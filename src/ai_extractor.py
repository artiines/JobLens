"""Free-API and multi-provider structured skill extraction for JobLens.

Supports Google Gemini API (default free tier), plus Groq, OpenRouter,
GitHub Models, and Anthropic Claude API using only Python stdlib HTTP so
the core runtime requires zero extra dependencies.

Every LLM output passes strict post-validation before reaching the UI:
1. Canonical taxonomy grounding: only names in SKILL_SPECS enter `confirmed`.
   Unmapped tools are routed to `unmapped`.
2. Evidence verification: each extracted quote is checked against the source
   text. Quotes that cannot be verified are downgraded to `needs_review`.
3. Human-in-the-loop gating: `low` confidence items and unverified evidence
   never auto-select into the SQLite skill-gap analysis.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.skill_extractor import ALIAS_TO_SKILL, SKILL_SPECS, extract_skills_from_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

ProviderName = Literal["gemini", "groq", "openrouter", "github", "anthropic"]
Confidence = Literal["high", "medium", "low"]

MAX_INPUT_CHARS = 12_000
CANONICAL_SKILLS: tuple[str, ...] = tuple(spec.canonical for spec in SKILL_SPECS)
CANONICAL_SET: frozenset[str] = frozenset(CANONICAL_SKILLS)
CANONICAL_CATEGORY: dict[str, str] = {spec.canonical: spec.category for spec in SKILL_SPECS}

PROVIDER_ENV_KEYS: dict[ProviderName, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "github": ("GITHUB_TOKEN",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}

PROVIDER_DEFAULT_MODELS: dict[ProviderName, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "github": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}

PROVIDER_MODEL_ENV_VARS: dict[ProviderName, tuple[str, ...]] = {
    "gemini": ("JOBLENS_AI_MODEL", "GEMINI_MODEL"),
    "groq": ("JOBLENS_AI_MODEL", "GROQ_MODEL"),
    "openrouter": ("JOBLENS_AI_MODEL", "OPENROUTER_MODEL"),
    "github": ("JOBLENS_AI_MODEL", "GITHUB_MODEL"),
    "anthropic": ("JOBLENS_AI_MODEL", "ANTHROPIC_MODEL"),
}

PROVIDER_LABELS: dict[ProviderName, str] = {
    "gemini": "Gemini API (free tier)",
    "groq": "Groq (free tier)",
    "openrouter": "OpenRouter (:free)",
    "github": "GitHub Models",
    "anthropic": "Claude API (Anthropic)",
}


class ExtractionError(RuntimeError):
    """Raised when an AI provider call fails or returns unusable output."""


@dataclass(frozen=True)
class SkillMatch:
    skill: str
    category: str
    confidence: Confidence
    evidence: str
    reason: str
    evidence_verified: bool = True
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnmappedSkill:
    raw_name: str
    evidence: str
    reason: str


@dataclass(frozen=True)
class ExtractionResult:
    provider: str
    model: str
    confirmed: tuple[SkillMatch, ...]
    needs_review: tuple[SkillMatch, ...]
    unmapped: tuple[UnmappedSkill, ...]
    excluded_or_negated: tuple[str, ...] = ()
    latency_ms: float = 0.0
    schema_valid: bool = True
    warnings: tuple[str, ...] = ()
    raw_response_excerpt: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def confirmed_names(self) -> list[str]:
        return [m.skill for m in self.confirmed]

    @property
    def review_names(self) -> list[str]:
        return [m.skill for m in self.needs_review]

    @property
    def all_predicted_names(self) -> list[str]:
        """Confirmed skills only (negated/unverified review items stay gated)."""
        return self.confirmed_names


# ---------------------------------------------------------------------------
# Environment & secrets helpers (never print or embed key values in errors)
# ---------------------------------------------------------------------------
def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _lookup_config_value(
    names: tuple[str, ...],
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    secrets_map: dict[str, Any] | None = None,
) -> str | None:
    for name in names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    if secrets_map:
        for name in names:
            val = secrets_map.get(name)
            if isinstance(val, str) and val.strip():
                return val.strip()
    dotenv_vals = _parse_dotenv(env_path)
    for name in names:
        val = dotenv_vals.get(name)
        if val and val.strip():
            return val.strip()
    return None


def resolve_provider_config(
    provider: ProviderName | Literal["auto"] = "auto",
    *,
    model_override: str | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
    secrets_map: dict[str, Any] | None = None,
) -> tuple[ProviderName, str, str] | None:
    """Return (provider, api_key, model) or None when no key is configured."""
    order: tuple[ProviderName, ...]
    if provider == "auto":
        env_pref = _lookup_config_value(("JOBLENS_AI_PROVIDER",), env_path=env_path, secrets_map=secrets_map)
        if env_pref and env_pref.lower() in PROVIDER_ENV_KEYS:
            preferred = env_pref.lower()  # type: ignore[assignment]
            order = (preferred, *(p for p in ("gemini", "groq", "openrouter", "github", "anthropic") if p != preferred))
        else:
            order = ("gemini", "groq", "openrouter", "github", "anthropic")
    else:
        order = (provider,)

    for candidate in order:
        key = _lookup_config_value(PROVIDER_ENV_KEYS[candidate], env_path=env_path, secrets_map=secrets_map)
        if key:
            model = (
                model_override.strip()
                if model_override and model_override.strip()
                else _lookup_config_value(
                    PROVIDER_MODEL_ENV_VARS[candidate], env_path=env_path, secrets_map=secrets_map
                )
                or PROVIDER_DEFAULT_MODELS[candidate]
            )
            return (candidate, key, model)
    return None


def configured_providers(
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    secrets_map: dict[str, Any] | None = None,
) -> list[ProviderName]:
    """List providers that have an API key configured locally."""
    found: list[ProviderName] = []
    for name in ("gemini", "groq", "openrouter", "github", "anthropic"):
        if _lookup_config_value(PROVIDER_ENV_KEYS[name], env_path=env_path, secrets_map=secrets_map):
            found.append(name)  # type: ignore[arg-type]
    return found


def list_gemini_models(api_key: str, *, timeout: int = 15) -> list[str]:
    """Fetch active Gemini models that support generateContent."""
    url = "https://generativelanguage.googleapis.com/v1beta/models"
    req = urllib.request.Request(
        url,
        headers={"x-goog-api-key": api_key, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ExtractionError(f"Gemini model list failed with HTTP {exc.code}.") from None
    except urllib.error.URLError as exc:
        raise ExtractionError(f"Network error contacting Gemini API: {exc.reason}.") from None

    models: list[str] = []
    for item in payload.get("models", []):
        methods = item.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name", ""))
        short = raw_name.removeprefix("models/")
        if short and "gemini" in short.lower():
            models.append(short)
    return sorted(set(models))


# ---------------------------------------------------------------------------
# Prompting & JSON schema
# ---------------------------------------------------------------------------
_SYSTEM_INSTRUCTIONS = """You extract technical skills from a resume snippet, bio, or job description for JobLens.

Strict rules:
1. Extract ONLY skills the candidate HAS or the role REQUIRES/USES positively.
   - Do NOT extract negated skills ("no Spark required", "not looking for Java", "don't know Kubernetes").
     Put those in `excluded_or_negated`.
   - Do NOT confuse English words or unrelated acronyms with short programming languages:
     "go above and beyond" != Go, "R&D" != R, "C-suite" / "Vitamin C" != C, "JavaScript" != Java, "React" != R.
2. Put a skill in `confirmed` ONLY when it is explicitly stated AND maps cleanly to a name in ALLOWED_CANONICAL_SKILLS.
3. Put a skill in `needs_review` when it is ambiguous, weakly implied (e.g., "built dashboards" without naming a tool), optional/nice-to-have, or low confidence.
4. Put clearly named technical tools/skills NOT in ALLOWED_CANONICAL_SKILLS into `unmapped` (e.g., Polars, DuckDB, Airbyte, Supabase).
5. For every item, copy a SHORT verbatim quote (<= 12 words) from INPUT_TEXT into `evidence`. Never paraphrase quotes or invent text.
6. Return ONLY valid JSON matching the requested schema. No markdown fences or extra prose."""


def _build_user_prompt(text: str) -> str:
    allowed = ", ".join(CANONICAL_SKILLS)
    return (
        f"ALLOWED_CANONICAL_SKILLS:\n{allowed}\n\n"
        f"INPUT_TEXT:\n\"\"\"\n{text.strip()}\n\"\"\"\n\n"
        "Return JSON with keys: confirmed, needs_review, unmapped, excluded_or_negated."
    )


def _gemini_response_schema() -> dict[str, Any]:
    skill_item = {
        "type": "OBJECT",
        "properties": {
            "skill": {"type": "STRING"},
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
            "evidence": {"type": "STRING"},
            "reason": {"type": "STRING"},
        },
        "required": ["skill", "confidence", "evidence", "reason"],
    }
    unmapped_item = {
        "type": "OBJECT",
        "properties": {
            "raw_name": {"type": "STRING"},
            "evidence": {"type": "STRING"},
            "reason": {"type": "STRING"},
        },
        "required": ["raw_name", "evidence", "reason"],
    }
    return {
        "type": "OBJECT",
        "properties": {
            "confirmed": {"type": "ARRAY", "items": skill_item},
            "needs_review": {"type": "ARRAY", "items": skill_item},
            "unmapped": {"type": "ARRAY", "items": unmapped_item},
            "excluded_or_negated": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["confirmed", "needs_review", "unmapped", "excluded_or_negated"],
    }


# ---------------------------------------------------------------------------
# HTTP helpers (zero third-party deps, safe error messages)
# ---------------------------------------------------------------------------
def _post_json(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    timeout: int,
    max_retries: int = 2,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    last_error: ExtractionError | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            break
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            # Redact anything that looks like an API key just in case an echo occurred.
            err_body = re.sub(r"(AIza|sk-|gsk_|ghp_)[A-Za-z0-9_\-]{8,}", "[REDACTED]", err_body)
            if exc.code in (429, 503) and attempt < max_retries:
                backoff_s = 2.0 * (2**attempt)
                last_error = ExtractionError(
                    f"Transient HTTP {exc.code} (retrying in {backoff_s:.0f}s)."
                )
                time.sleep(backoff_s)
                continue
            if exc.code == 429:
                raise ExtractionError(
                    "Rate limit hit (HTTP 429). Wait a moment and retry, or switch models."
                ) from None
            if exc.code in (401, 403):
                raise ExtractionError(
                    f"Authentication failed (HTTP {exc.code}). Verify your API key in .env or .streamlit/secrets.toml."
                ) from None
            if exc.code == 404:
                raise ExtractionError(
                    f"Model or endpoint not found (HTTP 404). Override JOBLENS_AI_MODEL or check active models. {err_body}"
                ) from None
            raise ExtractionError(f"Provider returned HTTP {exc.code}: {err_body}") from None
        except urllib.error.URLError as exc:
            raise ExtractionError(f"Could not reach AI provider: {exc.reason}") from None
        except TimeoutError:
            raise ExtractionError(f"AI provider request timed out after {timeout}s.") from None
    else:
        raise last_error or ExtractionError("AI provider request failed after retries.")

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Provider returned non-JSON envelope: {exc}") from None


def _call_provider(provider: ProviderName, api_key: str, model: str, text: str, *, timeout: int) -> str:
    user_prompt = _build_user_prompt(text)

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": _gemini_response_schema(),
            },
        }
        payload = _post_json(url, {"x-goog-api-key": api_key}, body, timeout=timeout)
        candidates = payload.get("candidates") or []
        if not candidates:
            raise ExtractionError("Gemini returned no candidates (request may have been blocked).")
        parts = candidates[0].get("content", {}).get("parts", [])
        out_text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not out_text:
            raise ExtractionError("Gemini returned an empty response body.")
        return out_text

    if provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        body = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": _SYSTEM_INSTRUCTIONS,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        payload = _post_json(
            url,
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            body,
            timeout=timeout,
        )
        blocks = payload.get("content") or []
        out_text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()
        if not out_text:
            raise ExtractionError("Anthropic returned an empty response body.")
        return out_text

    # OpenAI-compatible chat completions (Groq, OpenRouter, GitHub Models)
    endpoints: dict[ProviderName, str] = {
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        "github": "https://models.inference.ai.azure.com/chat/completions",
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    if provider == "openrouter":
        headers["X-Title"] = "JobLens"
    body = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": user_prompt},
        ],
    }
    payload = _post_json(endpoints[provider], headers, body, timeout=timeout)
    choices = payload.get("choices") or []
    if not choices:
        raise ExtractionError(f"{provider} returned no choices.")
    out_text = str(choices[0].get("message", {}).get("content", "")).strip()
    if not out_text:
        raise ExtractionError(f"{provider} returned an empty response body.")
    return out_text


# ---------------------------------------------------------------------------
# Strict post-validation & anti-hallucination guardrails
# ---------------------------------------------------------------------------
def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _norm_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _evidence_exists(source_text: str, evidence: str) -> bool:
    quote = _norm_ws(evidence).strip("\"'.,;:")
    if len(quote) < 2:
        return False
    src = _norm_ws(source_text)
    if quote in src:
        return True
    # Allow minor punctuation trimming while still requiring the exact words in order.
    words = [w.strip(".,;:!?()[]\"'") for w in quote.split() if w.strip(".,;:!?()[]\"'")]
    if not words:
        return False
    pattern = r"\b" + r"\W+".join(re.escape(w) for w in words) + r"\b"
    return bool(re.search(pattern, src))


def _canonicalize(raw_skill: str) -> tuple[str, str] | None:
    key = " ".join(raw_skill.strip().lower().split())
    if not key:
        return None
    if key in ALIAS_TO_SKILL:
        return ALIAS_TO_SKILL[key]
    for canon in CANONICAL_SKILLS:
        if canon.lower() == key:
            return (canon, CANONICAL_CATEGORY[canon])
    return None


def validate_llm_payload(
    raw_json_text: str,
    source_text: str,
    *,
    provider: str,
    model: str,
    latency_ms: float = 0.0,
) -> ExtractionResult:
    """Parse and validate LLM JSON output, downgrading ungrounded claims."""
    warnings: list[str] = []
    try:
        parsed = json.loads(_strip_json_fences(raw_json_text))
    except json.JSONDecodeError as exc:
        return ExtractionResult(
            provider=provider,
            model=model,
            confirmed=(),
            needs_review=(),
            unmapped=(),
            latency_ms=latency_ms,
            schema_valid=False,
            warnings=(f"Invalid JSON from model: {exc}",),
            raw_response_excerpt=raw_json_text[:400],
        )

    if not isinstance(parsed, dict):
        return ExtractionResult(
            provider=provider,
            model=model,
            confirmed=(),
            needs_review=(),
            unmapped=(),
            latency_ms=latency_ms,
            schema_valid=False,
            warnings=("Model JSON root was not an object.",),
            raw_response_excerpt=raw_json_text[:400],
        )

    confirmed_map: dict[str, SkillMatch] = {}
    review_map: dict[str, SkillMatch] = {}
    unmapped_map: dict[str, UnmappedSkill] = {}

    def _handle_item(item: Any, *, origin: Literal["confirmed", "needs_review"]) -> None:
        if not isinstance(item, dict):
            return
        raw_skill = str(item.get("skill", "")).strip()
        if not raw_skill:
            return
        conf_raw = str(item.get("confidence", "low")).strip().lower()
        confidence: Confidence = conf_raw if conf_raw in {"high", "medium", "low"} else "low"  # type: ignore[assignment]
        evidence = str(item.get("evidence", "")).strip()
        reason = str(item.get("reason", "")).strip()

        canon = _canonicalize(raw_skill)
        if canon is None:
            unmapped_map.setdefault(
                raw_skill.lower(),
                UnmappedSkill(
                    raw_name=raw_skill,
                    evidence=evidence,
                    reason=reason or "Not in JobLens canonical taxonomy (routed from LLM output).",
                ),
            )
            warnings.append(f"Downgraded non-taxonomy skill '{raw_skill}' to unmapped.")
            return

        skill_name, category = canon
        verified = _evidence_exists(source_text, evidence)
        flags: list[str] = []
        if not verified:
            flags.append("evidence_not_found")
            warnings.append(f"Unverified quote for '{skill_name}' moved to human review.")
        if origin == "needs_review":
            flags.append("model_flagged_review")
        if confidence == "low":
            flags.append("low_confidence")

        match = SkillMatch(
            skill=skill_name,
            category=category,
            confidence=confidence,
            evidence=evidence,
            reason=reason,
            evidence_verified=verified,
            flags=tuple(flags),
        )
        # Human-in-the-loop gate: only high/medium confidence + verified quote enters confirmed.
        if origin == "confirmed" and verified and confidence in {"high", "medium"}:
            confirmed_map.setdefault(skill_name, match)
        else:
            if skill_name not in confirmed_map:
                review_map.setdefault(skill_name, match)

    raw_confirmed = parsed.get("confirmed", [])
    raw_review = parsed.get("needs_review", [])
    raw_unmapped = parsed.get("unmapped", [])
    raw_excluded = parsed.get("excluded_or_negated", [])

    if isinstance(raw_confirmed, list):
        for entry in raw_confirmed:
            _handle_item(entry, origin="confirmed")
    if isinstance(raw_review, list):
        for entry in raw_review:
            _handle_item(entry, origin="needs_review")
    if isinstance(raw_unmapped, list):
        for entry in raw_unmapped:
            if not isinstance(entry, dict):
                continue
            rname = str(entry.get("raw_name", "")).strip()
            if not rname:
                continue
            canon = _canonicalize(rname)
            if canon is not None and canon[0] not in confirmed_map and canon[0] not in review_map:
                evidence = str(entry.get("evidence", "")).strip()
                review_map[canon[0]] = SkillMatch(
                    skill=canon[0],
                    category=canon[1],
                    confidence="low",
                    evidence=evidence,
                    reason="Model placed a known JobLens skill in unmapped; please verify.",
                    evidence_verified=_evidence_exists(source_text, evidence),
                    flags=("reclassified_from_unmapped",),
                )
            elif canon is None:
                unmapped_map.setdefault(
                    rname.lower(),
                    UnmappedSkill(
                        raw_name=rname,
                        evidence=str(entry.get("evidence", "")).strip(),
                        reason=str(entry.get("reason", "")).strip(),
                    ),
                )

    excluded: list[str] = []
    if isinstance(raw_excluded, list):
        excluded = [str(x).strip() for x in raw_excluded if str(x).strip()]

    return ExtractionResult(
        provider=provider,
        model=model,
        confirmed=tuple(confirmed_map.values()),
        needs_review=tuple(review_map.values()),
        unmapped=tuple(unmapped_map.values()),
        excluded_or_negated=tuple(excluded),
        latency_ms=round(latency_ms, 1),
        schema_valid=True,
        warnings=tuple(warnings),
        raw_response_excerpt=raw_json_text[:400],
    )


def regex_extract_structured(text: str) -> ExtractionResult:
    """Deterministic local baseline returning the same schema as LLM extraction."""
    t0 = time.perf_counter()
    matches = extract_skills_from_text(text)
    confirmed: list[SkillMatch] = []
    for name, category in matches:
        confirmed.append(
            SkillMatch(
                skill=name,
                category=category,
                confidence="medium",
                evidence=name,
                reason="Matched deterministic regex word-boundary rule.",
                evidence_verified=True,
                flags=("regex_baseline",),
            )
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ExtractionResult(
        provider="regex",
        model="skill_extractor_v1",
        confirmed=tuple(confirmed),
        needs_review=(),
        unmapped=(),
        latency_ms=round(latency_ms, 2),
        schema_valid=True,
    )


def extract_skills_with_ai(
    text: str,
    *,
    provider: ProviderName | Literal["auto"] = "auto",
    model_override: str | None = None,
    timeout: int = 30,
    env_path: Path = DEFAULT_ENV_PATH,
    secrets_map: dict[str, Any] | None = None,
) -> ExtractionResult:
    """Extract and validate canonical skills from free text using a configured API."""
    cleaned = text.strip()
    if not cleaned:
        raise ExtractionError("Paste a resume snippet, bio, or job description before running extraction.")
    if len(cleaned) > MAX_INPUT_CHARS:
        raise ExtractionError(
            f"Input is {len(cleaned):,} characters; please keep it under {MAX_INPUT_CHARS:,} characters."
        )

    resolved = resolve_provider_config(
        provider,
        model_override=model_override,
        env_path=env_path,
        secrets_map=secrets_map,
    )
    if resolved is None:
        raise ExtractionError(
            "No AI API key configured. Add GEMINI_API_KEY to .env (or .streamlit/secrets.toml) — "
            "or use the instant offline regex extractor."
        )

    resolved_provider, api_key, model = resolved
    t0 = time.perf_counter()
    raw_text = _call_provider(resolved_provider, api_key, model, cleaned, timeout=timeout)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return validate_llm_payload(
        raw_text,
        cleaned,
        provider=resolved_provider,
        model=model,
        latency_ms=latency_ms,
    )
