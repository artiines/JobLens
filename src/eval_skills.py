"""Reproducible evaluation harness comparing regex baseline vs. LLM extractors.

Usage:
    # Run offline deterministic regex baseline only (no API key needed)
    python -m src.eval_skills --baseline-only

    # Compare regex baseline vs. Google Gemini API free tier
    python -m src.eval_skills --provider gemini

    # Test a subset quickly or slow down for free-tier RPM limits
    python -m src.eval_skills --provider gemini --limit 15 --delay 2.0

    # List active Gemini models available to your key
    python -m src.eval_skills --list-gemini-models

Never fabricates API scores: if no API key is configured, only the verified
regex baseline is recorded and LLM comparison is marked pending.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.ai_extractor import (
    CANONICAL_SET,
    ExtractionError,
    ExtractionResult,
    ProviderName,
    extract_skills_with_ai,
    list_gemini_models,
    regex_extract_structured,
    resolve_provider_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "eval" / "benchmark.jsonl"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "eval" / "results.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "eval" / "REPORT.md"


def load_benchmark(path: Path = DEFAULT_BENCHMARK_PATH) -> list[dict[str, Any]]:
    """Load JSONL benchmark and verify all expected_skills exist in SKILL_SPECS."""
    cases: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        case = json.loads(line)
        unknown = [s for s in case.get("expected_skills", []) if s not in CANONICAL_SET]
        if unknown:
            raise ValueError(
                f"Benchmark {path}:{line_no} ({case.get('id')}) contains unknown canonical skills: {unknown}"
            )
        cases.append(case)
    return cases


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def score_predictions(
    cases: list[dict[str, Any]],
    results: list[ExtractionResult],
) -> dict[str, Any]:
    """Compute micro P/R/F1, exact-match rate, category breakdown, and error audit."""
    if len(cases) != len(results):
        raise ValueError("Case count and result count must match.")

    total_tp = total_fp = total_fn = 0
    rev_tp = rev_fp = rev_fn = 0
    ok_tp = ok_fp = ok_fn = 0
    exact_matches = 0
    schema_valid_count = 0
    review_items_total = 0
    unverified_quotes_total = 0
    errors_count = 0
    latencies: list[float] = []

    by_cat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])  # tp, fp, fn, n, exact
    fp_skills: Counter[str] = Counter()
    fn_skills: Counter[str] = Counter()
    failure_examples: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []

    for case, res in zip(cases, results):
        expected = set(case["expected_skills"])
        predicted = set(res.all_predicted_names)
        cat = str(case.get("category", "uncategorized"))

        tp_set = expected & predicted
        fp_set = predicted - expected
        fn_set = expected - predicted

        tp, fp, fn = len(tp_set), len(fp_set), len(fn_set)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        by_cat_counts[cat][0] += tp
        by_cat_counts[cat][1] += fp
        by_cat_counts[cat][2] += fn
        by_cat_counts[cat][3] += 1

        combined = predicted | set(res.review_names)
        rev_tp += len(expected & combined)
        rev_fp += len(combined - expected)
        rev_fn += len(expected - combined)

        if not res.extra.get("error"):
            ok_tp += tp
            ok_fp += fp
            ok_fn += fn

        if fp == 0 and fn == 0:
            exact_matches += 1
            by_cat_counts[cat][4] += 1
        else:
            if len(failure_examples) < 16:
                failure_examples.append(
                    {
                        "id": case["id"],
                        "category": cat,
                        "text": case["text"],
                        "expected": sorted(expected),
                        "predicted": sorted(predicted),
                        "false_positives": sorted(fp_set),
                        "false_negatives": sorted(fn_set),
                        "needs_review": sorted(res.review_names),
                        "notes": case.get("notes", ""),
                    }
                )

        fp_skills.update(fp_set)
        fn_skills.update(fn_set)
        if res.schema_valid:
            schema_valid_count += 1
        if res.extra.get("error"):
            errors_count += 1
        review_items_total += len(res.needs_review)
        unverified_quotes_total += sum(
            1 for m in (*res.confirmed, *res.needs_review) if not m.evidence_verified
        )
        if res.latency_ms > 0:
            latencies.append(res.latency_ms)

        per_case.append(
            {
                "id": case["id"],
                "category": cat,
                "expected": sorted(expected),
                "predicted": sorted(predicted),
                "needs_review": sorted(res.review_names),
                "unmapped": [u.raw_name for u in res.unmapped],
                "fp": sorted(fp_set),
                "fn": sorted(fn_set),
                "exact_match": fp == 0 and fn == 0,
                "latency_ms": res.latency_ms,
                "warnings": list(res.warnings),
            }
        )

    overall = _prf(total_tp, total_fp, total_fn)
    with_review = _prf(rev_tp, rev_fp, rev_fn)
    excluding_api_errors = _prf(ok_tp, ok_fp, ok_fn)
    by_category = {
        cat: {**_prf(vals[0], vals[1], vals[2]), "cases": vals[3], "exact_matches": vals[4]}
        for cat, vals in sorted(by_cat_counts.items())
    }
    lat_arr = np.asarray(latencies, dtype=float) if latencies else np.array([], dtype=float)

    n = len(cases)
    first_res = results[0] if results else None
    return {
        "provider": first_res.provider if first_res else "unknown",
        "model": first_res.model if first_res else "unknown",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "num_cases": n,
        "overall": overall,
        "with_review_queue": with_review,
        "excluding_api_errors": excluding_api_errors,
        "exact_match_rate": round(exact_matches / n, 4) if n else 0.0,
        "exact_matches": exact_matches,
        "schema_valid_rate": round(schema_valid_count / n, 4) if n else 0.0,
        "api_errors": errors_count,
        "review_items_flagged": review_items_total,
        "unverified_evidence_downgraded": unverified_quotes_total,
        "latency_ms_median": round(float(np.median(lat_arr)), 2) if lat_arr.size else 0.0,
        "latency_ms_p95": round(float(np.percentile(lat_arr, 95)), 2) if lat_arr.size else 0.0,
        "by_category": by_category,
        "top_false_positives": fp_skills.most_common(10),
        "top_false_negatives": fn_skills.most_common(10),
        "failure_examples": failure_examples,
        "per_case": per_case,
    }


def _run_extractor_on_cases(
    cases: list[dict[str, Any]],
    *,
    mode: str,
    model_override: str | None = None,
    delay_sec: float = 0.0,
    timeout: int = 30,
) -> list[ExtractionResult]:
    results: list[ExtractionResult] = []
    for idx, case in enumerate(cases, start=1):
        if mode == "regex":
            res = regex_extract_structured(case["text"])
        else:
            try:
                res = extract_skills_with_ai(
                    case["text"],
                    provider=mode,  # type: ignore[arg-type]
                    model_override=model_override,
                    timeout=timeout,
                )
            except ExtractionError as exc:
                res = ExtractionResult(
                    provider=mode,
                    model=model_override or "error",
                    confirmed=(),
                    needs_review=(),
                    unmapped=(),
                    schema_valid=False,
                    warnings=(str(exc),),
                    extra={"error": str(exc)},
                )
            print(
                f"  [{idx:>2}/{len(cases)}] {case['id']} -> "
                f"{len(res.confirmed)} confirmed, {len(res.needs_review)} review, {res.latency_ms:.0f} ms"
                + (f" (WARN: {res.warnings[0]})" if res.warnings else ""),
                flush=True,
            )
            if delay_sec > 0 and idx < len(cases):
                time.sleep(delay_sec)
        results.append(res)
    return results


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Generate a concise, honest Markdown evaluation report from results.json."""
    runs: dict[str, dict[str, Any]] = payload.get("runs", {})
    lines: list[str] = [
        "# JobLens Skill Extraction Evaluation Report",
        "",
        f"- **Benchmark:** `{payload.get('benchmark_path', 'eval/benchmark.jsonl')}` "
        f"({payload.get('benchmark_cases', 0)} hand-labeled cases across 6 categories)",
        f"- **Last updated (UTC):** `{payload.get('updated_at_utc', 'unknown')}`",
        "- **Scope:** Compares deterministic regex rules (`src/skill_extractor.py`) against "
        "optional free-API LLM structured extraction (`src/ai_extractor.py`). "
        "All numbers below come directly from executed runs — no synthetic LLM scores are recorded.",
        "",
        "## Summary comparison",
        "",
        "| Run | Model | Cases | Precision | Recall | F1 | Exact match | Schema valid | Median ms | Flagged for review |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, run in runs.items():
        ov = run["overall"]
        wr = run.get("with_review_queue")
        wr_note = f" (w/ review: **{wr['f1']:.3f}**)" if wr and run.get("review_items_flagged", 0) > 0 else ""
        lines.append(
            f"| `{key}` | `{run['model']}` | {run['num_cases']} | "
            f"{ov['precision']:.3f} | {ov['recall']:.3f} | **{ov['f1']:.3f}**{wr_note} | "
            f"{run['exact_match_rate']:.1%} ({run['exact_matches']}/{run['num_cases']}) | "
            f"{run['schema_valid_rate']:.1%} | {run['latency_ms_median']:.1f} | "
            f"{run['review_items_flagged']} |"
        )

    if len(runs) == 1 and "regex" in runs:
        lines.extend(
            [
                "",
                "> **LLM comparison status:** Pending local API key. Add `GEMINI_API_KEY` to `.env` "
                "(free tier at Google AI Studio) and run `python -m src.eval_skills --provider gemini` "
                "to append live Gemini results to this report.",
            ]
        )

    lines.extend(["", "## F1 and exact match by error category", ""])
    cats = sorted({c for r in runs.values() for c in r.get("by_category", {})})
    run_keys = list(runs.keys())
    header = "| Category | Cases | " + " | ".join(f"`{k}` F1 (P/R, exact)" for k in run_keys) + " |"
    sep = "| --- | ---: | " + " | ".join("---:" for _ in run_keys) + " |"
    lines.extend([header, sep])
    for cat in cats:
        sample_n = max(runs[k]["by_category"].get(cat, {}).get("cases", 0) for k in run_keys)
        row_cells = []
        for k in run_keys:
            m = runs[k]["by_category"].get(cat)
            if not m:
                row_cells.append("—")
            else:
                exact_str = f"{m.get('exact_matches', 0)}/{m['cases']}" if "exact_matches" in m else "n/a"
                row_cells.append(f"**{m['f1']:.3f}** ({m['precision']:.2f}/{m['recall']:.2f}, {exact_str})")
        lines.append(f"| `{cat}` | {sample_n} | " + " | ".join(row_cells) + " |")
    lines.append("")
    lines.append("_Note: On `no_skills_or_soft` (0 expected skills), any single false positive yields `F1 = 0.000`; use exact match (e.g., `7/8`) to read true specificity._")

    for key, run in runs.items():
        lines.extend(["", f"## Error audit: `{key}` (`{run['model']}`)", ""])
        fp_list = run.get("top_false_positives", [])
        fn_list = run.get("top_false_negatives", [])
        lines.append(
            "- **Top false positives:** "
            + (", ".join(f"`{s}` ({c})" for s, c in fp_list) if fp_list else "none")
        )
        lines.append(
            "- **Top false negatives:** "
            + (", ".join(f"`{s}` ({c})" for s, c in fn_list) if fn_list else "none")
        )
        if run.get("unverified_evidence_downgraded", 0):
            lines.append(
                f"- **Hallucinated/unverified quotes downgraded to review:** "
                f"{run['unverified_evidence_downgraded']}"
            )
        if run.get("api_errors", 0):
            ex_err = run.get("excluding_api_errors")
            suffix = (
                f" (on successful calls only: P={ex_err['precision']:.3f}, "
                f"R={ex_err['recall']:.3f}, F1={ex_err['f1']:.3f})"
                if ex_err
                else ""
            )
            lines.append(f"- **API errors during run:** {run['api_errors']}{suffix}")

        examples = run.get("failure_examples", [])[:10]
        if examples:
            lines.extend(["", "| Case | Category | False positives | False negatives | Why it matters |", "| --- | --- | --- | --- | --- |"])
            for ex in examples:
                fps = ", ".join(ex["false_positives"]) or "—"
                fns = ", ".join(ex["false_negatives"]) or "—"
                note = str(ex.get("notes", "")).replace("|", "/")
                lines.append(f"| `{ex['id']}` | `{ex['category']}` | {fps} | {fns} | {note} |")

    lines.extend(
        [
            "",
            "## Where a human must stay in the loop",
            "",
            "1. **Negation & legacy stack mentions:** Regex rules cannot tell whether a skill is required or excluded (\"no Kubernetes required\", \"migrated off Oracle\").",
            "2. **English homographs & substrings:** Words like `excel` or `spark` trigger false positives unless context is checked.",
            "3. **Unverified evidence quotes:** `src/ai_extractor.py` checks every LLM-quoted snippet against the input text and automatically routes unverified or low-confidence skills into the manual review queue instead of auto-selecting them.",
            "4. **Out-of-taxonomy tools:** Tools such as `Polars`, `DuckDB`, or `Dagster` do not appear in the 2023 historical SQLite snapshot; users should keep them labeled as unmapped instead of mapping them to unrelated skills.",
            "5. **Salary & demand math:** Neither regex nor the LLM computes market percentages or median salaries — every number displayed in JobLens comes directly from SQLite/NumPy.",
            "",
        ]
    )
    return "\n".join(lines)


def _save_outputs(
    payload: dict[str, Any],
    results_path: Path,
    report_path: Path,
) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.write_text(render_markdown_report(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate regex vs. free-API skill extraction.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--provider",
        choices=("auto", "gemini", "groq", "openrouter", "github", "anthropic"),
        default="gemini",
        help="LLM provider to compare against regex (default: gemini).",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional model override.")
    parser.add_argument("--baseline-only", action="store_true", help="Run offline regex baseline only.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of cases to run.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between API calls (default: 1.0).")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout per request (default: 30).")
    parser.add_argument("--list-gemini-models", action="store_true", help="List active Gemini models for your key.")
    args = parser.parse_args(argv)

    if args.list_gemini_models:
        resolved = resolve_provider_config("gemini")
        if resolved is None:
            print("No GEMINI_API_KEY found in environment or .env.", file=sys.stderr)
            return 1
        models = list_gemini_models(resolved[1])
        print("Active Gemini generateContent models:")
        for m in models:
            print(f"  - {m}")
        return 0

    cases = load_benchmark(args.benchmark)
    if args.limit is not None and args.limit > 0:
        cases = cases[: args.limit]

    existing_runs: dict[str, dict[str, Any]] = {}
    if args.results.is_file():
        try:
            old = json.loads(args.results.read_text(encoding="utf-8"))
            if isinstance(old.get("runs"), dict):
                existing_runs = old["runs"]
        except json.JSONDecodeError:
            existing_runs = {}

    print(f"Loaded {len(cases)} benchmark cases from {args.benchmark}")
    print("Running deterministic regex baseline...")
    regex_results = _run_extractor_on_cases(cases, mode="regex")
    regex_summary = score_predictions(cases, regex_results)
    existing_runs["regex"] = regex_summary
    ov = regex_summary["overall"]
    print(
        f"  regex: P={ov['precision']:.3f} R={ov['recall']:.3f} F1={ov['f1']:.3f} "
        f"exact={regex_summary['exact_matches']}/{len(cases)}"
    )

    if not args.baseline_only:
        resolved = resolve_provider_config(args.provider, model_override=args.model)
        if resolved is None:
            print(
                f"\nNo API key found for provider '{args.provider}'. "
                "Add GEMINI_API_KEY to .env (free at https://aistudio.google.com/apikey) "
                "and re-run without --baseline-only. Saving regex baseline only."
            )
        else:
            prov_name, _, model_name = resolved
            print(f"\nRunning {prov_name} ({model_name}) on {len(cases)} cases (delay={args.delay}s)...")
            ai_results = _run_extractor_on_cases(
                cases,
                mode=prov_name,
                model_override=model_name,
                delay_sec=args.delay,
                timeout=args.timeout,
            )
            ai_summary = score_predictions(cases, ai_results)
            run_key = f"{prov_name}:{model_name}" if args.limit else prov_name
            existing_runs[run_key] = ai_summary
            aov = ai_summary["overall"]
            print(
                f"  {run_key}: P={aov['precision']:.3f} R={aov['recall']:.3f} F1={aov['f1']:.3f} "
                f"exact={ai_summary['exact_matches']}/{len(cases)} "
                f"errors={ai_summary['api_errors']}"
            )

    payload = {
        "benchmark_path": str(args.benchmark.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if args.benchmark.resolve().is_relative_to(PROJECT_ROOT.resolve())
        else str(args.benchmark),
        "benchmark_cases": len(cases),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runs": existing_runs,
    }
    _save_outputs(payload, args.results, args.report)
    print(f"\nSaved:\n  - {args.results}\n  - {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
