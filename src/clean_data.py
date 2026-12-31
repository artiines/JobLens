"""Dual-adapter ETL pipeline for JobLens.

Normalizes either:
- Luke Barousse's Data Jobs dataset (data/raw/data_jobs.csv, Apache-2.0, 2023)
- Kaggle's LinkedIn Job Postings dataset (data/raw/postings.csv, CC BY 4.0, 2023-2024)

into a single canonical SQLite database (data/cleaned/joblens.db) ready for SQL analytics
and the Streamlit dashboard.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.database import DEFAULT_DB_PATH, create_indexes_and_views, init_tables
from src.skill_extractor import (
    extract_skills_from_text,
    merge_skills,
    parse_lukebarousse_skills,
    parse_skill_list,
    normalize_skill,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"

SALARY_MIN_USD = 15_000.0
SALARY_MAX_USD = 1_000_000.0

PAY_PERIOD_MULTIPLIERS: dict[str, float] = {
    "YEARLY": 1.0,
    "YEAR": 1.0,
    "ANNUAL": 1.0,
    "MONTHLY": 12.0,
    "MONTH": 12.0,
    "BIWEEKLY": 26.0,
    "WEEKLY": 52.0,
    "WEEK": 52.0,
    "DAILY": 260.0,
    "DAY": 260.0,
    "HOURLY": 2080.0,
    "HOUR": 2080.0,
}

# Ordered regex rules to standardize raw LinkedIn titles into canonical role categories.
TITLE_ROLE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Machine Learning Engineer", re.compile(r"\b(?:machine\s+learning|ml)\s+(?:engineer|developer|architect|scientist)\b", re.I)),
    ("Senior Data Scientist", re.compile(r"\b(?:senior|sr\.?|lead|staff|principal)\s+data\s+scientist\b", re.I)),
    ("Data Scientist", re.compile(r"\bdata\s+scientist\b", re.I)),
    ("Senior Data Engineer", re.compile(r"\b(?:senior|sr\.?|lead|staff|principal)\s+(?:data|analytics)\s+engineer\b", re.I)),
    ("Data Engineer", re.compile(r"\b(?:data|analytics|etl|bi)\s+engineer\b", re.I)),
    ("Senior Data Analyst", re.compile(r"\b(?:senior|sr\.?|lead|staff|principal)\s+data\s+analyst\b", re.I)),
    ("Data Analyst", re.compile(r"\bdata\s+analyst\b", re.I)),
    ("Business Analyst", re.compile(r"\b(?:business\s+intelligence|bi|business)\s+analyst\b", re.I)),
    ("Cloud Engineer", re.compile(r"\bcloud\s+(?:engineer|architect)\b", re.I)),
    ("Software Engineer", re.compile(r"\b(?:software|backend|frontend|full[\s-]?stack)\s+(?:engineer|developer)\b", re.I)),
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = " ".join(str(value).strip().split())
    return text if text and text.lower() not in {"nan", "none", "null"} else None


def _clean_bool_int(value: Any) -> int | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isnan(float(value)):
            return None
        return 1 if float(value) > 0 else 0
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return 1
    if text in {"false", "0", "no", "n", "f"}:
        return 0
    return None


def _parse_iso_date(value: Any) -> str | None:
    if _is_missing(value):
        return None
    # Handle epoch milliseconds (LinkedIn original_listed_time / listed_time).
    if isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
        if not math.isfinite(num) or num <= 0:
            return None
        # LinkedIn timestamps are commonly milliseconds since Unix epoch.
        seconds = num / 1000.0 if num > 1e11 else num
        try:
            dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
            if 2000 <= dt.year <= 2035:
                return dt.strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            return None
        return None

    text = str(value).strip()
    if not text:
        return None
    # Fast path for strings starting with YYYY-MM-DD.
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        candidate = text[:10]
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            pass
    try:
        num = float(text)
        return _parse_iso_date(num)
    except ValueError:
        pass
    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def standardize_role(raw_title: str | None, existing_short: str | None = None) -> str:
    """Standardize job title into a canonical JobLens role category."""
    if existing_short:
        cleaned = _clean_text(existing_short)
        if cleaned:
            return cleaned
    title = _clean_text(raw_title) or "Other"
    for role_name, pattern in TITLE_ROLE_RULES:
        if pattern.search(title):
            return role_name
    return "Other"


def normalize_salary(
    *,
    yearly_avg: Any = None,
    hourly_avg: Any = None,
    min_salary: Any = None,
    med_salary: Any = None,
    max_salary: Any = None,
    pay_period: Any = None,
    currency: Any = None,
    allow_unknown_currency: bool = True,
) -> tuple[float | None, str | None, int]:
    """Return (annual_usd_or_none, original_rate_label, is_outlier_flag)."""
    curr = _clean_text(currency)
    if curr is not None and curr.upper() != "USD":
        return (None, f"NON_USD:{curr.upper()}", 0)
    if curr is None and not allow_unknown_currency:
        return (None, None, 0)

    def _to_float(val: Any) -> float | None:
        if _is_missing(val):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) and num > 0 else None

    annual: float | None = None
    rate_label: str | None = None

    yr = _to_float(yearly_avg)
    hr = _to_float(hourly_avg)
    if yr is not None:
        annual = yr
        rate_label = "YEARLY"
    elif hr is not None:
        annual = hr * 2080.0
        rate_label = "HOURLY"
    else:
        med = _to_float(med_salary)
        lo = _to_float(min_salary)
        hi = _to_float(max_salary)
        raw_amount: float | None = None
        if med is not None:
            raw_amount = med
        elif lo is not None and hi is not None:
            raw_amount = (lo + hi) / 2.0
        elif lo is not None:
            raw_amount = lo
        elif hi is not None:
            raw_amount = hi

        if raw_amount is not None:
            period = (_clean_text(pay_period) or "YEARLY").upper()
            mult = PAY_PERIOD_MULTIPLIERS.get(period)
            if mult is None:
                # Infer conservatively if period text is non-standard.
                mult = 2080.0 if raw_amount < 500 else (12.0 if raw_amount < 15_000 else 1.0)
                period = f"INFERRED_{period}"
            annual = raw_amount * mult
            rate_label = period

    if annual is None:
        return (None, None, 0)

    is_outlier = 1 if (annual < SALARY_MIN_USD or annual > SALARY_MAX_USD) else 0
    return (round(annual, 2), rate_label, is_outlier)


def _extract_state_or_city(location_raw: str | None, country: str | None) -> str | None:
    if not location_raw:
        return None
    text = location_raw.strip()
    if text.lower() in {"anywhere", "remote"}:
        return "Remote / Anywhere"
    if country and text.lower() == country.strip().lower():
        return f"Countrywide ({country})"
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) >= 2:
        # E.g. "San Francisco, CA" -> "San Francisco, CA"; "Austin, TX, USA" -> "Austin, TX"
        if len(parts) >= 3 and country and parts[-1].lower() in {country.lower(), "usa", "us", "united states"}:
            return ", ".join(parts[:2])
        return ", ".join(parts[:2])
    return text


def _infer_country_from_location(location_raw: str | None) -> str:
    """Infer country for LinkedIn postings (predominantly United States)."""
    if not location_raw:
        return "Unspecified"
    text = location_raw.strip()
    lower = text.lower()
    if lower in {"united states", "us", "usa"} or lower.endswith(", us") or lower.endswith(", usa"):
        return "United States"
    if re.search(r",\s*[A-Z]{2}$", text):
        return "United States"
    if "united kingdom" in lower or lower.endswith(", uk"):
        return "United Kingdom"
    if "canada" in lower:
        return "Canada"
    if "india" in lower:
        return "India"
    if "germany" in lower:
        return "Germany"
    if lower in {"remote", "anywhere"}:
        return "Unspecified"
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return parts[-1] if len(parts) >= 2 else "United States"


def _make_job_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.blake2b(
        "|".join("" if p is None else str(p).strip().lower() for p in parts).encode("utf-8"),
        digest_size=10,
    ).hexdigest()
    return f"{prefix}_{digest}"


def _detect_source(raw_dir: Path, requested: str, explicit_input: Path | None) -> tuple[str, Path]:
    if explicit_input is not None:
        path = Path(explicit_input)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        if requested == "auto":
            header = pd.read_csv(path, nrows=0).columns.tolist()
            if "job_title_short" in header or "job_skills" in header:
                return ("lukebarousse", path)
            return ("linkedin", path)
        return (requested, path)

    lb_path = raw_dir / "data_jobs.csv"
    li_path = raw_dir / "postings.csv"
    if requested == "lukebarousse":
        if not lb_path.exists():
            raise FileNotFoundError(f"Expected {lb_path}. Run `python -m src.download_data` first.")
        return ("lukebarousse", lb_path)
    if requested == "linkedin":
        if not li_path.exists():
            raise FileNotFoundError(f"Expected {li_path}. Place Kaggle LinkedIn postings.csv in {raw_dir}.")
        return ("linkedin", li_path)
    if li_path.exists() and not lb_path.exists():
        return ("linkedin", li_path)
    if lb_path.exists():
        return ("lukebarousse", lb_path)
    if li_path.exists():
        return ("linkedin", li_path)
    raise FileNotFoundError(
        f"No raw dataset found in {raw_dir}. Run `python -m src.download_data` "
        "or place LinkedIn postings.csv into data/raw/."
    )


def _normalize_schedule(value: Any) -> str | None:
    text = _clean_text(value)
    if not text:
        return None
    # Luke Barousse sometimes concatenates schedules like "Full-time and Contractor".
    lower = text.lower()
    if "full-time" in lower or "full time" in lower:
        return "Full-time"
    if "part-time" in lower or "part time" in lower:
        return "Part-time"
    if "intern" in lower:
        return "Internship"
    if "contract" in lower:
        return "Contract"
    if "temp" in lower:
        return "Temporary"
    return text.title()


def _dedup_key(company: str | None, title: str, location: str | None, posted_date: str | None) -> tuple[str, str, str, str]:
    return (
        (company or "").strip().lower(),
        title.strip().lower(),
        (location or "").strip().lower(),
        posted_date or "",
    )


def _load_linkedin_lookups(raw_dir: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load optional companies.csv and job_skills.csv alongside LinkedIn postings.csv."""
    company_map: dict[str, str] = {}
    companies_path = raw_dir / "companies.csv"
    if companies_path.exists():
        cdf = pd.read_csv(companies_path, usecols=lambda c: c in {"company_id", "name"}, dtype=str)
        if {"company_id", "name"}.issubset(cdf.columns):
            for cid, name in zip(cdf["company_id"], cdf["name"]):
                if _clean_text(cid) and _clean_text(name):
                    company_map[str(cid).strip()] = str(name).strip()

    skills_map: dict[str, list[str]] = {}
    job_skills_path = raw_dir / "job_skills.csv"
    if job_skills_path.exists():
        sdf = pd.read_csv(job_skills_path, usecols=lambda c: c in {"job_id", "skill_abr"}, dtype=str)
        if {"job_id", "skill_abr"}.issubset(sdf.columns):
            for jid, abr in zip(sdf["job_id"], sdf["skill_abr"]):
                if _clean_text(jid) and _clean_text(abr):
                    skills_map.setdefault(str(jid).strip(), []).append(str(abr).strip())
    return company_map, skills_map


def _transform_lukebarousse_chunk(chunk: pd.DataFrame) -> list[tuple[dict[str, Any], list[tuple[str, str]]]]:
    records: list[tuple[dict[str, Any], list[tuple[str, str]]]] = []
    cols = set(chunk.columns)

    for row in chunk.to_dict(orient="records"):
        raw_title = _clean_text(row.get("job_title")) or _clean_text(row.get("job_title_short"))
        if not raw_title:
            continue
        role_category = standardize_role(raw_title, existing_short=row.get("job_title_short"))
        company = _clean_text(row.get("company_name"))
        location_raw = _clean_text(row.get("job_location"))
        country = _clean_text(row.get("job_country")) or "Unspecified"
        state_or_city = _extract_state_or_city(location_raw, country)
        is_remote = _clean_bool_int(row.get("job_work_from_home")) if "job_work_from_home" in cols else None
        schedule = _normalize_schedule(row.get("job_schedule_type"))
        posted_date = _parse_iso_date(row.get("job_posted_date"))
        no_degree = _clean_bool_int(row.get("job_no_degree_mention"))
        salary_annual, rate_label, is_outlier = normalize_salary(
            yearly_avg=row.get("salary_year_avg"),
            hourly_avg=row.get("salary_hour_avg"),
            allow_unknown_currency=True,
        )
        skills = parse_lukebarousse_skills(row.get("job_skills"), row.get("job_type_skills"))
        job_id = _make_job_id("lb", company, raw_title, location_raw, posted_date)
        records.append(
            (
                {
                    "job_id": job_id,
                    "source_dataset": "lukebarousse_data_jobs_2023",
                    "company_name": company,
                    "job_title_raw": raw_title,
                    "role_category": role_category,
                    "location_raw": location_raw,
                    "country": country,
                    "state_or_city": state_or_city,
                    "is_remote": is_remote,
                    "schedule_type": schedule,
                    "experience_level": None,
                    "posted_date": posted_date,
                    "salary_annual_usd": salary_annual,
                    "salary_original_rate": rate_label,
                    "salary_is_outlier": is_outlier,
                    "no_degree_mention": no_degree,
                    "has_skills": 1 if skills else 0,
                },
                skills,
            )
        )
    return records


def _transform_linkedin_chunk(
    chunk: pd.DataFrame,
    company_map: dict[str, str],
    extra_skills_map: dict[str, list[str]],
) -> list[tuple[dict[str, Any], list[tuple[str, str]]]]:
    records: list[tuple[dict[str, Any], list[tuple[str, str]]]] = []

    for row in chunk.to_dict(orient="records"):
        raw_title = _clean_text(row.get("title"))
        if not raw_title:
            continue
        raw_jid = _clean_text(row.get("job_id"))
        raw_cid = _clean_text(row.get("company_id"))
        company = _clean_text(row.get("company_name")) or (company_map.get(raw_cid) if raw_cid else None)
        role_category = standardize_role(raw_title)
        location_raw = _clean_text(row.get("location"))
        country = _infer_country_from_location(location_raw)
        state_or_city = _extract_state_or_city(location_raw, country)
        is_remote = _clean_bool_int(row.get("remote_allowed"))
        schedule = _normalize_schedule(row.get("formatted_work_type") or row.get("work_type"))
        experience = _clean_text(row.get("formatted_experience_level"))
        posted_date = _parse_iso_date(row.get("original_listed_time") or row.get("listed_time"))

        salary_annual, rate_label, is_outlier = normalize_salary(
            yearly_avg=row.get("normalized_salary"),
            min_salary=row.get("min_salary"),
            med_salary=row.get("med_salary"),
            max_salary=row.get("max_salary"),
            pay_period=row.get("pay_period"),
            currency=row.get("currency"),
            allow_unknown_currency=True,
        )

        # Basic NLP skill extraction across description + skills_desc (+ optional CSV hints).
        desc = _clean_text(row.get("description")) or ""
        skills_desc = _clean_text(row.get("skills_desc")) or ""
        nlp_skills = extract_skills_from_text(f"{raw_title}\n{skills_desc}\n{desc}")
        hint_skills: list[tuple[str, str]] = []
        if raw_jid and raw_jid in extra_skills_map:
            for item in extra_skills_map[raw_jid]:
                norm = normalize_skill(item)
                if norm is not None:
                    hint_skills.append(norm)
        skills = merge_skills(nlp_skills, hint_skills)

        job_id = f"li_{raw_jid}" if raw_jid else _make_job_id("li", company, raw_title, location_raw, posted_date)
        records.append(
            (
                {
                    "job_id": job_id,
                    "source_dataset": "linkedin_job_postings_2023_2024",
                    "company_name": company,
                    "job_title_raw": raw_title,
                    "role_category": role_category,
                    "location_raw": location_raw,
                    "country": country,
                    "state_or_city": state_or_city,
                    "is_remote": is_remote,
                    "schedule_type": schedule,
                    "experience_level": experience,
                    "posted_date": posted_date,
                    "salary_annual_usd": salary_annual,
                    "salary_original_rate": rate_label,
                    "salary_is_outlier": is_outlier,
                    "no_degree_mention": None,
                    "has_skills": 1 if skills else 0,
                },
                skills,
            )
        )
    return records


def _record_quality_score(job: dict[str, Any], skills: list[tuple[str, str]]) -> int:
    """Prefer richer duplicate records when deduplicating near-identical postings."""
    score = 0
    if job["salary_annual_usd"] is not None and job["salary_is_outlier"] == 0:
        score += 4
    if skills:
        score += 2 + min(len(skills), 5)
    if job["is_remote"] is not None:
        score += 1
    if job["experience_level"] is not None:
        score += 1
    return score


def _write_database(
    db_path: Path,
    jobs_map: dict[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]],
    metadata: dict[str, str],
) -> dict[str, int]:
    """Write normalized records atomically into SQLite."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.parent / f".{db_path.name}.tmp"
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute("PRAGMA journal_mode = OFF;")
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("PRAGMA cache_size = -128000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        init_tables(conn)

        company_ids: dict[str, int] = {}
        skill_ids: dict[str, int] = {}
        seen_job_ids: set[str] = set()

        company_rows: list[tuple[int, str]] = []
        skill_rows: list[tuple[int, str, str]] = []
        job_rows: list[tuple[Any, ...]] = []
        job_skill_rows: list[tuple[str, int]] = []

        for job, skills in jobs_map.values():
            jid = job["job_id"]
            if jid in seen_job_ids:
                continue
            seen_job_ids.add(jid)

            cname = job["company_name"]
            cid: int | None = None
            if cname:
                if cname not in company_ids:
                    cid = len(company_ids) + 1
                    company_ids[cname] = cid
                    company_rows.append((cid, cname))
                else:
                    cid = company_ids[cname]

            job_rows.append(
                (
                    jid,
                    job["source_dataset"],
                    cid,
                    cname,
                    job["job_title_raw"],
                    job["role_category"],
                    job["location_raw"],
                    job["country"],
                    job["state_or_city"],
                    job["is_remote"],
                    job["schedule_type"],
                    job["experience_level"],
                    job["posted_date"],
                    job["salary_annual_usd"],
                    job["salary_original_rate"],
                    job["salary_is_outlier"],
                    job["no_degree_mention"],
                    1 if skills else 0,
                )
            )

            seen_sids: set[int] = set()
            for sname, scat in skills:
                if sname not in skill_ids:
                    sid = len(skill_ids) + 1
                    skill_ids[sname] = sid
                    skill_rows.append((sid, sname, scat))
                else:
                    sid = skill_ids[sname]
                if sid not in seen_sids:
                    seen_sids.add(sid)
                    job_skill_rows.append((jid, sid))

        print(
            f"  Writing SQLite tables: {len(job_rows):,} jobs, {len(company_rows):,} companies, "
            f"{len(skill_rows):,} skills, {len(job_skill_rows):,} links...",
            flush=True,
        )
        conn.executemany("INSERT INTO companies (company_id, name) VALUES (?, ?);", company_rows)
        conn.executemany("INSERT INTO skills (skill_id, name, category) VALUES (?, ?, ?);", skill_rows)
        conn.executemany(
            """
            INSERT INTO jobs (
                job_id, source_dataset, company_id, company_name, job_title_raw,
                role_category, location_raw, country, state_or_city, is_remote,
                schedule_type, experience_level, posted_date, salary_annual_usd,
                salary_original_rate, salary_is_outlier, no_degree_mention, has_skills
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            job_rows,
        )
        conn.executemany(
            "INSERT INTO job_skills (job_id, skill_id) VALUES (?, ?);",
            job_skill_rows,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES (?, ?);",
            list(metadata.items()),
        )
        conn.commit()
        print("  Building indexes and analytical views...", flush=True)
        create_indexes_and_views(conn)
        conn.execute("ANALYZE;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_db, db_path)
    return {
        "jobs": len(job_rows),
        "companies": len(company_rows),
        "skills": len(skill_rows),
        "job_skills": len(job_skill_rows),
    }


def _stratified_sample(
    jobs_map: dict[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]],
    sample_n: int,
    seed: int = 42,
) -> dict[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]]:
    """Take a deterministic, role-stratified sample for compact deploy snapshots."""
    if len(jobs_map) <= sample_n:
        return jobs_map
    items = list(jobs_map.items())
    by_role: dict[str, list[tuple[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]]]] = {}
    for item in items:
        by_role.setdefault(item[1][0]["role_category"], []).append(item)

    rng = np.random.default_rng(seed)
    total = len(items)
    selected: dict[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]] = {}
    for role, bucket in sorted(by_role.items()):
        quota = max(1, round((len(bucket) / total) * sample_n))
        quota = min(quota, len(bucket))
        indices = rng.choice(len(bucket), size=quota, replace=False)
        for idx in indices:
            key, val = bucket[int(idx)]
            selected[key] = val
    return selected


def build_database(
    *,
    source: str = "auto",
    input_path: Path | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    chunksize: int = 50_000,
    sample_n: int | None = None,
    data_roles_only: bool = False,
    export_parquet: Path | None = None,
) -> dict[str, Any]:
    """Run the end-to-end ETL pipeline and return a quality summary dictionary."""
    resolved_source, csv_path = _detect_source(Path(raw_dir), source, input_path)
    print(f"Detected source: {resolved_source} ({csv_path})")

    company_map: dict[str, str] = {}
    extra_skills_map: dict[str, list[str]] = {}
    if resolved_source == "linkedin":
        company_map, extra_skills_map = _load_linkedin_lookups(csv_path.parent)

    usecols_lb = {
        "job_title_short",
        "job_title",
        "job_location",
        "job_schedule_type",
        "job_work_from_home",
        "job_posted_date",
        "job_no_degree_mention",
        "job_country",
        "salary_year_avg",
        "salary_hour_avg",
        "company_name",
        "job_skills",
        "job_type_skills",
    }
    usecols_li = {
        "job_id",
        "company_id",
        "company_name",
        "title",
        "description",
        "skills_desc",
        "location",
        "remote_allowed",
        "formatted_work_type",
        "work_type",
        "formatted_experience_level",
        "original_listed_time",
        "listed_time",
        "min_salary",
        "med_salary",
        "max_salary",
        "normalized_salary",
        "pay_period",
        "currency",
    }
    allowed_cols = usecols_lb if resolved_source == "lukebarousse" else usecols_li

    raw_rows = 0
    deduped_replaced = 0
    deduped_dropped = 0
    jobs_map: dict[tuple[str, str, str, str], tuple[dict[str, Any], list[tuple[str, str]]]] = {}

    reader = pd.read_csv(
        csv_path,
        usecols=lambda c: c in allowed_cols,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk_idx, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        if resolved_source == "lukebarousse":
            batch = _transform_lukebarousse_chunk(chunk)
        else:
            batch = _transform_linkedin_chunk(chunk, company_map, extra_skills_map)

        for job, skills in batch:
            if data_roles_only and job["role_category"] == "Other":
                continue
            dkey = _dedup_key(job["company_name"], job["job_title_raw"], job["location_raw"], job["posted_date"])
            if dkey in jobs_map:
                existing_job, existing_skills = jobs_map[dkey]
                if _record_quality_score(job, skills) > _record_quality_score(existing_job, existing_skills):
                    jobs_map[dkey] = (job, skills)
                    deduped_replaced += 1
                else:
                    deduped_dropped += 1
            else:
                jobs_map[dkey] = (job, skills)

        if chunk_idx % 4 == 0 or len(chunk) < chunksize:
            print(f"  Processed {raw_rows:,} raw rows -> {len(jobs_map):,} unique postings", flush=True)

    is_sample = False
    if sample_n is not None and sample_n > 0 and len(jobs_map) > sample_n:
        jobs_map = _stratified_sample(jobs_map, sample_n=sample_n, seed=42)
        is_sample = True
        print(f"  Applied stratified sample: {len(jobs_map):,} postings (seed=42)")

    valid_salaries = sum(
        1 for j, _ in jobs_map.values() if j["salary_annual_usd"] is not None and j["salary_is_outlier"] == 0
    )
    outliers = sum(1 for j, _ in jobs_map.values() if j["salary_is_outlier"] == 1)
    remote_known = sum(1 for j, _ in jobs_map.values() if j["is_remote"] is not None)
    with_skills = sum(1 for _, s in jobs_map.values() if s)
    dates = sorted(j["posted_date"] for j, _ in jobs_map.values() if j["posted_date"])
    min_date = dates[0] if dates else "unknown"
    max_date = dates[-1] if dates else "unknown"

    if resolved_source == "lukebarousse":
        dataset_label = "Luke Barousse Data Jobs (Hugging Face, Apache-2.0)"
        salary_note = (
            "Salaries combine salary_year_avg and annualized salary_hour_avg (*2080). "
            "No explicit currency column is provided in the raw CSV; values are predominantly USD-scale "
            "and clipped to [$15,000, $1,000,000] for medians."
        )
        skill_note = "Skills parsed safely via ast.literal_eval from pre-extracted job_skills and job_type_skills."
    else:
        dataset_label = "LinkedIn Job Postings 2023-2024 (Kaggle, CC BY 4.0)"
        salary_note = (
            "Salaries use normalized_salary, med_salary, or (min+max)/2 annualized by pay_period; "
            "non-USD rows are excluded and values outside [$15,000, $1,000,000] are flagged as outliers."
        )
        skill_note = "Skills extracted from titles, skills_desc, and full descriptions via regex NLP taxonomy."

    metadata = {
        "source_key": resolved_source,
        "dataset_label": dataset_label,
        "is_sample": "true" if is_sample else "false",
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_rows": str(raw_rows),
        "clean_jobs": str(len(jobs_map)),
        "duplicates_removed": str(deduped_dropped + deduped_replaced),
        "valid_salary_rows": str(valid_salaries),
        "salary_outliers_flagged": str(outliers),
        "remote_known_rows": str(remote_known),
        "rows_with_skills": str(with_skills),
        "min_posted_date": min_date,
        "max_posted_date": max_date,
        "salary_note": salary_note,
        "skill_note": skill_note,
    }

    counts = _write_database(db_path, jobs_map, metadata)
    db_size_mb = Path(db_path).stat().st_size / (1024 * 1024)

    if export_parquet is not None:
        export_parquet = Path(export_parquet)
        export_parquet.parent.mkdir(parents=True, exist_ok=True)
        flat_rows = [
            {**j, "skills": [name for name, _ in s]}
            for j, s in jobs_map.values()
        ]
        pd.DataFrame(flat_rows).to_parquet(export_parquet, index=False)
        print(f"  Exported cleaned Parquet: {export_parquet}")

    summary = {
        "source": resolved_source,
        "db_path": str(Path(db_path).resolve()),
        "db_size_mb": round(db_size_mb, 2),
        "raw_rows": raw_rows,
        "counts": counts,
        "valid_salaries": valid_salaries,
        "salary_outliers": outliers,
        "rows_with_skills": with_skills,
        "date_range": f"{min_date} to {max_date}",
    }
    print(
        f"Database ready: {summary['db_path']} ({summary['db_size_mb']:.2f} MiB)\n"
        f"  Jobs: {counts['jobs']:,} | Companies: {counts['companies']:,} | "
        f"Skills: {counts['skills']:,} | Job-skill links: {counts['job_skills']:,}\n"
        f"  Valid salaries: {valid_salaries:,} (outliers flagged: {outliers:,}) | "
        f"With skills: {with_skills:,} | Dates: {min_date} -> {max_date}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean job postings CSV and build JobLens SQLite database.")
    parser.add_argument(
        "--source",
        choices=("auto", "lukebarousse", "linkedin"),
        default="auto",
        help="Dataset adapter (default: auto-detect in data/raw/).",
    )
    parser.add_argument("--input", type=Path, default=None, help="Explicit CSV path override.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Raw dataset directory.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Output SQLite database path.")
    parser.add_argument("--chunksize", type=int, default=50_000, help="CSV rows per chunk.")
    parser.add_argument(
        "--sample-n",
        type=int,
        default=None,
        help="Optional deterministic role-stratified sample size (useful for compact deploy snapshots).",
    )
    parser.add_argument(
        "--data-roles-only",
        action="store_true",
        help="Drop postings mapped to 'Other' (useful for noisy general job boards).",
    )
    parser.add_argument(
        "--export-parquet",
        type=Path,
        default=None,
        help="Optional cleaned Parquet output path for notebook exploration.",
    )
    args = parser.parse_args(argv)

    build_database(
        source=args.source,
        input_path=args.input,
        raw_dir=args.raw_dir,
        db_path=args.db,
        chunksize=args.chunksize,
        sample_n=args.sample_n,
        data_roles_only=args.data_roles_only,
        export_parquet=args.export_parquet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
