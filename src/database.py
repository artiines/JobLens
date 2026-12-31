"""SQLite schema, query loader, and read-only analytics helpers for JobLens."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cleaned" / "joblens.db"
DEFAULT_SAMPLE_DB_PATH = PROJECT_ROOT / "data" / "cleaned" / "joblens_sample.db"
SQL_QUERIES_PATH = PROJECT_ROOT / "sql" / "queries.sql"


def resolve_default_db_path() -> Path:
    """Prefer the full local SQLite DB, falling back to the compact GitHub snapshot."""
    if DEFAULT_DB_PATH.is_file():
        return DEFAULT_DB_PATH
    if DEFAULT_SAMPLE_DB_PATH.is_file():
        return DEFAULT_SAMPLE_DB_PATH
    return DEFAULT_DB_PATH

TABLES_SQL = """
CREATE TABLE IF NOT EXISTS dataset_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS companies (
    company_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    source_dataset TEXT NOT NULL,
    company_id INTEGER,
    company_name TEXT,
    job_title_raw TEXT NOT NULL,
    role_category TEXT NOT NULL,
    location_raw TEXT,
    country TEXT,
    state_or_city TEXT,
    is_remote INTEGER CHECK (is_remote IN (0, 1) OR is_remote IS NULL),
    schedule_type TEXT,
    experience_level TEXT,
    posted_date TEXT,
    salary_annual_usd REAL,
    salary_original_rate TEXT,
    salary_is_outlier INTEGER NOT NULL DEFAULT 0 CHECK (salary_is_outlier IN (0, 1)),
    no_degree_mention INTEGER CHECK (no_degree_mention IN (0, 1) OR no_degree_mention IS NULL),
    has_skills INTEGER NOT NULL DEFAULT 0 CHECK (has_skills IN (0, 1)),
    FOREIGN KEY (company_id) REFERENCES companies (company_id)
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_skills (
    job_id TEXT NOT NULL,
    skill_id INTEGER NOT NULL,
    PRIMARY KEY (job_id, skill_id),
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE,
    FOREIGN KEY (skill_id) REFERENCES skills (skill_id) ON DELETE CASCADE
);
"""

INDEXES_AND_VIEWS_SQL = """
CREATE INDEX IF NOT EXISTS idx_jobs_role_country ON jobs (role_category, country);
CREATE INDEX IF NOT EXISTS idx_jobs_country ON jobs (country);
CREATE INDEX IF NOT EXISTS idx_jobs_is_remote ON jobs (is_remote);
CREATE INDEX IF NOT EXISTS idx_jobs_posted_date ON jobs (posted_date);
CREATE INDEX IF NOT EXISTS idx_jobs_salary ON jobs (salary_annual_usd) WHERE salary_annual_usd IS NOT NULL AND salary_is_outlier = 0;
CREATE INDEX IF NOT EXISTS idx_job_skills_skill_job ON job_skills (skill_id, job_id);

CREATE VIEW IF NOT EXISTS v_role_summary AS
SELECT
    role_category,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_postings,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_postings,
    ROUND(AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END), 2) AS avg_salary_usd
FROM jobs
GROUP BY role_category
ORDER BY postings DESC;

CREATE VIEW IF NOT EXISTS v_location_summary AS
SELECT
    COALESCE(NULLIF(country, ''), 'Unspecified') AS country,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_postings,
    COUNT(DISTINCT company_name) AS unique_companies
FROM jobs
GROUP BY country
ORDER BY postings DESC;

CREATE VIEW IF NOT EXISTS v_skill_demand_overall AS
SELECT
    s.name AS skill,
    s.category AS category,
    COUNT(*) AS postings,
    ROUND(CAST(COUNT(*) AS REAL) * 100.0 / NULLIF((SELECT COUNT(*) FROM jobs), 0), 2) AS demand_pct
FROM job_skills js
JOIN skills s ON s.skill_id = js.skill_id
GROUP BY s.skill_id, s.name, s.category
ORDER BY postings DESC;
"""

SCHEMA_SQL = f"PRAGMA foreign_keys = ON;\n{TABLES_SQL}\n{INDEXES_AND_VIEWS_SQL}"


@dataclass(frozen=True)
class JobFilter:
    """Shared filter state mapped directly to SQLite named parameters."""

    role: str | None = None
    country: str | None = None
    is_remote: int | None = None
    schedule: str | None = None
    experience: str | None = None

    def to_params(self) -> dict[str, str | int | None]:
        return {
            "role": self.role,
            "country": self.country,
            "is_remote": self.is_remote,
            "schedule": self.schedule,
            "experience": self.experience,
        }


def init_tables(conn: sqlite3.Connection) -> None:
    """Create JobLens base tables (without secondary indexes for fast bulk loading)."""
    conn.executescript(TABLES_SQL)


def create_indexes_and_views(conn: sqlite3.Connection) -> None:
    """Create analytical indexes and views after bulk data loads."""
    conn.executescript(INDEXES_AND_VIEWS_SQL)


def init_schema(conn: sqlite3.Connection) -> None:
    """Create JobLens tables, indexes, and analytical views."""
    conn.executescript(SCHEMA_SQL)


def load_queries(sql_path: Path = SQL_QUERIES_PATH) -> dict[str, str]:
    """Parse `-- name: <key>` blocks from sql/queries.sql."""
    text = Path(sql_path).read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = stripped.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name is not None:
        queries[current_name] = "\n".join(buffer).strip()
    return queries


def _to_readonly_uri(db_path: Path) -> str:
    resolved = Path(db_path).resolve().as_posix()
    encoded = quote(resolved, safe="/:")
    return f"file:{encoded}?mode=ro"


@contextmanager
def connect_readonly(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a short-lived, thread-safe read-only SQLite connection tuned for analytics."""
    conn = sqlite3.connect(_to_readonly_uri(db_path), uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA cache_size = -128000;")
    conn.execute("PRAGMA mmap_size = 700000000;")
    try:
        yield conn
    finally:
        conn.close()


def compute_salary_stats(values: Sequence[float] | np.ndarray) -> dict[str, float | int | None]:
    """Compute robust salary summary statistics using NumPy."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "count": 0,
            "median": None,
            "mean": None,
            "p25": None,
            "p75": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    p25, median, p75 = np.percentile(arr, [25, 50, 75])
    return {
        "count": n,
        "median": float(median),
        "mean": float(np.mean(arr)),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def get_metadata(db_path: Path = DEFAULT_DB_PATH) -> dict[str, str]:
    queries = load_queries()
    with connect_readonly(db_path) as conn:
        rows = conn.execute(queries["metadata"]).fetchall()
    return {row["key"]: row["value"] for row in rows}


def get_filter_options(db_path: Path = DEFAULT_DB_PATH) -> dict[str, pd.DataFrame]:
    queries = load_queries()
    with connect_readonly(db_path) as conn:
        return {
            "roles": pd.read_sql_query(queries["filter_roles"], conn),
            "countries": pd.read_sql_query(queries["filter_countries"], conn),
            "schedules": pd.read_sql_query(queries["filter_schedules"], conn),
            "experience": pd.read_sql_query(queries["filter_experience"], conn),
        }


def get_kpis(job_filter: JobFilter, db_path: Path = DEFAULT_DB_PATH) -> dict[str, float | int | str | None]:
    where_sql, params = _where_clause(job_filter, alias="j")
    salary_where = f"{where_sql} AND " if where_sql else "WHERE "
    with connect_readonly(db_path) as conn:
        row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_postings,
                SUM(CASE WHEN j.is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
                SUM(CASE WHEN j.is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
                SUM(CASE WHEN j.has_skills = 1 THEN 1 ELSE 0 END) AS with_skills_count,
                COUNT(DISTINCT j.company_name) AS unique_companies,
                MIN(j.posted_date) AS min_date,
                MAX(j.posted_date) AS max_date
            FROM jobs j
            {where_sql};
            """,
            params,
        ).fetchone()
        salaries = [
            r[0]
            for r in conn.execute(
                f"""
                SELECT j.salary_annual_usd
                FROM jobs j
                {salary_where} j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0;
                """,
                params,
            ).fetchall()
            if r[0] is not None
        ]
    stats = compute_salary_stats(salaries)
    total = int(row["total_postings"] or 0)
    remote_count = int(row["remote_count"] or 0)
    remote_known = int(row["remote_known_count"] or 0)
    with_skills = int(row["with_skills_count"] or 0)
    return {
        "total_postings": total,
        "salary_count": stats["count"],
        "salary_median": stats["median"],
        "salary_mean": stats["mean"],
        "salary_p25": stats["p25"],
        "salary_p75": stats["p75"],
        "remote_count": remote_count,
        "remote_known_count": remote_known,
        "remote_share": (remote_count / remote_known) if remote_known > 0 else None,
        "with_skills_count": with_skills,
        "skill_coverage_rate": (with_skills / total) if total > 0 else None,
        "unique_companies": int(row["unique_companies"] or 0),
        "min_date": row["min_date"],
        "max_date": row["max_date"],
    }


def get_salary_distribution(job_filter: JobFilter, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    where_sql, params = _where_clause(job_filter, alias="j")
    prefix = f"{where_sql} AND " if where_sql else "WHERE "
    sql = f"""
    SELECT j.salary_annual_usd, j.is_remote
    FROM jobs j
    {prefix} j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0;
    """
    with connect_readonly(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    if df.empty:
        return pd.DataFrame(columns=["salary_annual_usd", "is_remote", "work_mode"])
    df["work_mode"] = df["is_remote"].map({1: "Remote", 0: "On-site / hybrid"}).fillna("Unspecified")
    return df


def get_skill_demand(
    job_filter: JobFilter,
    limit: int = 50,
    min_count: int = 1,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    where_sql, params = _where_clause(job_filter, alias="j")
    sql = f"""
    WITH filtered_jobs AS MATERIALIZED (
        SELECT j.job_id
        FROM jobs j
        {where_sql}
    ),
    totals AS (
        SELECT COUNT(*) AS total_postings FROM filtered_jobs
    )
    SELECT
        s.name AS skill,
        s.category AS category,
        COUNT(*) AS postings,
        totals.total_postings AS total_postings,
        CAST(COUNT(*) AS REAL) / NULLIF(totals.total_postings, 0) AS demand_share
    FROM filtered_jobs fj
    JOIN job_skills js ON js.job_id = fj.job_id
    JOIN skills s ON s.skill_id = js.skill_id
    CROSS JOIN totals
    GROUP BY s.skill_id, s.name, s.category, totals.total_postings
    HAVING COUNT(*) >= ?
    ORDER BY postings DESC, s.name ASC
    LIMIT ?;
    """
    with connect_readonly(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=[*params, int(min_count), int(limit)])


def get_skill_salary_stats(
    job_filter: JobFilter,
    min_sample: int = 30,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Compute per-skill median, P25, P75, IQR, and mean salaries with NumPy."""
    where_sql, params = _where_clause(job_filter, alias="j")
    prefix = f"{where_sql} AND " if where_sql else "WHERE "
    sql = f"""
    SELECT
        s.name AS skill,
        s.category AS category,
        j.salary_annual_usd AS salary_annual_usd
    FROM jobs j
    JOIN job_skills js ON js.job_id = j.job_id
    JOIN skills s ON s.skill_id = js.skill_id
    {prefix} j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0;
    """
    with connect_readonly(db_path) as conn:
        raw = pd.read_sql_query(sql, conn, params=params)
    if raw.empty:
        return pd.DataFrame(
            columns=["skill", "category", "salary_n", "median_salary", "mean_salary", "p25", "p75", "iqr"]
        )

    rows: list[dict[str, object]] = []
    for (skill, category), group in raw.groupby(["skill", "category"], sort=False):
        stats = compute_salary_stats(group["salary_annual_usd"].to_numpy())
        count = int(stats["count"] or 0)
        if count < min_sample:
            continue
        rows.append(
            {
                "skill": skill,
                "category": category,
                "salary_n": count,
                "median_salary": stats["median"],
                "mean_salary": stats["mean"],
                "p25": stats["p25"],
                "p75": stats["p75"],
                "iqr": stats["iqr"],
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["skill", "category", "salary_n", "median_salary", "mean_salary", "p25", "p75", "iqr"]
        )
    return pd.DataFrame(rows).sort_values(["median_salary", "salary_n"], ascending=[False, False]).reset_index(drop=True)


def get_location_demand(
    job_filter: JobFilter,
    limit: int = 20,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[pd.DataFrame, str]:
    """Return location demand; drills down to state/city when a country is selected."""
    if job_filter.country:
        col_expr = "COALESCE(NULLIF(j.state_or_city, ''), 'Unspecified')"
        scoped_filter = job_filter
        level = "city_state"
    else:
        col_expr = "COALESCE(NULLIF(j.country, ''), 'Unspecified')"
        scoped_filter = JobFilter(
            role=job_filter.role,
            country=None,
            is_remote=job_filter.is_remote,
            schedule=job_filter.schedule,
            experience=job_filter.experience,
        )
        level = "country"
    where_sql, params = _where_clause(scoped_filter, alias="j")
    sql = f"""
    SELECT
        {col_expr} AS location,
        COUNT(*) AS postings,
        SUM(CASE WHEN j.is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
        SUM(CASE WHEN j.is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
        SUM(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
        AVG(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN j.salary_annual_usd END) AS salary_mean,
        COUNT(DISTINCT j.company_name) AS unique_companies
    FROM jobs j
    {where_sql}
    GROUP BY location
    ORDER BY postings DESC
    LIMIT ?;
    """
    with connect_readonly(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=[*params, int(limit)])
    if not df.empty:
        df["remote_share"] = np.where(
            df["remote_known_count"] > 0,
            df["remote_count"] / df["remote_known_count"],
            np.nan,
        )
    return df, level


def get_remote_breakdown(job_filter: JobFilter, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    base_filter = JobFilter(
        role=job_filter.role,
        country=job_filter.country,
        is_remote=None,
        schedule=job_filter.schedule,
        experience=job_filter.experience,
    )
    where_sql, params = _where_clause(base_filter, alias="j")
    sal_prefix = f"{where_sql} AND " if where_sql else "WHERE "
    with connect_readonly(db_path) as conn:
        summary = pd.read_sql_query(
            f"""
            SELECT
                CASE
                    WHEN j.is_remote = 1 THEN 'Remote'
                    WHEN j.is_remote = 0 THEN 'On-site / hybrid'
                    ELSE 'Unspecified'
                END AS work_mode,
                COUNT(*) AS postings,
                SUM(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
                AVG(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN j.salary_annual_usd END) AS salary_mean
            FROM jobs j
            {where_sql}
            GROUP BY work_mode
            ORDER BY postings DESC;
            """,
            conn,
            params=params,
        )
        sal_raw = pd.read_sql_query(
            f"""
            SELECT
                CASE
                    WHEN j.is_remote = 1 THEN 'Remote'
                    WHEN j.is_remote = 0 THEN 'On-site / hybrid'
                    ELSE 'Unspecified'
                END AS work_mode,
                j.salary_annual_usd
            FROM jobs j
            {sal_prefix} j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0;
            """,
            conn,
            params=params,
        )
    if summary.empty:
        return summary
    medians: dict[str, float | None] = {}
    if not sal_raw.empty:
        for mode, grp in sal_raw.groupby("work_mode"):
            medians[str(mode)] = compute_salary_stats(grp["salary_annual_usd"].to_numpy())["median"]
    summary["salary_median"] = summary["work_mode"].map(medians)
    total = summary["postings"].sum()
    summary["share"] = summary["postings"] / total if total > 0 else 0.0
    return summary


def get_monthly_trend(job_filter: JobFilter, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    where_sql, params = _where_clause(job_filter, alias="j")
    prefix = f"{where_sql} AND " if where_sql else "WHERE "
    sql = f"""
    SELECT
        SUBSTR(j.posted_date, 1, 7) AS month,
        COUNT(*) AS postings,
        SUM(CASE WHEN j.is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
        SUM(CASE WHEN j.is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count
    FROM jobs j
    {prefix} j.posted_date IS NOT NULL AND LENGTH(j.posted_date) >= 7
    GROUP BY month
    ORDER BY month ASC;
    """
    with connect_readonly(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    if not df.empty:
        df["remote_share"] = np.where(
            df["remote_known_count"] > 0,
            df["remote_count"] / df["remote_known_count"],
            np.nan,
        )
    return df


def get_role_comparison(
    job_filter: JobFilter,
    limit: int = 12,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    base_filter = JobFilter(
        role=None,
        country=job_filter.country,
        is_remote=job_filter.is_remote,
        schedule=job_filter.schedule,
        experience=job_filter.experience,
    )
    where_sql, params = _where_clause(base_filter, alias="j")
    prefix = f"{where_sql} AND " if where_sql else "WHERE "
    sql = f"""
    SELECT
        j.role_category,
        COUNT(*) AS postings,
        SUM(CASE WHEN j.is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
        SUM(CASE WHEN j.is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
        SUM(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
        AVG(CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN j.salary_annual_usd END) AS salary_mean
    FROM jobs j
    {prefix} j.role_category IS NOT NULL
    GROUP BY j.role_category
    ORDER BY postings DESC
    LIMIT ?;
    """
    with connect_readonly(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=[*params, int(limit)])
    if not df.empty:
        df["remote_share"] = np.where(
            df["remote_known_count"] > 0,
            df["remote_count"] / df["remote_known_count"],
            np.nan,
        )
    return df


def _where_clause(job_filter: JobFilter, alias: str = "j") -> tuple[str, list[object]]:
    """Build parameterized positional WHERE clauses safely (values always bound)."""
    clauses: list[str] = []
    params: list[object] = []
    if job_filter.role is not None:
        clauses.append(f"{alias}.role_category = ?")
        params.append(job_filter.role)
    if job_filter.country is not None:
        clauses.append(f"{alias}.country = ?")
        params.append(job_filter.country)
    if job_filter.is_remote is not None:
        clauses.append(f"{alias}.is_remote = ?")
        params.append(int(job_filter.is_remote))
    if job_filter.schedule is not None:
        clauses.append(f"{alias}.schedule_type = ?")
        params.append(job_filter.schedule)
    if job_filter.experience is not None:
        clauses.append(f"{alias}.experience_level = ?")
        params.append(job_filter.experience)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def get_cooccurrence_with_known(
    job_filter: JobFilter,
    known_skills: Sequence[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Measure % of postings containing any known skill that also mention each other skill."""
    cleaned = sorted({s.strip() for s in known_skills if isinstance(s, str) and s.strip()})
    if not cleaned:
        return pd.DataFrame(columns=["skill", "pair_postings", "base_postings", "cooccurrence_share"])

    where_sql, filter_params = _where_clause(job_filter, alias="j")
    placeholders = ", ".join("?" for _ in cleaned)

    sql = f"""
    WITH known_jobs AS (
        SELECT DISTINCT j.job_id
        FROM jobs j
        JOIN job_skills js ON js.job_id = j.job_id
        JOIN skills s ON s.skill_id = js.skill_id
        {where_sql + (' AND ' if where_sql else 'WHERE ')} s.name IN ({placeholders})
    ),
    base AS (
        SELECT COUNT(*) AS base_postings FROM known_jobs
    )
    SELECT
        s.name AS skill,
        COUNT(*) AS pair_postings,
        base.base_postings AS base_postings,
        CAST(COUNT(*) AS REAL) / NULLIF(base.base_postings, 0) AS cooccurrence_share
    FROM known_jobs kj
    JOIN job_skills js ON js.job_id = kj.job_id
    JOIN skills s ON s.skill_id = js.skill_id
    CROSS JOIN base
    GROUP BY s.skill_id, s.name, base.base_postings
    ORDER BY pair_postings DESC;
    """
    with connect_readonly(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=[*filter_params, *cleaned])


def get_top_skill_cooccurrence_matrix(
    job_filter: JobFilter,
    top_skills: Sequence[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Build conditional probability matrix P(col_skill | row_skill) for top skills."""
    skills = [s for s in top_skills if isinstance(s, str) and s.strip()]
    if len(skills) < 2:
        return pd.DataFrame()

    where_sql, filter_params = _where_clause(job_filter, alias="j")
    placeholders = ", ".join("?" for _ in skills)
    prefix = f"{where_sql} AND " if where_sql else "WHERE "

    sql = f"""
    WITH scoped AS (
        SELECT j.job_id, s.name AS skill
        FROM jobs j
        JOIN job_skills js ON js.job_id = j.job_id
        JOIN skills s ON s.skill_id = js.skill_id
        {prefix} s.name IN ({placeholders})
    ),
    counts AS (
        SELECT skill, COUNT(*) AS skill_n
        FROM scoped
        GROUP BY skill
    )
    SELECT
        a.skill AS row_skill,
        b.skill AS col_skill,
        COUNT(*) AS pair_n,
        c.skill_n AS row_n
    FROM scoped a
    JOIN scoped b ON a.job_id = b.job_id
    JOIN counts c ON c.skill = a.skill
    GROUP BY a.skill, b.skill, c.skill_n;
    """
    with connect_readonly(db_path) as conn:
        pairs = pd.read_sql_query(sql, conn, params=[*filter_params, *skills])
    if pairs.empty:
        return pd.DataFrame()

    pairs["cond_prob"] = np.where(pairs["row_n"] > 0, pairs["pair_n"] / pairs["row_n"], 0.0)
    ordered = [s for s in skills if s in set(pairs["row_skill"])]
    matrix = (
        pairs.pivot(index="row_skill", columns="col_skill", values="cond_prob")
        .reindex(index=ordered, columns=ordered)
        .fillna(0.0)
    )
    return matrix


def get_sample_postings(
    job_filter: JobFilter,
    limit: int = 100,
    offset: int = 0,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    queries = load_queries()
    params = {**job_filter.to_params(), "limit": int(limit), "offset": int(offset)}
    with connect_readonly(db_path) as conn:
        return pd.read_sql_query(queries["sample_postings"], conn, params=params)


def verify_database(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Quick structural and row-count integrity report."""
    with connect_readonly(db_path) as conn:
        tables = {
            name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in ("jobs", "companies", "skills", "job_skills", "dataset_metadata")
        }
        meta = dict(conn.execute("SELECT key, value FROM dataset_metadata").fetchall())
        orphan_skills = conn.execute(
            "SELECT COUNT(*) FROM job_skills js LEFT JOIN jobs j ON j.job_id = js.job_id WHERE j.job_id IS NULL"
        ).fetchone()[0]
        return {
            "db_path": str(Path(db_path).resolve()),
            "size_mb": round(Path(db_path).stat().st_size / (1024 * 1024), 2),
            "table_counts": tables,
            "orphan_job_skills": int(orphan_skills),
            "metadata": meta,
        }
