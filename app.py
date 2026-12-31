"""JobLens — Job Market Intelligence Platform (Streamlit + Plotly)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_extractor import (
    ExtractionError,
    ExtractionResult,
    PROVIDER_LABELS,
    configured_providers,
    extract_skills_with_ai,
    regex_extract_structured,
)
from src.database import (
    JobFilter,
    compute_salary_stats,
    get_cooccurrence_with_known,
    get_filter_options,
    get_kpis,
    get_location_demand,
    get_metadata,
    get_monthly_trend,
    get_remote_breakdown,
    get_role_comparison,
    get_salary_distribution,
    get_sample_postings,
    get_skill_demand,
    get_skill_salary_stats,
    get_top_skill_cooccurrence_matrix,
    load_queries,
    resolve_default_db_path,
)
from src.recommendations import RankingMode, analyze_skill_gap

DB_PATH = resolve_default_db_path()
EVAL_RESULTS_PATH = Path(__file__).resolve().parent / "eval" / "results.json"

RANKING_LABELS: dict[str, RankingMode] = {
    "Market demand": "demand",
    "Balanced": "balanced",
    "Salary-associated": "salary",
}

st.set_page_config(
    page_title="JobLens — Job market intelligence",
    page_icon=":material/analytics:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Theme & formatting helpers
# ---------------------------------------------------------------------------
def _is_dark_theme() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def _palette() -> dict[str, str]:
    if _is_dark_theme():
        return {
            "primary": "#60A5FA",
            "secondary": "#34D399",
            "accent": "#FBBF24",
            "muted": "#94A3B8",
            "text": "#F1F5F9",
            "grid": "rgba(148, 163, 184, 0.22)",
            "known": "#34D399",
            "gap": "#60A5FA",
            "remote": "#34D399",
            "onsite": "#60A5FA",
            "unspec": "#94A3B8",
            "danger": "#F87171",
        }
    return {
        "primary": "#1D4ED8",
        "secondary": "#059669",
        "accent": "#D97706",
        "muted": "#64748B",
        "text": "#0F172A",
        "grid": "rgba(100, 116, 139, 0.18)",
        "known": "#059669",
        "gap": "#1D4ED8",
        "remote": "#059669",
        "onsite": "#1D4ED8",
        "unspec": "#94A3B8",
        "danger": "#DC2626",
    }


def _apply_plotly_layout(fig: go.Figure, *, height: int = 360, title: str | None = None) -> go.Figure:
    pal = _palette()
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=pal["text"]), x=0) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text"], family="Inter, sans-serif", size=12),
        margin=dict(l=12, r=20, t=42 if title else 18, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title=None),
        hoverlabel=dict(font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(gridcolor=pal["grid"], zerolinecolor=pal["grid"])
    fig.update_yaxes(gridcolor=pal["grid"], zerolinecolor=pal["grid"])
    return fig


def _fmt_currency(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "Insufficient data"
    return f"${value:,.0f}"


def _fmt_pct(value: float | None, decimals: int = 0) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def _build_filter(
    career: str,
    location: str,
    work_mode: str,
    schedule: str,
    experience: str,
) -> JobFilter:
    remote_map = {"All": None, "Remote": 1, "On-site / hybrid": 0}
    return JobFilter(
        role=None if career == "All careers" else career,
        country=None if location == "All locations" else location,
        is_remote=remote_map.get(work_mode),
        schedule=None if schedule == "All schedules" else schedule,
        experience=None if experience == "All levels" else experience,
    )


# ---------------------------------------------------------------------------
# Cached read-only SQLite loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_metadata(db_mtime: float) -> dict[str, str]:
    _ = db_mtime
    return get_metadata(DB_PATH)


@st.cache_data(show_spinner=False)
def cached_filter_options(db_mtime: float) -> dict[str, pd.DataFrame]:
    _ = db_mtime
    return get_filter_options(DB_PATH)


@st.cache_data(show_spinner=False)
def cached_kpis(db_mtime: float, f: JobFilter) -> dict[str, Any]:
    _ = db_mtime
    return get_kpis(f, DB_PATH)


@st.cache_data(show_spinner=False)
def cached_skill_demand(db_mtime: float, f: JobFilter, limit: int = 60) -> pd.DataFrame:
    _ = db_mtime
    return get_skill_demand(f, limit=limit, min_count=1, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_skill_salaries(db_mtime: float, f: JobFilter, min_sample: int) -> pd.DataFrame:
    _ = db_mtime
    return get_skill_salary_stats(f, min_sample=min_sample, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_salary_distribution(db_mtime: float, f: JobFilter) -> pd.DataFrame:
    _ = db_mtime
    return get_salary_distribution(f, DB_PATH)


@st.cache_data(show_spinner=False)
def cached_location_demand(db_mtime: float, f: JobFilter, limit: int = 200) -> tuple[pd.DataFrame, str]:
    _ = db_mtime
    return get_location_demand(f, limit=limit, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_remote_breakdown(db_mtime: float, f: JobFilter) -> pd.DataFrame:
    _ = db_mtime
    return get_remote_breakdown(f, DB_PATH)


@st.cache_data(show_spinner=False)
def cached_monthly_trend(db_mtime: float, f: JobFilter) -> pd.DataFrame:
    _ = db_mtime
    return get_monthly_trend(f, DB_PATH)


@st.cache_data(show_spinner=False)
def cached_role_comparison(db_mtime: float, f: JobFilter) -> pd.DataFrame:
    _ = db_mtime
    return get_role_comparison(f, limit=12, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_cooccurrence(db_mtime: float, f: JobFilter, known: tuple[str, ...]) -> pd.DataFrame:
    _ = db_mtime
    return get_cooccurrence_with_known(f, known, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_cooc_matrix(db_mtime: float, f: JobFilter, skills: tuple[str, ...]) -> pd.DataFrame:
    _ = db_mtime
    return get_top_skill_cooccurrence_matrix(f, skills, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_sample_postings(db_mtime: float, f: JobFilter, limit: int = 200, offset: int = 0) -> pd.DataFrame:
    _ = db_mtime
    return get_sample_postings(f, limit=limit, offset=offset, db_path=DB_PATH)


@st.cache_data(show_spinner=False)
def cached_sql_queries() -> dict[str, str]:
    return load_queries()


@st.cache_data(show_spinner=False)
def cached_eval_results(results_mtime: float) -> dict[str, Any] | None:
    _ = results_mtime
    if not EVAL_RESULTS_PATH.is_file():
        return None
    try:
        return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _safe_secrets_map() -> dict[str, Any]:
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def _apply_extracted_skills(selected_skills: list[str], mode: str) -> None:
    """Callback that updates known_skills safely before the next script rerun."""
    cleaned = list(dict.fromkeys(s for s in selected_skills if s))
    if mode == "replace":
        st.session_state.known_skills = cleaned
    else:
        existing = list(st.session_state.get("known_skills", []))
        st.session_state.known_skills = list(dict.fromkeys([*existing, *cleaned]))
    st.session_state.ai_apply_notice = f"Applied {len(cleaned)} skill(s) to the skill-gap benchmark."


# ---------------------------------------------------------------------------
# Guard: Missing database setup screen (no simulated fallback numbers)
# ---------------------------------------------------------------------------
if not DB_PATH.exists():
    st.title("JobLens", icon=":material/analytics:", anchor=False)
    st.caption("Explore careers. Discover skills. Identify opportunities.")
    st.warning(
        "The local SQLite database has not been built yet. Download a real dataset and run "
        "the cleaning pipeline to launch JobLens.",
        title="Database not found",
        icon=":material/database:",
    )
    st.code(
        "python -m src.download_data\n"
        "python -m src.clean_data --source auto\n"
        "streamlit run app.py",
        language="bash",
    )
    st.info(
        "Prefer LinkedIn Job Postings (2023–2024)? Download `postings.csv` manually from "
        "Kaggle into `data/raw/` and run `python -m src.clean_data --source linkedin`.",
        icon=":material/info:",
    )
    st.stop()

db_mtime = DB_PATH.stat().st_mtime
meta = cached_metadata(db_mtime)
options = cached_filter_options(db_mtime)

role_options = ["All careers", *options["roles"]["role_category"].tolist()]
country_options = ["All locations", *options["countries"]["country"].tolist()]
schedule_options = ["All schedules", *options["schedules"]["schedule_type"].tolist()]
experience_options = ["All levels", *options["experience"]["experience_level"].tolist()]

default_role = "Data Scientist" if "Data Scientist" in role_options else role_options[0]
default_country = "United States" if "United States" in country_options else country_options[0]

# Initialize widget state defaults once.
if "known_skills" not in st.session_state:
    st.session_state.known_skills = ["Python", "SQL"]
if "ai_extraction_result" not in st.session_state:
    st.session_state.ai_extraction_result = None
if "ai_extraction_error" not in st.session_state:
    st.session_state.ai_extraction_error = None
if "ai_apply_notice" not in st.session_state:
    st.session_state.ai_apply_notice = None


def _reset_filters() -> None:
    st.session_state.career = default_role
    st.session_state.location = default_country
    st.session_state.work_mode = "All"
    st.session_state.schedule = "All schedules"
    st.session_state.experience = "All levels"
    st.session_state.benchmark_k = 15
    st.session_state.min_salary_n = 30


def _clear_known_skills() -> None:
    st.session_state.known_skills = []


def _preset_python_sql(available: list[str]) -> None:
    st.session_state.known_skills = [s for s in ("Python", "SQL") if s in available]


# ---------------------------------------------------------------------------
# Header & historical provenance bar
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("JobLens", icon=":material/analytics:", anchor=False)
        st.caption("Explore careers. Discover skills. Identify opportunities.")
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        st.button("Reset filters", icon=":material/restart_alt:", type="tertiary", on_click=_reset_filters)

dataset_label = meta.get("dataset_label", "Local job postings database")
date_window = f"{meta.get('min_posted_date', '?')} to {meta.get('max_posted_date', '?')}"
clean_total = int(meta.get("clean_jobs", "0"))
sample_tag = " · Stratified sample" if meta.get("is_sample") == "true" else ""
st.caption(
    f":material/history: Historical snapshot: **{dataset_label}**{sample_tag} · "
    f"Posted **{date_window}** · **{clean_total:,}** deduplicated postings"
)

# ---------------------------------------------------------------------------
# Global filter toolbar (shareable via URL query parameters)
# ---------------------------------------------------------------------------
with st.container(border=True):
    fcol1, fcol2, fcol3, fcol4 = st.columns([1.4, 1.4, 1.5, 0.7], vertical_alignment="bottom")
    with fcol1:
        career = st.selectbox(
            "Target career",
            options=role_options,
            index=role_options.index(default_role),
            key="career",
            bind="query-params",
        )
    with fcol2:
        location = st.selectbox(
            "Location",
            options=country_options,
            index=country_options.index(default_country),
            key="location",
            bind="query-params",
        )
    with fcol3:
        work_mode = st.segmented_control(
            "Work arrangement",
            options=["All", "Remote", "On-site / hybrid"],
            default="All",
            required=True,
            key="work_mode",
            bind="query-params",
        )
    with fcol4:
        with st.popover("More filters", icon=":material/tune:", width="stretch"):
            schedule = st.selectbox("Schedule type", options=schedule_options, index=0, key="schedule")
            if len(experience_options) > 1:
                experience = st.selectbox(
                    "Experience level", options=experience_options, index=0, key="experience"
                )
            else:
                experience = "All levels"
                st.caption("Experience level is not included in this dataset.")
            benchmark_k = st.slider(
                "Skill-gap benchmark size (top K skills)",
                min_value=6,
                max_value=25,
                value=15,
                step=1,
                key="benchmark_k",
            )
            min_salary_n = st.slider(
                "Minimum postings per skill for salary stats",
                min_value=10,
                max_value=100,
                value=30,
                step=5,
                key="min_salary_n",
            )

active_filter = _build_filter(career, location, work_mode, schedule, experience)
kpis = cached_kpis(db_mtime, active_filter)
total_slice = int(kpis["total_postings"] or 0)

# Active filter summary when secondary filters narrow the slice.
secondary_notes: list[str] = []
if schedule != "All schedules":
    secondary_notes.append(f"Schedule: {schedule}")
if experience != "All levels":
    secondary_notes.append(f"Experience: {experience}")
if secondary_notes:
    st.caption(f":material/filter_alt: Active extra filters: {' · '.join(secondary_notes)}")

# ---------------------------------------------------------------------------
# KPI strip (consistent cards with explicit sample disclosures)
# ---------------------------------------------------------------------------
with st.grid(4, min_column_width=190):
    pct_of_db = (total_slice / clean_total * 100.0) if clean_total > 0 else 0.0
    st.metric(
        "Job postings",
        f"{total_slice:,}",
        help=f"{pct_of_db:.1f}% of the {clean_total:,} deduplicated postings in the database.",
        border=True,
        height="stretch",
    )
    st.metric(
        "Median annual salary",
        _fmt_currency(kpis["salary_median"]),
        help=(
            f"Based on n={int(kpis['salary_count'] or 0):,} valid annualized postings "
            f"(IQR: {_fmt_currency(kpis['salary_p25'])} – {_fmt_currency(kpis['salary_p75'])})."
        ),
        border=True,
        height="stretch",
    )
    st.metric(
        "Remote jobs",
        _fmt_pct(kpis["remote_share"], decimals=0),
        help=(
            f"{int(kpis['remote_count'] or 0):,} remote out of "
            f"{int(kpis['remote_known_count'] or 0):,} postings with work-mode data."
        ),
        border=True,
        height="stretch",
    )
    st.metric(
        "Postings with skills",
        _fmt_pct(kpis["skill_coverage_rate"], decimals=0),
        help=(
            f"{int(kpis['with_skills_count'] or 0):,} postings include extracted skills "
            f"across {int(kpis['unique_companies'] or 0):,} unique companies."
        ),
        border=True,
        height="stretch",
    )

if total_slice == 0:
    st.info(
        "No postings match the current filter combination. Try switching Location to "
        "'All locations' or resetting filters.",
        title="Empty slice",
        icon=":material/search_off:",
    )
    st.stop()

# Shared demand data used across Skill Gap and Skills tabs.
skill_demand_df = cached_skill_demand(db_mtime, active_filter, limit=80)
all_slice_skills = skill_demand_df["skill"].tolist() if not skill_demand_df.empty else []

# Keep user's selected skills valid for multiselect options even when switching slices.
valid_known = [s for s in st.session_state.known_skills if s in all_slice_skills]
multiselect_skill_options = all_slice_skills + [
    s for s in st.session_state.known_skills if s not in all_slice_skills
]

# ---------------------------------------------------------------------------
# Primary tabbed views (on_change="rerun" skips hidden tab computation)
# ---------------------------------------------------------------------------
tab_gap, tab_skills, tab_salary, tab_loc, tab_sql = st.tabs(
    [
        ":material/target: Skill gap & recommendations",
        ":material/bar_chart: Skills & demand",
        ":material/payments: Salary & skills",
        ":material/public: Locations & remote",
        ":material/data_object: Data & SQL explorer",
    ],
    on_change="rerun",
)

# ===========================================================================
# TAB 1: Personalized Skill Gap Analysis & Recommendations
# ===========================================================================
if tab_gap.open:
    with tab_gap:
        if skill_demand_df.empty:
            st.warning("No skills were extracted for the selected postings.", icon=":material/info:")
        else:
            secrets_map = _safe_secrets_map()
            avail_providers = configured_providers(secrets_map=secrets_map)
            default_extract_mode = "AI (free API)" if avail_providers else "Offline regex"

            ai_exp = st.expander(
                "Extract skills from a resume or job description (AI + human review)",
                expanded=st.session_state.ai_extraction_result is not None,
                icon=":material/auto_awesome:",
                key="ai_extractor_panel",
                on_change="rerun",
            )
            if ai_exp.open:
                with ai_exp:
                    st.caption(
                        ":material/shield: **Privacy & grounding:** Do not paste SSNs, addresses, or phone numbers. "
                        "Free-tier AI APIs may log prompts. Every extracted quote is verified against your text, "
                        "and low-confidence or unverified skills stay unchecked until you approve them."
                    )
                    if not avail_providers:
                        st.info(
                            "No API key detected — **Offline regex** works immediately. To enable free-tier "
                            "**Gemini API**, add `GEMINI_API_KEY` in **Streamlit Cloud → Settings → Secrets** "
                            "(or locally in `.env` / `.streamlit/secrets.toml`).",
                            title="AI provider not configured",
                            icon=":material/key:",
                        )

                    ai_text = st.text_area(
                        "Paste a resume snippet, bio, or job description",
                        height=120,
                        placeholder=(
                            "Example: I build ETL pipelines in Python and PostgreSQL and create dashboards "
                            "in Power BI. No Kubernetes required. Also experimenting with Polars and DuckDB."
                        ),
                        key="ai_input_text",
                    )
                    mcol1, mcol2, mcol3 = st.columns([1.3, 1.3, 1.0], vertical_alignment="bottom")
                    with mcol1:
                        extract_mode = st.segmented_control(
                            "Extraction mode",
                            options=["Offline regex", "AI (free API)"],
                            default=default_extract_mode,
                            required=True,
                            key="ai_extract_mode",
                        )
                    with mcol2:
                        if extract_mode == "AI (free API)" and avail_providers:
                            selected_provider = st.selectbox(
                                "Configured provider",
                                options=avail_providers,
                                format_func=lambda p: PROVIDER_LABELS.get(p, p),
                                key="ai_provider_choice",
                            )
                        elif extract_mode == "AI (free API)":
                            selected_provider = "auto"
                            st.caption("Requires `GEMINI_API_KEY` in Secrets (or `.env`).")
                        else:
                            selected_provider = "auto"
                            st.caption("Uses deterministic word-boundary rules from `src/skill_extractor.py`.")
                    with mcol3:
                        run_extract = st.button(
                            "Extract skills",
                            icon=":material/psychology:",
                            type="primary",
                            width="stretch",
                            key="ai_extract_btn",
                        )

                    if run_extract:
                        st.session_state.ai_apply_notice = None
                        if not ai_text or not ai_text.strip():
                            st.session_state.ai_extraction_error = (
                                "Paste a resume snippet, bio, or job description before extracting skills."
                            )
                            st.session_state.ai_extraction_result = None
                        elif extract_mode == "Offline regex":
                            res_obj = regex_extract_structured(ai_text)
                            st.session_state.ai_extraction_result = res_obj
                            st.session_state.ai_extraction_error = None
                            st.session_state.ai_confirmed_picks = res_obj.confirmed_names
                            st.session_state.ai_review_picks = []
                        else:
                            try:
                                with st.spinner("Extracting skills and verifying evidence quotes..."):
                                    res_obj = extract_skills_with_ai(
                                        ai_text,
                                        provider=selected_provider,  # type: ignore[arg-type]
                                        secrets_map=secrets_map,
                                    )
                                st.session_state.ai_extraction_result = res_obj
                                st.session_state.ai_extraction_error = None
                                st.session_state.ai_confirmed_picks = res_obj.confirmed_names
                                st.session_state.ai_review_picks = []
                            except ExtractionError as exc:
                                st.session_state.ai_extraction_error = str(exc)
                                st.session_state.ai_extraction_result = None

                    if st.session_state.ai_extraction_error:
                        st.error(st.session_state.ai_extraction_error, title="Extraction failed", icon=":material/error:")
                    if st.session_state.ai_apply_notice:
                        st.success(st.session_state.ai_apply_notice, icon=":material/check_circle:")

                    res: ExtractionResult | None = st.session_state.ai_extraction_result
                    if res is not None:
                        st.caption(
                            f"Run: `{res.provider}` / `{res.model}` · **{res.latency_ms:.0f} ms** · "
                            f"Schema valid: **{'Yes' if res.schema_valid else 'No'}** · "
                            f"**{len(res.confirmed)}** confirmed · **{len(res.needs_review)}** needs review · "
                            f"**{len(res.unmapped)}** unmapped"
                        )
                        for warn in res.warnings[:4]:
                            st.warning(warn, icon=":material/warning:")

                        if res.confirmed:
                            st.pills(
                                "Confirmed skills (pre-selected — click to toggle)",
                                options=[m.skill for m in res.confirmed],
                                selection_mode="multi",
                                key="ai_confirmed_picks",
                            )
                            conf_rows = [
                                {
                                    "Skill": m.skill,
                                    "Category": m.category,
                                    "Confidence": m.confidence,
                                    "Quote verified": "Yes" if m.evidence_verified else "No",
                                    "Evidence": m.evidence,
                                    "Note": m.reason,
                                }
                                for m in res.confirmed
                            ]
                            st.dataframe(
                                pd.DataFrame(conf_rows),
                                hide_index=True,
                                width="stretch",
                                alt="Confirmed extracted skills with confidence level and verbatim evidence quotes",
                            )
                        else:
                            st.info("No confirmed canonical skills were found in this text.", icon=":material/info:")

                        if res.needs_review:
                            st.markdown("**Needs human review (unchecked by default)**")
                            st.pills(
                                "Approve flagged skills to include",
                                options=[m.skill for m in res.needs_review],
                                selection_mode="multi",
                                key="ai_review_picks",
                            )
                            rev_rows = [
                                {
                                    "Skill": m.skill,
                                    "Confidence": m.confidence,
                                    "Flags": ", ".join(m.flags) if m.flags else "review",
                                    "Evidence": m.evidence,
                                    "Reason": m.reason,
                                }
                                for m in res.needs_review
                            ]
                            st.dataframe(
                                pd.DataFrame(rev_rows),
                                hide_index=True,
                                width="stretch",
                                alt="Ambiguous or unverified extracted skills waiting for manual human review",
                            )

                        if res.excluded_or_negated:
                            st.caption(
                                f":material/block: Excluded / negated mentions: {', '.join(res.excluded_or_negated)}"
                            )
                        if res.unmapped:
                            st.caption(
                                ":material/extension: Mentioned tools outside the 2023 SQLite taxonomy (not scored): "
                                + ", ".join(u.raw_name for u in res.unmapped)
                            )

                        chosen_all = [
                            *st.session_state.get("ai_confirmed_picks", []),
                            *st.session_state.get("ai_review_picks", []),
                        ]
                        acol1, acol2, _ = st.columns([1.15, 1.15, 1.5])
                        with acol1:
                            st.button(
                                f"Add {len(chosen_all)} to known skills",
                                icon=":material/add_circle:",
                                width="stretch",
                                disabled=not chosen_all,
                                on_click=_apply_extracted_skills,
                                args=(chosen_all, "merge"),
                                key="ai_apply_merge",
                            )
                        with acol2:
                            st.button(
                                f"Replace known skills ({len(chosen_all)})",
                                icon=":material/swap_horiz:",
                                width="stretch",
                                disabled=not chosen_all,
                                on_click=_apply_extracted_skills,
                                args=(chosen_all, "replace"),
                                key="ai_apply_replace",
                            )

            with st.container(border=True):
                ctrl_left, ctrl_right = st.columns([2.2, 1.0], vertical_alignment="bottom")
                with ctrl_left:
                    st.multiselect(
                        "Select the skills you already know",
                        options=multiselect_skill_options,
                        key="known_skills",
                        persist_state="page",
                        placeholder="Choose skills (e.g., Python, SQL, AWS)...",
                        help="Coverage is measured against the top K most-demanded skills for your selected career and location.",
                    )
                with ctrl_right:
                    rank_label = st.segmented_control(
                        "Rank recommendations by",
                        options=list(RANKING_LABELS.keys()),
                        default="Market demand",
                        required=True,
                        key="rank_mode",
                        persist_state="page",
                    )

                with st.container(horizontal=True, vertical_alignment="center"):
                    st.button(
                        "Python + SQL starter",
                        icon=":material/bolt:",
                        type="tertiary",
                        on_click=_preset_python_sql,
                        args=(all_slice_skills,),
                    )
                    st.button(
                        "Clear skills",
                        icon=":material/clear_all:",
                        type="tertiary",
                        on_click=_clear_known_skills,
                    )
                    if len(st.session_state.known_skills) != len(valid_known):
                        missing_from_slice = [s for s in st.session_state.known_skills if s not in valid_known]
                        st.caption(
                            f"Not mentioned in this slice: {', '.join(missing_from_slice[:5])}"
                        )

            ranking_mode = RANKING_LABELS[rank_label]
            # Load extra signals only when helpful for the active view.
            salary_stats_for_gap = cached_skill_salaries(db_mtime, active_filter, min_sample=1)
            cooc_df = (
                cached_cooccurrence(db_mtime, active_filter, tuple(valid_known))
                if valid_known
                else pd.DataFrame()
            )
            report = analyze_skill_gap(
                skill_demand_df,
                st.session_state.known_skills,
                benchmark_k=benchmark_k,
                ranking_mode=ranking_mode,
                salary_stats_df=salary_stats_for_gap,
                baseline_median_salary=kpis["salary_median"],
                cooccurrence_df=cooc_df,
                min_salary_sample=min_salary_n,
            )

            left_col, right_col = st.columns([1.05, 1.0], gap="medium")
            with left_col:
                with st.container(border=True):
                    st.subheader("Demand-weighted skill coverage", anchor=False)
                    cov_a, cov_b = st.columns([1.0, 1.4], vertical_alignment="center")
                    with cov_a:
                        st.metric(
                            "Coverage score",
                            f"{report.coverage_pct:.0f}%",
                            delta=f"{len(report.matched_skills)} of {report.benchmark_size} benchmark skills",
                            delta_color="off",
                        )
                    with cov_b:
                        st.progress(min(max(report.coverage_pct / 100.0, 0.0), 1.0))
                        st.caption(
                            f"Exact weighted share: **{report.coverage_pct:.1f}%** across the top "
                            f"**{report.benchmark_size}** skills in **{total_slice:,}** postings."
                        )
                    st.caption(
                        ":material/info: Historical posting snapshot — **skill coverage is not a hiring probability.**"
                    )

                    # Plotly chart comparing Known vs Gap benchmark skills (color + label text).
                    pal = _palette()
                    bdf = report.benchmark_df.sort_values("demand_share", ascending=True).copy()
                    bdf["demand_pct"] = bdf["demand_share"] * 100.0
                    bdf["label_text"] = bdf.apply(
                        lambda r: f"{r['demand_pct']:.0f}% · {'Known' if r['is_known'] else 'Gap'}",
                        axis=1,
                    )
                    fig_gap = px.bar(
                        bdf,
                        x="demand_pct",
                        y="skill",
                        orientation="h",
                        color="status",
                        text="label_text",
                        color_discrete_map={"Known": pal["known"], "Gap": pal["gap"]},
                        category_orders={"status": ["Known", "Gap"]},
                        labels={"demand_pct": "Share of postings (%)", "skill": "", "status": "Status"},
                        custom_data=["category", "postings", "marginal_gain_pp"],
                    )
                    fig_gap.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{y}</b> (%{customdata[0]})<br>"
                            "Demand: %{x:.1f}% (%{customdata[1]:,} postings)<br>"
                            "Coverage gain if learned: +%{customdata[2]:.1f} pp<extra></extra>"
                        ),
                    )
                    fig_gap.update_xaxes(range=[0, max(float(bdf["demand_pct"].max()) * 1.32, 10.0)])
                    _apply_plotly_layout(
                        fig_gap,
                        height=max(320, 26 * len(bdf) + 60),
                        title=f"Top {report.benchmark_size} benchmark skills: known vs. gap",
                    )
                    st.plotly_chart(
                        fig_gap,
                        width="stretch",
                        alt=(
                            f"Horizontal bar chart comparing {len(report.matched_skills)} known skills "
                            f"and {len(report.missing_skills)} gap skills across the top {report.benchmark_size} "
                            f"skills for {career} in {location}."
                        ),
                    )

            with right_col:
                with st.container(border=True):
                    st.subheader("Recommended skills to learn next", anchor=False)
                    mode_caption = {
                        "demand": "Ranked by posting demand percentage in your selected slice.",
                        "balanced": "Weighted blend: 65% demand + 35% co-occurrence with your known skills.",
                        "salary": f"Ranked by median salary among skills with at least n={min_salary_n} salary records (correlation, not causation).",
                    }[ranking_mode]
                    st.caption(mode_caption)

                    recs = report.recommendations_df
                    if recs.empty:
                        st.success(
                            "You selected every skill in the current top-K benchmark set! "
                            "Increase the benchmark size in **More filters** to explore deeper skills.",
                            title="100% benchmark coverage",
                            icon=":material/check_circle:",
                        )
                    else:
                        top_recs = recs.head(5)
                        for _, r in top_recs.iterrows():
                            with st.container(border=True):
                                c_rank, c_info, c_stat = st.columns([0.45, 2.1, 1.3], vertical_alignment="center")
                                with c_rank:
                                    st.markdown(f"**#{int(r['rank'])}**")
                                with c_info:
                                    st.markdown(f"**{r['skill']}**  :gray-badge[{r['category']}]")
                                    sub_parts = [f"+{r['marginal_gain_pp']:.1f} pp coverage"]
                                    if np.isfinite(r["cooccurrence_share"]) and valid_known:
                                        sub_parts.append(f"in {r['cooccurrence_share'] * 100:.0f}% of matching jobs")
                                    st.caption(" · ".join(sub_parts))
                                with c_stat:
                                    st.markdown(f"**{r['demand_share'] * 100:.0f}% demand**")
                                    if not bool(r["low_sample"]) and np.isfinite(r["median_salary"]):
                                        st.caption(f"Median ${r['median_salary']:,.0f} (n={int(r['salary_n']):,})")
                                    elif int(r["salary_n"]) > 0:
                                        st.caption(f"Low salary sample (n={int(r['salary_n'])})")
                                    else:
                                        st.caption("No salary sample")

                        if len(recs) > 5:
                            st.markdown("**Full ranked gap list**")
                            show_cols = recs[
                                [
                                    "rank",
                                    "skill",
                                    "category",
                                    "demand_share",
                                    "marginal_gain_pp",
                                    "median_salary",
                                    "salary_n",
                                ]
                            ].copy()
                            show_cols["median_salary"] = np.where(
                                recs["low_sample"], np.nan, recs["median_salary"]
                            )
                            st.dataframe(
                                show_cols,
                                hide_index=True,
                                width="stretch",
                                column_config={
                                    "rank": st.column_config.NumberColumn("#", format="%d"),
                                    "skill": "Skill",
                                    "category": "Category",
                                    "demand_share": st.column_config.NumberColumn("Demand", format="percent"),
                                    "marginal_gain_pp": st.column_config.NumberColumn("Coverage gain", format="+%.1f pp"),
                                    "median_salary": st.column_config.NumberColumn(
                                        f"Median (n≥{min_salary_n})", format="$%,.0f"
                                    ),
                                    "salary_n": st.column_config.NumberColumn("Salary n", format="%,d"),
                                },
                                alt="Complete ranked list of missing benchmark skills with demand and salary statistics",
                            )

# ===========================================================================
# TAB 2: Skills & Demand EDA
# ===========================================================================
if tab_skills.open:
    with tab_skills:
        if skill_demand_df.empty:
            st.info("No skill data available for this filter.", icon=":material/info:")
        else:
            categories = sorted(skill_demand_df["category"].unique().tolist())
            selected_cats = st.pills(
                "Filter by skill category",
                options=categories,
                selection_mode="multi",
                key="skill_cats",
                persist_state="page",
            )
            filtered_skills = (
                skill_demand_df[skill_demand_df["category"].isin(selected_cats)]
                if selected_cats
                else skill_demand_df
            )
            top_20 = filtered_skills.head(20).sort_values("demand_share", ascending=True).copy()
            top_20["demand_pct"] = top_20["demand_share"] * 100.0

            col_s1, col_s2 = st.columns([1.1, 1.0], gap="medium")
            with col_s1:
                with st.container(border=True):
                    st.subheader("Most in-demand skills", anchor=False)
                    fig_demand = px.bar(
                        top_20,
                        x="demand_pct",
                        y="skill",
                        orientation="h",
                        color="category",
                        text=top_20["demand_pct"].map(lambda v: f"{v:.1f}%"),
                        labels={"demand_pct": "Share of postings (%)", "skill": "", "category": "Category"},
                        custom_data=["postings"],
                    )
                    fig_demand.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{y}</b><br>Demand: %{x:.1f}%<br>"
                            "Postings: %{customdata[0]:,}<extra></extra>"
                        ),
                    )
                    if not top_20.empty:
                        fig_demand.update_xaxes(range=[0, max(float(top_20["demand_pct"].max()) * 1.25, 10.0)])
                    _apply_plotly_layout(fig_demand, height=max(380, 24 * len(top_20) + 70))
                    st.plotly_chart(
                        fig_demand,
                        width="stretch",
                        alt="Horizontal bar chart of the top 20 most in-demand skills by percentage of job postings",
                    )

            with col_s2:
                with st.container(border=True):
                    st.subheader("Skill co-occurrence matrix", anchor=False)
                    st.caption("Probability that a posting requiring the row skill also mentions the column skill.")
                    top_matrix_skills = tuple(filtered_skills["skill"].head(10).tolist())
                    matrix = cached_cooc_matrix(db_mtime, active_filter, top_matrix_skills)
                    if matrix.empty:
                        st.info("Not enough overlapping skills to compute co-occurrence.", icon=":material/info:")
                    else:
                        fig_heat = go.Figure(
                            data=go.Heatmap(
                                z=(matrix.to_numpy() * 100.0),
                                x=matrix.columns.tolist(),
                                y=matrix.index.tolist(),
                                colorscale="Blues",
                                zmin=0,
                                zmax=100,
                                text=np.round(matrix.to_numpy() * 100.0, 0).astype(int),
                                texttemplate="%{text}%",
                                hovertemplate="When <b>%{y}</b> is listed → <b>%{x}</b> appears %{z:.1f}% of the time<extra></extra>",
                                colorbar=dict(title="%", ticksuffix="%"),
                            )
                        )
                        fig_heat.update_yaxes(autorange="reversed")
                        _apply_plotly_layout(fig_heat, height=440)
                        st.plotly_chart(
                            fig_heat,
                            width="stretch",
                            alt="Heatmap of conditional skill co-occurrence percentages across the top 10 skills",
                        )

# ===========================================================================
# TAB 3: Salary & Skills Statistical Analysis
# ===========================================================================
if tab_salary.open:
    with tab_salary:
        sal_dist = cached_salary_distribution(db_mtime, active_filter)
        if sal_dist.empty:
            st.warning(
                "No valid annualized USD salary postings match this filter slice.",
                title="Insufficient salary data",
                icon=":material/payments:",
            )
        else:
            sal_stats = compute_salary_stats(sal_dist["salary_annual_usd"].to_numpy())
            with st.grid(4, min_column_width=170):
                st.metric("Median salary", _fmt_currency(sal_stats["median"]), border=True, height="stretch")
                st.metric("Mean salary", _fmt_currency(sal_stats["mean"]), border=True, height="stretch")
                st.metric(
                    "IQR (P25–P75)",
                    f"${sal_stats['p25'] / 1000:.0f}k – ${sal_stats['p75'] / 1000:.0f}k",
                    border=True,
                    height="stretch",
                )
                st.metric("Salary postings (n)", f"{int(sal_stats['count']):,}", border=True, height="stretch")

            pal = _palette()
            with st.container(border=True):
                st.subheader("Annual salary distribution", anchor=False)
                fig_hist = px.histogram(
                    sal_dist,
                    x="salary_annual_usd",
                    nbins=40,
                    color_discrete_sequence=[pal["primary"]],
                    labels={"salary_annual_usd": "Annualized salary (USD)", "count": "Postings"},
                )
                fig_hist.add_vline(
                    x=sal_stats["median"],
                    line_dash="solid",
                    line_color=pal["secondary"],
                    line_width=2,
                    annotation_text=f"Median ${sal_stats['median']:,.0f}",
                    annotation_position="top left",
                )
                fig_hist.add_vline(
                    x=sal_stats["mean"],
                    line_dash="dash",
                    line_color=pal["accent"],
                    line_width=2,
                    annotation_text=f"Mean ${sal_stats['mean']:,.0f}",
                    annotation_position="top right",
                )
                fig_hist.update_xaxes(tickprefix="$", tickformat=",.0f")
                _apply_plotly_layout(fig_hist, height=340)
                st.plotly_chart(
                    fig_hist,
                    width="stretch",
                    alt="Histogram of annualized salaries showing median and mean vertical reference lines",
                )

            skill_sal_df = cached_skill_salaries(db_mtime, active_filter, min_sample=min_salary_n)
            with st.container(border=True):
                st.subheader(f"Salary range by skill (n ≥ {min_salary_n})", anchor=False)
                st.caption(
                    "Bars show the interquartile range (P25 to P75); dots mark median annual salary. "
                    "Higher medians reflect correlation (often seniority/domain mix), not causal salary lift."
                )
                if skill_sal_df.empty:
                    st.info(
                        f"No skills reach the minimum sample threshold (n ≥ {min_salary_n}). "
                        "Lower the threshold in **More filters** or broaden your location.",
                        icon=":material/info:",
                    )
                else:
                    top_sal = skill_sal_df.head(18).sort_values("median_salary", ascending=True).copy()
                    fig_iqr = go.Figure()
                    for _, row in top_sal.iterrows():
                        fig_iqr.add_trace(
                            go.Scatter(
                                x=[row["p25"], row["p75"]],
                                y=[row["skill"], row["skill"]],
                                mode="lines",
                                line=dict(color=pal["muted"], width=4),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )
                    fig_iqr.add_trace(
                        go.Scatter(
                            x=top_sal["median_salary"],
                            y=top_sal["skill"],
                            mode="markers",
                            name="Median salary",
                            marker=dict(color=pal["primary"], size=10),
                            customdata=np.stack(
                                [top_sal["p25"], top_sal["p75"], top_sal["salary_n"]], axis=-1
                            ),
                            hovertemplate=(
                                "<b>%{y}</b><br>Median: $%{x:,.0f}<br>"
                                "IQR: $%{customdata[0]:,.0f} – $%{customdata[1]:,.0f}<br>"
                                "Sample size: n=%{customdata[2]:,}<extra></extra>"
                            ),
                        )
                    )
                    fig_iqr.update_xaxes(tickprefix="$", tickformat=",.0f", title="Annualized salary (USD)")
                    _apply_plotly_layout(fig_iqr, height=max(360, 24 * len(top_sal) + 70))
                    st.plotly_chart(
                        fig_iqr,
                        width="stretch",
                        alt="Range chart showing P25 to P75 salary intervals and median salaries by skill",
                    )
                    st.dataframe(
                        skill_sal_df[["skill", "category", "salary_n", "median_salary", "p25", "p75", "iqr", "mean_salary"]],
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "skill": "Skill",
                            "category": "Category",
                            "salary_n": st.column_config.NumberColumn("Sample n", format="%,d"),
                            "median_salary": st.column_config.NumberColumn("Median", format="$%,.0f"),
                            "p25": st.column_config.NumberColumn("P25", format="$%,.0f"),
                            "p75": st.column_config.NumberColumn("P75", format="$%,.0f"),
                            "iqr": st.column_config.NumberColumn("IQR", format="$%,.0f"),
                            "mean_salary": st.column_config.NumberColumn("Mean", format="$%,.0f"),
                        },
                        alt="Summary table of median, quartile, IQR, and mean salaries by skill",
                    )
            st.caption(f":material/info: {meta.get('salary_note', '')}")

# ===========================================================================
# TAB 4: Locations, Remote vs. On-site & Trend
# ===========================================================================
if tab_loc.open:
    with tab_loc:
        loc_df, loc_level = cached_location_demand(db_mtime, active_filter, limit=200)
        remote_df = cached_remote_breakdown(db_mtime, active_filter)
        trend_df = cached_monthly_trend(db_mtime, active_filter)
        pal = _palette()

        loc_heading = f"Top cities / states in {location}" if loc_level == "city_state" else "Top countries by demand"
        lcol1, lcol2 = st.columns([1.25, 0.95], gap="medium")
        with lcol1:
            with st.container(border=True):
                st.subheader(loc_heading, anchor=False)
                if loc_df.empty:
                    st.info("No location data for this filter.", icon=":material/info:")
                else:
                    top_locs = loc_df.head(15).sort_values("postings", ascending=True)
                    fig_loc = px.bar(
                        top_locs,
                        x="postings",
                        y="location",
                        orientation="h",
                        color_discrete_sequence=[pal["primary"]],
                        text=top_locs["postings"].map(lambda v: f"{v:,}"),
                        labels={"postings": "Job postings", "location": ""},
                        custom_data=["unique_companies", "remote_share"],
                    )
                    fig_loc.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{y}</b><br>Postings: %{x:,}<br>"
                            "Companies: %{customdata[0]:,}<br>"
                            "Remote share: %{customdata[1]:.1%}<extra></extra>"
                        ),
                    )
                    fig_loc.update_xaxes(range=[0, max(float(top_locs["postings"].max()) * 1.25, 5.0)])
                    _apply_plotly_layout(fig_loc, height=max(360, 24 * len(top_locs) + 60))
                    st.plotly_chart(
                        fig_loc,
                        width="stretch",
                        alt=f"Horizontal bar chart of top 15 locations by job postings ({loc_heading})",
                    )

        with lcol2:
            with st.container(border=True):
                st.subheader("Remote vs. on-site / hybrid", anchor=False)
                if remote_df.empty:
                    st.info("No work-mode breakdown available.", icon=":material/info:")
                else:
                    fig_rem = px.bar(
                        remote_df,
                        x="work_mode",
                        y="postings",
                        color="work_mode",
                        color_discrete_map={
                            "Remote": pal["remote"],
                            "On-site / hybrid": pal["onsite"],
                            "Unspecified": pal["unspec"],
                        },
                        text=remote_df["share"].map(lambda s: f"{s * 100:.1f}%"),
                        labels={"work_mode": "", "postings": "Postings"},
                    )
                    fig_rem.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
                    fig_rem.update_yaxes(range=[0, max(float(remote_df["postings"].max()) * 1.22, 5.0)])
                    _apply_plotly_layout(fig_rem, height=250)
                    st.plotly_chart(
                        fig_rem,
                        width="stretch",
                        alt="Bar chart comparing remote and on-site or hybrid posting counts and shares",
                    )

                    rem_table = remote_df[["work_mode", "postings", "share", "salary_median", "salary_count"]].copy()
                    st.dataframe(
                        rem_table,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "work_mode": "Work mode",
                            "postings": st.column_config.NumberColumn("Postings", format="%,d"),
                            "share": st.column_config.NumberColumn("Share", format="percent"),
                            "salary_median": st.column_config.NumberColumn("Median salary", format="$%,.0f"),
                            "salary_count": st.column_config.NumberColumn("Salary n", format="%,d"),
                        },
                        alt="Comparison table of posting counts, share, and median salary by work arrangement",
                    )

        if loc_level == "country" and not loc_df.empty:
            with st.container(border=True):
                st.subheader("Global posting map", anchor=False)
                map_df = loc_df[loc_df["location"] != "Unspecified"].copy()
                if not map_df.empty:
                    fig_map = px.choropleth(
                        map_df,
                        locations="location",
                        locationmode="country names",
                        color="postings",
                        color_continuous_scale="Blues",
                        hover_name="location",
                        hover_data={"postings": ":,", "unique_companies": ":,", "location": False},
                    )
                    fig_map.update_geos(showframe=False, showcoastlines=True, bgcolor="rgba(0,0,0,0)")
                    _apply_plotly_layout(fig_map, height=360)
                    st.plotly_chart(
                        fig_map,
                        width="stretch",
                        alt="Global choropleth map showing job posting volume by country",
                    )

        tcol1, tcol2 = st.columns([1.2, 1.0], gap="medium")
        with tcol1:
            with st.container(border=True):
                st.subheader("Monthly posting trend", anchor=False)
                if trend_df.empty:
                    st.info("No posting dates available for this filter.", icon=":material/info:")
                else:
                    fig_trend = go.Figure()
                    fig_trend.add_trace(
                        go.Scatter(
                            x=trend_df["month"],
                            y=trend_df["postings"],
                            mode="lines+markers",
                            name="Postings",
                            line=dict(color=pal["primary"], width=2.5),
                            hovertemplate="%{x}: <b>%{y:,}</b> postings<extra></extra>",
                        )
                    )
                    _apply_plotly_layout(fig_trend, height=300)
                    fig_trend.update_xaxes(type="category")
                    st.plotly_chart(
                        fig_trend,
                        width="stretch",
                        alt="Line chart of monthly historical job posting volume over the dataset period",
                    )

        with tcol2:
            with st.container(border=True):
                st.subheader("Postings by career category", anchor=False)
                role_df = cached_role_comparison(db_mtime, active_filter)
                if not role_df.empty:
                    rdf = role_df.sort_values("postings", ascending=True)
                    fig_role = px.bar(
                        rdf,
                        x="postings",
                        y="role_category",
                        orientation="h",
                        color_discrete_sequence=[pal["secondary"]],
                        text=rdf["postings"].map(lambda v: f"{v:,}"),
                        labels={"postings": "Postings", "role_category": ""},
                    )
                    fig_role.update_traces(textposition="outside", cliponaxis=False)
                    fig_role.update_xaxes(range=[0, max(float(rdf["postings"].max()) * 1.25, 5.0)])
                    _apply_plotly_layout(fig_role, height=300)
                    st.plotly_chart(
                        fig_role,
                        width="stretch",
                        alt="Horizontal bar chart comparing posting volume across career categories",
                    )

# ===========================================================================
# TAB 5: Data Provenance, Preview & SQL Explorer
# ===========================================================================
if tab_sql.open:
    with tab_sql:
        pcol1, pcol2 = st.columns([1.0, 1.3], gap="medium")
        with pcol1:
            with st.container(border=True):
                st.subheader("Dataset provenance & quality", anchor=False)
                st.table(
                    {
                        "Dataset": meta.get("dataset_label", "Unknown"),
                        "Date range": f"{meta.get('min_posted_date', '?')} to {meta.get('max_posted_date', '?')}",
                        "Built (UTC)": meta.get("built_at_utc", "Unknown"),
                        "Raw CSV rows": f"{int(meta.get('raw_rows', '0')):,}",
                        "Clean unique postings": f"{int(meta.get('clean_jobs', '0')):,}",
                        "Duplicates removed": f"{int(meta.get('duplicates_removed', '0')):,}",
                        "Valid salary rows": f"{int(meta.get('valid_salary_rows', '0')):,}",
                        "Salary outliers flagged": f"{int(meta.get('salary_outliers_flagged', '0')):,}",
                        "Rows with skills": f"{int(meta.get('rows_with_skills', '0')):,}",
                        "Skill extraction": meta.get("skill_note", ""),
                    },
                    border="horizontal",
                    alt="Dataset provenance, row counts, salary coverage, and extraction methodology summary",
                )
        with pcol2:
            with st.container(border=True):
                st.subheader("SQL query library", anchor=False)
                st.caption("Parameterized analytical queries loaded directly from `sql/queries.sql`.")
                queries = cached_sql_queries()
                qname = st.selectbox(
                    "Inspect query",
                    options=list(queries.keys()),
                    key="sql_query_pick",
                    persist_state="page",
                )
                st.code(queries[qname], language="sql")

        with st.container(border=True):
            h_left, h_right = st.columns([3.0, 1.0], vertical_alignment="center")
            with h_left:
                st.subheader("Filtered postings preview (top 200)", anchor=False)
                st.caption("Rows with valid annualized salaries are listed first for readability.")
            preview_df = cached_sample_postings(db_mtime, active_filter, limit=200, offset=0)
            with h_right:
                st.download_button(
                    "Download CSV",
                    data=preview_df.to_csv(index=False).encode("utf-8"),
                    file_name="joblens_sample_postings.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            st.dataframe(
                preview_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "salary_annual_usd": st.column_config.NumberColumn("Annual salary", format="$%,.0f"),
                    "job_title_raw": "Job title",
                    "role_category": "Career",
                    "company_name": "Company",
                    "country": "Country",
                    "state_or_city": "City / state",
                    "work_mode": "Work mode",
                    "schedule_type": "Schedule",
                    "experience_level": "Experience",
                    "posted_date": "Posted",
                    "source_dataset": "Source",
                    "job_id": None,
                },
                alt="Preview table of up to 200 job postings matching the current filters",
            )

        eval_payload = (
            cached_eval_results(EVAL_RESULTS_PATH.stat().st_mtime) if EVAL_RESULTS_PATH.is_file() else None
        )
        if eval_payload and isinstance(eval_payload.get("runs"), dict) and eval_payload["runs"]:
            with st.container(border=True):
                st.subheader("Skill extraction evaluation benchmark", anchor=False)
                st.caption(
                    f"Measured on `{eval_payload.get('benchmark_path', 'eval/benchmark.jsonl')}` "
                    f"({eval_payload.get('benchmark_cases', 0)} hand-labeled cases). "
                    "Only executed runs appear below — run `python -m src.eval_skills --provider gemini` "
                    "with a free `GEMINI_API_KEY` to append live AI metrics."
                )
                summary_rows = []
                for run_key, rdata in eval_payload["runs"].items():
                    ov = rdata["overall"]
                    summary_rows.append(
                        {
                            "Run": run_key,
                            "Model": rdata["model"],
                            "Cases": rdata["num_cases"],
                            "Precision": round(ov["precision"], 3),
                            "Recall": round(ov["recall"], 3),
                            "F1": round(ov["f1"], 3),
                            "Exact match": f"{rdata['exact_match_rate'] * 100:.1f}% ({rdata['exact_matches']}/{rdata['num_cases']})",
                            "Schema valid": f"{rdata['schema_valid_rate'] * 100:.1f}%",
                            "Median ms": rdata["latency_ms_median"],
                            "Flagged review": rdata["review_items_flagged"],
                        }
                    )
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Measured precision, recall, F1, exact match, and latency comparison of skill extractors",
                )
                first_cats = []
                for run_key, rdata in eval_payload["runs"].items():
                    for cat_name, cm in rdata.get("by_category", {}).items():
                        first_cats.append(
                            {
                                "Run": run_key,
                                "Category": cat_name,
                                "Cases": cm["cases"],
                                "Precision": round(cm["precision"], 2),
                                "Recall": round(cm["recall"], 2),
                                "F1": round(cm["f1"], 3),
                                "Exact": f"{cm.get('exact_matches', 0)}/{cm['cases']}",
                            }
                        )
                if first_cats:
                    st.dataframe(
                        pd.DataFrame(first_cats),
                        hide_index=True,
                        width="stretch",
                        alt="Skill extraction accuracy broken down by error category such as negations and short-token traps",
                    )
