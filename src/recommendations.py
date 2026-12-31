"""Personalized skill-gap analysis and recommendation logic for JobLens.

Formula for demand-weighted skill coverage over benchmark skill set S:
    Coverage(U, S) = sum_{s in U intersect S} demand(s) / sum_{s in S} demand(s) * 100

Note: Skill coverage measures alignment with posting mention frequencies in the
selected historical slice. It is NOT a hiring probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

RankingMode = Literal["demand", "balanced", "salary"]
MIN_SALARY_SAMPLE = 30


@dataclass(frozen=True)
class SkillGapReport:
    coverage_pct: float
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    benchmark_size: int
    total_postings: int
    ranking_mode: RankingMode
    benchmark_df: pd.DataFrame
    recommendations_df: pd.DataFrame


def analyze_skill_gap(
    skill_demand_df: pd.DataFrame,
    known_skills: Sequence[str],
    *,
    benchmark_k: int = 15,
    ranking_mode: RankingMode = "demand",
    salary_stats_df: pd.DataFrame | None = None,
    baseline_median_salary: float | None = None,
    cooccurrence_df: pd.DataFrame | None = None,
    min_salary_sample: int = MIN_SALARY_SAMPLE,
) -> SkillGapReport:
    """Compute demand-weighted coverage and rank unowned skills to learn next."""
    if skill_demand_df.empty or benchmark_k <= 0:
        empty_rec = pd.DataFrame(
            columns=[
                "rank",
                "skill",
                "category",
                "demand_share",
                "postings",
                "marginal_gain_pp",
                "cooccurrence_share",
                "median_salary",
                "salary_n",
                "salary_lift_usd",
                "low_sample",
                "score",
            ]
        )
        return SkillGapReport(
            coverage_pct=0.0,
            matched_skills=(),
            missing_skills=(),
            benchmark_size=0,
            total_postings=0,
            ranking_mode=ranking_mode,
            benchmark_df=empty_rec.copy(),
            recommendations_df=empty_rec,
        )

    bench = skill_demand_df.sort_values(["demand_share", "postings"], ascending=[False, False]).head(benchmark_k).copy()
    total_postings = int(bench["total_postings"].iloc[0]) if "total_postings" in bench.columns else 0

    known_lookup = {s.strip().lower(): s.strip() for s in known_skills if isinstance(s, str) and s.strip()}
    bench["is_known"] = bench["skill"].str.lower().isin(known_lookup)

    total_weight = float(bench["demand_share"].sum())
    if total_weight <= 0:
        coverage_pct = 0.0
        bench["marginal_gain_pp"] = 0.0
    else:
        matched_weight = float(bench.loc[bench["is_known"], "demand_share"].sum())
        coverage_pct = (matched_weight / total_weight) * 100.0
        bench["marginal_gain_pp"] = np.where(
            bench["is_known"],
            0.0,
            (bench["demand_share"] / total_weight) * 100.0,
        )

    # Merge optional co-occurrence statistics.
    if cooccurrence_df is not None and not cooccurrence_df.empty:
        cooc_map = cooccurrence_df.set_index("skill")["cooccurrence_share"].to_dict()
        bench["cooccurrence_share"] = bench["skill"].map(cooc_map).astype(float)
    else:
        bench["cooccurrence_share"] = np.nan

    # Merge optional per-skill salary statistics.
    if salary_stats_df is not None and not salary_stats_df.empty:
        sal_sub = salary_stats_df[["skill", "median_salary", "salary_n"]].drop_duplicates("skill")
        bench = bench.merge(sal_sub, on="skill", how="left")
    else:
        bench["median_salary"] = np.nan
        bench["salary_n"] = 0

    bench["salary_n"] = bench["salary_n"].fillna(0).astype(int)
    bench["low_sample"] = bench["salary_n"] < min_salary_sample
    if baseline_median_salary is not None and baseline_median_salary > 0:
        bench["salary_lift_usd"] = np.where(
            (~bench["low_sample"]) & bench["median_salary"].notna(),
            bench["median_salary"] - baseline_median_salary,
            np.nan,
        )
    else:
        bench["salary_lift_usd"] = np.nan

    bench["status"] = np.where(bench["is_known"], "Known", "Gap")
    matched = tuple(bench.loc[bench["is_known"], "skill"].tolist())
    missing_df = bench.loc[~bench["is_known"]].copy()

    if missing_df.empty:
        empty_rec = missing_df.assign(rank=pd.Series(dtype=int), score=pd.Series(dtype=float))
        return SkillGapReport(
            coverage_pct=round(coverage_pct, 2),
            matched_skills=matched,
            missing_skills=(),
            benchmark_size=len(bench),
            total_postings=total_postings,
            ranking_mode=ranking_mode,
            benchmark_df=bench.reset_index(drop=True),
            recommendations_df=empty_rec,
        )

    # Compute transparent ranking score.
    demand_max = float(missing_df["demand_share"].max()) or 1.0
    demand_norm = missing_df["demand_share"] / demand_max

    if ranking_mode == "balanced":
        cooc_filled = missing_df["cooccurrence_share"].fillna(0.0)
        cooc_max = float(cooc_filled.max())
        if cooc_max > 0:
            cooc_norm = cooc_filled / cooc_max
            missing_df["score"] = 0.65 * demand_norm + 0.35 * cooc_norm
        else:
            missing_df["score"] = demand_norm
        missing_df = missing_df.sort_values(["score", "demand_share"], ascending=[False, False])
    elif ranking_mode == "salary":
        missing_df["score"] = np.where(
            (~missing_df["low_sample"]) & missing_df["median_salary"].notna(),
            missing_df["median_salary"],
            -1.0,
        )
        missing_df = missing_df.sort_values(["score", "demand_share"], ascending=[False, False])
    else:
        missing_df["score"] = missing_df["demand_share"]
        missing_df = missing_df.sort_values(["demand_share", "postings", "skill"], ascending=[False, False, True])

    missing_df = missing_df.reset_index(drop=True)
    missing_df.insert(0, "rank", np.arange(1, len(missing_df) + 1))

    return SkillGapReport(
        coverage_pct=round(coverage_pct, 2),
        matched_skills=matched,
        missing_skills=tuple(missing_df["skill"].tolist()),
        benchmark_size=len(bench),
        total_postings=total_postings,
        ranking_mode=ranking_mode,
        benchmark_df=bench.reset_index(drop=True),
        recommendations_df=missing_df,
    )
