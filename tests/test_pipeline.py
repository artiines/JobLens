"""Unit and integration tests for JobLens ETL, NLP, SQLite, and recommendations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.clean_data import build_database, normalize_salary, standardize_role
from src.database import (
    JobFilter,
    compute_salary_stats,
    get_cooccurrence_with_known,
    get_kpis,
    get_location_demand,
    get_remote_breakdown,
    get_skill_demand,
    get_skill_salary_stats,
    get_top_skill_cooccurrence_matrix,
    load_queries,
    verify_database,
)
from src.recommendations import analyze_skill_gap
from src.skill_extractor import (
    extract_skills_from_text,
    parse_lukebarousse_skills,
    parse_skill_list,
)


class SkillExtractorTests(unittest.TestCase):
    def test_safe_boundaries_avoid_false_positives(self) -> None:
        text = "We are looking for core engineers who go above and beyond on reports."
        found = {name for name, _ in extract_skills_from_text(text)}
        self.assertNotIn("R", found)
        self.assertNotIn("C", found)
        self.assertNotIn("Go", found)

    def test_detects_punctuation_and_aliases(self) -> None:
        text = (
            "Requirements: Python/R, SQL, Postgres, scikit-learn, PowerBI, C++, C#, "
            "AWS S3, Apache Airflow, and statistical analysis. Also familiar with Go programming."
        )
        found = {name for name, _ in extract_skills_from_text(text)}
        expected = {
            "Python",
            "R",
            "SQL",
            "PostgreSQL",
            "scikit-learn",
            "Power BI",
            "C++",
            "C#",
            "AWS",
            "AWS S3",
            "Airflow",
            "Statistics",
            "Go",
        }
        self.assertTrue(expected.issubset(found), f"Missing: {expected - found}")

    def test_parse_lukebarousse_skills_dedup_and_malformed(self) -> None:
        raw = "['python', 'sql', 'postgres', 'postgresql', 'power bi', 'customtool']"
        raw_types = "{'programming': ['python', 'sql'], 'other': ['customtool']}"
        parsed = dict(parse_lukebarousse_skills(raw, raw_types))
        self.assertEqual(parsed["Python"], "Programming")
        self.assertEqual(parsed["SQL"], "Programming")
        self.assertEqual(parsed["PostgreSQL"], "Databases")
        self.assertEqual(parsed["Power BI"], "BI & Visualization")
        self.assertEqual(parsed["Customtool"], "Tools & DevOps")
        self.assertEqual(parse_skill_list("['unclosed"), [])
        self.assertEqual(parse_skill_list(None), [])


class SalaryAndRoleTests(unittest.TestCase):
    def test_salary_annualization_and_outliers(self) -> None:
        self.assertEqual(normalize_salary(hourly_avg=50.0), (104_000.0, "HOURLY", 0))
        self.assertEqual(
            normalize_salary(min_salary=5_000, max_salary=7_000, pay_period="MONTHLY", currency="USD"),
            (72_000.0, "MONTHLY", 0),
        )
        self.assertEqual(
            normalize_salary(min_salary=100_000, max_salary=120_000, pay_period="YEARLY", currency="EUR"),
            (None, "NON_USD:EUR", 0),
        )
        self.assertEqual(normalize_salary(yearly_avg=2_500_000.0), (2_500_000.0, "YEARLY", 1))
        self.assertEqual(normalize_salary(yearly_avg=8_000.0), (8_000.0, "YEARLY", 1))

    def test_role_standardization(self) -> None:
        self.assertEqual(standardize_role("Senior Business Intelligence Analyst"), "Business Analyst")
        self.assertEqual(standardize_role("Lead Data Scientist, Ranking"), "Senior Data Scientist")
        self.assertEqual(standardize_role("ML Engineer - Vision"), "Machine Learning Engineer")
        self.assertEqual(standardize_role("Office Manager"), "Other")
        self.assertEqual(standardize_role("Anything", existing_short="Data Analyst"), "Data Analyst")

    def test_numpy_salary_stats(self) -> None:
        stats = compute_salary_stats([80_000, 100_000, 120_000, 140_000])
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["median"], 110_000.0)
        self.assertEqual(stats["mean"], 110_000.0)
        self.assertEqual(stats["p25"], 95_000.0)
        self.assertEqual(stats["p75"], 125_000.0)
        self.assertEqual(stats["iqr"], 30_000.0)
        self.assertIsNone(compute_salary_stats([])["median"])


class PipelineAndDatabaseTests(unittest.TestCase):
    def test_sql_queries_file_parses_all_named_blocks(self) -> None:
        queries = load_queries()
        for key in (
            "metadata",
            "filter_roles",
            "filter_countries",
            "kpis",
            "salary_values",
            "skill_demand",
            "skill_salaries",
            "location_demand",
            "city_state_demand",
            "remote_breakdown",
            "monthly_trend",
            "sample_postings",
        ):
            self.assertIn(key, queries)
            self.assertTrue(len(queries[key]) > 20)

    def test_lukebarousse_etl_and_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "data_jobs.csv"
            db_path = tmp_path / "joblens.db"

            df = pd.DataFrame(
                [
                    {
                        "job_title_short": "Data Scientist",
                        "job_title": "Data Scientist",
                        "job_location": "San Francisco, CA",
                        "job_country": "United States",
                        "job_schedule_type": "Full-time",
                        "job_work_from_home": True,
                        "job_posted_date": "2023-05-10 12:00:00",
                        "job_no_degree_mention": False,
                        "salary_year_avg": 130_000.0,
                        "salary_hour_avg": None,
                        "company_name": "Acme AI",
                        "job_skills": "['python', 'sql', 'aws', 'scikit-learn']",
                        "job_type_skills": "{'programming': ['python', 'sql'], 'cloud': ['aws']}",
                    },
                    # Duplicate row without salary; pipeline should keep richer row above.
                    {
                        "job_title_short": "Data Scientist",
                        "job_title": "Data Scientist",
                        "job_location": "San Francisco, CA",
                        "job_country": "United States",
                        "job_schedule_type": "Full-time",
                        "job_work_from_home": True,
                        "job_posted_date": "2023-05-10 15:00:00",
                        "job_no_degree_mention": False,
                        "salary_year_avg": None,
                        "salary_hour_avg": None,
                        "company_name": "Acme AI",
                        "job_skills": "['python']",
                        "job_type_skills": None,
                    },
                    {
                        "job_title_short": "Data Scientist",
                        "job_title": "Applied Data Scientist",
                        "job_location": "Austin, TX",
                        "job_country": "United States",
                        "job_schedule_type": "Full-time",
                        "job_work_from_home": False,
                        "job_posted_date": "2023-06-01",
                        "job_no_degree_mention": False,
                        "salary_year_avg": None,
                        "salary_hour_avg": 55.0,
                        "company_name": "Beta Data",
                        "job_skills": "['python', 'sql', 'tableau']",
                        "job_type_skills": "{'analyst_tools': ['tableau']}",
                    },
                    {
                        "job_title_short": "Data Analyst",
                        "job_title": "Data Analyst",
                        "job_location": "Toronto, Canada",
                        "job_country": "Canada",
                        "job_schedule_type": "Contract",
                        "job_work_from_home": False,
                        "job_posted_date": "2023-07-15",
                        "job_no_degree_mention": True,
                        "salary_year_avg": 90_000.0,
                        "salary_hour_avg": None,
                        "company_name": "Maple Corp",
                        "job_skills": "['sql', 'excel', 'power bi']",
                        "job_type_skills": None,
                    },
                ]
            )
            df.to_csv(csv_path, index=False)

            summary = build_database(source="lukebarousse", input_path=csv_path, db_path=db_path)
            self.assertEqual(summary["counts"]["jobs"], 3)
            self.assertEqual(summary["valid_salaries"], 3)

            report = verify_database(db_path)
            self.assertEqual(report["orphan_job_skills"], 0)

            ds_filter = JobFilter(role="Data Scientist", country="United States")
            kpis = get_kpis(ds_filter, db_path=db_path)
            self.assertEqual(kpis["total_postings"], 2)
            self.assertEqual(kpis["remote_share"], 0.5)
            # Median of [114400, 130000] = 122200
            self.assertAlmostEqual(kpis["salary_median"], 122_200.0, places=1)

            demand = get_skill_demand(ds_filter, limit=10, db_path=db_path)
            self.assertAlmostEqual(
                float(demand.loc[demand["skill"] == "Python", "demand_share"].iloc[0]), 1.0
            )

            loc_df, level = get_location_demand(ds_filter, db_path=db_path)
            self.assertEqual(level, "city_state")
            self.assertEqual(len(loc_df), 2)

            remote_df = get_remote_breakdown(ds_filter, db_path=db_path)
            self.assertEqual(set(remote_df["work_mode"]), {"Remote", "On-site / hybrid"})

            cooc = get_cooccurrence_with_known(ds_filter, ["AWS"], db_path=db_path)
            self.assertIn("scikit-learn", set(cooc["skill"]))

            mat = get_top_skill_cooccurrence_matrix(ds_filter, ["Python", "SQL", "AWS"], db_path=db_path)
            self.assertAlmostEqual(float(mat.loc["AWS", "Python"]), 1.0)
            self.assertAlmostEqual(float(mat.loc["Python", "AWS"]), 0.5)

            # Injection-safety check returns zero rows cleanly.
            bad_filter = JobFilter(role="Data Scientist' OR '1'='1")
            self.assertEqual(get_kpis(bad_filter, db_path=db_path)["total_postings"], 0)

    def test_linkedin_etl_adapter_and_nlp_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "postings.csv"
            db_path = tmp_path / "li.db"

            pd.DataFrame(
                [
                    {
                        "job_id": "101",
                        "company_name": "Northstar Labs",
                        "title": "Junior Data Scientist",
                        "description": "Build machine learning models with Python, SQL, and AWS.",
                        "skills_desc": "Statistics and Tableau preferred.",
                        "location": "New York, NY",
                        "remote_allowed": 1,
                        "formatted_work_type": "Full-time",
                        "formatted_experience_level": "Entry level",
                        "original_listed_time": 1700000000000,  # 2023-11-14
                        "min_salary": 90_000,
                        "max_salary": 110_000,
                        "med_salary": None,
                        "pay_period": "YEARLY",
                        "currency": "USD",
                    }
                ]
            ).to_csv(csv_path, index=False)

            summary = build_database(source="linkedin", input_path=csv_path, db_path=db_path)
            self.assertEqual(summary["counts"]["jobs"], 1)
            demand = get_skill_demand(JobFilter(role="Data Scientist"), db_path=db_path)
            skills = set(demand["skill"])
            self.assertTrue({"Python", "SQL", "AWS", "Machine Learning", "Statistics", "Tableau"}.issubset(skills))
            sal_df = get_skill_salary_stats(JobFilter(), min_sample=1, db_path=db_path)
            self.assertAlmostEqual(float(sal_df.iloc[0]["median_salary"]), 100_000.0)


class RecommendationTests(unittest.TestCase):
    def test_matches_prototype_45_percent_example(self) -> None:
        demand = pd.DataFrame(
            [
                {"skill": "Python", "category": "Programming", "postings": 890, "total_postings": 1000, "demand_share": 0.89},
                {"skill": "SQL", "category": "Programming", "postings": 760, "total_postings": 1000, "demand_share": 0.76},
                {"skill": "Machine Learning", "category": "ML & AI", "postings": 720, "total_postings": 1000, "demand_share": 0.72},
                {"skill": "Statistics", "category": "Analytics & Stats", "postings": 650, "total_postings": 1000, "demand_share": 0.65},
                {"skill": "AWS", "category": "Cloud", "postings": 380, "total_postings": 1000, "demand_share": 0.38},
                {"skill": "Tableau", "category": "BI & Visualization", "postings": 290, "total_postings": 1000, "demand_share": 0.29},
            ]
        )
        report = analyze_skill_gap(demand, ["Python", "SQL"], benchmark_k=6, ranking_mode="demand")
        self.assertAlmostEqual(report.coverage_pct, 44.72, places=2)
        self.assertEqual(round(report.coverage_pct), 45)
        self.assertEqual(list(report.recommendations_df["skill"].head(3)), ["Machine Learning", "Statistics", "AWS"])
        # Marginal gain for Machine Learning = 0.72 / 3.69 * 100 = 19.51 pp
        self.assertAlmostEqual(float(report.recommendations_df.iloc[0]["marginal_gain_pp"]), 19.51, places=2)

    def test_edge_cases_and_salary_sample_guard(self) -> None:
        demand = pd.DataFrame(
            [
                {"skill": "Python", "category": "Programming", "postings": 80, "total_postings": 100, "demand_share": 0.80},
                {"skill": "AWS", "category": "Cloud", "postings": 40, "total_postings": 100, "demand_share": 0.40},
                {"skill": "dbt", "category": "Data Engineering", "postings": 20, "total_postings": 100, "demand_share": 0.20},
            ]
        )
        salary_stats = pd.DataFrame(
            [
                {"skill": "AWS", "median_salary": 140_000.0, "salary_n": 45},
                {"skill": "dbt", "median_salary": 190_000.0, "salary_n": 8},  # Low sample!
            ]
        )
        # Empty known skills -> 0%
        self.assertEqual(analyze_skill_gap(demand, [], benchmark_k=3).coverage_pct, 0.0)
        # All known -> 100%
        full = analyze_skill_gap(demand, ["Python", "AWS", "dbt"], benchmark_k=3)
        self.assertEqual(full.coverage_pct, 100.0)
        self.assertTrue(full.recommendations_df.empty)
        # Salary ranking puts AWS (n=45) ahead of dbt (n=8 < 30).
        sal_report = analyze_skill_gap(
            demand,
            ["Python"],
            benchmark_k=3,
            ranking_mode="salary",
            salary_stats_df=salary_stats,
            baseline_median_salary=120_000.0,
            min_salary_sample=30,
        )
        self.assertEqual(sal_report.recommendations_df.iloc[0]["skill"], "AWS")
        self.assertTrue(bool(sal_report.recommendations_df.iloc[1]["low_sample"]))


if __name__ == "__main__":
    unittest.main()
