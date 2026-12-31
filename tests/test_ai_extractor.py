"""Offline unit tests for JobLens AI extraction guardrails and eval scoring."""

from __future__ import annotations

import json
import unittest

from src.ai_extractor import (
    _parse_dotenv,
    regex_extract_structured,
    validate_llm_payload,
)
from src.eval_skills import load_benchmark, score_predictions


class AiValidationTests(unittest.TestCase):
    def test_verified_and_unverified_evidence_gating(self) -> None:
        source = "Built ETL pipelines in Python and PostgreSQL. No Kubernetes required. Using DuckDB."
        payload = json.dumps(
            {
                "confirmed": [
                    {
                        "skill": "Python",
                        "confidence": "high",
                        "evidence": "Python and PostgreSQL",
                        "reason": "Explicitly used.",
                    },
                    {
                        "skill": "PostgreSQL",
                        "confidence": "medium",
                        "evidence": "completely fabricated quote not in text",
                        "reason": "Should be downgraded to review.",
                    },
                    {
                        "skill": "Airflow",
                        "confidence": "low",
                        "evidence": "ETL pipelines",
                        "reason": "Low confidence must go to review.",
                    },
                    {
                        "skill": "FakeMagicDB",
                        "confidence": "high",
                        "evidence": "DuckDB",
                        "reason": "Unknown skill must route to unmapped.",
                    },
                ],
                "needs_review": [],
                "unmapped": [
                    {
                        "raw_name": "DuckDB",
                        "evidence": "Using DuckDB",
                        "reason": "Not in taxonomy.",
                    }
                ],
                "excluded_or_negated": ["Kubernetes"],
            }
        )
        res = validate_llm_payload(payload, source, provider="gemini", model="test-model", latency_ms=123.4)
        self.assertTrue(res.schema_valid)
        self.assertEqual(res.confirmed_names, ["Python"])
        self.assertEqual(set(res.review_names), {"PostgreSQL", "Airflow"})
        pg = next(m for m in res.needs_review if m.skill == "PostgreSQL")
        self.assertFalse(pg.evidence_verified)
        self.assertIn("evidence_not_found", pg.flags)
        self.assertEqual({u.raw_name for u in res.unmapped}, {"FakeMagicDB", "DuckDB"})
        self.assertEqual(res.excluded_or_negated, ("Kubernetes",))

    def test_invalid_json_handled_cleanly(self) -> None:
        res = validate_llm_payload("not valid json {{{", "Python", provider="gemini", model="test")
        self.assertFalse(res.schema_valid)
        self.assertEqual(res.confirmed, ())
        self.assertTrue(res.warnings)

    def test_markdown_fenced_json_parsed(self) -> None:
        raw = '```json\n{"confirmed":[{"skill":"SQL","confidence":"high","evidence":"SQL queries","reason":"ok"}],"needs_review":[],"unmapped":[],"excluded_or_negated":[]}\n```'
        res = validate_llm_payload(raw, "Wrote SQL queries daily.", provider="gemini", model="test")
        self.assertTrue(res.schema_valid)
        self.assertEqual(res.confirmed_names, ["SQL"])

    def test_known_skill_in_unmapped_reclassified_to_review(self) -> None:
        raw = json.dumps(
            {
                "confirmed": [],
                "needs_review": [],
                "unmapped": [{"raw_name": "Postgres", "evidence": "Postgres db", "reason": "unknown?"}],
                "excluded_or_negated": [],
            }
        )
        res = validate_llm_payload(raw, "Maintained Postgres db.", provider="gemini", model="test")
        self.assertEqual(res.review_names, ["PostgreSQL"])
        self.assertEqual(res.unmapped, ())


class EvalHarnessTests(unittest.TestCase):
    def test_benchmark_loads_with_valid_taxonomy_labels(self) -> None:
        cases = load_benchmark()
        self.assertGreaterEqual(len(cases), 50)
        results = [regex_extract_structured(c["text"]) for c in cases]
        scored = score_predictions(cases, results)
        self.assertEqual(scored["num_cases"], len(cases))
        self.assertIn("negation_exclusion", scored["by_category"])
        self.assertIn("exact_matches", scored["by_category"]["no_skills_or_soft"])
        self.assertIn("with_review_queue", scored)
        self.assertIn("excluding_api_errors", scored)

    def test_review_queue_metrics_capture_human_approval_lift(self) -> None:
        cases = [{"id": "c1", "category": "test", "text": "Python and GitLab", "expected_skills": ["Python", "Git"]}]
        payload = json.dumps(
            {
                "confirmed": [{"skill": "Python", "confidence": "high", "evidence": "Python", "reason": "ok"}],
                "needs_review": [{"skill": "Git", "confidence": "low", "evidence": "GitLab", "reason": "alias"}],
                "unmapped": [],
                "excluded_or_negated": [],
            }
        )
        res = validate_llm_payload(payload, "Python and GitLab", provider="gemini", model="m")
        scored = score_predictions(cases, [res])
        self.assertAlmostEqual(scored["overall"]["recall"], 0.5)
        self.assertAlmostEqual(scored["with_review_queue"]["recall"], 1.0)
        self.assertAlmostEqual(scored["with_review_queue"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
