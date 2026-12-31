# JobLens Skill Extraction Evaluation Report

- **Benchmark:** `eval/benchmark.jsonl` (60 hand-labeled cases across 6 categories)
- **Last updated (UTC):** `2026-12-31T03:08:33Z`
- **Scope:** Compares deterministic regex rules (`src/skill_extractor.py`) against optional free-API LLM structured extraction (`src/ai_extractor.py`). All numbers below come directly from executed runs — no synthetic LLM scores are recorded.

## Summary comparison

| Run | Model | Cases | Precision | Recall | F1 | Exact match | Schema valid | Median ms | Flagged for review |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regex` | `skill_extractor_v1` | 60 | 0.810 | 0.975 | **0.885** | 70.0% (42/60) | 100.0% | 0.3 | 0 |
| `gemini_no_retry` | `gemini-3.5-flash-lite` | 60 | 1.000 | 0.712 | **0.832** | 68.3% (41/60) | 90.0% | 4024.6 | 13 |
| `gemini` | `gemini-3.5-flash-lite` | 60 | 1.000 | 0.780 | **0.876** (w/ review: **0.943**) | 75.0% (45/60) | 98.3% | 2846.9 | 17 |

## F1 and exact match by error category

| Category | Cases | `regex` F1 (P/R, exact) | `gemini_no_retry` F1 (P/R, exact) | `gemini` F1 (P/R, exact) |
| --- | ---: | ---: | ---: | ---: |
| `alias_and_implicit` | 10 | **0.943** (1.00/0.89, 7/10) | **0.833** (1.00/0.71, 3/10) | **0.880** (1.00/0.79, 5/10) |
| `mixed_and_unmapped` | 10 | **0.950** (0.90/1.00, 8/10) | **0.812** (1.00/0.68, 6/10) | **0.914** (1.00/0.84, 7/10) |
| `negation_exclusion` | 10 | **0.588** (0.42/1.00, 0/10) | **0.929** (1.00/0.87, 9/10) | **0.966** (1.00/0.93, 9/10) |
| `no_skills_or_soft` | 8 | **0.000** (0.00/0.00, 7/8) | **1.000** (1.00/1.00, 8/8) | **1.000** (1.00/1.00, 8/8) |
| `short_token_trap` | 10 | **0.917** (0.85/1.00, 9/10) | **0.625** (1.00/0.45, 8/10) | **0.842** (1.00/0.73, 9/10) |
| `standard_positive` | 12 | **0.989** (0.98/1.00, 11/12) | **0.846** (1.00/0.73, 7/12) | **0.831** (1.00/0.71, 7/12) |

_Note: On `no_skills_or_soft` (0 expected skills), any single false positive yields `F1 = 0.000`; use exact match (e.g., `7/8`) to read true specificity._

## Error audit: `regex` (`skill_extractor_v1`)

- **Top false positives:** `Spark` (3), `Excel` (2), `SQL` (1), `Kubernetes` (1), `Docker` (1), `Scala` (1), `Java` (1), `Hadoop` (1), `Oracle` (1), `Teradata` (1)
- **Top false negatives:** `Power BI` (1), `BigQuery` (1), `SQL` (1)

| Case | Category | False positives | False negatives | Why it matters |
| --- | --- | --- | --- | --- |
| `std_10` | `standard_positive` | SQL | — | Finance analyst stack |
| `trap_02` | `short_token_trap` | Excel, Spark | — | English verbs excel and spark are not Excel or Spark |
| `neg_01` | `negation_exclusion` | Docker, Kubernetes | — | Explicit negation: Kubernetes/Docker not required |
| `neg_02` | `negation_exclusion` | Java, Scala | — | Explicitly excluded languages |
| `neg_03` | `negation_exclusion` | Hadoop, Spark | — | Candidate states lack of experience |
| `neg_04` | `negation_exclusion` | Oracle, Teradata | — | Deprecated stack vs active stack |
| `neg_05` | `negation_exclusion` | Excel, VBA | — | Negated legacy tasks |
| `neg_06` | `negation_exclusion` | Deep Learning, TensorFlow | — | Skills explicitly ruled out |
| `neg_07` | `negation_exclusion` | AWS, AWS Lambda, Redshift | — | Cloud negation |
| `neg_08` | `negation_exclusion` | Salesforce | — | Prior mention of Salesforce is historical context, not core required stack |

## Error audit: `gemini_no_retry` (`gemini-3.5-flash-lite`)

- **Top false positives:** none
- **Top false negatives:** `SQL` (4), `Git` (2), `Statistics` (2), `AWS` (2), `CI/CD` (1), `Data Modeling` (1), `PostgreSQL` (1), `BigQuery` (1), `Cognos` (1), `SSRS` (1)
- **API errors during run:** 6

| Case | Category | False positives | False negatives | Why it matters |
| --- | --- | --- | --- | --- |
| `std_04` | `standard_positive` | — | CI/CD, Git | Alias k8s and GitHub Actions |
| `std_05` | `standard_positive` | — | BigQuery, Data Modeling, PostgreSQL, SQL | SQL dialect and warehouse aliases |
| `std_07` | `standard_positive` | — | Statistics | R detected via RStudio/ggplot2 |
| `std_08` | `standard_positive` | — | AWS, Cognos, Looker, SSRS | Legacy to modern BI migration |
| `std_12` | `standard_positive` | — | Git | Python dashboarding + GitLab alias |
| `trap_01` | `short_token_trap` | — | CSS, JavaScript, TypeScript | Must not match Java from JavaScript |
| `trap_08` | `short_token_trap` | — | Python, R, SQL | Both JavaScript and Python/R, still not Java |
| `neg_06` | `negation_exclusion` | — | SQL, Statistics | Skills explicitly ruled out |
| `alias_01` | `alias_and_implicit` | — | Power BI | Abbreviation PBI rarely caught by exact regex |
| `alias_04` | `alias_and_implicit` | — | SQL | Implies SQL alongside PostgreSQL |

## Error audit: `gemini` (`gemini-3.5-flash-lite`)

- **Top false positives:** none
- **Top false negatives:** `SQL` (3), `Git` (2), `Statistics` (2), `AWS` (2), `CI/CD` (1), `PostgreSQL` (1), `Data Modeling` (1), `AWS S3` (1), `SSRS` (1), `dbt` (1)
- **Hallucinated/unverified quotes downgraded to review:** 2
- **API errors during run:** 1 (on successful calls only: P=1.000, R=0.821, F1=0.902)

| Case | Category | False positives | False negatives | Why it matters |
| --- | --- | --- | --- | --- |
| `std_04` | `standard_positive` | — | CI/CD, Git | Alias k8s and GitHub Actions |
| `std_05` | `standard_positive` | — | Data Modeling, PostgreSQL, SQL | SQL dialect and warehouse aliases |
| `std_07` | `standard_positive` | — | Statistics | R detected via RStudio/ggplot2 |
| `std_08` | `standard_positive` | — | AWS, AWS S3, Cognos, Looker, SSRS, dbt | Legacy to modern BI migration |
| `std_12` | `standard_positive` | — | Git | Python dashboarding + GitLab alias |
| `trap_08` | `short_token_trap` | — | Python, R, SQL | Both JavaScript and Python/R, still not Java |
| `neg_06` | `negation_exclusion` | — | Statistics | Skills explicitly ruled out |
| `alias_04` | `alias_and_implicit` | — | SQL | Implies SQL alongside PostgreSQL |
| `alias_05` | `alias_and_implicit` | — | Azure | ELT maps to ETL; Azure services imply Azure |
| `alias_07` | `alias_and_implicit` | — | LLMs / GenAI | Both generative AI and LLM map to LLMs / GenAI |

## Where a human must stay in the loop

1. **Negation & legacy stack mentions:** Regex rules cannot tell whether a skill is required or excluded ("no Kubernetes required", "migrated off Oracle").
2. **English homographs & substrings:** Words like `excel` or `spark` trigger false positives unless context is checked.
3. **Unverified evidence quotes:** `src/ai_extractor.py` checks every LLM-quoted snippet against the input text and automatically routes unverified or low-confidence skills into the manual review queue instead of auto-selecting them.
4. **Out-of-taxonomy tools:** Tools such as `Polars`, `DuckDB`, or `Dagster` do not appear in the 2023 historical SQLite snapshot; users should keep them labeled as unmapped instead of mapping them to unrelated skills.
5. **Salary & demand math:** Neither regex nor the LLM computes market percentages or median salaries — every number displayed in JobLens comes directly from SQLite/NumPy.
