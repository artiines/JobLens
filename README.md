# JobLens — Job Market Intelligence Platform

> **Live app:** [joblens-kp8hfwrtbappqsnvzmazjrk.streamlit.app](https://joblens-kp8hfwrtbappqsnvzmazjrk.streamlit.app/)  
> **Eval report:** [eval/REPORT.md](eval/REPORT.md) · **Plain-English guide:** [GUIDE.md](GUIDE.md)

An end-to-end workforce analytics and personalized skill-gap platform built with **Python, Pandas, SQLite, NumPy, Plotly, Streamlit**, and an optional **free-tier Gemini API** skill extractor with a **reproducible evaluation harness** and **human-in-the-loop review**.

JobLens lets job seekers and career advisors choose a target career, location, work arrangement, and current skills — either manually or by pasting a resume snippet / job description — then computes **demand-weighted skill coverage** and ranks the highest-impact skills to learn next using real historical employment data.

> **Historical data & grounding notice:** All market percentages and salary medians come strictly from **SQLite / NumPy** on historical 2023 postings (`data/cleaned/joblens_sample.db`, 35,001 stratified postings included for instant cloning; rebuild the full 775,253-row DB locally anytime). **The LLM never computes salaries, percentages, or hiring probabilities.** Demand-weighted skill coverage measures alignment with posting mention frequencies and **is not a hiring probability**.

---

## Features

- **AI + human-in-the-loop skill extractor (Tab 1)** — Paste a messy resume bio or job description to extract structured skills grounded in JobLens's `SKILL_SPECS` taxonomy using free-tier **Google Gemini API** (default, zero extra Python deps via stdlib HTTP), **Groq**, **OpenRouter**, **GitHub Models**, **Claude API**, or instant **offline regex**.
  - Every LLM quote is checked verbatim against the input text; unverified or low-confidence items are downgraded to an **unchecked `needs_review` queue**.
  - Negated/excluded mentions (*"no Kubernetes required"*) and out-of-taxonomy tools (*"Polars"*, *"DuckDB"*) are separated instead of polluting the skill-gap score.
- **Reproducible 60-case evaluation harness (`eval/`)** — Benchmarks deterministic regex vs. `gemini-3.5-flash-lite` across 6 categories (`standard_positive`, `short_token_trap`, `negation_exclusion`, `alias_and_implicit`, `mixed_and_unmapped`, `no_skills_or_soft`). See [eval/REPORT.md](eval/REPORT.md).
- **Plain-English user & handoff guide** — Written for non-technical users, career advisors, and teammates taking over the project: [GUIDE.md](GUIDE.md).
- **Personalized skill-gap analysis** — Demand-weighted coverage against the top-K skills for your target role and market, with three transparent ranking modes: *Market demand*, *Balanced (demand + co-occurrence)*, and *Salary-associated*.
- **Most in-demand skills & co-occurrence** — Category-filtered demand rankings and conditional probability matrix `P(col | row)`.
- **Salary comparison by skill** — Annualized salary distributions (median, P25–P75 IQR, mean) using NumPy with explicit minimum sample-size (`n`) guardrails.
- **Location, remote & SQL explorer** — Country-to-city/state drill-down, remote vs. on-site breakdown, monthly posting trend, dataset provenance audit, live eval results table, and parameterized read-only SQL queries loaded from `sql/queries.sql`.

---

## Verified Extraction Evaluation (`eval/REPORT.md`)

Measured on `eval/benchmark.jsonl` (60 hand-labeled cases):

| Run | Model | Precision | Recall | F1 | Exact match | Schema valid | Median ms | Flagged review |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regex` | `skill_extractor_v1` | `0.810` | `0.975` | **`0.885`** | 70.0% (42/60) | 100.0% | `0.3` | 0 |
| `gemini_no_retry` | `gemini-3.5-flash-lite` | `1.000` | `0.712` | **`0.832`** | 68.3% (41/60) | 90.0% | `4024.6` | 13 |
| `gemini` *(w/ backoff)* | `gemini-3.5-flash-lite` | **`1.000`** | `0.780` | **`0.876`** *(w/ review: **`0.943`**)* | **75.0% (45/60)** | 98.3% | `2846.9` | 17 |

**What the eval actually taught us (why a human stays in the loop):**
- **Regex wins on speed and recall** (`0.3 ms`, `R=0.975`), **but fails `0/10` on negations** (`P=0.42`, `F1=0.588`) and triggers false positives on English verbs (`"excel at"`, `"spark curiosity"`).
- **The free Gemini tier hit `6/60` transient HTTP `503`/`429` errors** without retries (15 RPM limit on `gemini-3.5-flash-lite`). Adding exponential backoff cut errors to **`1/60`** (an intermittent HTTP 401 on `std_08`; F1 on the 59 successful calls was **`0.902`**).
- **Gemini hit `1.000` precision (`0` false positives)**, scored **`9/10` on negations (`F1=0.966`)** and **`8/8` on soft-skill fluff**, and had **`2` unverified evidence quotes** caught and downgraded by our post-validator. Because the model stayed conservative (`17` skills routed to `needs_review`), keeping a human reviewer in the loop lifted F1 from **`0.876` → `0.943`**.

---

## Quickstart (runs immediately with the included snapshot DB)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The repo includes **`data/cleaned/joblens_sample.db`** (**27.61 MiB**, **35,001** deterministic role-stratified postings from the 775,253-row cleaned Luke Barousse 2023 dataset, `seed=42`, `1,525` valid salary rows, `221` skills) so the dashboard runs right after cloning. If a full `data/cleaned/joblens.db` exists locally, `app.py` automatically prefers it.

### Optional: enable free-tier Gemini API extraction

1. Create a free API key in [Google AI Studio](https://aistudio.google.com/apikey) (no billing required; `gemini-3.5-flash-lite` free tier is 15 RPM / 500 RPD).
2. Copy `.env.example` → `.env` (or `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml`) and set `GEMINI_API_KEY=...`. Both files are gitignored.
3. Re-run the evaluation benchmark (`--delay 4.2` stays under 15 RPM):
   ```bash
   python -m src.eval_skills --provider gemini --delay 4.2
   ```
   Offline regex-only evaluation requires no key: `python -m src.eval_skills --baseline-only`.

### Optional: rebuild the full 775k-row database locally

```bash
python -m src.download_data
python -m src.clean_data --source auto
```

Or place Kaggle's [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) `postings.csv` (and optionally `companies.csv`) inside `data/raw/` and run `python -m src.clean_data --source linkedin`.

### Run tests

```bash
python -m unittest discover -s tests -v
```

---

## Project structure

```text
JobLens/
├── .streamlit/
│   ├── config.toml                # Dual light/dark theme (no CSS hacks)
│   └── secrets.toml.example       # Template for cloud/local API secrets
├── data/
│   ├── raw/                       # Raw CSV datasets (gitignored)
│   └── cleaned/
│       └── joblens_sample.db      # 35,001-row stratified snapshot (27.61 MiB)
├── eval/
│   ├── benchmark.jsonl            # 60 hand-labeled test cases across 6 categories
│   ├── results.json               # Raw verified metrics & per-case outputs
│   └── REPORT.md                  # Auto-generated comparison & error audit
├── notebooks/
│   └── analysis.ipynb             # Exploratory analysis & methodology walkthrough
├── sql/
│   └── queries.sql                # Named, parameterized analytical SQL queries
├── src/
│   ├── download_data.py           # HTTPS downloader for Luke Barousse dataset
│   ├── skill_extractor.py         # Deterministic regex NLP + alias parser
│   ├── ai_extractor.py            # Stdlib multi-provider LLM extractor + quote validator
│   ├── eval_skills.py             # Reproducible evaluation harness & Markdown reporter
│   ├── clean_data.py              # Dual-adapter ETL pipeline -> SQLite
│   ├── database.py                # Schema, snapshot fallback, read-only query API
│   └── recommendations.py         # Demand-weighted coverage & ranking engine
├── tests/
│   ├── test_pipeline.py           # ETL, NLP, SQLite, and recommendation tests
│   └── test_ai_extractor.py       # Guardrail, validation, and eval-harness tests
├── GUIDE.md                       # Plain-English user & non-technical handoff guide
├── app.py                         # Streamlit + Plotly dashboard
├── .env.example                   # Local environment template (no secrets)
├── requirements.txt
└── README.md
```

---

## Methodology & limitations

- **Salary normalization:** Hourly (`* 2080`), daily (`* 260`), weekly (`* 52`), biweekly (`* 26`), and monthly (`* 12`) rates are annualized. Non-USD rows (when currency is provided) are excluded and values outside `[$15,000, $1,000,000]` are flagged as outliers (`salary_is_outlier = 1`) and excluded from medians while kept for demand counts. *Note:* Luke Barousse's dataset does not include an explicit currency column; figures are predominantly USD-scale scraped values.
- **Deduplication:** Postings sharing `(lower(company_name), lower(job_title_raw), lower(location_raw), posted_date)` are collapsed, keeping the richer record.
- **Demand-weighted coverage formula:**

  $$\text{Coverage}(U, S) = \frac{\sum_{s \in U \cap S} d(s)}{\sum_{s \in S} d(s)} \times 100\%$$

  where $S$ is the top-$K$ benchmark skill set for the selected slice and $d(s)$ is the share of postings mentioning skill $s$.
- **Observational & privacy caveats:** Many postings omit salary, so medians skew toward disclosing employers and reflect correlation, not causation. When using free-tier AI APIs, never paste SSNs, addresses, or phone numbers.

## Data attribution & licenses

- **JobLens code:** Released under the [MIT License](LICENSE) © 2027 Artur Sahakyan.
- **Luke Barousse Data Jobs (2023):** [lukebarousse/data_jobs](https://huggingface.co/datasets/lukebarousse/data_jobs) — Apache License 2.0.
- **LinkedIn Job Postings (2023–2024):** [arshkon/linkedin-job-postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) — CC BY 4.0.
