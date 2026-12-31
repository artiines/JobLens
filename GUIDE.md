# JobLens — Plain-English User & Handoff Guide

This guide is for anyone using or supporting JobLens **without writing code** — such as a career advisor, student club officer, job seeker, or teammate taking over the project.

---

## What JobLens does (in one minute)

JobLens takes **real historical data-job postings** (from 2023) and helps a job seeker answer three practical questions:

1. **What skills show up most often** for my target role and location?
2. **How much of those skills do I already cover**, and what are the highest-impact gaps to learn next?
3. **What do postings that disclose pay actually report** (median and typical middle-50% range, with sample size)?

You can also paste a short resume bio or job description to auto-extract skills — then **review and approve every skill yourself** before it changes any chart.

---

## Quick start (5 minutes)

1. **Open the app:** Ask your teammate for the hosted link, or run locally from the project folder:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
2. **Pick your filters at the top:** Target career (e.g., *Data Analyst* or *Data Scientist*), Location, and Work arrangement (*All*, *Remote*, *On-site / hybrid*).
   - Use **More filters** only if you want to filter by Schedule type, change how many top skills make up the benchmark (`top K`), or adjust the minimum sample size for salary medians.
   - The URL updates as you change filters, so you can **copy and share a filtered view** directly.
3. **Enter your skills (two ways):**
   - **Manual:** Choose skills directly from *"Select the skills you already know"*.
   - **Paste text:** Open *"Extract skills from a resume or job description (AI + human review)"*, paste a short snippet, and click **Extract skills**.
     - *No API key?* Select **Offline regex** — it runs instantly on your computer for free.
     - *With a free Gemini API key:* Select **AI (free API)** for better handling of negations (*"no Kubernetes required"*) and tricky wording.
4. **Always review before applying:**
   - **Confirmed skills** are pre-selected, each showing the exact quote from your text. Uncheck anything that feels wrong.
   - **Needs human review** items are **unchecked on purpose** (low confidence, ambiguous, or quote could not be verified verbatim). Only check them if *you* confirm they truly apply.
   - Click **Add to known skills** or **Replace known skills**.

---

## What NOT to trust (read this before advising someone)

| Output | Why to be careful |
| --- | --- |
| **Coverage score (e.g., 45%)** | Measures overlap with skill mentions in historical postings — **it is NOT a hiring probability** and ignores portfolios, communication, referrals, and location licensing. |
| **Salary medians & ranges** | Only a small share of postings disclose salary, and disclosed salaries skew higher than average. Treat differences between skills as **correlation, not guaranteed raises** (senior roles often list cloud/ML skills). |
| **Low sample (`n < 30`)** | JobLens hides low-sample skills from salary rankings by default so one or two unusual postings don't mislead you. |
| **Dataset dates (2023)** | Newer tools like `Polars`, `DuckDB`, `Dagster`, or modern AI frameworks barely appear — or don't appear at all — in the 2023 snapshot. JobLens lists those as **unmapped** instead of guessing. |
| **AI extraction without review** | Even strong AI models occasionally misclassify an implied skill or drop a tool. Never paste personal secrets (SSN, full street address, phone number), because free-tier APIs may log prompts. |

---

## How to spot when something is broken (and what to do)

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| *"Database not found"* screen | Missing `data/cleaned/joblens_sample.db` (or full `joblens.db`) | Confirm you cloned the full repo, or rebuild via `python -m src.download_data && python -m src.clean_data --source auto`. |
| *"Rate limit hit (HTTP 429)"* | Free Gemini API quota hit (15 requests/min, 500 requests/day for `gemini-3.5-flash-lite`) | Wait 60 seconds and retry, or switch **Extraction mode** to **Offline regex**. When running the eval CLI, pass `--delay 4.2` to stay under 15 RPM. |
| *"Model or endpoint not found (HTTP 404)"* | Google retired or renamed the default model string | Run `python -m src.eval_skills --list-gemini-models` and set `JOBLENS_AI_MODEL` in `.env` or `.streamlit/secrets.toml`. |
| *"Authentication failed (HTTP 401/403)"* | Missing, expired, or mistyped `GEMINI_API_KEY` | Check `.env` (local) or Streamlit Cloud Secrets. Never commit `.env` or `.streamlit/secrets.toml` to GitHub. |
| Empty charts for a narrow slice | Too few postings match that career + country + remote filter | Switch Location to **All locations** or click **Reset filters**. |

---

## Handoff checklist (for the person taking this over)

- [ ] Confirm `python -m unittest discover -s tests -v` passes.
- [ ] Confirm **neither** `.env` nor `.streamlit/secrets.toml` is committed to Git (`git status`).
- [ ] Rotate the `GEMINI_API_KEY` in Google AI Studio if a teammate leaves or shares a screen with secrets visible.
- [ ] Check `eval/REPORT.md` after changing prompts or upgrading the model — don't ship a prompt change without re-running `python -m src.eval_skills --provider gemini`.
- [ ] Watch one real user (a student or peer) paste their own resume bio into Tab 1 without coaching them. Note any confusing wording or missed tool and log it in `eval/benchmark.jsonl`.
