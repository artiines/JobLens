"""Skill extraction and normalization for JobLens.

Handles two input paths cleanly:
1. Structured skill lists/dicts from Luke Barousse's dataset (parsed safely via ast.literal_eval).
2. Unstructured job description text from LinkedIn postings.csv (compiled regex NLP with
   safe word boundaries and disambiguation for short tokens like R, C, and Go).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SkillSpec:
    canonical: str
    category: str
    aliases: tuple[str, ...] = ()
    text_patterns: tuple[str, ...] = ()


# Human-friendly category labels used across the UI and SQLite database.
CATEGORY_LABELS: dict[str, str] = {
    "programming": "Programming",
    "databases": "Databases",
    "cloud": "Cloud",
    "ml_ai": "ML & AI",
    "bi_viz": "BI & Visualization",
    "data_engineering": "Data Engineering",
    "analytics_stats": "Analytics & Stats",
    "devops_tools": "Tools & DevOps",
    "web_apis": "Web & APIs",
    "collaboration": "Collaboration",
    "other": "Other",
}

# Mapping from Luke Barousse's job_type_skills dict keys to JobLens category labels.
LUKEBAROUSSE_CATEGORY_MAP: dict[str, str] = {
    "programming": "Programming",
    "databases": "Databases",
    "cloud": "Cloud",
    "libraries": "ML & AI",
    "analyst_tools": "BI & Visualization",
    "os": "Tools & DevOps",
    "webframeworks": "Web & APIs",
    "async": "Collaboration",
    "sync": "Collaboration",
    "other": "Tools & DevOps",
}


def _b(literal: str) -> str:
    """Wrap a literal token with safe boundaries that handle +, #, and dots."""
    return rf"(?<![A-Za-z0-9_+#.]){re.escape(literal)}(?![A-Za-z0-9_+#])"


# Curated high-signal technical taxonomy (~95 skills).
SKILL_SPECS: tuple[SkillSpec, ...] = (
    # Programming
    SkillSpec("Python", "Programming", ("python", "python3", "py"), (_b("python"), _b("python3"))),
    SkillSpec("SQL", "Programming", ("sql", "t-sql", "tsql", "pl/sql", "plsql"), (_b("sql"), _b("t-sql"), _b("pl/sql"))),
    SkillSpec(
        "R",
        "Programming",
        ("r", "r programming", "r language", "rstudio"),
        (
            r"\bR\s+(?:programming|language|scripts?|packages?|shiny|markdown)\b",
            r"\b(?:RStudio|ggplot2|tidyverse)\b",
            r"(?:Python|SQL|SAS|MATLAB)\s*[/,]\s*R(?![A-Za-z0-9_])",
            r"(?<![A-Za-z0-9_])R\s*[/,]\s*(?:Python|SQL|SAS|MATLAB)\b",
        ),
    ),
    SkillSpec("Java", "Programming", ("java",), (_b("java"),)),
    SkillSpec("JavaScript", "Programming", ("javascript", "js"), (_b("javascript"),)),
    SkillSpec("TypeScript", "Programming", ("typescript", "ts"), (_b("typescript"),)),
    SkillSpec("Scala", "Programming", ("scala",), (_b("scala"),)),
    SkillSpec(
        "Go",
        "Programming",
        ("go", "golang"),
        (_b("golang"), r"\bGo\s+(?:programming|language|developer|services?|backend)\b", r"(?:Python|Java|Rust|C\+\+)\s*[/,]\s*Go\b"),
    ),
    SkillSpec("C++", "Programming", ("c++", "cpp"), (r"(?<![A-Za-z0-9_])c\+\+(?![A-Za-z0-9_])",)),
    SkillSpec("C#", "Programming", ("c#", "csharp", "c-sharp"), (r"(?<![A-Za-z0-9_])c#(?![A-Za-z0-9_])", _b("csharp"))),
    SkillSpec(
        "C",
        "Programming",
        ("c",),
        (r"\bC/C\+\+(?![A-Za-z0-9_])", r"\bC\s+(?:programming|language)\b"),
    ),
    SkillSpec("Rust", "Programming", ("rust",), (_b("rust"),)),
    SkillSpec("Julia", "Programming", ("julia",), (_b("julia"),)),
    SkillSpec("MATLAB", "Programming", ("matlab",), (_b("matlab"),)),
    SkillSpec("SAS", "Programming", ("sas",), (_b("sas"),)),
    SkillSpec("Bash / Shell", "Programming", ("shell", "bash", "unix shell", "powershell"), (_b("bash"), _b("shell scripting"), _b("powershell"))),
    SkillSpec("VBA", "Programming", ("vba", "visual basic"), (_b("vba"), _b("visual basic"))),
    SkillSpec("HTML", "Programming", ("html", "html5"), (_b("html"), _b("html5"))),
    SkillSpec("CSS", "Programming", ("css", "css3"), (_b("css"), _b("css3"))),
    SkillSpec("NoSQL", "Databases", ("nosql",), (_b("nosql"),)),
    # Databases & Warehouses
    SkillSpec("PostgreSQL", "Databases", ("postgresql", "postgres", "psql"), (_b("postgresql"), _b("postgres"))),
    SkillSpec("MySQL", "Databases", ("mysql",), (_b("mysql"),)),
    SkillSpec("SQL Server", "Databases", ("sql server", "ms sql", "mssql", "microsoft sql server"), (_b("sql server"), _b("mssql"), _b("ms sql"))),
    SkillSpec("Oracle", "Databases", ("oracle", "oracle db"), (_b("oracle"),)),
    SkillSpec("SQLite", "Databases", ("sqlite",), (_b("sqlite"),)),
    SkillSpec("MongoDB", "Databases", ("mongodb", "mongo"), (_b("mongodb"),)),
    SkillSpec("Redis", "Databases", ("redis",), (_b("redis"),)),
    SkillSpec("Cassandra", "Databases", ("cassandra",), (_b("cassandra"),)),
    SkillSpec("DynamoDB", "Databases", ("dynamodb", "dynamo db"), (_b("dynamodb"),)),
    SkillSpec("Elasticsearch", "Databases", ("elasticsearch", "elastic search"), (_b("elasticsearch"),)),
    SkillSpec("Neo4j", "Databases", ("neo4j",), (_b("neo4j"),)),
    SkillSpec("Snowflake", "Databases", ("snowflake",), (_b("snowflake"),)),
    SkillSpec("BigQuery", "Databases", ("bigquery", "big query", "google bigquery"), (_b("bigquery"), _b("big query"))),
    SkillSpec("Redshift", "Databases", ("redshift", "amazon redshift", "aws redshift"), (_b("redshift"),)),
    SkillSpec("Databricks", "Databases", ("databricks",), (_b("databricks"),)),
    SkillSpec("Teradata", "Databases", ("teradata",), (_b("teradata"),)),
    # Cloud
    SkillSpec("AWS", "Cloud", ("aws", "amazon web services"), (_b("aws"), _b("amazon web services"))),
    SkillSpec("Azure", "Cloud", ("azure", "microsoft azure"), (_b("azure"),)),
    SkillSpec("GCP", "Cloud", ("gcp", "google cloud", "google cloud platform"), (_b("gcp"), _b("google cloud"))),
    SkillSpec("AWS S3", "Cloud", ("s3", "amazon s3", "aws s3"), (_b("aws s3"), _b("amazon s3"), r"\bS3\b")),
    SkillSpec("AWS Lambda", "Cloud", ("aws lambda", "lambda"), (_b("aws lambda"),)),
    SkillSpec("Azure Synapse", "Cloud", ("synapse", "azure synapse"), (_b("azure synapse"), _b("synapse analytics"))),
    SkillSpec("Azure Data Factory", "Cloud", ("azure data factory", "adf"), (_b("azure data factory"),)),
    SkillSpec("IBM Cloud", "Cloud", ("ibm cloud",), (_b("ibm cloud"),)),
    SkillSpec("Oracle Cloud", "Cloud", ("oracle cloud", "oci"), (_b("oracle cloud"),)),
    # ML & AI
    SkillSpec("Machine Learning", "ML & AI", ("machine learning", "ml"), (_b("machine learning"),)),
    SkillSpec("Deep Learning", "ML & AI", ("deep learning",), (_b("deep learning"),)),
    SkillSpec("NLP", "ML & AI", ("nlp", "natural language processing"), (_b("nlp"), _b("natural language processing"))),
    SkillSpec("Computer Vision", "ML & AI", ("computer vision", "cv"), (_b("computer vision"),)),
    SkillSpec("LLMs / GenAI", "ML & AI", ("llm", "llms", "large language models", "generative ai", "genai"), (_b("llm"), _b("llms"), _b("large language model"), _b("generative ai"), _b("genai"))),
    SkillSpec("scikit-learn", "ML & AI", ("scikit-learn", "sklearn", "scikit learn"), (_b("scikit-learn"), _b("sklearn"), _b("scikit learn"))),
    SkillSpec("TensorFlow", "ML & AI", ("tensorflow", "tf"), (_b("tensorflow"),)),
    SkillSpec("PyTorch", "ML & AI", ("pytorch",), (_b("pytorch"),)),
    SkillSpec("Keras", "ML & AI", ("keras",), (_b("keras"),)),
    SkillSpec("XGBoost", "ML & AI", ("xgboost",), (_b("xgboost"),)),
    SkillSpec("LightGBM", "ML & AI", ("lightgbm",), (_b("lightgbm"),)),
    SkillSpec("Pandas", "ML & AI", ("pandas",), (_b("pandas"),)),
    SkillSpec("NumPy", "ML & AI", ("numpy",), (_b("numpy"),)),
    SkillSpec("SciPy", "ML & AI", ("scipy",), (_b("scipy"),)),
    SkillSpec("MLflow", "ML & AI", ("mlflow",), (_b("mlflow"),)),
    SkillSpec("MLOps", "ML & AI", ("mlops",), (_b("mlops"),)),
    SkillSpec("LangChain", "ML & AI", ("langchain",), (_b("langchain"),)),
    SkillSpec("Hugging Face", "ML & AI", ("hugging face", "huggingface"), (_b("hugging face"), _b("huggingface"))),
    SkillSpec("SageMaker", "ML & AI", ("sagemaker", "aws sagemaker"), (_b("sagemaker"),)),
    # BI & Visualization
    SkillSpec("Tableau", "BI & Visualization", ("tableau",), (_b("tableau"),)),
    SkillSpec("Power BI", "BI & Visualization", ("power bi", "powerbi", "power_bi", "ms power bi"), (_b("power bi"), _b("powerbi"))),
    SkillSpec("Excel", "BI & Visualization", ("excel", "ms excel", "microsoft excel"), (_b("excel"),)),
    SkillSpec("Looker", "BI & Visualization", ("looker", "looker studio"), (_b("looker"),)),
    SkillSpec("Qlik", "BI & Visualization", ("qlik", "qlikview", "qlik sense"), (_b("qlik"), _b("qlikview"), _b("qlik sense"))),
    SkillSpec("Google Sheets", "BI & Visualization", ("sheets", "google sheets"), (_b("google sheets"),)),
    SkillSpec("Alteryx", "BI & Visualization", ("alteryx",), (_b("alteryx"),)),
    SkillSpec("DAX", "BI & Visualization", ("dax",), (_b("dax"),)),
    SkillSpec("SSRS", "BI & Visualization", ("ssrs",), (_b("ssrs"),)),
    SkillSpec("Matplotlib", "BI & Visualization", ("matplotlib",), (_b("matplotlib"),)),
    SkillSpec("Seaborn", "BI & Visualization", ("seaborn",), (_b("seaborn"),)),
    SkillSpec("Plotly", "BI & Visualization", ("plotly",), (_b("plotly"),)),
    SkillSpec("D3.js", "BI & Visualization", ("d3", "d3.js"), (_b("d3.js"),)),
    SkillSpec("PowerPoint", "BI & Visualization", ("powerpoint", "ms powerpoint"), (_b("powerpoint"),)),
    SkillSpec("Word", "BI & Visualization", ("word", "ms word"), (_b("ms word"), _b("microsoft word"))),
    SkillSpec("SAP", "BI & Visualization", ("sap",), (_b("sap"),)),
    SkillSpec("MicroStrategy", "BI & Visualization", ("microstrategy",), (_b("microstrategy"),)),
    SkillSpec("Cognos", "BI & Visualization", ("cognos",), (_b("cognos"),)),
    SkillSpec("SPSS", "Analytics & Stats", ("spss",), (_b("spss"),)),
    # Data Engineering
    SkillSpec("Spark", "Data Engineering", ("spark", "apache spark"), (_b("apache spark"), _b("spark"))),
    SkillSpec("PySpark", "Data Engineering", ("pyspark",), (_b("pyspark"),)),
    SkillSpec("Hadoop", "Data Engineering", ("hadoop",), (_b("hadoop"),)),
    SkillSpec("Airflow", "Data Engineering", ("airflow", "apache airflow"), (_b("airflow"),)),
    SkillSpec("Kafka", "Data Engineering", ("kafka", "apache kafka"), (_b("kafka"),)),
    SkillSpec("dbt", "Data Engineering", ("dbt",), (_b("dbt"),)),
    SkillSpec("ETL", "Data Engineering", ("etl", "elt", "etl/elt"), (_b("etl"), _b("elt"))),
    SkillSpec("SSIS", "Data Engineering", ("ssis",), (_b("ssis"),)),
    SkillSpec("Informatica", "Data Engineering", ("informatica",), (_b("informatica"),)),
    SkillSpec("Talend", "Data Engineering", ("talend",), (_b("talend"),)),
    SkillSpec("Fivetran", "Data Engineering", ("fivetran",), (_b("fivetran"),)),
    SkillSpec("Data Modeling", "Data Engineering", ("data modeling", "data modelling"), (_b("data modeling"), _b("data modelling"))),
    # Analytics & Stats
    SkillSpec("Statistics", "Analytics & Stats", ("statistics", "statistical analysis", "statistical modeling"), (_b("statistics"), _b("statistical analysis"), _b("statistical modeling"))),
    SkillSpec("A/B Testing", "Analytics & Stats", ("a/b testing", "ab testing", "experimentation"), (_b("a/b testing"), _b("ab testing"), _b("experimentation"))),
    SkillSpec("Time Series", "Analytics & Stats", ("time series", "forecasting"), (_b("time series"),)),
    # Tools & DevOps
    SkillSpec("Git", "Tools & DevOps", ("git", "github", "gitlab"), (_b("git"), _b("github"), _b("gitlab"))),
    SkillSpec("Docker", "Tools & DevOps", ("docker",), (_b("docker"),)),
    SkillSpec("Kubernetes", "Tools & DevOps", ("kubernetes", "k8s"), (_b("kubernetes"), _b("k8s"))),
    SkillSpec("Terraform", "Tools & DevOps", ("terraform",), (_b("terraform"),)),
    SkillSpec("Jenkins", "Tools & DevOps", ("jenkins",), (_b("jenkins"),)),
    SkillSpec("CI/CD", "Tools & DevOps", ("ci/cd", "cicd", "github actions"), (_b("ci/cd"), _b("github actions"))),
    SkillSpec("Linux", "Tools & DevOps", ("linux", "unix"), (_b("linux"), _b("unix"))),
    SkillSpec("Jira", "Collaboration", ("jira",), (_b("jira"),)),
    SkillSpec("Confluence", "Collaboration", ("confluence",), (_b("confluence"),)),
    SkillSpec("Salesforce", "Collaboration", ("salesforce",), (_b("salesforce"),)),
    # Web & APIs
    SkillSpec("FastAPI", "Web & APIs", ("fastapi",), (_b("fastapi"),)),
    SkillSpec("Flask", "Web & APIs", ("flask",), (_b("flask"),)),
    SkillSpec("Django", "Web & APIs", ("django",), (_b("django"),)),
    SkillSpec("Streamlit", "Web & APIs", ("streamlit",), (_b("streamlit"),)),
    SkillSpec("REST APIs", "Web & APIs", ("rest api", "rest apis", "restful"), (_b("rest api"), _b("rest apis"), _b("restful"))),
    SkillSpec("GraphQL", "Web & APIs", ("graphql",), (_b("graphql"),)),
    SkillSpec("Flow", "Collaboration", ("flow",), ()),
    SkillSpec("Slack", "Collaboration", ("slack",), ()),
    SkillSpec("Zoom", "Collaboration", ("zoom",), ()),
    SkillSpec("Teams", "Collaboration", ("ms teams", "microsoft teams"), (_b("microsoft teams"),)),
    SkillSpec("Notion", "Collaboration", ("notion",), ()),
    SkillSpec("AirTable", "Collaboration", ("airtable",), ()),
    SkillSpec("Workday", "Collaboration", ("workday",), ()),
)

# Build fast lookup maps (first entry wins when aliases overlap).
ALIAS_TO_SKILL: dict[str, tuple[str, str]] = {}
for _spec in SKILL_SPECS:
    ALIAS_TO_SKILL.setdefault(_spec.canonical.lower(), (_spec.canonical, _spec.category))
    for _alias in _spec.aliases:
        ALIAS_TO_SKILL.setdefault(_alias.lower(), (_spec.canonical, _spec.category))

# Precompile regex patterns for unstructured text extraction.
_COMPILED_PATTERNS: tuple[tuple[str, str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (
        spec.canonical,
        spec.category,
        tuple(
            re.compile(pat, re.IGNORECASE if spec.canonical not in {"R", "C", "Go"} else 0)
            for pat in spec.text_patterns
        ),
    )
    for spec in SKILL_SPECS
    if spec.text_patterns
)


def _format_unknown_skill(raw: str) -> str:
    """Turn an unmapped lowercase token into a readable display label."""
    cleaned = raw.strip().replace("_", " ")
    if not cleaned:
        return ""
    if len(cleaned) <= 3 and cleaned.isalpha():
        return cleaned.upper()
    return cleaned.title()


def normalize_skill(raw_skill: str, fallback_category: str = "Other") -> tuple[str, str] | None:
    """Map a raw skill string to (canonical_name, category)."""
    if not isinstance(raw_skill, str):
        return None
    token = " ".join(raw_skill.strip().lower().split())
    if not token:
        return None
    mapped = ALIAS_TO_SKILL.get(token)
    if mapped is not None:
        return mapped
    return (_format_unknown_skill(token), fallback_category)


def parse_skill_list(raw_value: object) -> list[str]:
    """Safely parse a stringified Python list (e.g. \"['python', 'sql']\")."""
    if raw_value is None:
        return []
    if isinstance(raw_value, (list, tuple, set)):
        return [str(item) for item in raw_value if item is not None and str(item).strip()]
    if not isinstance(raw_value, str):
        return []
    text = raw_value.strip()
    if not text or text.lower() in {"nan", "none", "null", "[]"}:
        return []
    if text.startswith("["):
        if not text.endswith("]"):
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return [str(item) for item in parsed if item is not None and str(item).strip()]
        except (ValueError, SyntaxError):
            return []
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_type_skill_categories(raw_type_skills: object) -> dict[str, str]:
    """Safely parse Luke Barousse's job_type_skills dict to {raw_lower_skill: category}."""
    if not isinstance(raw_type_skills, str):
        return {}
    text = raw_type_skills.strip()
    if not text or not (text.startswith("{") and text.endswith("}")):
        return {}
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {}
    if not isinstance(parsed, dict):
        return {}

    mapping: dict[str, str] = {}
    for raw_cat, skills in parsed.items():
        if not isinstance(skills, (list, tuple, set)):
            continue
        label = LUKEBAROUSSE_CATEGORY_MAP.get(str(raw_cat).strip().lower(), "Other")
        for skill in skills:
            if isinstance(skill, str):
                key = " ".join(skill.strip().lower().split())
                if key:
                    mapping[key] = label
    return mapping


def parse_lukebarousse_skills(
    raw_skills: object,
    raw_type_skills: object = None,
) -> list[tuple[str, str]]:
    """Return deduplicated [(canonical_name, category), ...] from a Luke Barousse row."""
    skills = parse_skill_list(raw_skills)
    if not skills:
        return []
    fallback_cats = parse_type_skill_categories(raw_type_skills)
    seen: dict[str, str] = {}
    for raw in skills:
        key = " ".join(raw.strip().lower().split())
        fallback = fallback_cats.get(key, "Other")
        normalized = normalize_skill(raw, fallback_category=fallback)
        if normalized is None:
            continue
        name, cat = normalized
        seen.setdefault(name, cat)
    return list(seen.items())


def extract_skills_from_text(text: str | None) -> list[tuple[str, str]]:
    """Extract deduplicated [(canonical_name, category), ...] from free-text descriptions."""
    if not isinstance(text, str) or not text.strip():
        return []
    found: dict[str, str] = {}
    for canonical, category, patterns in _COMPILED_PATTERNS:
        if canonical in found:
            continue
        if any(pat.search(text) for pat in patterns):
            found[canonical] = category
    return list(found.items())


def merge_skills(*skill_groups: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge multiple (name, category) iterables, preserving first-seen category."""
    merged: dict[str, str] = {}
    for group in skill_groups:
        for name, category in group:
            if name:
                merged.setdefault(name, category or "Other")
    return list(merged.items())
