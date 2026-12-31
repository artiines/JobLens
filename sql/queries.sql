-- JobLens Analytical SQL Queries
-- Loaded by src/database.py using `-- name: <query_name>` markers.
-- All filter parameters are bound safely as SQLite named parameters.

-- name: metadata
SELECT key, value
FROM dataset_metadata
ORDER BY key;

-- name: filter_roles
SELECT role_category, COUNT(*) AS postings
FROM jobs
WHERE role_category IS NOT NULL AND role_category != ''
GROUP BY role_category
ORDER BY postings DESC;

-- name: filter_countries
SELECT country, COUNT(*) AS postings
FROM jobs
WHERE country IS NOT NULL AND country != ''
GROUP BY country
ORDER BY postings DESC;

-- name: filter_schedules
SELECT schedule_type, COUNT(*) AS postings
FROM jobs
WHERE schedule_type IS NOT NULL AND schedule_type != ''
GROUP BY schedule_type
ORDER BY postings DESC;

-- name: filter_experience
SELECT experience_level, COUNT(*) AS postings
FROM jobs
WHERE experience_level IS NOT NULL AND experience_level != ''
GROUP BY experience_level
ORDER BY postings DESC;

-- name: kpis
SELECT
    COUNT(*) AS total_postings,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
    AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END) AS salary_mean,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
    SUM(CASE WHEN is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
    SUM(CASE WHEN has_skills = 1 THEN 1 ELSE 0 END) AS with_skills_count,
    COUNT(DISTINCT company_name) AS unique_companies,
    MIN(posted_date) AS min_date,
    MAX(posted_date) AS max_date
FROM jobs
WHERE (:role IS NULL OR role_category = :role)
  AND (:country IS NULL OR country = :country)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience);

-- name: salary_values
SELECT salary_annual_usd, is_remote
FROM jobs
WHERE salary_annual_usd IS NOT NULL
  AND salary_is_outlier = 0
  AND (:role IS NULL OR role_category = :role)
  AND (:country IS NULL OR country = :country)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience);

-- name: skill_demand
WITH filtered_jobs AS (
    SELECT job_id
    FROM jobs
    WHERE (:role IS NULL OR role_category = :role)
      AND (:country IS NULL OR country = :country)
      AND (:is_remote IS NULL OR is_remote = :is_remote)
      AND (:schedule IS NULL OR schedule_type = :schedule)
      AND (:experience IS NULL OR experience_level = :experience)
),
totals AS (
    SELECT COUNT(*) AS total_postings
    FROM filtered_jobs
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
HAVING COUNT(*) >= :min_count
ORDER BY postings DESC, s.name ASC
LIMIT :limit;

-- name: skill_salaries
SELECT
    s.name AS skill,
    s.category AS category,
    j.salary_annual_usd AS salary_annual_usd
FROM jobs j
JOIN job_skills js ON js.job_id = j.job_id
JOIN skills s ON s.skill_id = js.skill_id
WHERE j.salary_annual_usd IS NOT NULL
  AND j.salary_is_outlier = 0
  AND (:role IS NULL OR j.role_category = :role)
  AND (:country IS NULL OR j.country = :country)
  AND (:is_remote IS NULL OR j.is_remote = :is_remote)
  AND (:schedule IS NULL OR j.schedule_type = :schedule)
  AND (:experience IS NULL OR j.experience_level = :experience);

-- name: location_demand
SELECT
    COALESCE(NULLIF(country, ''), 'Unspecified') AS location,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
    SUM(CASE WHEN is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
    AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END) AS salary_mean,
    COUNT(DISTINCT company_name) AS unique_companies
FROM jobs
WHERE (:role IS NULL OR role_category = :role)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience)
GROUP BY location
ORDER BY postings DESC
LIMIT :limit;

-- name: city_state_demand
SELECT
    COALESCE(NULLIF(state_or_city, ''), 'Unspecified') AS location,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
    SUM(CASE WHEN is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
    AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END) AS salary_mean,
    COUNT(DISTINCT company_name) AS unique_companies
FROM jobs
WHERE (:role IS NULL OR role_category = :role)
  AND (:country IS NULL OR country = :country)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience)
GROUP BY location
ORDER BY postings DESC
LIMIT :limit;

-- name: remote_breakdown
SELECT
    CASE
        WHEN is_remote = 1 THEN 'Remote'
        WHEN is_remote = 0 THEN 'On-site / hybrid'
        ELSE 'Unspecified'
    END AS work_mode,
    COUNT(*) AS postings,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
    AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END) AS salary_mean
FROM jobs
WHERE (:role IS NULL OR role_category = :role)
  AND (:country IS NULL OR country = :country)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience)
GROUP BY work_mode
ORDER BY postings DESC;

-- name: monthly_trend
SELECT
    SUBSTR(posted_date, 1, 7) AS month,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
    SUM(CASE WHEN is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count
FROM jobs
WHERE posted_date IS NOT NULL
  AND LENGTH(posted_date) >= 7
  AND (:role IS NULL OR role_category = :role)
  AND (:country IS NULL OR country = :country)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience)
GROUP BY month
ORDER BY month ASC;

-- name: role_comparison
SELECT
    role_category,
    COUNT(*) AS postings,
    SUM(CASE WHEN is_remote = 1 THEN 1 ELSE 0 END) AS remote_count,
    SUM(CASE WHEN is_remote IS NOT NULL THEN 1 ELSE 0 END) AS remote_known_count,
    SUM(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN 1 ELSE 0 END) AS salary_count,
    AVG(CASE WHEN salary_annual_usd IS NOT NULL AND salary_is_outlier = 0 THEN salary_annual_usd END) AS salary_mean
FROM jobs
WHERE role_category IS NOT NULL
  AND (:country IS NULL OR country = :country)
  AND (:is_remote IS NULL OR is_remote = :is_remote)
  AND (:schedule IS NULL OR schedule_type = :schedule)
  AND (:experience IS NULL OR experience_level = :experience)
GROUP BY role_category
ORDER BY postings DESC
LIMIT :limit;

-- name: sample_postings
SELECT
    j.job_id,
    j.job_title_raw,
    j.role_category,
    j.company_name,
    j.country,
    j.state_or_city,
    CASE
        WHEN j.is_remote = 1 THEN 'Remote'
        WHEN j.is_remote = 0 THEN 'On-site / hybrid'
        ELSE 'Unspecified'
    END AS work_mode,
    j.schedule_type,
    j.experience_level,
    CASE WHEN j.salary_is_outlier = 0 THEN ROUND(j.salary_annual_usd, 0) ELSE NULL END AS salary_annual_usd,
    j.posted_date,
    j.source_dataset
FROM jobs j
WHERE (:role IS NULL OR j.role_category = :role)
  AND (:country IS NULL OR j.country = :country)
  AND (:is_remote IS NULL OR j.is_remote = :is_remote)
  AND (:schedule IS NULL OR j.schedule_type = :schedule)
  AND (:experience IS NULL OR j.experience_level = :experience)
ORDER BY
    CASE WHEN j.salary_annual_usd IS NOT NULL AND j.salary_is_outlier = 0 THEN 0 ELSE 1 END,
    j.posted_date DESC
LIMIT :limit OFFSET :offset;
