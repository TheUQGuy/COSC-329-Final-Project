"""Build one feature row per student enrolment from the raw OULAD CSVs.

    python src/data_prep/preprocess.py

Reads data/raw/*.csv with DuckDB (SQL straight on the CSV files, no database
server) and writes the feature tables to data/processed/ (see below).

Only information dated on or before CUTOFF_DAY is used, to simulate making a
prediction at the midterm. See FEATURES.md for what each column means.

One dataset is written per entry in EARLY_WITHDRAWAL_MODES:
    features_drop.*  students who unregistered on or before the cut-off are removed
    features_keep.*  they stay in (as at-risk), described only by activity before the cut-off
"""
import os
from pathlib import Path

import duckdb


def find_project_root(start: Path | None = None) -> Path:
    """The project folder: the nearest folder above this file that holds requirements.txt.

    Found by searching upwards rather than counting folder levels, so moving a file
    into a subfolder can't silently point data/ and results/ at the wrong place.
    Set OULAD_ROOT to override (e.g. data kept somewhere else).
    """
    if os.environ.get("OULAD_ROOT"):
        return Path(os.environ["OULAD_ROOT"]).resolve()
    here = Path(start or __file__).resolve()
    for folder in here.parents:
        if (folder / "requirements.txt").exists():
            return folder
    raise FileNotFoundError(f"No requirements.txt above {here}: can't tell where the project root is. "
                            "Set OULAD_ROOT to the project folder.")


# ==== PARAMETERS =============================================================
CUTOFF_DAY = 60                 # last day of data we're allowed to see (day 0 = module start)
# What to do with students who unregistered on or before CUTOFF_DAY. Both are written so you
# can compare model results: "drop" = only students still enrolled at the cut-off,
# "keep" = include them as positives. date_unregistration is never a feature either way.
EARLY_WITHDRAWAL_MODES = ("drop", "keep")
ASSESSMENT_TYPES = ("TMA", "CMA")   # exams are at the end of the module, so never before the cut-off
# VLE activity types that get their own click-count column; all others go in clicks_other.
ACTIVITY_TYPES = ("forumng", "oucontent", "resource", "subpage", "homepage", "quiz", "url")
POSITIVE_RESULTS = ("Fail", "Withdrawn")   # label 1 = at risk

ROOT = find_project_root()      # folder with requirements.txt (same rule as pipeline/config.py)
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
# =============================================================================


def sql_list(values):
    """('a', 'b') -> 'a', 'b'  for use inside SQL IN (...)."""
    return ", ".join(f"'{v}'" for v in values)


def load_raw_tables(con):
    """Expose each CSV as a SQL view. OULAD writes missing values as '?' or blanks."""
    for name in ["studentInfo", "studentRegistration", "assessments",
                 "studentAssessment", "studentVle", "vle", "courses"]:
        path = RAW_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python scripts/download_oulad.py")
        con.execute(f"""
            CREATE VIEW {name} AS
            SELECT * FROM read_csv('{path}', header = true, nullstr = ['?', ''])
        """)


def build_base(con, early_withdrawal):
    """One row per enrolment: demographics, registration date and the label."""
    early_filter = (
        f"AND (r.date_unregistration IS NULL OR r.date_unregistration > {CUTOFF_DAY})"
        if early_withdrawal == "drop" else ""
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE base AS
        SELECT
            s.code_module, s.code_presentation, s.id_student,
            s.gender, s.region, s.highest_education,
            COALESCE(s.imd_band, 'Missing') AS imd_band,
            s.age_band, s.disability,
            s.num_of_prev_attempts, s.studied_credits,
            r.date_registration,
            -- date_unregistration is deliberately NOT kept: it only exists for
            -- students who withdrew, so it would leak the label.
            CASE WHEN s.final_result IN ({sql_list(POSITIVE_RESULTS)}) THEN 1 ELSE 0 END AS at_risk
        FROM studentInfo s
        JOIN studentRegistration r USING (code_module, code_presentation, id_student)
        WHERE TRUE {early_filter}
    """)


def build_assessment_features(con):
    """Scores and submission behaviour for TMAs/CMAs due on or before the cut-off."""
    con.execute(f"""
        CREATE OR REPLACE TABLE assess AS
        WITH due AS (            -- every (student, assessment) pair that was due by the cut-off
            SELECT b.code_module, b.code_presentation, b.id_student,
                   a.id_assessment, a.assessment_type, a.date AS due_date, a.weight
            FROM base b
            JOIN assessments a USING (code_module, code_presentation)
            WHERE a.assessment_type IN ({sql_list(ASSESSMENT_TYPES)})
              AND a.date <= {CUTOFF_DAY}
        ),
        joined AS (              -- attach the submission, if it arrived by the cut-off
            SELECT d.*, sa.score, sa.is_banked,
                   CASE WHEN sa.date_submitted <= {CUTOFF_DAY} THEN sa.date_submitted END AS date_submitted
            FROM due d
            LEFT JOIN studentAssessment sa
              ON sa.id_assessment = d.id_assessment AND sa.id_student = d.id_student
        )
        SELECT
            code_module, code_presentation, id_student,
            COUNT(*)                                             AS n_assess_due,
            COUNT(date_submitted)                                AS n_assess_submitted,
            COUNT(*) - COUNT(date_submitted)                     AS n_assess_missed,
            COUNT(*) FILTER (WHERE date_submitted > due_date)    AS n_assess_late,
            AVG(due_date - date_submitted)                       AS mean_days_early,  -- negative = late
            AVG(score) FILTER (WHERE date_submitted IS NOT NULL) AS mean_score,
            MIN(score) FILTER (WHERE date_submitted IS NOT NULL) AS min_score,
            -- weighted by assessment weight; NULL when every due assessment has weight 0 (common for CMAs)
            SUM(score * weight) FILTER (WHERE date_submitted IS NOT NULL)
                / NULLIF(SUM(weight) FILTER (WHERE date_submitted IS NOT NULL), 0) AS weighted_score,
            -- same, but a missed assessment counts as 0: rewards showing up
            SUM(CASE WHEN date_submitted IS NOT NULL THEN score * weight ELSE 0 END)
                / NULLIF(SUM(weight), 0)                         AS weighted_score_missing_as_zero,
            AVG(score) FILTER (WHERE assessment_type = 'TMA' AND date_submitted IS NOT NULL) AS mean_tma_score,
            AVG(score) FILTER (WHERE assessment_type = 'CMA' AND date_submitted IS NOT NULL) AS mean_cma_score,
            COUNT(*) FILTER (WHERE is_banked = 1 AND date_submitted IS NOT NULL) AS n_assess_banked
        FROM joined
        GROUP BY ALL
    """)


def build_vle_features(con):
    """Click activity on the online learning environment up to the cut-off."""
    per_type = ",\n            ".join(
        f"SUM(sum_click) FILTER (WHERE activity_type = '{t}') AS clicks_{t}"
        for t in ACTIVITY_TYPES
    )
    n_full_weeks = (CUTOFF_DAY + 1) // 7   # only complete weeks (days 0..6, 7..13, ...) go into the trend
    con.execute(f"""
        CREATE OR REPLACE TABLE vle_clicks AS        -- the ~10M-row table, filtered once
        SELECT sv.code_module, sv.code_presentation, sv.id_student, sv.date, sv.sum_click, v.activity_type
        FROM studentVle sv
        JOIN vle v USING (id_site, code_module, code_presentation)
        WHERE sv.date <= {CUTOFF_DAY}
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE vle_feats AS
        WITH totals AS (
            SELECT code_module, code_presentation, id_student,
                SUM(sum_click)                                   AS total_clicks,
                COUNT(DISTINCT date)                             AS active_days,
                SUM(sum_click) FILTER (WHERE date < 0)           AS clicks_before_start,
                SUM(sum_click) FILTER (WHERE date > {CUTOFF_DAY} - 14) AS clicks_last_14_days,
                {CUTOFF_DAY} - MAX(date)                         AS days_since_last_activity,
                {per_type},
                SUM(sum_click) FILTER (WHERE activity_type NOT IN ({sql_list(ACTIVITY_TYPES)})) AS clicks_other
            FROM vle_clicks
            GROUP BY ALL
        ),
        weekly AS (                       -- clicks per week, with 0 for weeks with no activity
            SELECT b.code_module, b.code_presentation, b.id_student, w.week,
                   COALESCE(SUM(c.sum_click), 0) AS clicks
            FROM base b
            CROSS JOIN range({n_full_weeks}) w(week)
            LEFT JOIN vle_clicks c
              ON c.code_module = b.code_module AND c.code_presentation = b.code_presentation
             AND c.id_student = b.id_student AND c.date >= 0 AND c.date // 7 = w.week
            GROUP BY ALL
        ),
        trend AS (
            SELECT code_module, code_presentation, id_student,
                   AVG(clicks)              AS clicks_per_week,
                   regr_slope(clicks, week) AS weekly_clicks_trend   -- + = more active over time
            FROM weekly
            GROUP BY ALL
        )
        SELECT * FROM trend LEFT JOIN totals USING (code_module, code_presentation, id_student)
    """)


def build_final(con):
    """Join everything. Students with no activity get 0 counts plus a flag, not silent blanks."""
    count_cols = (["total_clicks", "active_days", "clicks_before_start", "clicks_last_14_days", "clicks_other"]
                  + [f"clicks_{t}" for t in ACTIVITY_TYPES])
    zero_fill = ",\n            ".join(f"COALESCE(v.{c}, 0) AS {c}" for c in count_cols)
    con.execute(f"""
        CREATE OR REPLACE TABLE features AS
        SELECT
            b.* EXCLUDE (at_risk),
            COALESCE(a.n_assess_due, 0)       AS n_assess_due,
            COALESCE(a.n_assess_submitted, 0) AS n_assess_submitted,
            COALESCE(a.n_assess_missed, 0)    AS n_assess_missed,
            COALESCE(a.n_assess_late, 0)      AS n_assess_late,
            COALESCE(a.n_assess_banked, 0)    AS n_assess_banked,
            a.mean_days_early, a.mean_score, a.min_score, a.weighted_score,
            a.weighted_score_missing_as_zero, a.mean_tma_score, a.mean_cma_score,
            (COALESCE(a.n_assess_submitted, 0) = 0)::INT AS no_assessment_submitted,
            {zero_fill},
            v.clicks_per_week, v.weekly_clicks_trend,
            COALESCE(v.days_since_last_activity, {CUTOFF_DAY} + 1) AS days_since_last_activity,
            (COALESCE(v.total_clicks, 0) = 0)::INT AS no_vle_activity,
            COALESCE(v.total_clicks / NULLIF(v.active_days, 0), 0) AS clicks_per_active_day,
            b.at_risk
        FROM base b
        LEFT JOIN assess a USING (code_module, code_presentation, id_student)
        LEFT JOIN vle_feats v USING (code_module, code_presentation, id_student)
        ORDER BY b.code_module, b.code_presentation, b.id_student
    """)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()   # in-memory; nothing to set up or clean up
    load_raw_tables(con)
    print(f"Cut-off day {CUTOFF_DAY}")
    for mode in EARLY_WITHDRAWAL_MODES:
        build_base(con, mode)
        build_assessment_features(con)
        build_vle_features(con)
        build_final(con)

        out = OUT_DIR / f"features_{mode}"
        con.execute(f"COPY features TO '{out}.parquet' (FORMAT parquet)")
        con.execute(f"COPY features TO '{out}.csv' (HEADER)")
        n, n_cols, pos = con.execute(
            "SELECT COUNT(*), (SELECT COUNT(*) FROM (DESCRIBE features)), AVG(at_risk) FROM features"
        ).fetchone()
        print(f"  {mode:<4}: {n} enrolments x {n_cols} columns, at-risk rate {pos:.3f} -> {out.name}.parquet/.csv")


if __name__ == "__main__":
    main()
