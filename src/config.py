from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "online_learning_dropout.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"

RANDOM_STATE = 42
TARGET = "target"
LEAKAGE_AUC = 0.95          # univariate CV-AUC above this => suspected leakage

EMPTY_COLS = ["father_education", "extra_col_29", "extra_col_30"]
LEAKAGE_COLS = ["ever_dropped_out", "dropout_reason"]   # post-outcome by design

ENGAGEMENT_ITEMS = ["regular_login", "watch_full_lectures", "complete_quizzes",
                    "active_participation_live", "routine_consistency_support"]
EXPERIENCE_ITEMS = ["teaching_method_clarity", "materials_helpfulness",
                    "motivation_to_continue", "teacher_connection", "meets_expectations"]
TECH_ITEMS = ["technical_problems", "internet_connectivity_issue"]
LIKERT_COLS = ENGAGEMENT_ITEMS + EXPERIENCE_ITEMS + TECH_ITEMS

TEXT_COLS = ["like_most_text", "problems_faced_text", "improvements_suggested_text",
             "overall_feeling_text", "dislike_most_text"]

ENGINEERED_NUMERIC = ["age", "education_ord", "usage_months", "hours_week", "perf_change",
                      "n_issues", "issue_internet", "issue_app", "issue_zoom", "issue_website"]
NUMERIC_FEATURES = LIKERT_COLS + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = ["father_profession", "mother_profession"]
TEXT_FEATURE = "text_all"
COMPOSITES = ["engagement_index", "experience_index", "tech_burden"]

CORR_COLS = LIKERT_COLS + ["age", "education_ord", "usage_months", "hours_week",
                           "perf_change", "n_issues"]
LOGIT_PREDICTORS = COMPOSITES + ["hours_week", "usage_months", "perf_change", "age", "education_ord"]

PRETTY = {
    "regular_login": "Regular login", "watch_full_lectures": "Watches full lectures",
    "complete_quizzes": "Completes quizzes", "active_participation_live": "Live-class participation",
    "routine_consistency_support": "Routine consistency", "teaching_method_clarity": "Teaching clarity",
    "materials_helpfulness": "Materials helpfulness", "motivation_to_continue": "Motivation to continue",
    "teacher_connection": "Teacher connection", "meets_expectations": "Meets expectations",
    "technical_problems": "Technical problems", "internet_connectivity_issue": "Connectivity issues",
    "age": "Age", "education_ord": "Education level", "usage_months": "Platform tenure (months)",
    "hours_week": "Study hours / week", "perf_change": "Academic performance change",
    "n_issues": "# issue types", "issue_internet": "Issue: internet", "issue_app": "Issue: app",
    "issue_zoom": "Issue: Zoom", "issue_website": "Issue: website",
    "engagement_index": "Engagement index", "experience_index": "Experience index",
    "tech_burden": "Technical burden", "target": "Dropout (target)",
    "father_profession": "Father profession", "mother_profession": "Mother profession",
    "text_all": "Free-text responses", "const": "Intercept",
}


def pretty(name: str) -> str:
    base = str(name)
    for pre in ("num__", "cat__", "txt__"):
        if base.startswith(pre):
            base = base[len(pre):]
    if base.startswith("missingindicator_"):
        return "Missing: " + pretty(base[len("missingindicator_"):])
    for cat in CATEGORICAL_FEATURES:
        if base.startswith(cat + "_"):
            return f"{PRETTY[cat]} = {base[len(cat) + 1:]}"
    return PRETTY.get(base, base.replace("_", " ").strip().capitalize())