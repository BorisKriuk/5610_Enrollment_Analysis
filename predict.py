"""Score new students:  python predict.py --input data/new_students.csv"""
import argparse

import joblib
import pandas as pd

from src import config as C
from src.preprocessing import engineer, load_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", default=str(C.MODEL_DIR / "dropout_model.joblib"))
    ap.add_argument("--output", default=str(C.OUT_DIR / "new_predictions.csv"))
    a = ap.parse_args()
    b = joblib.load(a.model)
    raw = load_raw(a.input)
    df = engineer(raw, text_cols=b["text_cols"])
    p = b["model"].predict_proba(df[b["features"]])[:, 1]
    t = b["threshold"]
    out = raw.copy()
    out["dropout_probability"] = p.round(4)
    out["flag_at_risk"] = (p >= t).astype(int)
    out["risk_tier"] = pd.cut(p, [0, t / 2, t, 1.0001], labels=["Low", "Medium", "High"], right=False)
    out.to_csv(a.output, index=False)
    print(f"Scored {len(out)} students → {a.output}  (threshold {t:.2f}, model: {b['best_model']})")
    print(out["risk_tier"].value_counts().to_string())


if __name__ == "__main__":
    main()