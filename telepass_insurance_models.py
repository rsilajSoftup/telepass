#!/usr/bin/env python3
"""
Telepass insurance purchase prediction — three binary classifiers with grouped CV.

Run from this directory:
  python telepass_insurance_models.py

Outputs:
  - Console: cross-validated metrics
  - model_comparison_results.csv — metrics by model
  - assignment_submission_summary.txt — one-page numbers for your write-up
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
N_SPLITS = 5
DATA_PATH = Path(__file__).resolve().parent / "Telepass.xlsx"
TOP_BRANDS = 15


def _sentinel_active(series: pd.Series) -> pd.Series:
    """Treat HBS sentinel 9998-12-31 as 'still active' / not cancelled."""
    s = pd.to_datetime(series, errors="coerce")
    return s.dt.year > 9000


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    quotes = pd.read_excel(DATA_PATH, sheet_name="Insurance Quotes")
    trans = pd.read_excel(DATA_PATH, sheet_name="Transactions")
    return quotes, trans


def add_transaction_features(quotes: pd.DataFrame, trans: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Telepass usage strictly before the quote date (no leakage)."""
    q = quotes.copy()
    q["policy_quoted_at"] = pd.to_datetime(q["policy_quoted_at"], errors="coerce")
    t = trans.copy()
    t["year_month"] = pd.to_datetime(t["year_month"], errors="coerce")

    key = q[["quotation_id", "client_id", "policy_quoted_at"]].merge(
        t, on="client_id", how="left"
    )
    prior = key[key["year_month"] < key["policy_quoted_at"]]
    agg = (
        prior.groupby("quotation_id", as_index=False)
        .agg(
            tx_total_exp=("expenditures", "sum"),
            tx_total_n=("number_transactions", "sum"),
            tx_n_rows=("service_type", "size"),
            tx_n_services=("service_type", "nunique"),
            tx_telepass_pay_rate=("telepass_pay", "mean"),
        )
    )
    out = q.merge(agg, on="quotation_id", how="left")
    tx_cols = [
        "tx_total_exp",
        "tx_total_n",
        "tx_n_rows",
        "tx_n_services",
        "tx_telepass_pay_rate",
    ]
    out[tx_cols] = out[tx_cols].fillna(0.0)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build modeling frame; excludes post-outcome / identifier-only fields."""
    d = df.copy()
    d["policy_quoted_at"] = pd.to_datetime(d["policy_quoted_at"], errors="coerce")
    d["car_immatriculation_date"] = pd.to_datetime(
        d["car_immatriculation_date"], errors="coerce"
    )
    d["birth_date"] = pd.to_datetime(d["birth_date"], errors="coerce")
    d["insurance_expires_at"] = pd.to_datetime(
        d["insurance_expires_at"], errors="coerce"
    )
    d["base_subscription"] = pd.to_datetime(d["base_subscription"], errors="coerce")
    d["pay_subscription"] = pd.to_datetime(d["pay_subscription"], errors="coerce")
    d["premium_subscription"] = pd.to_datetime(
        d["premium_subscription"], errors="coerce"
    )
    d["premium_cancellation"] = pd.to_datetime(
        d["premium_cancellation"], errors="coerce"
    )

    d["car_age_years"] = (
        (d["policy_quoted_at"] - d["car_immatriculation_date"]).dt.days / 365.25
    )
    d["customer_age_years"] = (
        (d["policy_quoted_at"] - d["birth_date"]).dt.days / 365.25
    )
    d["days_to_insurance_expiry"] = (
        d["insurance_expires_at"] - d["policy_quoted_at"]
    ).dt.days
    d["telepass_tenure_days"] = (
        d["policy_quoted_at"] - d["base_subscription"]
    ).dt.days

    d["has_pay_subscription"] = d["pay_subscription"].notna().astype(int)
    d["has_premium_subscription"] = d["premium_subscription"].notna().astype(int)
    d["premium_still_active"] = _sentinel_active(d["premium_cancellation"]).astype(int)

    top = d["car_brand"].value_counts().nlargest(TOP_BRANDS).index
    d["car_brand_group"] = d["car_brand"].where(d["car_brand"].isin(top), "OTHER")

    optional_price_cols = [
        "driver_injury",
        "legal_protection",
        "waive_right_compensation",
        "uninsured_vehicles",
        "protected_bonus",
        "windows",
        "natural_events",
        "theft_fire",
        "kasko",
        "license_revoked",
        "collision",
        "vandalism",
        "key_loss",
    ]
    for c in optional_price_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)

    d["county_filled"] = d["county"].fillna("MISSING")
    d["gender_filled"] = d["gender"].fillna("MISSING")
    d["operating_system_filled"] = d["operating_system"].fillna("MISSING")

    return d


def build_xy(engineered: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    y = engineered["issued"].astype(bool).values
    y_bin = y.astype(np.int8)

    drop_cols = {
        "issued",
        "quotation_id",
        "client_id",
        "guarantees_purchased",  # defined only after purchase; leakage
        "car_model",
        "car_brand",
        "county",
        "gender",
        "operating_system",
        # raw dates — replaced by engineered scalars
        "car_immatriculation_date",
        "birth_date",
        "insurance_expires_at",
        "base_subscription",
        "pay_subscription",
        "pay_cancellation",
        "premium_subscription",
        "premium_cancellation",
        "policy_quoted_at",
        "guarantees_available",  # long text; optional cover flags/prices capture bundle
    }
    X = engineered.drop(columns=[c for c in drop_cols if c in engineered.columns])

    # Ensure numeric core columns
    for c in ["price_sale", "price_full", "discount_percent", "basic_coverage"]:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")

    groups = engineered["client_id"].values
    return X, y_bin, groups


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [
        "driving_type",
        "base_type",
        "county_filled",
        "gender_filled",
        "operating_system_filled",
        "car_brand_group",
    ]
    num_cols = [c for c in X.columns if c not in cat_cols]

    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> None:
    quotes, trans = load_raw()
    quotes = add_transaction_features(quotes, trans)
    quotes = engineer_features(quotes)
    X, y, groups = build_xy(quotes)

    pre = make_preprocessor(X)
    cv = GroupKFold(n_splits=N_SPLITS)

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("prep", pre),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("prep", make_preprocessor(X)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=10,
                        min_samples_leaf=80,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("prep", make_preprocessor(X)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }

    scoring = {
        "neg_log_loss": "neg_log_loss",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    rows = []
    print("Dataset:", DATA_PATH)
    print("Rows:", len(y), " Positive rate (issued):", float(y.mean()))
    print("GroupKFold by client_id — same customer never in train and test.\n")

    for name, est in models.items():
        res = cross_validate(
            est,
            X,
            y,
            cv=cv,
            scoring=scoring,
            groups=groups,
            n_jobs=1,  # avoid multiprocessing issues in some environments
            error_score="raise",
        )
        print(f"=== {name} ===")
        for mkey in scoring:
            vals = res[f"test_{mkey}"]
            mean_v = vals.mean()
            std_v = vals.std()
            label = mkey.replace("neg_", "") if mkey.startswith("neg_") else mkey
            if mkey.startswith("neg_"):
                reported_mean = -mean_v  # e.g. neg_log_loss -> log_loss
            else:
                reported_mean = mean_v
            print(f"  {label}: mean={reported_mean:.5f}  std={std_v:.5f}")
            rows.append(
                {
                    "model": name,
                    "metric": label,
                    "mean": float(reported_mean),
                    "std": float(std_v),
                }
            )
        print()

    out_csv = Path(__file__).resolve().parent / "model_comparison_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Pick best by mean log loss (lower better)
    ll = pd.DataFrame(rows)
    ll = ll[ll["metric"] == "log_loss"].sort_values("mean")
    best = ll.iloc[0]["model"]
    print("Best model by mean CV log loss (lower is better):", best)

    # Build submission summary with this run's numbers
    def _metric(model: str, metric: str) -> tuple[float, float]:
        r = pd.DataFrame(rows)
        row = r[(r["model"] == model) & (r["metric"] == metric)].iloc[0]
        return float(row["mean"]), float(row["std"])

    summary_path = Path(__file__).resolve().parent / "assignment_submission_summary.txt"
    lr_ll, lr_lls = _metric("logistic_regression", "log_loss")
    dt_ll, dt_lls = _metric("decision_tree", "log_loss")
    rf_ll, rf_lls = _metric("random_forest", "log_loss")
    lr_auc, _ = _metric("logistic_regression", "roc_auc")
    dt_auc, _ = _metric("decision_tree", "roc_auc")
    rf_auc, _ = _metric("random_forest", "roc_auc")
    lr_ap, _ = _metric("logistic_regression", "average_precision")
    dt_ap, _ = _metric("decision_tree", "average_precision")
    rf_ap, _ = _metric("random_forest", "average_precision")

    summary_path.write_text(
        f"""Telepass insurance purchase prediction — submission summary
(Data: Telepass.xlsx, sheet "Insurance Quotes" + transaction aggregates from "Transactions")

VALIDATION
- 5-fold GroupKFold by client_id (same customer not in train and test simultaneously).
- Primary metric: log loss (probability calibration). Secondary: ROC-AUC, average precision.

RESULTS (mean ± std across folds)
- Logistic regression:   log_loss={lr_ll:.5f} ± {lr_lls:.5f} | ROC-AUC={lr_auc:.4f} | AP={lr_ap:.4f}
- Decision tree:         log_loss={dt_ll:.5f} ± {dt_lls:.5f} | ROC-AUC={dt_auc:.4f} | AP={dt_ap:.4f}
- Random forest:         log_loss={rf_ll:.5f} ± {rf_lls:.5f} | ROC-AUC={rf_auc:.4f} | AP={rf_ap:.4f}

BEST MODEL (lowest mean CV log loss): {best}

See telepass_insurance_models.py for feature list, preprocessing, and model settings.
CSV details: {out_csv.name}
""",
        encoding="utf-8",
    )
    print(f"\nWrote: {summary_path.name}")

    print("\n--- Assignment narrative (expand in your write-up) ---\n")
    print(
        """
1) Approach (all models)
   - Target: `issued` (TRUE if the customer bought the policy after the quote).
   - Features: quote-level prices and optional-cover amounts, driving and subscription
     context, vehicle/customer age, broker, OS, geography, and Telepass transaction
     history aggregated *before* `policy_quoted_at` (merged on `client_id`).
   - Excluded `guarantees_purchased` (only populated after purchase — label leakage).
   - Validation: GroupKFold by `client_id` so the same person does not appear in both
     train and test — a realistic out-of-sample test for “new” customer-weeks.

2) Evaluation
   - Primary: log loss — rewards calibrated purchase probabilities (matches Telepass
     prioritizing “probability of purchase” for targeting).
   - Secondary: ROC-AUC (ranking ability) and average precision (sensitivity to the
     minority positive class).

3) Model-specific notes
   - Logistic regression: linear boundary with balanced class weights; interpretable
     coefficients after one-hot encoding.
   - Decision tree: non-linear splits; tuned shallow tree + wide leaves to limit
     overfitting within grouped CV.
   - Random forest: bagged trees with subsampling; typically strongest on tabular
     mixed-type data when some signals are non-linear/interaction-heavy.

4) Business implication
   - Use the best-calibrated model (lowest CV log loss) to score quotes; set contact
     or discount budgets where expected value = P(purchase) * margin − contact cost.
   - Monitor drift in pricing and product bundles; optional text field
     `guarantees_available` can be encoded later if quotes change materially.
"""
    )


if __name__ == "__main__":
    main()
