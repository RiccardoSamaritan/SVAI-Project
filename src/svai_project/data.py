from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "compas-scores-two-years.csv"

SEED = 0
TEST_SIZE = 0.2

# Order of the network inputs. Binary encodings:
#   sex: 1 = Male, 0 = Female
#   race: 1 = African-American, 0 = Caucasian      
#   c_charge_degree: 1 = F (felony), 0 = M (misdemeanor)      
FEATURES = [
    "age",
    "sex",
    "race",
    "priors_count",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "c_charge_degree",
]
RACE_IDX = FEATURES.index("race")
PRIORS_IDX = FEATURES.index("priors_count")
TARGET = "two_year_recid"

# Columns computed from the outcome or from the COMPAS score. They are never used as features.
OUTCOME_COLUMNS = ["is_recid", "decile_score", "score_text", "violent_recid", "is_violent_recid"]
OUTCOME_PREFIXES = ("r_", "vr_", "v_")


@dataclass
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_filtered(path: Path = CSV_PATH) -> pd.DataFrame:
    """Apply the standard ProPublica filter (6,172 rows), then keep two race groups (5,278 rows)."""
    df = pd.read_csv(path)
    df = df[
        df["days_b_screening_arrest"].between(-30, 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
        & df["score_text"].notna()
    ]
    assert len(df) == 6172, f"ProPublica filter: expected 6172 rows, got {len(df)}"
    df = df[df["race"].isin(["African-American", "Caucasian"])].copy()
    assert len(df) == 5278, f"two race groups: expected 5278 rows, got {len(df)}"
    return df


def encode(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return X (n, 8) in real units and y (n,), both float32."""
    out = pd.DataFrame(
        {
            "age": df["age"],
            "sex": (df["sex"] == "Male").astype(int),
            "race": (df["race"] == "African-American").astype(int),
            "priors_count": df["priors_count"],
            "juv_fel_count": df["juv_fel_count"],
            "juv_misd_count": df["juv_misd_count"],
            "juv_other_count": df["juv_other_count"],
            "c_charge_degree": (df["c_charge_degree"] == "F").astype(int),
        }
    )[FEATURES]
    return out.to_numpy(np.float32), df[TARGET].to_numpy(np.float32)


def load_split(path: Path = CSV_PATH) -> Split:
    """Stratified 80/20 split with a fixed seed."""
    X, y = encode(load_filtered(path))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    return Split(X_tr, y_tr, X_te, y_te)


def leakage_tables(path: Path = CSV_PATH) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The leakage checks and the group statistics as tables.

    features: for each feature, correlation with the target and with race, test accuracy of a
    logistic regression on that feature alone, observed range and 99th percentile.
    groups: rows, recidivism rate and mean priors for each race group.
    Also returns the outcome-derived columns that are excluded from the features.
    """
    df = load_filtered(path)
    X, y = encode(df)
    leaked = sorted(c for c in df.columns if c in OUTCOME_COLUMNS or c.startswith(OUTCOME_PREFIXES))
    assert not set(leaked) & set(FEATURES)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    feats = []
    for i, name in enumerate(FEATURES):
        clf = LogisticRegression().fit(X_tr[:, [i]], y_tr)
        feats.append({
            "feature": name,
            "corr_target": np.corrcoef(X[:, i], y)[0, 1],
            "corr_race": np.corrcoef(X[:, i], X[:, RACE_IDX])[0, 1],
            "one_feature_acc": clf.score(X_te[:, [i]], y_te),
            "min": X[:, i].min(), "max": X[:, i].max(), "p99": np.percentile(X[:, i], 99),
        })
    race = X[:, RACE_IDX]
    groups = [{"group": label, "rows": int((race == r).sum()), "recid_rate": y[race == r].mean(),
               "mean_priors": X[race == r, PRIORS_IDX].mean()}
              for r, label in [(1, "African-American"), (0, "Caucasian")]]
    groups.append({"group": "majority-class test accuracy", "rows": len(y_te),
                   "recid_rate": max(y_te.mean(), 1 - y_te.mean()), "mean_priors": np.nan})
    return pd.DataFrame(feats), pd.DataFrame(groups), leaked


def leakage_report(path: Path = CSV_PATH) -> None:
    """Print the leakage checks and the group statistics, and write them to
    results/data_features.csv and results/data_groups.csv."""
    feats, groups, leaked = leakage_tables(path)
    print(f"Excluded outcome-derived columns: {leaked}")
    print(f"\n{feats.to_string(index=False, float_format='%.3f')}")
    print(f"\n{groups.to_string(index=False, float_format='%.3f')}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    feats.to_csv(out / "data_features.csv", index=False)
    groups.to_csv(out / "data_groups.csv", index=False)
    print(f"\nwrote data_features.csv and data_groups.csv in {out}")


if __name__ == "__main__":
    leakage_report()
