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


def leakage_report(path: Path = CSV_PATH) -> None:
    """Print the leakage checks, the group statistics and the observed range of each feature.

    Leakage checks: excluded outcome columns, correlation of each feature with the target
    and with race, and the test accuracy of a logistic regression on each feature alone.
    """
    df = load_filtered(path)
    X, y = encode(df)
    leaked = [c for c in df.columns if c in OUTCOME_COLUMNS or c.startswith(OUTCOME_PREFIXES)]
    assert not set(leaked) & set(FEATURES)
    print(f"Excluded outcome-derived columns: {sorted(leaked)}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    base = max(y_te.mean(), 1 - y_te.mean())
    print(f"\nMajority-class test accuracy: {base:.3f}")
    print(f"{'feature':<17}{'corr(y)':>9}{'corr(race)':>12}{'1-feat acc':>12}")
    for i, name in enumerate(FEATURES):
        corr_y = np.corrcoef(X[:, i], y)[0, 1]
        corr_r = np.corrcoef(X[:, i], X[:, RACE_IDX])[0, 1]
        clf = LogisticRegression().fit(X_tr[:, [i]], y_tr)
        acc = clf.score(X_te[:, [i]], y_te)
        print(f"{name:<17}{corr_y:>9.3f}{corr_r:>12.3f}{acc:>12.3f}")

    race = X[:, RACE_IDX]
    for r, label in [(1, "African-American"), (0, "Caucasian")]:
        m = race == r
        print(
            f"\n{label}: n={m.sum()}, recidivism rate={y[m].mean():.2f}, "
            f"mean priors={X[m, PRIORS_IDX].mean():.1f}"
        )
    print("\nDomain (observed range):")
    for i, name in enumerate(FEATURES):
        print(f"  {name:<17}{X[:, i].min():>4.0f} – {X[:, i].max():.0f}  (p99 {np.percentile(X[:, i], 99):.0f})")


if __name__ == "__main__":
    leakage_report()
