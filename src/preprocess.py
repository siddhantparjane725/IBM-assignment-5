"""Data loading and the preprocessing transformer.

The ColumnTransformer only uses standard scikit-learn classes (no custom functions), so the
fitted pipeline can be pickled and served by IBM Watson Machine Learning without shipping
our source code.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import (REAL_DATA_PATH, SYNTHETIC_DATA_PATH, TARGET, DROP_COLS,
                     FEATURES, NUMERIC, CATEGORICAL)


def load_data() -> pd.DataFrame:
    """Load the real Kaggle dataset if present, else the synthetic one (generated on demand)."""
    if REAL_DATA_PATH.exists():
        df = pd.read_csv(REAL_DATA_PATH)
    else:
        if not SYNTHETIC_DATA_PATH.exists():
            from .data_gen import generate
            SYNTHETIC_DATA_PATH.parent.mkdir(exist_ok=True)
            generate().to_csv(SYNTHETIC_DATA_PATH, index=False)
        df = pd.read_csv(SYNTHETIC_DATA_PATH)
    return df


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=[c for c in DROP_COLS + [TARGET] if c in df.columns])[FEATURES]
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
