from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .data_collect import PANEL_COLUMNS


CATEGORICAL_COLUMNS = ["region"]
NON_MODEL_COLUMNS = {"month"}
NUMERIC_COLUMNS = [column for column in PANEL_COLUMNS if column not in CATEGORICAL_COLUMNS and column not in NON_MODEL_COLUMNS]


def build_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", build_one_hot_encoder(), CATEGORICAL_COLUMNS),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ]
    )
