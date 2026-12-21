import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _safe_log1p(X):
    arr = np.asarray(X, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def build_preprocessor(
    config: dict,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    features = list(config["data"]["features"])
    log_cols = [c for c in config["data"]["log1p_features"] if c in features]
    num_cols = [c for c in features if c not in log_cols]

    transformers = []
    if log_cols:
        log_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "log1p",
                    FunctionTransformer(_safe_log1p, feature_names_out="one-to-one"),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_num", log_pipe, log_cols))

    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("std_num", num_pipe, num_cols))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    steps = [("ct", ct)]

    if reduction is not None:
        if n_components is None:
            raise ValueError("n_components wajib diisi saat reduction aktif.")
        key = reduction.lower()
        if key == "pca":
            steps.append(
                (
                    "pca",
                    PCA(
                        n_components=n_components,
                        random_state=config["project"]["seed"],
                    ),
                )
            )
        elif key == "selectkbest":
            steps.append(
                ("select", SelectKBest(score_func=f_classif, k=n_components))
            )
        else:
            raise ValueError(f"Metode reduksi tidak dikenal: {reduction}")

    return Pipeline(steps=steps)
