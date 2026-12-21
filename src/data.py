from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path else get_project_root() / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw_data(config: dict | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    data_path = get_project_root() / cfg["paths"]["raw_data"]
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
    for col in cfg["data"]["features"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop_duplicates().reset_index(drop=True)
    return out


def data_quality_summary(df: pd.DataFrame, config: dict | None = None) -> dict:
    cfg = config or load_config()
    target = cfg["data"]["target_col"]
    class_order = cfg["data"]["class_order"]
    counts = df[target].value_counts().reindex(class_order, fill_value=0).to_dict()
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "missing_per_col": df.isna().sum().to_dict(),
        "n_stations": int(df["kode"].nunique()) if "kode" in df.columns else None,
        "class_counts": {k: int(v) for k, v in counts.items()},
    }


def get_feature_target(
    df: pd.DataFrame, config: dict | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    cfg = config or load_config()
    features = cfg["data"]["features"]
    target = cfg["data"]["target_col"]
    return df[features].copy(), df[target].astype(str).copy()


def split_train_test(df: pd.DataFrame, config: dict | None = None):
    cfg = config or load_config()
    target = cfg["data"]["target_col"]
    stratify_col = df[target].astype(str) if cfg["data"].get("stratify", True) else None

    df_train, df_test = train_test_split(
        df,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["project"]["seed"],
        stratify=stratify_col,
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    X_train, y_train = get_feature_target(df_train, cfg)
    X_test, y_test = get_feature_target(df_test, cfg)
    return X_train, X_test, y_train, y_test, df_train, df_test
