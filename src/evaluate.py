import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from src.data import get_project_root


def make_cv_splitter(config: dict) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=config["cv"]["shuffle"],
        random_state=config["project"]["seed"],
    )


def _run_cv_evaluation(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    splitter,
    config: dict,
    groups: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    class_order = config["data"]["class_order"]
    X_arr = X.reset_index(drop=True)
    y_arr = y.reset_index(drop=True)
    g_arr = groups.reset_index(drop=True) if groups is not None else None

    rows = []
    for name, template in models.items():
        splits = (
            splitter.split(X_arr, y_arr, g_arr)
            if g_arr is not None
            else splitter.split(X_arr, y_arr)
        )
        for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
            X_tr, X_va = X_arr.iloc[tr_idx], X_arr.iloc[va_idx]
            y_tr, y_va = y_arr.iloc[tr_idx], y_arr.iloc[va_idx]

            model = clone(template)
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            y_tr_pred = model.predict(X_tr)
            t1 = time.perf_counter()
            y_va_pred = model.predict(X_va)
            pred_time = time.perf_counter() - t1

            if isinstance(model, Pipeline) and len(model.steps) > 1:
                n_feat = int(model[:-1].transform(X_tr.iloc[:1]).shape[1])
            else:
                n_feat = int(X_tr.shape[1])

            prec_per_cls = precision_score(
                y_va, y_va_pred, labels=class_order, average=None, zero_division=0
            )
            rec_per_cls = recall_score(
                y_va, y_va_pred, labels=class_order, average=None, zero_division=0
            )
            f1_per_cls = f1_score(
                y_va, y_va_pred, labels=class_order, average=None, zero_division=0
            )

            row = {
                "model": name,
                "fold": fold,
                "n_features": n_feat,
                "fit_time_s": fit_time,
                "predict_time_s": pred_time,
                "train_accuracy": accuracy_score(y_tr, y_tr_pred),
                "train_f1_macro": f1_score(
                    y_tr, y_tr_pred, average="macro", zero_division=0
                ),
                "accuracy": accuracy_score(y_va, y_va_pred),
                "precision_macro": precision_score(
                    y_va, y_va_pred, average="macro", zero_division=0
                ),
                "recall_macro": recall_score(
                    y_va, y_va_pred, average="macro", zero_division=0
                ),
                "f1_macro": f1_score(
                    y_va, y_va_pred, average="macro", zero_division=0
                ),
            }
            for cls, p_val, r_val, f_val in zip(
                class_order, prec_per_cls, rec_per_cls, f1_per_cls
            ):
                row[f"precision_{cls}"] = float(p_val)
                row[f"recall_{cls}"] = float(r_val)
                row[f"f1_{cls}"] = float(f_val)
            rows.append(row)

    df_folds = pd.DataFrame(rows)
    metric_cols = [c for c in df_folds.columns if c not in {"model", "fold"}]
    agg = df_folds.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{col}_{stat}" for col, stat in agg.columns]
    df_summary = (
        agg.reset_index()
        .sort_values("f1_macro_mean", ascending=False)
        .reset_index(drop=True)
    )
    return df_folds, df_summary


def evaluate_models_cv(
    models: dict, X: pd.DataFrame, y: pd.Series, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _run_cv_evaluation(models, X, y, make_cv_splitter(config), config)


def evaluate_models_group_cv(
    models: dict, X: pd.DataFrame, y: pd.Series, groups: pd.Series, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupKFold(n_splits=config["cv"]["n_splits"])
    return _run_cv_evaluation(models, X, y, splitter, config, groups=groups)


def tune_pipeline_cv(
    pipeline: Pipeline,
    param_grid: dict | list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    scoring: str = "f1_macro",
) -> tuple[GridSearchCV, pd.DataFrame]:
    gs = GridSearchCV(
        estimator=clone(pipeline),
        param_grid=param_grid,
        cv=make_cv_splitter(config),
        scoring=scoring,
        refit=True,
        n_jobs=-1,
        return_train_score=True,
    )
    gs.fit(X.reset_index(drop=True), y.reset_index(drop=True))
    df_results = (
        pd.DataFrame(gs.cv_results_)
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )
    return gs, df_results


def verify_agreement(
    model_scratch, model_sklearn, X: pd.DataFrame, y: pd.Series, config: dict
) -> dict:
    cv = make_cv_splitter(config)
    X_arr = X.reset_index(drop=True)
    y_arr = y.reset_index(drop=True)
    oof_s = np.empty(len(y_arr), dtype=object)
    oof_k = np.empty(len(y_arr), dtype=object)

    for tr_idx, va_idx in cv.split(X_arr, y_arr):
        m_s = clone(model_scratch).fit(X_arr.iloc[tr_idx], y_arr.iloc[tr_idx])
        m_k = clone(model_sklearn).fit(X_arr.iloc[tr_idx], y_arr.iloc[tr_idx])
        oof_s[va_idx] = m_s.predict(X_arr.iloc[va_idx])
        oof_k[va_idx] = m_k.predict(X_arr.iloc[va_idx])

    same = oof_s == oof_k
    return {
        "agreement_pct": float(100.0 * same.mean()),
        "n_disagree": int((~same).sum()),
        "f1_scratch": float(f1_score(y_arr, oof_s, average="macro", zero_division=0)),
        "f1_sklearn": float(f1_score(y_arr, oof_k, average="macro", zero_division=0)),
    }


def evaluate_holdout(
    fitted_model, X_train, y_train, X_test, y_test, config: dict
) -> dict:
    class_order = config["data"]["class_order"]
    y_tr_pred = fitted_model.predict(X_train)
    y_te_pred = fitted_model.predict(X_test)
    result = {
        "train_accuracy": float(accuracy_score(y_train, y_tr_pred)),
        "train_f1_macro": float(
            f1_score(y_train, y_tr_pred, average="macro", zero_division=0)
        ),
        "test_accuracy": float(accuracy_score(y_test, y_te_pred)),
        "test_precision_macro": float(
            precision_score(y_test, y_te_pred, average="macro", zero_division=0)
        ),
        "test_recall_macro": float(
            recall_score(y_test, y_te_pred, average="macro", zero_division=0)
        ),
        "test_f1_macro": float(
            f1_score(y_test, y_te_pred, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_test, y_te_pred, labels=class_order),
        "report": classification_report(
            y_test, y_te_pred, labels=class_order, output_dict=True, zero_division=0
        ),
        "y_pred": y_te_pred,
    }
    if hasattr(fitted_model, "predict_proba"):
        proba = fitted_model.predict_proba(X_test)
        order_idx = [list(fitted_model.classes_).index(c) for c in class_order]
        proba_ordered = proba[:, order_idx]
        result["y_proba_ordered"] = proba_ordered

        y_test_bin = label_binarize(y_test, classes=class_order)
        ap_per_cls = {}
        roc_per_cls = {}
        for j, cls in enumerate(class_order):
            ap_per_cls[cls] = float(
                average_precision_score(y_test_bin[:, j], proba_ordered[:, j])
            )
            roc_per_cls[cls] = float(
                roc_auc_score(y_test_bin[:, j], proba_ordered[:, j])
            )
        result["pr_ap_per_class"] = ap_per_cls
        result["pr_ap_macro"] = float(np.mean(list(ap_per_cls.values())))
        result["roc_auc_per_class"] = roc_per_cls
        result["roc_auc_ovr_macro"] = float(np.mean(list(roc_per_cls.values())))
    return result


def get_misclassified_samples(
    fitted_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test_meta: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    class_order = config["data"]["class_order"]
    y_pred = fitted_model.predict(X_test)
    mask = np.asarray(y_test) != np.asarray(y_pred)
    out = df_test_meta.loc[mask].copy().reset_index(drop=True)
    out["y_true"] = np.asarray(y_test)[mask]
    out["y_pred"] = np.asarray(y_pred)[mask]

    if hasattr(fitted_model, "predict_proba"):
        proba = fitted_model.predict_proba(X_test)[mask]
        order_idx = [list(fitted_model.classes_).index(c) for c in class_order]
        proba_ordered = proba[:, order_idx]
        for j, cls in enumerate(class_order):
            out[f"prob_{cls}"] = proba_ordered[:, j]
        out["confidence"] = proba_ordered.max(axis=1)
    return out


def save_cv_results(
    df_folds: pd.DataFrame,
    df_summary: pd.DataFrame,
    config: dict,
    metrics_path: str | None = None,
    summary_path: str | None = None,
) -> None:
    root = get_project_root()
    cv_path = root / (metrics_path or config["paths"]["metrics_cv"])
    sum_path = root / (summary_path or config["paths"]["summary"])
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(cv_path, index=False)
    df_summary.to_csv(sum_path, index=False)
