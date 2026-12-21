import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.features import build_preprocessor


class KNNScratch(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_neighbors: int = 5,
        metric: str = "euclidean",
        p: float = 3.0,
        weights: str = "uniform",
        batch_size: int = 256,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.p = p
        self.weights = weights
        self.batch_size = batch_size

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        self.classes_, self._y_idx = np.unique(y_arr, return_inverse=True)
        self._X_train = X_arr
        self.n_features_in_ = X_arr.shape[1]
        if self.metric not in {"euclidean", "manhattan", "minkowski", "chebyshev"}:
            raise ValueError(f"Metrik jarak tidak didukung: {self.metric}")
        if self.weights not in {"uniform", "distance"}:
            raise ValueError(f"Skema bobot tidak didukung: {self.weights}")
        return self

    def _compute_distances(self, X_batch: np.ndarray) -> np.ndarray:
        diff = X_batch[:, None, :] - self._X_train[None, :, :]
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff * diff, axis=2))
        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=2)
        if self.metric == "minkowski":
            return np.sum(np.abs(diff) ** self.p, axis=2) ** (1.0 / self.p)
        return np.max(np.abs(diff), axis=2)

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        n_samples = X_arr.shape[0]
        n_classes = len(self.classes_)
        k = min(self.n_neighbors, self._X_train.shape[0])
        probs = np.zeros((n_samples, n_classes), dtype=float)

        for start in range(0, n_samples, self.batch_size):
            end = start + self.batch_size
            dists = self._compute_distances(X_arr[start:end])
            idx = np.argsort(dists, axis=1, kind="stable")[:, :k]
            nbr_dists = np.take_along_axis(dists, idx, axis=1)
            nbr_y = self._y_idx[idx]

            if self.weights == "uniform":
                w = np.ones_like(nbr_dists, dtype=float)
            else:
                zero_mask = nbr_dists == 0.0
                has_zero = zero_mask.any(axis=1, keepdims=True)
                safe_dists = np.where(zero_mask, 1.0, nbr_dists)
                w = np.where(has_zero, zero_mask.astype(float), 1.0 / safe_dists)

            batch_probs = np.zeros((dists.shape[0], n_classes), dtype=float)
            for c_idx in range(n_classes):
                batch_probs[:, c_idx] = np.sum(w * (nbr_y == c_idx), axis=1)
            row_sums = batch_probs.sum(axis=1, keepdims=True)
            np.divide(batch_probs, row_sums, out=batch_probs, where=row_sums > 0)
            probs[start:end] = batch_probs
        return probs

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GaussianScratch(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        covariance_type: str = "full",
        reg_param: float = 0.0,
        var_smoothing: float = 1e-9,
    ):
        self.covariance_type = covariance_type
        self.reg_param = reg_param
        self.var_smoothing = var_smoothing

    @staticmethod
    def _ensure_pd(cov: np.ndarray) -> np.ndarray:
        sign, _ = np.linalg.slogdet(cov)
        if sign > 0:
            return cov
        d = cov.shape[0]
        return cov + 1e-6 * np.eye(d)

    def fit(self, X, y):
        if self.covariance_type not in {"full", "pooled", "diag"}:
            raise ValueError(f"covariance_type tidak didukung: {self.covariance_type}")
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)

        self.priors_ = np.zeros(n_classes, dtype=float)
        self.means_ = np.zeros((n_classes, n_features), dtype=float)

        if self.covariance_type == "full":
            self.covs_ = []
            for i, c in enumerate(self.classes_):
                Xc = X_arr[y_arr == c]
                self.priors_[i] = len(Xc) / n_samples
                self.means_[i] = Xc.mean(axis=0)
                cov = np.atleast_2d(np.cov(Xc, rowvar=False, ddof=1))
                cov = cov + self.reg_param * np.eye(n_features)
                self.covs_.append(self._ensure_pd(cov))
        elif self.covariance_type == "pooled":
            sw = np.zeros((n_features, n_features), dtype=float)
            for i, c in enumerate(self.classes_):
                Xc = X_arr[y_arr == c]
                self.priors_[i] = len(Xc) / n_samples
                self.means_[i] = Xc.mean(axis=0)
                diff = Xc - self.means_[i]
                sw += diff.T @ diff
            denom = max(n_samples - n_classes, 1)
            pooled = sw / denom + self.reg_param * np.eye(n_features)
            self.pooled_cov_ = self._ensure_pd(pooled)
        else:
            max_var = float(np.var(X_arr, axis=0, ddof=0).max())
            eps = self.var_smoothing * max_var if max_var > 0 else 1e-12
            self.vars_ = np.zeros((n_classes, n_features), dtype=float)
            for i, c in enumerate(self.classes_):
                Xc = X_arr[y_arr == c]
                self.priors_[i] = len(Xc) / n_samples
                self.means_[i] = Xc.mean(axis=0)
                self.vars_[i] = np.var(Xc, axis=0, ddof=0) + eps
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        n_samples, d = X.shape
        n_classes = len(self.classes_)
        jll = np.zeros((n_samples, n_classes), dtype=float)
        const = d * np.log(2.0 * np.pi)

        for i in range(n_classes):
            diff = X - self.means_[i]
            log_prior = np.log(self.priors_[i])
            if self.covariance_type == "full":
                cov = self.covs_[i]
                _, logdet = np.linalg.slogdet(cov)
                sol = np.linalg.solve(cov, diff.T).T
                quad = np.sum(diff * sol, axis=1)
                jll[:, i] = log_prior - 0.5 * (const + logdet + quad)
            elif self.covariance_type == "pooled":
                cov = self.pooled_cov_
                _, logdet = np.linalg.slogdet(cov)
                sol = np.linalg.solve(cov, diff.T).T
                quad = np.sum(diff * sol, axis=1)
                jll[:, i] = log_prior - 0.5 * (const + logdet + quad)
            else:
                var = self.vars_[i]
                ll = -0.5 * np.sum(np.log(2.0 * np.pi * var) + (diff * diff) / var, axis=1)
                jll[:, i] = log_prior + ll
        return jll

    def predict_log_proba(self, X) -> np.ndarray:
        jll = self._joint_log_likelihood(np.asarray(X, dtype=float))
        log_norm = logsumexp(jll, axis=1, keepdims=True)
        return jll - log_norm

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        jll = self._joint_log_likelihood(np.asarray(X, dtype=float))
        return self.classes_[np.argmax(jll, axis=1)]


def build_model_pipeline(
    estimator,
    config: dict,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    prep = build_preprocessor(config, reduction=reduction, n_components=n_components)
    return Pipeline(steps=[("prep", prep), ("clf", estimator)])


def build_dummy_pipeline(
    config: dict,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    return build_model_pipeline(
        DummyClassifier(strategy=config["models"]["dummy"]["strategy"]),
        config,
        reduction=reduction,
        n_components=n_components,
    )


def build_gnb_pipeline(
    config: dict,
    uniform_priors: bool = False,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    g_cfg = config["models"]["gaussian"]
    priors = None
    if uniform_priors:
        n_classes = len(config["data"]["class_order"])
        priors = [1.0 / n_classes] * n_classes
    return build_model_pipeline(
        GaussianNB(priors=priors, var_smoothing=g_cfg["var_smoothing"]),
        config,
        reduction=reduction,
        n_components=n_components,
    )


def build_knn_pipeline(
    config: dict,
    n_neighbors: int = 5,
    metric: str | None = None,
    weights: str | None = None,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    knn_cfg = config["models"]["knn"]
    m = metric or knn_cfg["metrics"][0]
    w = weights or knn_cfg["weights"][0]
    return build_model_pipeline(
        KNeighborsClassifier(n_neighbors=n_neighbors, metric=m, weights=w),
        config,
        reduction=reduction,
        n_components=n_components,
    )


def build_svm_pipeline(
    config: dict,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str | float = "scale",
    class_weight: str | dict | None = None,
    reduction: str | None = None,
    n_components: int | None = None,
) -> Pipeline:
    svm_cfg = config["models"]["svm"]
    return build_model_pipeline(
        SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            probability=svm_cfg.get("probability", True),
            random_state=config["project"]["seed"],
        ),
        config,
        reduction=reduction,
        n_components=n_components,
    )


def get_knn_param_grid(config: dict) -> dict:
    knn_cfg = config["models"]["knn"]
    return {
        "clf__n_neighbors": list(knn_cfg["k_values"]),
    }


def get_svm_param_grid(config: dict) -> list[dict]:
    svm_cfg = config["models"]["svm"]
    return [
        {
            "clf__kernel": ["linear"],
            "clf__C": list(svm_cfg["c_values"]),
        },
        {
            "clf__kernel": ["rbf"],
            "clf__C": list(svm_cfg["c_values"]),
            "clf__gamma": list(svm_cfg["gamma_values"]),
        },
    ]


def get_proposal_models(
    config: dict,
    knn_k: int = 5,
    svm_params: dict | None = None,
    reduction: str | None = None,
    n_components: int | None = None,
) -> dict[str, Pipeline]:
    svm_p = svm_params or {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
    knn_metric = config["models"]["knn"]["metrics"][0]
    if svm_p["kernel"] == "rbf":
        svm_label = f"SVM (RBF, C={svm_p['C']}, gamma={svm_p.get('gamma', 'scale')})"
    else:
        svm_label = f"SVM (linear, C={svm_p['C']})"

    return {
        "Dummy (most_frequent)": build_dummy_pipeline(
            config, reduction=reduction, n_components=n_components
        ),
        "Gaussian NB (default)": build_gnb_pipeline(
            config, uniform_priors=False, reduction=reduction, n_components=n_components
        ),
        f"k-NN (k={knn_k}, {knn_metric})": build_knn_pipeline(
            config,
            n_neighbors=knn_k,
            metric=knn_metric,
            reduction=reduction,
            n_components=n_components,
        ),
        svm_label: build_svm_pipeline(
            config,
            kernel=svm_p["kernel"],
            C=svm_p["C"],
            gamma=svm_p.get("gamma", "scale"),
            class_weight=None,
            reduction=reduction,
            n_components=n_components,
        ),
    }


def get_p2_models(
    config: dict,
    svm_params: dict | None = None,
    reduction: str | None = None,
    n_components: int | None = None,
) -> dict[str, Pipeline]:
    p2_cfg = config["imbalance_p2"]
    svm_p = svm_params or {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
    cw = p2_cfg.get("svm_class_weight", "balanced")
    return {
        "Gaussian NB (default prior)": build_gnb_pipeline(
            config, uniform_priors=False, reduction=reduction, n_components=n_components
        ),
        "Gaussian NB (uniform prior)": build_gnb_pipeline(
            config,
            uniform_priors=p2_cfg.get("nb_uniform_priors", True),
            reduction=reduction,
            n_components=n_components,
        ),
        "SVM (default)": build_svm_pipeline(
            config,
            kernel=svm_p["kernel"],
            C=svm_p["C"],
            gamma=svm_p.get("gamma", "scale"),
            class_weight=None,
            reduction=reduction,
            n_components=n_components,
        ),
        f"SVM (class_weight={cw})": build_svm_pipeline(
            config,
            kernel=svm_p["kernel"],
            C=svm_p["C"],
            gamma=svm_p.get("gamma", "scale"),
            class_weight=cw,
            reduction=reduction,
            n_components=n_components,
        ),
    }


def get_core_models(config: dict) -> dict[str, Pipeline]:
    g_cfg = config["models"]["gaussian"]
    return {
        "Dummy (most_frequent)": build_dummy_pipeline(config),
        "KNN Scratch (k=5, Euclidean)": build_model_pipeline(
            KNNScratch(n_neighbors=5, metric="euclidean"), config
        ),
        "Gaussian Scratch (QDA / full)": build_model_pipeline(
            GaussianScratch(covariance_type="full", reg_param=g_cfg["reg_param"]),
            config,
        ),
        "Gaussian Scratch (LDA / pooled)": build_model_pipeline(
            GaussianScratch(covariance_type="pooled", reg_param=g_cfg["reg_param"]),
            config,
        ),
        "Gaussian Scratch (NB / diag)": build_model_pipeline(
            GaussianScratch(
                covariance_type="diag", var_smoothing=g_cfg["var_smoothing"]
            ),
            config,
        ),
    }


def get_sklearn_reference_models(config: dict) -> dict[str, Pipeline]:
    g_cfg = config["models"]["gaussian"]
    return {
        "KNN Scratch (k=5, Euclidean)": build_model_pipeline(
            KNeighborsClassifier(n_neighbors=5, metric="euclidean"), config
        ),
        "Gaussian Scratch (QDA / full)": build_model_pipeline(
            QuadraticDiscriminantAnalysis(reg_param=g_cfg["reg_param"]), config
        ),
        "Gaussian Scratch (LDA / pooled)": build_model_pipeline(
            LinearDiscriminantAnalysis(), config
        ),
        "Gaussian Scratch (NB / diag)": build_model_pipeline(
            GaussianNB(var_smoothing=g_cfg["var_smoothing"]), config
        ),
    }
