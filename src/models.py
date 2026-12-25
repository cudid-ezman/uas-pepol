from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.features import build_preprocessor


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
        "SVM (C=10, gamma=0.1)": build_svm_pipeline(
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
