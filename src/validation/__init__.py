"""Walk-forward validation with a purge gap (spec 002; contracts/validation_api.md).

This is the out-of-sample evaluation layer used by model comparisons, the backtester and the UI.
"""

from src.validation.classification import ClassificationResult, walk_forward_classifier
from src.validation.classification_metrics import classification_metrics, confusion_matrix
from src.validation.compare import compare_models
from src.validation.errors import (FoldConfigError, HoldoutModeError, HoldoutReuseWarning,
                                   WalkForwardError)
from src.validation.final_eval import final_classification, final_evaluation
from src.validation.folds import Fold, FoldPlan, FoldSpec, make_fold_spec, make_folds
from src.validation.leakage import check_classifier_walk_forward_leakage, check_walk_forward_leakage
from src.validation.metrics import compute_metrics, directional_accuracy, mae, mape, qlike, rmse, variance_mae
from src.validation.results import (ComparisonResult, FoldProgress, OnFold, RunDescription,
                                    WalkForwardResult)
from src.validation.runner import walk_forward
from src.validation.volatility import VolatilityComparison, compare_volatility, volatility_table

__all__ = [
    "FoldSpec", "Fold", "FoldPlan", "make_fold_spec", "make_folds",
    "walk_forward", "compare_models", "final_evaluation", "check_walk_forward_leakage",
    "WalkForwardResult", "ComparisonResult", "RunDescription", "FoldProgress", "OnFold",
    "rmse", "mae", "mape", "directional_accuracy", "compute_metrics",
    "FoldConfigError", "WalkForwardError", "HoldoutModeError", "HoldoutReuseWarning",
    # spec 010: direction classifiers
    "ClassificationResult", "walk_forward_classifier", "final_classification",
    "check_classifier_walk_forward_leakage", "classification_metrics", "confusion_matrix",
    # spec 011: volatility-forecast scoring
    "variance_mae", "qlike", "VolatilityComparison", "compare_volatility", "volatility_table",
]
