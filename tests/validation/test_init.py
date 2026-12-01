import src.validation as v

CONTRACT = [
    "FoldSpec", "Fold", "FoldPlan", "make_fold_spec", "make_folds",
    "walk_forward", "compare_models", "final_evaluation", "check_walk_forward_leakage",
    "WalkForwardResult", "ComparisonResult", "RunDescription",
    "FoldProgress", "OnFold",  # spec 006 progress callback
    "rmse", "mae", "mape", "directional_accuracy", "compute_metrics",
    "FoldConfigError", "WalkForwardError", "HoldoutModeError", "HoldoutReuseWarning",
]


def test_contract_names_importable():
    for name in CONTRACT:
        assert getattr(v, name) is not None, name
    assert sorted(v.__all__) == sorted(CONTRACT)
