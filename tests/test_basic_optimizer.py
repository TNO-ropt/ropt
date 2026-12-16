from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from ropt.workflow import BasicOptimizer, EvaluationBatchContext, EvaluationBatchResult
from ropt.workflow._legacy_config import translate_legacy_config


def _evaluator(
    variables: NDArray[np.float64], _: EvaluationBatchContext
) -> EvaluationBatchResult:
    return EvaluationBatchResult(
        objectives=np.zeros((variables.shape[0], 1)), constraints=None
    )


def _config(**sections: Any) -> dict[str, Any]:
    return {
        "variables": {
            "variable_count": 2,
            "lower_bounds": -2.0,
            "upper_bounds": 2.0,
            "perturbation_magnitudes": 0.01,
        },
        **sections,
    }


@pytest.mark.parametrize(
    ("policy", "expected"), [("speculative", True), ("separate", False)]
)
def test_basic_optimizer_moves_legacy_evaluation_policy(
    policy: str, *, expected: bool
) -> None:
    mixed_batches: list[bool] = []

    def _evaluator(
        variables: NDArray[np.float64], context: EvaluationBatchContext
    ) -> EvaluationBatchResult:
        perturbed = context.perturbations >= 0
        mixed_batches.append(bool(np.any(perturbed) and not np.all(perturbed)))
        return EvaluationBatchResult(
            objectives=np.sum(variables**2, axis=1, keepdims=True), constraints=None
        )

    config = _config(
        gradient={"evaluation_policy": policy}, optimizer={"max_functions": 2}
    )
    BasicOptimizer(config, _evaluator).run(np.ones(2))
    assert any(mixed_batches) is expected


def test_legacy_config_translation_leaves_input_unchanged() -> None:
    gradient = {"evaluation_policy": "separate", "merge_realizations": True}
    config = _config(gradient=gradient)
    translated = translate_legacy_config(config)
    assert config["gradient"] == {
        "evaluation_policy": "separate",
        "merge_realizations": True,
    }
    assert "optimizer" not in config
    assert translated["gradient"] == {"pool_realizations": True}
    assert translated["optimizer"] == {"evaluation_policy": "separate"}


def test_basic_optimizer_rejects_old_and_new_evaluation_policy() -> None:
    config = _config(
        gradient={"evaluation_policy": "separate"},
        optimizer={"evaluation_policy": "speculative"},
    )
    with pytest.raises(
        ValidationError,
        match=r"Use optimizer\.evaluation_policy instead of gradient\.evaluation_policy",
    ):
        BasicOptimizer(config, _evaluator)


def _legacy_components() -> dict[str, Any]:
    return {
        "realizations": {
            "weights": [1.0, 1.0, 1.0],
            "realization_min_success": 2,
        },
        "objectives": {
            "weights": [1.0, 1.0],
            "realization_filters": [0, None],
            "function_estimators": [0, 1],
        },
        "realization_filters": [
            {"method": "cvar-objective", "options": {"sort": [0], "percentile": 0.5}}
        ],
        "function_estimators": [{"method": "mean"}, {"method": "stddev"}],
        "samplers": [{"method": "scipy/uniform"}],
    }


_RENAMED_COMPONENT_KEYS = [
    ("realization_filters", "realization_filter"),
    ("function_estimators", "realization_aggregator"),
    ("samplers", "sampler"),
]


def test_legacy_config_translation_renames_component_keys() -> None:
    config = _config(
        nonlinear_constraints={
            "lower_bounds": 0.0,
            "upper_bounds": 1.0,
            "function_estimators": 1,
        },
        **_legacy_components(),
    )
    config["variables"]["samplers"] = [0, 0]
    translated = translate_legacy_config(config)
    for old, new in _RENAMED_COMPONENT_KEYS:
        assert translated[new] == config[old]
        assert old not in translated
        assert new not in config
    assert translated["objectives"] == {
        "weights": [1.0, 1.0],
        "realization_filters": [0, None],
        "realization_aggregators": [0, 1],
    }
    assert translated["nonlinear_constraints"] == {
        "lower_bounds": 0.0,
        "upper_bounds": 1.0,
        "realization_aggregators": 1,
    }
    assert config["objectives"] == _legacy_components()["objectives"]
    assert "function_estimators" in config["nonlinear_constraints"]
    assert translated["variables"]["samplers"] == [0, 0]


def _run(config: dict[str, Any]) -> NDArray[np.float64]:
    def _evaluator(
        variables: NDArray[np.float64], context: EvaluationBatchContext
    ) -> EvaluationBatchResult:
        offsets = context.realizations[:, np.newaxis].astype(np.float64)
        squares = np.sum(variables**2, axis=1, keepdims=True)
        return EvaluationBatchResult(
            objectives=np.hstack((squares + offsets, squares - offsets)),
            constraints=None,
        )

    optimizer = BasicOptimizer(config, _evaluator)
    optimizer.run(np.ones(2))
    results = optimizer.results
    assert results is not None
    assert results.target_objective is not None
    return np.append(results.variables, results.target_objective)


def test_basic_optimizer_accepts_legacy_component_keys() -> None:
    legacy = _config(optimizer={"max_functions": 3}, **_legacy_components())
    canonical = translate_legacy_config(legacy)
    default = _config(
        optimizer={"max_functions": 3},
        realizations={"weights": [1.0, 1.0, 1.0]},
        objectives={"weights": [1.0, 1.0]},
    )
    assert np.array_equal(_run(legacy), _run(canonical))
    assert not np.allclose(_run(legacy), _run(default))


@pytest.mark.parametrize(("old", "new"), _RENAMED_COMPONENT_KEYS)
def test_basic_optimizer_rejects_old_and_new_component_keys(old: str, new: str) -> None:
    config = _config(**{new: [], old: []})
    with pytest.raises(ValidationError, match=f"Use {new} instead of {old}"):
        BasicOptimizer(config, _evaluator)


@pytest.mark.parametrize("section", ["objectives", "nonlinear_constraints"])
def test_basic_optimizer_rejects_old_and_new_aggregator_indices(section: str) -> None:
    config = _config(
        **{section: {"function_estimators": 0, "realization_aggregators": 0}}
    )
    with pytest.raises(
        ValidationError,
        match=rf"Use {section}\.realization_aggregators instead of "
        rf"{section}\.function_estimators",
    ):
        BasicOptimizer(config, _evaluator)


def test_basic_optimizer_accepts_legacy_merge_realizations() -> None:
    sections = {
        "optimizer": {"max_functions": 3},
        "realizations": {"weights": [1.0, 1.0, 1.0]},
        "objectives": {"weights": [1.0, 1.0]},
    }
    legacy = _run(_config(gradient={"merge_realizations": True}, **sections))
    pooled = _run(_config(gradient={"pool_realizations": True}, **sections))
    assert np.array_equal(legacy, pooled)
    assert not np.allclose(legacy, _run(_config(**sections)))


def test_basic_optimizer_rejects_old_and_new_pool_realizations() -> None:
    config = _config(gradient={"merge_realizations": True, "pool_realizations": True})
    with pytest.raises(
        ValidationError,
        match=r"Use gradient\.pool_realizations instead of gradient\.merge_realizations",
    ):
        BasicOptimizer(config, _evaluator)
