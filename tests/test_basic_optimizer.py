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
    config = _config(gradient={"evaluation_policy": "separate"})
    translated = translate_legacy_config(config)
    assert config["gradient"] == {"evaluation_policy": "separate"}
    assert "optimizer" not in config
    assert translated["gradient"] == {}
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
