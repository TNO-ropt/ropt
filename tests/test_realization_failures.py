"""Tests for detecting failed realizations and reporting failed evaluations."""

import logging
from typing import Any, Literal, override

import numpy as np
import pytest
from numpy.typing import NDArray

from ropt import optimize
from ropt._core import EnsembleEvaluator
from ropt._core._evaluator import _get_failed_function_realizations
from ropt._core._gradient import _get_failed_gradient_realizations
from ropt._evaluation import EvaluationFunctionContext
from ropt._handlers import EventHandler, ResultsHandler
from ropt._running._run_evaluator import run_evaluation
from ropt.config import RealizationFilterConfig
from ropt.context import EnOptContext
from ropt.enums import ExitCode
from ropt.exceptions import TooFewRealizations
from ropt.realization_filter import RealizationFilter
from ropt.results import (
    ConstraintInfo,
    FunctionEvaluations,
    FunctionResults,
    Functions,
    GradientEvaluations,
    GradientResults,
    Realizations,
    ScaledFunctionResults,
    ScaledGradientResults,
)


def test_failed_function_realization_nan_objective() -> None:
    failed_realizations = _get_failed_function_realizations(np.array([[np.nan, 1.0]]))
    assert np.all(failed_realizations == [True])


@pytest.mark.parametrize(
    ("minimum_success", "values", "successes"),
    [
        pytest.param(1, [np.nan, np.nan], 0, id="all-failed"),
        pytest.param(3, [1.0, 2.0], 2, id="minimum-exceeds-configured-count"),
        pytest.param(None, [1.0, np.nan], 1, id="filter-excludes-failed-realization"),
    ],
)
def test_function_minimum_success_counts_only_nonzero_configured_weights(
    evaluator: Any,
    caplog: pytest.LogCaptureFixture,
    minimum_success: int | None,
    values: list[float],
    successes: int,
) -> None:
    caplog.set_level(logging.INFO, logger="ropt.core")

    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {
                "weights": [1.0, 1.0, 0.0],
                "realization_min_success": minimum_success,
            },
            "objectives": {"realization_filters": [0]},
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 0.5},
                }
            ],
        }
    )
    ensemble = EnsembleEvaluator(
        context, evaluator([lambda _, c: values[c.realization]])
    )
    (result,) = ensemble.calculate(
        np.zeros(1), compute_functions=True, compute_gradients=False
    )
    assert isinstance(result, FunctionResults)
    np.testing.assert_array_equal(
        result.realizations.evaluated_realizations, [True, True, False]
    )
    assert result.functions is None
    assert (
        f"Function evaluation: {successes}/2 realizations succeeded" in caplog.messages
    )


@pytest.mark.parametrize(
    ("minimum_success", "failed_realization", "expected"),
    [
        pytest.param(1, 2, (0, True), id="selected-realization-fails"),
        pytest.param(
            2, None, (1, False), id="filter-leaves-fewer-than-explicit-minimum"
        ),
        pytest.param(
            None, None, (1, False), id="filter-leaves-fewer-than-configured-count"
        ),
    ],
)
def test_filtered_gradient_respects_minimum_success(
    evaluator: Any,
    caplog: pytest.LogCaptureFixture,
    minimum_success: int | None,
    failed_realization: int | None,
    expected: tuple[int, bool],
) -> None:
    successes, function_succeeds = expected
    caplog.set_level(logging.INFO, logger="ropt.core")

    def _objective(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> float:
        if context.realization == failed_realization and context.perturbation >= 0:
            return np.nan
        return float(context.realization + variables[0])

    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"realization_filters": [0]},
            "realizations": {
                "weights": [1.0, 1.0, 1.0],
                "realization_min_success": minimum_success,
            },
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 1 / 3},
                }
            ],
            "gradient": {
                "number_of_perturbations": 2,
                "perturbation_min_success": 1,
            },
        }
    )
    ensemble = EnsembleEvaluator(context, evaluator([_objective]))
    (functions,) = ensemble.calculate(
        np.zeros(1), compute_functions=True, compute_gradients=False
    )
    (gradient,) = ensemble.calculate(
        np.zeros(1), compute_functions=False, compute_gradients=True
    )
    assert isinstance(functions, FunctionResults)
    assert (functions.functions is not None) == function_succeeds
    assert isinstance(gradient, GradientResults)
    np.testing.assert_array_equal(
        gradient.realizations.evaluated_realizations, [False, False, True]
    )
    assert gradient.gradients is None
    assert (
        f"Gradient evaluation: {successes}/1 realizations succeeded" in caplog.messages
    )


@pytest.mark.parametrize(
    ("objectives", "perturbed_objectives", "perturbation_min_success", "expected"),
    [
        pytest.param(
            np.array([[1.0, 1.0]]),
            np.array([[5 * [np.nan, 1.0]]]),
            1,
            [True],
            id="no_perturbation_success",
        ),
        pytest.param(
            np.array([[1.0, 1.0]]),
            np.array(
                [
                    [
                        [1.0, 1.0],
                        [1.0, 1.0],
                        [np.nan, 1.0],
                        [np.nan, 1.0],
                        [np.nan, np.nan],
                    ]
                ]
            ),
            4,
            [True],
        ),
        pytest.param(
            np.array([[1.0, 1.0]]),
            np.array([[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [np.nan, 1.0]]]),
            4,
            [False],
        ),
        pytest.param(
            np.array([[1.0, 1.0], [1.0, 1.0]]),
            np.array([[[1.0, 1.0]], [[np.nan, 1.0]]]),
            1,
            [False, True],
        ),
        pytest.param(
            np.array([[1.0, 1.0], [np.nan, 1.0]]),
            np.array([[[1.0], [1.0]], [[1.0], [1.0]]]),
            1,
            [False, True],
        ),
        pytest.param(
            np.array([[1.0, 1.0], [np.nan, np.nan]]),
            np.array([[[1.0], [1.0]], [[1.0], [1.0]]]),
            1,
            [False, True],
        ),
        pytest.param(
            np.array([[1.0, 1.0], [1.0, 1.0]]),
            np.array([[[1.0, 1.0], [1.0, 1.0]], [[np.nan, np.nan], [1.0, 1.0]]]),
            1,
            [False, False],
        ),
    ],
)
def test_failed_gradient_realizations(
    objectives: Any,
    perturbed_objectives: Any,
    perturbation_min_success: int,
    expected: list[bool],
) -> None:
    failed_realizations = _get_failed_gradient_realizations(
        objectives, perturbed_objectives, perturbation_min_success
    )
    assert np.all(failed_realizations == expected)


@pytest.fixture(name="config")
def config_fixture() -> dict[str, Any]:
    return {
        "variables": {"variable_count": 2},
        "objectives": {"weights": [1.0]},
        "realizations": {
            "weights": [1.0, 1.0, 1.0],
            "realization_min_success": 2,
        },
        "gradient": {
            "number_of_perturbations": 4,
            "perturbation_min_success": 3,
        },
    }


def _make_function_results(*, failed: bool) -> FunctionResults:
    evaluations = FunctionEvaluations.create(
        objectives=(
            np.array([[np.nan], [np.nan], [np.nan]], dtype=np.float64)
            if failed
            else np.array([[1.0], [1.0], [1.0]], dtype=np.float64)
        ),
    )
    return FunctionResults(
        batch_id=0,
        function_id=0,
        metadata={},
        names={},
        variables=np.array([0.0, 0.0]),
        evaluations=evaluations,
        realizations=Realizations(
            evaluated_realizations=np.ones(3, dtype=np.bool_),
        ),
        functions=None if failed else Functions(objectives=np.array([1.0])),
        target_objective=None if failed else np.array(1.0),
        scaled=ScaledFunctionResults(
            variables=np.array([0.0, 0.0]),
            functions=None if failed else Functions(objectives=np.array([1.0])),
        ),
    )


def _make_gradient_results(
    *, failed: bool, perturbation_failures: bool
) -> GradientResults:
    if perturbation_failures:
        perturbed_objectives = np.full((3, 4, 1), np.nan, dtype=np.float64)
        perturbed_objectives[:, 0, 0] = 1.0
    else:
        perturbed_objectives = np.ones((3, 4, 1), dtype=np.float64)
    evaluations = GradientEvaluations(
        perturbed_objectives=perturbed_objectives,
        metadata={},
    )
    return GradientResults(
        batch_id=0,
        source_key=(0, 0),
        metadata={},
        names={},
        variables=np.array([0.0, 0.0]),
        perturbed_variables=np.zeros((3, 4, 2), dtype=np.float64),
        evaluations=evaluations,
        realizations=Realizations(
            evaluated_realizations=np.ones(3, dtype=np.bool_),
        ),
        gradients=None if failed else object(),  # type: ignore[arg-type]
        target_gradient=None if failed else np.zeros(2),
        scaled=ScaledGradientResults(
            variables=np.array([0.0, 0.0]),
            perturbed_variables=np.zeros((3, 4, 2), dtype=np.float64),
            gradients=None if failed else object(),  # type: ignore[arg-type]
        ),
    )


def _square_failing_below_zero(
    variables: NDArray[np.float64], _: EvaluationFunctionContext
) -> float:
    return np.nan if variables[0] < 0.0 else float(variables[0] ** 2)


@pytest.mark.parametrize(("what", "target"), [("best", 1.0), ("last", 4.0)])
def test_results_handler_skips_an_evaluation_where_all_realizations_failed(
    evaluator: Any, what: Literal["best", "last"], target: float
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {"realization_min_success": 0},
        }
    )
    handler = ResultsHandler(what=what)
    run_evaluator = evaluator([_square_failing_below_zero])
    handlers: list[EventHandler] = []
    handlers.append(handler)
    run_evaluation(
        evaluator=run_evaluator,
        handlers=handlers,
        context=context,
        variables=[[-1.0], [1.0], [2.0], [-1.0]],
    )
    assert handler.result is not None
    assert handler.result.target_objective == target


@pytest.mark.parametrize(
    ("lower", "upper", "violation"),
    [
        pytest.param(np.nan, np.nan, np.nan, id="nan-value"),
        pytest.param(np.nan, -np.inf, 0.0, id="infinite-value-at-infinite-bound"),
        pytest.param(-1.5, -3.5, 1.5, id="value-below-lower-bound"),
    ],
)
def test_constraint_info_violation_is_nan_only_for_a_nan_value(
    lower: float, upper: float, violation: float
) -> None:
    info = ConstraintInfo(
        nonlinear_lower=np.array([lower]), nonlinear_upper=np.array([upper])
    )
    assert info.nonlinear_violation is not None
    assert np.array_equal(info.nonlinear_violation, [violation], equal_nan=True)


@pytest.mark.parametrize("pool_realizations", [False, True])
def test_gradient_is_nan_when_every_realization_failed(
    evaluator: Any, *, pool_realizations: bool
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 2},
            "realizations": {"weights": [1.0, 1.0], "realization_min_success": 0},
            "nonlinear_constraints": {"lower_bounds": [0.0], "upper_bounds": [1.0]},
            "gradient": {"pool_realizations": pool_realizations},
        }
    )
    failing = evaluator([lambda _0, _1: np.nan], [lambda _0, _1: np.nan])
    _, gradient = EnsembleEvaluator(context, failing).calculate(
        np.zeros(2), compute_functions=True, compute_gradients=True
    )
    assert isinstance(gradient, GradientResults)
    assert gradient.target_gradient is not None
    assert gradient.gradients is not None
    assert gradient.gradients.constraints is not None
    assert np.all(np.isnan(gradient.target_gradient))
    assert np.all(np.isnan(gradient.gradients.constraints))


def _failing_when_perturbed(
    variables: NDArray[np.float64], context: EvaluationFunctionContext
) -> float:
    if context.realization == 2 and context.perturbation >= 0:
        return np.nan
    return float((context.realization + 1) * variables[0])


@pytest.mark.parametrize("pool_realizations", [False, True])
def test_filtered_gradient_fails_when_too_few_weighted_realizations_succeed(
    evaluator: Any,
    caplog: pytest.LogCaptureFixture,
    *,
    pool_realizations: bool,
) -> None:
    caplog.set_level(logging.INFO, logger="ropt.core")
    # The filtered objective uses only the last realization, which fails when
    # perturbed. The unfiltered objective still has enough successful rows.
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"weights": [1.0, 1.0], "realization_filters": [0, None]},
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 1 / 3},
                }
            ],
            "realizations": {"weights": [1.0, 1.0, 1.0], "realization_min_success": 1},
            "gradient": {"pool_realizations": pool_realizations},
        }
    )
    functions = evaluator([_failing_when_perturbed, _failing_when_perturbed])
    function, gradient = EnsembleEvaluator(context, functions).calculate(
        np.ones(1), compute_functions=True, compute_gradients=True
    )
    assert isinstance(function, FunctionResults)
    assert function.functions is not None
    assert isinstance(gradient, GradientResults)
    assert gradient.gradients is None
    assert (
        "Gradient evaluation unavailable: objective 0 has 0 successful weighted "
        "realizations; minimum is 1"
    ) in caplog.messages


def test_filtered_function_fails_when_filter_selects_fewer_than_minimum(
    evaluator: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ropt.core")
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"weights": [1.0, 1.0], "realization_filters": [0, None]},
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 1 / 3},
                }
            ],
            "realizations": {"weights": [1.0, 1.0, 1.0], "realization_min_success": 2},
        }
    )
    functions = evaluator(
        [
            lambda variables, context: float(context.realization + variables[0]),
            lambda variables, context: float(context.realization + variables[0]),
        ]
    )
    (result,) = EnsembleEvaluator(context, functions).calculate(
        np.ones(1), compute_functions=True, compute_gradients=False
    )
    assert isinstance(result, FunctionResults)
    assert result.functions is None
    assert (
        "Function evaluation unavailable: objective 0 has 1 successful weighted "
        "realizations; minimum is 2"
    ) in caplog.messages


def test_filtered_gradient_requires_minimum_success_per_objective(
    evaluator: Any,
) -> None:
    def _objective(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> float:
        if context.realization == 2 and context.perturbation >= 0:
            return np.nan
        return float(context.realization + variables[0])

    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"weights": [1.0, 1.0], "realization_filters": [0, None]},
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 0.75},
                }
            ],
            "realizations": {
                "weights": [1.0, 1.0, 1.0, 1.0],
                "realization_min_success": 3,
            },
            "gradient": {
                "number_of_perturbations": 2,
                "perturbation_min_success": 1,
            },
        }
    )
    functions = evaluator([_objective, _objective])
    function, gradient = EnsembleEvaluator(context, functions).calculate(
        np.ones(1), compute_functions=True, compute_gradients=True
    )
    assert isinstance(function, FunctionResults)
    assert function.functions is not None
    assert isinstance(gradient, GradientResults)
    assert gradient.gradients is None


def _estimate(item: FunctionResults | GradientResults) -> object:
    return item.functions if isinstance(item, FunctionResults) else item.gradients


@pytest.mark.parametrize(
    ("evaluation_policy", "failing_rows", "expected"),
    [
        pytest.param(
            "speculative",
            "all",
            [("FunctionResults", True), ("GradientResults", True)],
            id="combined-batch-failing-in-the-function",
        ),
        pytest.param(
            "speculative",
            "perturbed",
            [("FunctionResults", False), ("GradientResults", True)],
            id="combined-batch-failing-in-the-gradient",
        ),
        pytest.param(
            "auto",
            "perturbed",
            [("FunctionResults", False), ("GradientResults", True)],
            id="gradient-batch",
        ),
    ],
)
def test_batch_with_a_failed_estimate_is_reported(
    evaluation_policy: str,
    failing_rows: Literal["all", "perturbed"],
    expected: list[tuple[str, bool]],
) -> None:
    # With one of the two realizations failing, the stddev aggregator has too
    # few realizations to produce a value, which stops the run.
    def _function(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> float:
        failing = context.realization == 1 and (
            failing_rows == "all" or context.perturbation >= 0
        )
        return np.nan if failing else float(np.sum(variables**2)) + context.realization

    reported: list[FunctionResults | GradientResults] = []
    result = optimize(
        {
            "variables": {"variable_count": 2, "perturbation_magnitudes": 0.01},
            "objectives": {"weights": [1.0], "realization_aggregators": [0]},
            "realization_aggregator": [{"method": "stddev"}],
            "realizations": {"weights": [1.0, 1.0], "realization_min_success": 1},
            "gradient": {"number_of_perturbations": 2},
            "optimizer": {"evaluation_policy": evaluation_policy},
        },
        np.ones(2),
        _function,
        result_callback=reported.append,
        report_gradients=True,
    )
    assert result.exit_code == ExitCode.TOO_FEW_REALIZATIONS
    assert [
        (type(item).__name__, _estimate(item) is None) for item in reported
    ] == expected


class _FailingFilter(RealizationFilter):
    def __init__(self, _: RealizationFilterConfig) -> None:
        pass

    @override
    def get_realization_weights(
        self,
        objectives: NDArray[np.float64],
        _: NDArray[np.float64] | None,
        *,
        configured_weights: NDArray[np.float64],
        objective_scales: NDArray[np.float64],
        maximize: NDArray[np.bool_],
        objective_weights: NDArray[np.float64],
        constraint_lower_bounds: NDArray[np.float64] | None,
        constraint_upper_bounds: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        raise TooFewRealizations


def test_gradient_is_not_estimated_when_the_filter_fails(evaluator: Any) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 2},
            "objectives": {"weights": [1.0], "realization_filters": [0]},
            "realization_filter": [
                _FailingFilter(RealizationFilterConfig(method="failing"))
            ],
            "realizations": {"weights": [1.0, 1.0]},
        }
    )
    squares = evaluator([lambda variables, _: float(np.sum(variables**2))])
    function, gradient = EnsembleEvaluator(context, squares).calculate(
        np.zeros(2), compute_functions=True, compute_gradients=True
    )
    assert isinstance(function, FunctionResults)
    assert isinstance(gradient, GradientResults)
    assert function.functions is None
    assert gradient.gradients is None
