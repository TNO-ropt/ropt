# ruff: file-ignore[float-equality-comparison]

from functools import partial
from typing import Any, Literal, override

import numpy as np
import pytest
from numpy.typing import NDArray

from ropt import optimize
from ropt._core import EnsembleEvaluator
from ropt._evaluation import EvaluationFunctionContext, EvaluationFunctionResult
from ropt._handlers import CallbackHandler
from ropt._running._batch_evaluator import make_batch_evaluator
from ropt.config._realization_filter_config import RealizationFilterConfig
from ropt.context import EnOptContext
from ropt.enums import EnOptEventType, ExitCode
from ropt.events import EnOptEvent
from ropt.exceptions import TooFewRealizations
from ropt.realization_filter import RealizationFilter
from ropt.realization_filter.default import (
    DefaultRealizationFilter,
    _get_cvar_weights_from_percentile,
)
from ropt.results import FunctionResults, GradientResults, Results

initial_values = 3 * [0]


@pytest.fixture(name="config")
def config_fixture() -> dict[str, Any]:
    return {
        "optimizer": {
            "max_functions": 10,
            "evaluation_policy": "speculative",
        },
        "objectives": {
            "weights": [0.75, 0.25],
        },
        "gradient": {
            "number_of_perturbations": 5,
        },
        "realizations": {
            "weights": 5 * [1.0],
            "realization_min_success": 2,  # CVaR selects 40% for separate gradients.
        },
        "variables": {
            "variable_count": 3,
            "perturbation_magnitudes": 0.01,
        },
    }


@pytest.mark.parametrize(
    ("failed", "percentile", "weights"),
    [
        ([False, False, False, False, False], 0.1, [0.0, 0.0, 0.0, 0.0, 0.1]),
        ([False, False, False, False, False], 0.2, [0.0, 0.0, 0.0, 0.0, 0.2]),
        ([False, False, False, False, False], 0.3, [0.0, 0.0, 0.0, 0.1, 0.2]),
        ([False, False, False, False, False], 0.35, [0.0, 0.0, 0.0, 0.15, 0.2]),
        ([False, False, False, False, False], 0.4, [0.0, 0.0, 0.0, 0.2, 0.2]),
        ([False, False, False, False, False], 0.9, [0.2, 0.1, 0.2, 0.2, 0.2]),
        ([False, False, False, False, False], 1.0, [0.2, 0.2, 0.2, 0.2, 0.2]),
        ([False, False, False, True, False], 0.4, [0, 0, 0.15, 0.0, 0.25]),
    ],
)
def test__get_cvar_weights_from_percentile(
    failed: list[bool], percentile: float, weights: list[float]
) -> None:
    values = np.array([3, 4, 2, 1, 0])
    estimated_weights = _get_cvar_weights_from_percentile(
        values,
        np.array(failed),
        percentile,
    )
    assert np.allclose(estimated_weights, weights)


@pytest.mark.parametrize(
    ("count", "percentile", "expected"), [(10, 0.3, 3), (6, 5 / 6, 5)]
)
def test_cvar_filter_does_not_add_a_realization_at_an_exact_boundary(
    count: int, percentile: float, expected: int
) -> None:
    weights = _get_cvar_weights_from_percentile(
        np.arange(count, dtype=np.float64), np.zeros(count, dtype=np.bool_), percentile
    )
    assert np.count_nonzero(weights) == expected


def test_cvar_filter_ranks_an_infinite_objective_worst() -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 2},
            "realizations": {"weights": 3 * [1.0]},
        }
    )
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0], "percentile": 1 / 3}
        )
    )
    weights = _weights(realization_filter, context, np.array([[1.0], [np.inf], [3.0]]))
    assert np.allclose(weights, [0.0, 1 / 3, 0.0])


def _filter_context(**objectives: Any) -> EnOptContext:
    return EnOptContext.model_validate(
        {
            "variables": {"variable_count": 2},
            "realizations": {"weights": 3 * [1.0]},
            "objectives": objectives or {"weights": [1.0]},
        }
    )


def _weights(
    realization_filter: RealizationFilter,
    context: EnOptContext,
    objectives: NDArray[np.float64],
) -> NDArray[np.float64]:
    return realization_filter.get_realization_weights(
        objectives,
        None,
        configured_weights=context.realizations.weights,
        objective_scales=context.get_objective_scales(),
        maximize=context.objectives.maximize,
        objective_weights=context.objectives.weights,
        constraint_lower_bounds=None,
        constraint_upper_bounds=None,
    )


def test_cvar_filter_ranks_a_maximized_objective_the_other_way() -> None:
    values = np.array([[1.0], [2.0], [3.0]])
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0], "percentile": 1 / 3}
        )
    )

    minimized = _weights(realization_filter, _filter_context(weights=[1.0]), values)
    # CVaR keeps the worst, which for a minimized objective is the largest.
    assert np.allclose(minimized, [0.0, 0.0, 1 / 3])

    maximized = _weights(
        realization_filter, _filter_context(weights=[1.0], maximize=True), values
    )
    assert np.allclose(maximized, [1 / 3, 0.0, 0.0])


def test_cvar_filter_takes_the_direction_of_the_objective_it_sorts_by() -> None:
    # Two objectives with different directions, ranking by the maximized one.
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [1], "percentile": 1 / 3}
        )
    )
    weights = _weights(
        realization_filter,
        _filter_context(weights=[0.25, 0.75], maximize=[False, True]),
        np.array([[9.0, 1.0], [9.0, 2.0], [9.0, 3.0]]),
    )
    # The direction of objective 1, not of objective 0, decides the ranking, so
    # the worst realization is the one with the smallest value.
    assert np.allclose(weights, [1 / 3, 0.0, 0.0])


def test_cvar_filter_applies_direction_before_the_weighted_sum() -> None:
    # Two objectives pulling in opposite directions, both in the sum. Applying
    # one sign to the combined value could not express this.
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0, 1], "percentile": 1 / 3}
        )
    )
    weights = _weights(
        realization_filter,
        _filter_context(weights=[0.5, 0.5], maximize=[False, True]),
        np.array([[1.0, 1.0], [2.0, 5.0], [3.0, 2.0]]),
    )
    # Ranks are 0.5 * f0 - 0.5 * f1: 0.0, -1.5 and 0.5, so realization 2 is the
    # worst. Flipping the combined sum instead would rank 1.0, 3.5 and 2.5, and
    # pick realization 1.
    assert np.allclose(weights, [0.0, 0.0, 1 / 3])


def test_cvar_filter_applies_the_objective_scales_before_the_weighted_sum() -> None:
    # Two objectives of very different magnitude, both in the sum. The scales
    # decide which realization ranks worst.
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0, 1], "percentile": 1 / 3}
        )
    )
    weights = _weights(
        realization_filter,
        _filter_context(weights=[0.5, 0.5], scales=[1.0, 10.0]),
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 8.0]]),
    )
    # Ranks are 0.5 * f0 + 0.05 * f1: 0.0, 0.5 and 0.4, so realization 1 is the
    # worst. Ranking the unscaled values would give 0.0, 0.5 and 4.0, and pick
    # realization 2.
    assert np.allclose(weights, [0.0, 1 / 3, 0.0])


def _constraint_weights(
    constraints: NDArray[np.float64],
    lower_bounds: list[float],
    upper_bounds: list[float],
    sort: int = 0,
) -> NDArray[np.float64]:
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-constraint", options={"sort": sort, "percentile": 1 / 3}
        )
    )
    return realization_filter.get_realization_weights(
        np.zeros((constraints.shape[0], 1)),
        constraints,
        configured_weights=np.ones(constraints.shape[0]),
        objective_scales=np.array([1.0]),
        maximize=np.array([False]),
        objective_weights=np.array([1.0]),
        constraint_lower_bounds=np.array(lower_bounds),
        constraint_upper_bounds=np.array(upper_bounds),
    )


def test_cvar_filter_ranks_an_upper_bounded_constraint_by_its_largest_values() -> None:
    weights = _constraint_weights(np.array([[1.0], [2.0], [3.0]]), [-np.inf], [1.5])
    assert np.allclose(weights, [0.0, 0.0, 1 / 3])


def test_cvar_filter_ranks_a_lower_bounded_constraint_by_its_smallest_values() -> None:
    weights = _constraint_weights(np.array([[1.0], [2.0], [3.0]]), [2.5], [np.inf])
    # Violations are 1.5, 0.5 and -0.5: realization 0 is the most violated.
    # Ranking by value alone would pick realization 2, the only feasible one.
    assert np.allclose(weights, [1 / 3, 0.0, 0.0])


def test_cvar_filter_ranks_an_equality_constraint_by_distance_to_the_bound() -> None:
    weights = _constraint_weights(np.array([[-5.0], [1.0], [3.0]]), [1.0], [1.0])
    # Realization 0 is furthest from the bound, on the low side.
    assert np.allclose(weights, [1 / 3, 0.0, 0.0])


def test_cvar_filter_detects_failures_in_the_constraint_it_sorts_by() -> None:
    weights = _constraint_weights(
        np.array([[np.nan, 5.0], [1.0, 1.0], [1.0, 2.0]]),
        [-np.inf, -np.inf],
        [0.0, 0.0],
        sort=1,
    )
    # Realization 0 violates constraint 1 the most, and takes part in the
    # ranking although its other constraint failed.
    assert np.allclose(weights, [1 / 3, 0.0, 0.0])


def _objective_function(
    variables: NDArray[np.float64],
    context: EvaluationFunctionContext,
    target: NDArray[np.float64],
) -> float:
    diff: NDArray[np.float64] = variables - target
    # Make sure that some realizations yield a different result:
    if context.realization % 2 == 0:
        diff += 1.0
    result = np.sum(diff**2)
    # Make sure the other realizations have a worse result:
    if context.realization % 2 == 1:
        result += 10.0
    return result


def _constraint_function(
    variables: NDArray[np.float64], context: EvaluationFunctionContext
) -> float:
    # Track how often this function is called.
    result = variables[0] + variables[2]
    # Break some realizations, same as in the distance function:
    if context.realization % 2 == 0:
        result = variables[0] + variables[2] - 10.0
    return float(result)


def _track_results(event: EnOptEvent, result_list: list[Results]) -> None:
    result_list.extend(event.results or ())


@pytest.mark.parametrize("evaluation_policy", ["separate", "speculative"])
def test_cvar_filter_on_objectives(
    config: Any,
    eval_func: Any,
    evaluation_policy: Literal["speculative", "separate", "auto"],
) -> None:
    objective_functions = [
        partial(_objective_function, target=np.array([0.5, 0.5, 0.5])),
        partial(_objective_function, target=np.array([-1.5, -1.5, 0.5])),
    ]

    config["optimizer"]["evaluation_policy"] = evaluation_policy

    opt_result = optimize(config, initial_values, eval_func(objective_functions))
    assert opt_result.results is not None
    assert not np.allclose(opt_result.results.variables, [0.0, 0.0, 0.5], atol=0.02)

    config["realization_filter"] = [
        {
            "method": "cvar-objective",
            "options": {
                "sort": [0],
                "percentile": 0.4,
            },
        },
    ]
    config["objectives"]["realization_filters"] = [0, 0]
    result_list: list[Results] = []

    opt_result = optimize(
        config,
        initial_values,
        eval_func(objective_functions),
        handlers=[
            CallbackHandler(
                event_types={EnOptEventType.FINISHED_EVALUATION},
                callback=partial(_track_results, result_list=result_list),
            )
        ],
    )
    assert opt_result.results is not None
    assert np.allclose(opt_result.results.variables, [0.0, 0.0, 0.5], atol=0.02)
    for result in result_list:
        assert result is not None
        if isinstance(result, FunctionResults):
            assert result.realizations is not None
            assert result.realizations.objective_weights is not None
            filtered = result.realizations.objective_weights[:, 0] == 0.0
        if isinstance(result, GradientResults):
            if evaluation_policy == "separate":
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] == 0.0
                )
            else:
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] != 0.0
                )


@pytest.mark.parametrize("evaluation_policy", ["separate", "speculative"])
def test_cvar_filter_on_objectives_with_constraints(
    config: Any,
    eval_func: Any,
    evaluation_policy: Literal["speculative", "separate", "auto"],
) -> None:
    objective_functions = [
        partial(_objective_function, target=np.array([0.5, 0.5, 0.5])),
        partial(_objective_function, target=np.array([-1.5, -1.5, 0.5])),
    ]
    constraint_functions = [
        partial(_constraint_function),
    ]

    config["optimizer"]["evaluation_policy"] = evaluation_policy

    config["nonlinear_constraints"] = {
        "lower_bounds": -np.inf,
        "upper_bounds": 0.4,
    }
    config["realization_filter"] = [
        {
            "method": "cvar-objective",
            "options": {
                "sort": [0],
                "percentile": 0.4,
            },
        },
    ]
    config["objectives"]["realization_filters"] = [0, 0]
    config["nonlinear_constraints"]["realization_filters"] = [0]
    result_list: list[Results] = []
    opt_result = optimize(
        config,
        initial_values,
        eval_func(objective_functions, constraint_functions),
        handlers=[
            CallbackHandler(
                event_types={EnOptEventType.FINISHED_EVALUATION},
                callback=partial(_track_results, result_list=result_list),
            )
        ],
    )
    assert opt_result.results is not None
    assert np.allclose(opt_result.results.variables, [-0.05, 0.0, 0.45], atol=0.02)
    for result in result_list:
        assert result is not None
        if isinstance(result, FunctionResults):
            assert result.realizations is not None
            assert result.realizations.objective_weights is not None
            filtered = result.realizations.objective_weights[:, 0] == 0.0
        if isinstance(result, GradientResults):
            assert result.evaluations.perturbed_constraints is not None
            if evaluation_policy == "separate":
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] == 0.0
                )
                assert np.all(
                    result.evaluations.perturbed_constraints[filtered, ...] == 0.0
                )
            else:
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] != 0.0
                )
                assert np.all(
                    result.evaluations.perturbed_constraints[filtered, ...] != 0.0
                )


@pytest.mark.parametrize("evaluation_policy", ["separate", "speculative"])
def test_cvar_filter_on_constraints(
    config: Any,
    eval_func: Any,
    evaluation_policy: Literal["speculative", "separate", "auto"],
) -> None:
    objective_functions = [
        partial(_objective_function, target=np.array([0.5, 0.5, 0.5])),
        partial(_objective_function, target=np.array([-1.5, -1.5, 0.5])),
    ]
    constraint_functions = [
        partial(_constraint_function),
    ]

    config["optimizer"]["evaluation_policy"] = evaluation_policy

    config["nonlinear_constraints"] = {
        "lower_bounds": -np.inf,
        "upper_bounds": 0.4,
    }
    config["realization_filter"] = [
        {
            "method": "cvar-constraint",
            "options": {
                "sort": 0,
                "percentile": 0.4,
            },
        },
    ]
    config["objectives"]["realization_filters"] = [0, 0]
    config["nonlinear_constraints"]["realization_filters"] = [0]
    result_list: list[Results] = []
    opt_result = optimize(
        config,
        initial_values,
        eval_func(objective_functions, constraint_functions),
        handlers=[
            CallbackHandler(
                event_types={EnOptEventType.FINISHED_EVALUATION},
                callback=partial(_track_results, result_list=result_list),
            )
        ],
    )
    assert opt_result.results is not None
    assert np.allclose(opt_result.results.variables, [-0.05, 0.0, 0.45], atol=0.02)
    for result in result_list:
        assert result is not None
        if isinstance(result, FunctionResults):
            assert result.realizations is not None
            assert result.realizations.objective_weights is not None
            filtered = result.realizations.objective_weights[:, 0] == 0.0
        if isinstance(result, GradientResults):
            assert result.evaluations.perturbed_constraints is not None
            if evaluation_policy == "separate":
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] == 0.0
                )
                assert np.all(
                    result.evaluations.perturbed_constraints[filtered, ...] == 0.0
                )
            else:
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] != 0.0
                )
                assert np.all(
                    result.evaluations.perturbed_constraints[filtered, ...] != 0.0
                )


@pytest.mark.parametrize("evaluation_policy", ["separate", "speculative"])
def test_cvar_filter_mixed(
    config: Any,
    eval_func: Any,
    evaluation_policy: Literal["speculative", "separate", "auto"],
) -> None:
    objective_functions = [
        partial(_objective_function, target=np.array([0.5, 0.5, 0.5])),
        partial(_objective_function, target=np.array([-1.5, -1.5, 0.5])),
        partial(_objective_function, target=np.array([0.5, 0.5, 0.5])),
        partial(_objective_function, target=np.array([-1.5, -1.5, 0.5])),
    ]

    config["optimizer"]["evaluation_policy"] = evaluation_policy
    config["objectives"]["weights"] = [0.75, 0.25, 0.75, 0.25]

    objective_values: list[NDArray[np.float64]] = []

    def _add_objective(event: EnOptEvent) -> None:
        for item in event.results or ():
            if isinstance(item, FunctionResults):
                assert item.scaled.functions is not None
                assert item.target_objective is not None
                objective_values.append(item.target_objective)
        _track_results(event, result_list=result_list)

    # Apply the filtering to all objectives, giving the expected result.
    config["realization_filter"] = [
        {
            "method": "cvar-objective",
            "options": {
                "sort": [0],
                "percentile": 0.4,
            },
        },
    ]
    config["objectives"]["realization_filters"] = [0, 0, 0, 0]

    result_list: list[Results] = []
    opt_result = optimize(
        config,
        initial_values,
        eval_func(objective_functions),
        handlers=[
            CallbackHandler(
                event_types={EnOptEventType.FINISHED_EVALUATION},
                callback=_add_objective,
            )
        ],
    )
    assert opt_result.results is not None
    assert np.allclose(opt_result.results.variables, [0.0, 0.0, 0.5], atol=0.02)
    for result in result_list:
        assert result is not None
        if isinstance(result, FunctionResults):
            assert result.realizations is not None
            assert result.realizations.objective_weights is not None
            filtered = result.realizations.objective_weights[:, 0] == 0.0
        if isinstance(result, GradientResults):
            if evaluation_policy == "separate":
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] == 0.0
                )
            else:
                assert np.all(
                    result.evaluations.perturbed_objectives[filtered, ...] != 0.0
                )

    # Apply filtering only to the first two, giving a wrong result.
    config["realization_filter"] = [
        {
            "method": "cvar-objective",
            "options": {
                "sort": [0],
                "percentile": 0.4,
            },
        },
    ]
    config["objectives"]["realization_filters"] = [0, 0, None, None]

    result_list = []
    opt_result = optimize(
        config,
        initial_values,
        eval_func(objective_functions),
        handlers=[
            CallbackHandler(
                event_types={EnOptEventType.FINISHED_EVALUATION},
                callback=_add_objective,
            )
        ],
    )
    assert opt_result.results is not None
    assert not np.allclose(opt_result.results.variables, [0.0, 0.0, 0.5], atol=0.02)
    for result in result_list:
        assert result is not None
        if isinstance(result, FunctionResults):
            assert result.realizations is not None
            assert result.realizations.objective_weights is not None
            filtered = result.realizations.objective_weights[:, 0] == 0.0

    # The first objective values should differ.
    assert objective_values[0] != objective_values[1]


@pytest.mark.parametrize("filtered_functions", ["objectives", "constraints"])
def test_mixed_filters_preserve_unfiltered_realization_weights(
    filtered_functions: str,
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {
                "weights": [1.0, 3.0],
                "realization_min_success": 1,
            },
            "objectives": {
                "weights": [0.5, 0.5],
                "realization_filters": (
                    [0, None] if filtered_functions == "objectives" else [None, None]
                ),
            },
            "nonlinear_constraints": {
                "lower_bounds": [-np.inf, -np.inf],
                "upper_bounds": [1.0, 1.0],
                "realization_filters": (
                    [0, None] if filtered_functions == "constraints" else [None, None]
                ),
            },
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 0.5},
                }
            ],
        }
    )

    def evaluate(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> EvaluationFunctionResult:
        value = context.realization * variables[0]
        return EvaluationFunctionResult(
            objectives=np.full(2, 100.0 * value), constraints=np.full(2, value)
        )

    ensemble = EnsembleEvaluator(
        context,
        make_batch_evaluator(function=evaluate, objective_count=2, constraint_count=2),
    )
    functions, gradients = ensemble.calculate(
        np.ones(1), compute_functions=True, compute_gradients=True
    )
    assert isinstance(functions, FunctionResults)
    assert isinstance(gradients, GradientResults)
    assert functions.functions is not None
    assert functions.functions.constraints is not None
    assert gradients.gradients is not None
    assert gradients.gradients.constraints is not None
    expected_objectives = (
        [100.0, 75.0] if filtered_functions == "objectives" else [75.0, 75.0]
    )
    expected_constraints = (
        [1.0, 0.75] if filtered_functions == "constraints" else [0.75, 0.75]
    )
    np.testing.assert_allclose(functions.functions.objectives, expected_objectives)
    np.testing.assert_allclose(functions.functions.constraints, expected_constraints)
    np.testing.assert_allclose(
        gradients.gradients.objectives, np.array(expected_objectives)[:, np.newaxis]
    )
    np.testing.assert_allclose(
        gradients.gradients.constraints, np.array(expected_constraints)[:, np.newaxis]
    )


@pytest.mark.parametrize("method", ["cvar-objective", "cvar-constraint"])
@pytest.mark.parametrize(
    ("values", "percentile", "expected"),
    [
        ([10.0, 0.0, 12.0], 1.0, 11.0),
        ([-10.0, 0.0, -12.0], 1 / 3, -10.0),
    ],
)
def test_cvar_filter_excludes_unevaluated_realizations(
    method: str, values: list[float], percentile: float, expected: float
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {
                "weights": [1.0, 0.0, 1.0],
                "realization_min_success": 1,
            },
            "objectives": {"realization_filters": [0]},
            "nonlinear_constraints": {
                "lower_bounds": [-np.inf],
                "upper_bounds": [0.0],
                "realization_filters": [0],
            },
            "realization_filter": [
                {
                    "method": method,
                    "options": {
                        "sort": [0] if method == "cvar-objective" else 0,
                        "percentile": percentile,
                    },
                }
            ],
        }
    )

    def evaluate(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> EvaluationFunctionResult:
        assert context.realization != 1
        value = values[context.realization] + variables[0]
        return EvaluationFunctionResult(
            objectives=np.array([value]), constraints=np.array([value])
        )

    ensemble = EnsembleEvaluator(
        context,
        make_batch_evaluator(function=evaluate, objective_count=1, constraint_count=1),
    )
    (result,) = ensemble.calculate(
        np.zeros(1), compute_functions=True, compute_gradients=False
    )
    assert isinstance(result, FunctionResults)
    assert result.functions is not None
    assert result.functions.constraints is not None
    np.testing.assert_allclose(result.functions.objectives, [expected])
    np.testing.assert_allclose(result.functions.constraints, [expected])
    assert result.realizations.objective_weights is not None
    assert result.realizations.constraint_weights is not None
    np.testing.assert_array_equal(result.realizations.objective_weights[1], 0.0)
    np.testing.assert_array_equal(result.realizations.constraint_weights[1], 0.0)


class CustomRealizationFilter(RealizationFilter):
    def __init__(self, _: RealizationFilterConfig) -> None:  # D107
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
        return np.where(configured_weights == 0.0, 0.0, 1.0)


def test_custom_realization_filter(
    config: Any, eval_func: Any, test_functions: Any
) -> None:
    config["objectives"]["realization_filters"] = 0
    config["realization_filter"] = [
        CustomRealizationFilter(RealizationFilterConfig(method="custom"))
    ]
    opt_result = optimize(config, initial_values, eval_func(test_functions))
    assert opt_result.results is not None
    assert np.allclose(opt_result.results.variables, [0.0, 0.0, 0.5], atol=0.02)


class _ScaleRecordingFilter(RealizationFilter):
    def __init__(self, _: RealizationFilterConfig) -> None:  # D107
        self.received: list[NDArray[np.float64]] = []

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
        self.received.append(objective_scales)
        return np.where(configured_weights == 0.0, 0.0, 1.0)


def test_filter_receives_the_configured_objective_scales(
    config: Any, eval_func: Any, test_functions: Any
) -> None:
    realization_filter = _ScaleRecordingFilter(RealizationFilterConfig(method="custom"))
    config["objectives"]["scales"] = [2.0, 4.0]
    config["objectives"]["realization_filters"] = 0
    config["realization_filter"] = [realization_filter]
    optimize(config, initial_values, eval_func(test_functions))
    assert realization_filter.received
    assert all(
        np.allclose(scales, [2.0, 4.0]) for scales in realization_filter.received
    )


@pytest.mark.parametrize("evaluation_policy", ["separate", "speculative"])
def test_run_with_a_cvar_filter_ends_with_too_few_realizations_when_all_failed(
    config: Any,
    eval_func: Any,
    evaluation_policy: Literal["speculative", "separate", "auto"],
) -> None:
    config["optimizer"]["evaluation_policy"] = evaluation_policy
    config["realization_filter"] = [
        {"method": "cvar-objective", "options": {"sort": [0], "percentile": 0.4}}
    ]
    config["objectives"]["realization_filters"] = [0, 0]
    failing = [lambda _0, _1: np.nan, lambda _0, _1: np.nan]
    result = optimize(config, initial_values, eval_func(failing))
    assert result.exit_code == ExitCode.TOO_FEW_REALIZATIONS


def test_realization_filter_is_skipped_when_every_realization_failed(
    evaluator: Any,
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {"weights": [1.0, 1.0, 0.0], "realization_min_success": 0},
            "objectives": {"weights": [1.0], "realization_filters": [0]},
            "realization_filter": [
                {
                    "method": "cvar-objective",
                    "options": {"sort": [0], "percentile": 0.5},
                }
            ],
        }
    )
    ensemble = EnsembleEvaluator(context, evaluator([lambda _0, _1: np.nan]))
    (results,) = ensemble.calculate(
        np.zeros(1), compute_functions=True, compute_gradients=False
    )
    assert isinstance(results, FunctionResults)
    assert results.realizations.objective_weights is None
    # The same NaN as without a filter, since realization_min_success is zero.
    assert results.target_objective is not None
    assert np.isnan(results.target_objective)


def test_cvar_filter_raises_too_few_realizations_when_all_failed() -> None:
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0], "percentile": 1 / 3}
        )
    )
    with pytest.raises(TooFewRealizations):
        _weights(realization_filter, _filter_context(), np.full((3, 1), np.nan))


def test_cvar_filter_raises_when_only_zero_weight_realizations_succeeded() -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "realizations": {"weights": [0.0, 0.0, 1.0]},
        }
    )
    realization_filter = DefaultRealizationFilter(
        RealizationFilterConfig(
            method="cvar-objective", options={"sort": [0], "percentile": 1.0}
        )
    )
    with pytest.raises(TooFewRealizations):
        _weights(realization_filter, context, np.array([[0.0], [0.0], [np.nan]]))
