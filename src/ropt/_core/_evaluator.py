from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.random import default_rng

from ropt._logging import get_logger
from ropt._scaling import scale, unscale_value
from ropt._utils import apply_direction
from ropt.exceptions import TooFewRealizations
from ropt.results import (
    ConstraintInfo,
    FunctionEvaluations,
    FunctionResults,
    Functions,
    GradientEvaluations,
    GradientResults,
    Gradients,
    Realizations,
    Results,
    ScaledFunctionResults,
    ScaledGradientResults,
)

from ._gradient import _GradientData, _StochasticGradient
from ._initial_values import _InitialValueFiller
from ._results import (
    _FunctionEvaluatorResults,
    _get_function_and_gradient_results,
    _get_function_results,
    _get_gradient_results,
    _get_realizations_to_evaluate,
    _GradientEvaluatorResults,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ropt._evaluation import BatchEvaluator
    from ropt.context import EnOptContext
    from ropt.realization_aggregator import RealizationAggregator
    from ropt.realization_filter import RealizationFilter


_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _GradientCalculation:
    scaled_aggregates: Gradients | None
    target_gradient: NDArray[np.float64] | None
    estimates: Gradients | None
    scaled_estimates: Gradients | None


SignalStartCallback = Callable[[], dict[str, Any]]
"""Called before each evaluated batch; returns the metadata for that batch."""

SignalFinishedCallback = Callable[[tuple[Results, ...]], None]
"""Called with the results after each evaluated batch.

Cached results are not evaluated, so neither callback runs for them.
"""


class EnsembleEvaluator:
    """Construct functions and gradients from an ensemble of functions.

    Uses the settings in an [`EnOptContext`][ropt.context.EnOptContext] to turn
    the raw values from an evaluator callable, usually built by
    [`make_batch_evaluator`][ropt._running._batch_evaluator.make_batch_evaluator], into function and
    gradient estimates.
    """

    def __init__(  # ruff: ignore[too-many-parameters]
        self,
        context: EnOptContext,
        evaluator: BatchEvaluator,
        *,
        f0: FunctionResults | None = None,
        g0: GradientResults | None = None,
        signal_start: SignalStartCallback | None = None,
        signal_finished: SignalFinishedCallback | None = None,
    ) -> None:
        """Initialize the EnsembleEvaluator.

        Args:
            context:           The optimization context object.
            evaluator:         The callable for evaluating individual functions.
            f0:                Optional function results at the initial variables.
            g0:                Optional gradient results at the initial variables.
            signal_start:      Optional callback, invoked before each evaluation.
            signal_finished:   Optional callback, invoked after each evaluation.

        Raises:
            ValueError: If `f0` or `g0` does not fit the configuration.
        """  # ruff: ignore[extraneous-docstring-exception]
        self._context = context
        self._signal_start_callback = signal_start
        self._signal_finished_callback = signal_finished
        self._gradient = _StochasticGradient(context.gradient)
        self._gradient.init(context)
        self._initial_values = (
            None
            if f0 is None and g0 is None
            else _InitialValueFiller(
                context,
                evaluator,
                f0,
                g0,
            )
        )
        self._evaluator = (
            evaluator if self._initial_values is None else self._initial_values
        )
        self._realization_filters: tuple[RealizationFilter, ...] = (
            context.realization_filter
        )
        self._realization_aggregators = self._init_realization_aggregators()
        self._init_samplers()
        self._cached_results: FunctionResults | None = None

    def calculate(
        self,
        variables: NDArray[np.float64],
        *,
        compute_functions: bool,
        compute_gradients: bool,
    ) -> tuple[Results, ...]:
        """Evaluate the given variable vectors.

        This method calculates functions, gradients, or both, based on the
        provided variable vectors and the specified flags.

        The `variables` argument can be a single vector or a matrix where each
        row is a variable vector.

        This method returns a tuple of [`Results`][ropt.results.Results]
        objects, which can be the result of function evaluations
        ([`FunctionResults`][ropt.results.FunctionResults]), gradient
        evaluations ([`GradientResults`][ropt.results.GradientResults]), or
        both, depending on the specified flags.

        Args:
            variables:         The variable vectors to evaluate.
            compute_functions: Whether to calculate functions.
            compute_gradients: Whether to calculate gradients.

        Returns:
            The results for function evaluations and/or gradient evaluations.
        """
        assert compute_functions or compute_gradients

        # Invalidate the cached results if not usable:
        if self._cached_results is not None and not np.array_equal(
            self._cached_results.scaled.variables, variables
        ):
            self._cached_results = None

        # Only functions:
        if compute_functions and not compute_gradients:
            if self._cached_results is not None:
                _logger.debug("Function evaluation: returning cached results")
                return (self._cached_results,)
            functions = self._calculate_functions(variables)
            # Gradient-based methods are currently not parallelized, and there is
            # only one function result. That function may be needed in a gradient
            # calculation, so it is cached here:
            self._cached_results = functions[0]
            return functions

        # Parallel evaluation is not supported for gradient-based optimizers:
        assert variables.ndim == 1

        # Only a gradient, and there is a cached function value:
        if (
            compute_gradients
            and not compute_functions
            and self._cached_results is not None
        ):
            _logger.debug("Gradient evaluation: using cached function results")
            return self._calculate_gradients(
                variables, self._context.variables.mask, self._cached_results
            )

        # A function + gradient, or a gradient without cached function. The
        # function is returned either way: it was computed, so it is reported.
        function_results, gradient_results = self._calculate_both(
            variables, self._context.variables.mask
        )
        self._cached_results = function_results
        return function_results, gradient_results

    def _signal_start(self) -> dict[str, Any]:
        if self._signal_start_callback is None:
            return {}
        return self._signal_start_callback()

    def _signal_finished(
        self, results: tuple[Results, ...], metadata: dict[str, Any]
    ) -> None:
        for result in results:
            result.metadata = deepcopy(metadata)
        if self._signal_finished_callback is not None:
            self._signal_finished_callback(results)

    def _calculate_functions(
        self, variables: NDArray[np.float64]
    ) -> tuple[FunctionResults, ...]:
        if variables.ndim == 1:
            variables = variables[np.newaxis, :]
        realizations_to_evaluate = _get_realizations_to_evaluate(self._context)
        metadata = self._signal_start()
        results = tuple(
            self._calculate_one_set_of_functions(
                idx, f_eval_results, variables[idx, :], realizations_to_evaluate
            )
            for idx, f_eval_results in _get_function_results(
                self._context,
                self._evaluator,
                variables,
                realizations_to_evaluate,
                deepcopy(metadata),
            )
        )
        self._signal_finished(results, metadata)
        return results

    def _calculate_one_set_of_functions(
        self,
        function_id: int,
        f_eval_results: _FunctionEvaluatorResults,
        variables: NDArray[np.float64],
        realizations_to_evaluate: NDArray[np.bool_],
    ) -> FunctionResults:
        failed_realizations = _get_failed_function_realizations(
            f_eval_results.objectives
        )
        failed_realizations |= ~realizations_to_evaluate
        successful_realizations = int(np.count_nonzero(~failed_realizations))
        _logger.info(
            "Function evaluation: %d/%d realizations succeeded",
            successful_realizations,
            int(np.count_nonzero(realizations_to_evaluate)),
        )
        minimum_success = self._context.realizations.realization_min_success
        assert minimum_success is not None
        if successful_realizations < minimum_success:
            _logger.info(
                "Function evaluation unavailable: %d successful realizations; "
                "minimum is %d",
                successful_realizations,
                minimum_success,
            )
        objective_weights: NDArray[np.float64] | None = None
        constraint_weights: NDArray[np.float64] | None = None
        scaled_functions: Functions | None = None
        target_objective: NDArray[np.float64] | None = None
        try:
            if successful_realizations > 0:
                objective_weights, constraint_weights = (
                    self._calculate_filtered_realization_weights(f_eval_results)
                )
            if successful_realizations >= minimum_success:
                scaled_functions, target_objective = self._compute_functions(
                    f_eval_results.objectives,
                    f_eval_results.constraints,
                    objective_weights,
                    constraint_weights,
                    failed_realizations,
                )
        except TooFewRealizations as error:
            # A filter or aggregator could not produce a value; record this
            # evaluation as failed, so that it is still reported and the batch
            # continues with the others.
            _logger.info(
                "Function evaluation unavailable: %s",
                str(error)
                or "a realization filter or aggregator could not produce a value",
            )
            scaled_functions = None
            target_objective = None

        scaled_constraint_info = ConstraintInfo.create(
            self._context,
            variables,
            scaled_functions.constraints if scaled_functions is not None else None,
        )

        return FunctionResults(
            batch_id=f_eval_results.batch_id,
            function_id=function_id,
            metadata={},
            names=self._context.names,
            variables=self._unscale_variables(variables),
            evaluations=FunctionEvaluations.create(
                objectives=f_eval_results.objectives,
                constraints=f_eval_results.constraints,
                metadata=f_eval_results.metadata,
            ),
            realizations=Realizations(
                evaluated_realizations=realizations_to_evaluate,
                objective_weights=objective_weights,
                constraint_weights=constraint_weights,
            ),
            functions=self._unscale_functions(scaled_functions),
            target_objective=target_objective,
            scaled=ScaledFunctionResults(
                variables=variables,
                functions=scaled_functions,
                constraint_info=scaled_constraint_info,
            ),
            constraint_info=self._unscale_constraint_info(scaled_constraint_info),
        )

    def _calculate_gradients(
        self,
        variables: NDArray[np.float64],
        mask: NDArray[np.bool_] | None,
        cached_function: FunctionResults,
    ) -> tuple[GradientResults]:
        metadata = self._signal_start()
        perturbed_variables = self._perturbed_variables(variables)

        # No functions are computed in this case, instead they must have been
        # computed in a previous run, with the results stored in the
        # cached_function argument. In that case, we can skip any realizations
        # that have a weight equal to zero, we we pull those from the cached
        # results.
        assert cached_function.realizations is not None
        objective_weights = cached_function.realizations.objective_weights
        constraint_weights = cached_function.realizations.constraint_weights
        realizations_to_evaluate = _get_realizations_to_evaluate(
            self._context,
            objective_weights=objective_weights,
            constraint_weights=constraint_weights,
        )
        g_eval_results = _get_gradient_results(
            self._context,
            self._evaluator,
            perturbed_variables,
            realizations_to_evaluate,
            deepcopy(metadata),
        )
        results = (
            self._calculate_one_gradient(
                variables=variables,
                mask=mask,
                perturbed_variables=perturbed_variables,
                g_eval_results=g_eval_results,
                function_results=cached_function,
                realizations_to_evaluate=realizations_to_evaluate,
            ),
        )
        self._signal_finished(results, metadata)
        return results

    def _calculate_one_gradient(  # ruff: ignore[too-many-parameters]
        self,
        *,
        variables: NDArray[np.float64],
        mask: NDArray[np.bool_] | None,
        perturbed_variables: NDArray[np.float64],
        g_eval_results: _GradientEvaluatorResults,
        function_results: FunctionResults,
        realizations_to_evaluate: NDArray[np.bool_],
    ) -> GradientResults:
        objective_weights = function_results.realizations.objective_weights
        constraint_weights = function_results.realizations.constraint_weights
        evaluations = function_results.evaluations
        data = _GradientData(
            variables=variables if mask is None else variables[mask],
            functions=_join_functions(evaluations.objectives, evaluations.constraints),
            perturbed_variables=(
                perturbed_variables if mask is None else perturbed_variables[..., mask]
            ),
            perturbed_functions=_join_functions(
                g_eval_results.perturbed_objectives,
                g_eval_results.perturbed_constraints,
            ),
        )

        failed_realizations = self._gradient.failed_realizations(data)
        failed_realizations |= ~realizations_to_evaluate
        successful_realizations = int(np.count_nonzero(~failed_realizations))
        _logger.info(
            "Gradient evaluation: %d/%d realizations succeeded",
            successful_realizations,
            int(np.count_nonzero(realizations_to_evaluate)),
        )
        minimum_success = self._context.realizations.realization_min_success
        assert minimum_success is not None
        if successful_realizations < minimum_success:
            _logger.info(
                "Gradient evaluation unavailable: %d successful realizations; "
                "minimum is %d",
                successful_realizations,
                minimum_success,
            )
        calculation = _GradientCalculation(
            scaled_aggregates=None,
            target_gradient=None,
            estimates=None,
            scaled_estimates=None,
        )
        # A failed function evaluation may lack the weights its gradient needs.
        if (
            function_results.functions is not None
            and successful_realizations >= minimum_success
        ):
            # Some realization aggregators cannot aggregate too few realizations.
            try:
                calculation = self._compute_gradients(
                    data,
                    mask,
                    objective_weights=objective_weights,
                    constraint_weights=constraint_weights,
                    failed_realizations=failed_realizations,
                )
            except TooFewRealizations as error:
                _logger.info(
                    "Gradient evaluation unavailable: %s",
                    str(error)
                    or ("a realization filter or aggregator could not produce a value"),
                )

        return GradientResults(
            batch_id=g_eval_results.batch_id,
            source_key=(function_results.batch_id, function_results.function_id),
            metadata={},
            names=self._context.names,
            variables=self._unscale_variables(variables),
            perturbed_variables=self._unscale_variables(perturbed_variables),
            evaluations=GradientEvaluations.create(
                perturbed_objectives=g_eval_results.perturbed_objectives,
                perturbed_constraints=g_eval_results.perturbed_constraints,
                metadata=g_eval_results.metadata,
            ),
            realizations=Realizations(
                evaluated_realizations=realizations_to_evaluate,
                objective_weights=objective_weights,
                constraint_weights=constraint_weights,
            ),
            gradients=self._unscale_gradients(calculation.scaled_aggregates),
            target_gradient=calculation.target_gradient,
            scaled=ScaledGradientResults(
                variables=variables,
                perturbed_variables=perturbed_variables,
                gradients=calculation.scaled_aggregates,
            ),
        )

    def _perturbed_variables(
        self, variables: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        perturbed_variables = self._gradient.perturbed_variables(variables)
        if self._initial_values is None:
            return perturbed_variables
        return self._initial_values.apply_to_perturbations(
            variables, perturbed_variables
        )

    def _calculate_both(
        self,
        variables: NDArray[np.float64],
        mask: NDArray[np.bool_] | None,
    ) -> tuple[FunctionResults, GradientResults]:
        metadata = self._signal_start()
        perturbed_variables = self._perturbed_variables(variables)
        realizations_to_evaluate = _get_realizations_to_evaluate(self._context)
        f_eval_results, g_eval_results = _get_function_and_gradient_results(
            self._context,
            self._evaluator,
            variables,
            perturbed_variables,
            realizations_to_evaluate,
            deepcopy(metadata),
        )
        function_results = self._calculate_one_set_of_functions(
            0, f_eval_results, variables, realizations_to_evaluate
        )
        gradient_results = self._calculate_one_gradient(
            variables=variables,
            mask=mask,
            perturbed_variables=perturbed_variables,
            g_eval_results=g_eval_results,
            function_results=function_results,
            realizations_to_evaluate=realizations_to_evaluate,
        )

        self._signal_finished((function_results, gradient_results), metadata)
        return function_results, gradient_results

    def _unscale_variables(self, variables: NDArray[np.float64]) -> NDArray[np.float64]:
        return unscale_value(
            variables,
            self._context.variables.scales,
            self._context.variables.offsets,
        )

    def _unscale_functions(self, scaled: Functions | None) -> Functions | None:
        return None if scaled is None else Functions.from_scaled(self._context, scaled)

    def _unscale_gradients(self, scaled: Gradients | None) -> Gradients | None:
        return None if scaled is None else Gradients.from_scaled(self._context, scaled)

    def _unscale_constraint_info(
        self, scaled: ConstraintInfo | None
    ) -> ConstraintInfo | None:
        return (
            None
            if scaled is None
            else ConstraintInfo.from_scaled(self._context, scaled)
        )

    def _compute_functions(
        self,
        objectives: NDArray[np.float64],
        constraints: NDArray[np.float64] | None,
        objective_weights: NDArray[np.float64] | None,
        constraint_weights: NDArray[np.float64] | None,
        failed_realizations: NDArray[np.bool_],
    ) -> tuple[Functions, NDArray[np.float64]]:
        minimum_success = self._context.realizations.realization_min_success
        assert minimum_success is not None
        # Individual objective and constraint functions are calculated from the
        # realizations using one or more realization aggregators:
        if np.all(failed_realizations):
            objectives = np.empty(
                self._context.objectives.weights.size, dtype=np.float64
            )
            objectives.fill(np.nan)
            if constraints is not None:
                assert self._context.nonlinear_constraints is not None
                constraints = np.empty(
                    self._context.nonlinear_constraints.lower_bounds.shape,
                    dtype=np.float64,
                )
                constraints.fill(np.nan)
            target_objective = np.array(np.nan)
        else:
            objectives = _calculate_aggregated_functions(
                self._realization_aggregators,
                self._context.objectives.realization_aggregators,
                objectives,
                (
                    self._context.realizations.weights
                    if objective_weights is None
                    else objective_weights
                ),
                failed_realizations,
                function_kind="objective",
                minimum_success=minimum_success,
            )
            if constraints is not None:
                assert self._context.nonlinear_constraints is not None
                constraints = _calculate_aggregated_functions(
                    self._realization_aggregators,
                    self._context.nonlinear_constraints.realization_aggregators,
                    constraints,
                    (
                        self._context.realizations.weights
                        if constraint_weights is None
                        else constraint_weights
                    ),
                    failed_realizations,
                    function_kind="constraint",
                    minimum_success=minimum_success,
                )

            objectives = scale(
                objectives,
                self._context.get_objective_scales(),
                self._context.get_objective_offsets(),
            )
            if constraints is not None:
                constraint_scales = self._context.get_constraint_scales()
                assert constraint_scales is not None
                constraints = scale(constraints, constraint_scales)

            # Maximizing an objective is minimizing its negation. The flip
            # belongs here, on the aggregate, and not on the values that went
            # into it: aggregation does not commute with negation, since a
            # measure of dispersion is positive whatever the sign of its inputs.
            objectives = apply_direction(objectives, self._context.objectives.maximize)

            target_objective = _weighted_sum(
                self._context.objectives.weights, objectives
            )

        return (
            Functions(objectives=objectives, constraints=constraints),
            target_objective,
        )

    def _compute_gradients(
        self,
        data: _GradientData,
        mask: NDArray[np.bool_] | None,
        *,
        objective_weights: NDArray[np.float64] | None,
        constraint_weights: NDArray[np.float64] | None,
        failed_realizations: NDArray[np.bool_],
    ) -> _GradientCalculation:
        estimates: Gradients | None = None
        scaled_estimates: Gradients | None = None
        if np.all(failed_realizations):
            gradients = np.full(
                (data.functions.shape[-1], data.variables.shape[-1]),
                np.nan,
                dtype=np.float64,
            )
        else:
            weights = self._gradient_weights(
                objective_weights, constraint_weights, failed_realizations
            )
            realization_gradients = self._gradient.estimate(data, weights)
            if not self._gradient.pools_realizations:
                scaled_estimates = self._convert_gradient_values(
                    realization_gradients,
                    mask,
                    failed_realizations,
                )
                estimates = self._unscale_gradients(scaled_estimates)
            try:
                gradients = self._aggregate_gradients(
                    data, realization_gradients, weights
                )
            except TooFewRealizations as error:
                _logger.info(
                    "Gradient evaluation unavailable: %s",
                    str(error)
                    or ("a realization filter or aggregator could not produce a value"),
                )
                return _GradientCalculation(
                    scaled_aggregates=None,
                    target_gradient=None,
                    estimates=estimates,
                    scaled_estimates=scaled_estimates,
                )

        converted_gradients = self._convert_gradient_values(gradients, mask)
        target_objective_gradient = _weighted_sum(
            self._context.objectives.weights, converted_gradients.objectives
        )
        return _GradientCalculation(
            scaled_aggregates=converted_gradients,
            target_gradient=target_objective_gradient,
            estimates=estimates,
            scaled_estimates=scaled_estimates,
        )

    def _convert_gradient_values(
        self,
        gradients: NDArray[np.float64],
        mask: NDArray[np.bool_] | None,
        failed_realizations: NDArray[np.bool_] | None = None,
    ) -> Gradients:
        objective_count = self._context.objectives.weights.size
        leading_dimensions = (1,) * (gradients.ndim - 2)
        objective_shape = (*leading_dimensions, objective_count, 1)
        objective_gradients = scale(
            gradients[..., :objective_count, :],
            self._context.get_objective_scales().reshape(objective_shape),
        )
        objective_gradients = apply_direction(
            objective_gradients,
            self._context.objectives.maximize.reshape(objective_shape),
        )
        constraint_gradients = None
        if self._context.nonlinear_constraints is not None:
            constraint_scales = self._context.get_constraint_scales()
            assert constraint_scales is not None
            constraint_shape = (
                *leading_dimensions,
                constraint_scales.size,
                1,
            )
            constraint_gradients = scale(
                gradients[..., objective_count:, :],
                constraint_scales.reshape(constraint_shape),
            )

        objective_gradients = self._expand_gradients(objective_gradients, mask)
        if constraint_gradients is not None:
            constraint_gradients = self._expand_gradients(constraint_gradients, mask)

        if failed_realizations is not None:
            objective_gradients[failed_realizations] = np.nan
            if constraint_gradients is not None:
                constraint_gradients[failed_realizations] = np.nan
        return Gradients(
            objectives=objective_gradients,
            constraints=constraint_gradients,
        )

    def _aggregate_gradients(
        self,
        data: _GradientData,
        realization_gradients: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        minimum_success = self._context.realizations.realization_min_success
        assert minimum_success is not None
        gradients = np.full(
            (data.functions.shape[-1], data.variables.shape[-1]),
            np.nan,
            dtype=np.float64,
        )
        objectives = slice(0, self._context.objectives.weights.size)
        gradients[objectives] = _calculate_aggregated_gradients(
            self._realization_aggregators,
            self._context.objectives.realization_aggregators,
            data.functions[:, objectives],
            (
                realization_gradients[objectives]
                if self._gradient.pools_realizations
                else realization_gradients[:, objectives, :]
            ),
            weights[:, objectives],
            pool_realizations=self._gradient.pools_realizations,
            function_kind="objective",
            minimum_success=minimum_success,
        )
        if self._context.nonlinear_constraints is not None:
            constraints = slice(objectives.stop, None)
            gradients[constraints] = _calculate_aggregated_gradients(
                self._realization_aggregators,
                self._context.nonlinear_constraints.realization_aggregators,
                data.functions[:, constraints],
                (
                    realization_gradients[constraints]
                    if self._gradient.pools_realizations
                    else realization_gradients[:, constraints, :]
                ),
                weights[:, constraints],
                pool_realizations=self._gradient.pools_realizations,
                function_kind="constraint",
                minimum_success=minimum_success,
            )
        return gradients

    def _gradient_weights(
        self,
        objective_weights: NDArray[np.float64] | None,
        constraint_weights: NDArray[np.float64] | None,
        failed_realizations: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        realization_weights = self._context.realizations.weights
        weights = np.broadcast_to(
            realization_weights[:, np.newaxis]
            if objective_weights is None
            else objective_weights,
            (realization_weights.size, self._context.objectives.weights.size),
        )
        if self._context.nonlinear_constraints is not None:
            constraint_shape = (
                realization_weights.size,
                self._context.nonlinear_constraints.lower_bounds.size,
            )
            weights = np.hstack(
                (
                    weights,
                    np.broadcast_to(
                        realization_weights[:, np.newaxis]
                        if constraint_weights is None
                        else constraint_weights,
                        constraint_shape,
                    ),
                )
            )
        # One column per function, normalized over successful realizations. A
        # column without any stays zero, and its gradient is not estimated.
        weights = np.where(failed_realizations[:, np.newaxis], 0.0, weights)
        weight_sums = weights.sum(axis=0, keepdims=True)
        np.divide(weights, weight_sums, out=weights, where=weight_sums != 0)
        return weights

    @staticmethod
    def _expand_gradients(
        gradients: NDArray[np.float64],
        mask: NDArray[np.bool_] | None,
    ) -> NDArray[np.float64]:
        if mask is None:
            return gradients
        shape = (*gradients.shape[:-1], mask.size)
        result = np.zeros(shape, dtype=np.float64)
        result[..., mask] = gradients
        return result

    def _calculate_filtered_realization_weights(
        self, evaluator_results: _FunctionEvaluatorResults
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        objective_weights: NDArray[np.float64] | None = None
        constraint_weights: NDArray[np.float64] | None = None

        objectives = evaluator_results.objectives
        constraints = evaluator_results.constraints

        objective_filters = self._context.objectives.realization_filters
        constraint_filters = (
            None
            if self._context.nonlinear_constraints is None
            else self._context.nonlinear_constraints.realization_filters
        )
        # The configured bounds, matching the unscaled values a filter is given.
        constraint_lower_bounds = (
            None
            if self._context.nonlinear_constraints is None
            else self._context.nonlinear_constraints.lower_bounds
        )
        constraint_upper_bounds = (
            None
            if self._context.nonlinear_constraints is None
            else self._context.nonlinear_constraints.upper_bounds
        )

        for index, realization_filter in enumerate(self._realization_filters):
            apply_to_objectives = (
                None
                if objective_filters is None
                else np.array([item == index for item in objective_filters])
            )
            apply_to_constraints = (
                None
                if constraint_filters is None
                else np.array([item == index for item in constraint_filters])
            )
            if (apply_to_objectives is None or not np.any(apply_to_objectives)) and (
                apply_to_constraints is None or not np.any(apply_to_constraints)
            ):
                continue

            weights = realization_filter.get_realization_weights(
                objectives,
                constraints,
                configured_weights=self._context.realizations.weights,
                objective_scales=self._context.get_objective_scales(),
                maximize=self._context.objectives.maximize,
                objective_weights=self._context.objectives.weights,
                constraint_lower_bounds=constraint_lower_bounds,
                constraint_upper_bounds=constraint_upper_bounds,
            )
            if apply_to_objectives is not None:
                if objective_weights is None:
                    objective_weights = np.broadcast_to(
                        self._context.realizations.weights[:, np.newaxis],
                        (
                            self._context.realizations.weights.size,
                            self._context.objectives.weights.size,
                        ),
                    ).copy()
                objective_weights[:, apply_to_objectives] = weights[:, np.newaxis]
            if constraint_filters is not None and apply_to_constraints is not None:
                assert self._context.nonlinear_constraints is not None
                if constraint_weights is None:
                    constraint_weights = np.broadcast_to(
                        self._context.realizations.weights[:, np.newaxis],
                        (
                            self._context.realizations.weights.size,
                            self._context.nonlinear_constraints.lower_bounds.size,
                        ),
                    ).copy()
                constraint_weights[:, apply_to_constraints] = weights[:, np.newaxis]
        return objective_weights, constraint_weights

    def _init_realization_aggregators(self) -> tuple[RealizationAggregator, ...]:
        for realization_aggregator in self._context.realization_aggregator:
            realization_aggregator.init(
                pool_realizations=self._gradient.pools_realizations
            )
        return self._context.realization_aggregator

    def _init_samplers(self) -> None:
        rng = default_rng(self._context.variables.seed)
        for index, sampler in enumerate(self._context.sampler):
            mask = np.asarray(
                self._context.variables.mask
                & np.array([item == index for item in self._context.variables.samplers])
            )
            sampler.init(
                variable_count=self._context.variables.variable_count,
                mask=mask,
                rng=rng,
            )


def _get_failed_function_realizations(
    objectives: NDArray[np.float64],
) -> NDArray[np.bool_]:
    return np.isnan(objectives[..., 0])


def _join_functions(
    objectives: NDArray[np.float64], constraints: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    if constraints is None:
        return objectives
    return np.concatenate((objectives, constraints), axis=-1)


def _weighted_sum(
    weights: NDArray[np.float64], values: NDArray[np.float64]
) -> NDArray[np.float64]:
    expanded_weights = weights.reshape((weights.size,) + (1,) * (values.ndim - 1))
    weighted_values = np.zeros_like(values)
    np.multiply(
        expanded_weights,
        values,
        out=weighted_values,
        where=np.not_equal(expanded_weights, 0.0),
    )
    with np.errstate(invalid="ignore"):
        total = np.asarray(weighted_values.sum(axis=0))
    # Opposite infinite contributions are undefined; treat as worst, not as failure.
    undefined = np.isnan(total) & ~np.isnan(weighted_values).any(axis=0)
    return np.where(undefined, np.inf, total)


def _calculate_aggregated_functions(  # ruff: ignore[too-many-parameters]
    realization_aggregators: tuple[RealizationAggregator, ...],
    aggregator_indices: tuple[int | None, ...] | None,
    functions: NDArray[np.float64],
    realization_weights: NDArray[np.float64],
    failed_realizations: NDArray[np.bool_],
    *,
    function_kind: str,
    minimum_success: int,
) -> NDArray[np.float64]:
    result: NDArray[np.float64] = np.full(functions.shape[-1], np.nan, dtype=np.float64)

    if aggregator_indices is None:
        aggregator_indices = (0,) * functions.shape[1]

    if realization_weights.ndim == 1:
        realization_weights = np.broadcast_to(
            realization_weights[:, np.newaxis], functions.shape
        )

    for index, aggregator in enumerate(realization_aggregators):
        mask = np.array([item == index for item in aggregator_indices])
        for idx in np.where(mask)[0]:
            weights = realization_weights[:, idx]
            weights = np.where(failed_realizations, 0.0, weights)
            successful_count = int(np.count_nonzero(weights))
            if successful_count < minimum_success:
                message = (
                    f"{function_kind} {idx} has {successful_count} successful "
                    f"weighted realizations; minimum is {minimum_success}"
                )
                raise TooFewRealizations(message)
            weights /= weights.sum()
            result[idx] = aggregator.calculate_function(functions[:, idx], weights)

    return result


def _calculate_aggregated_gradients(  # ruff: ignore[too-many-parameters]
    realization_aggregators: tuple[RealizationAggregator, ...],
    aggregator_indices: tuple[int | None, ...] | None,
    functions: NDArray[np.float64],
    realization_gradients: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    pool_realizations: bool,
    function_kind: str,
    minimum_success: int,
) -> NDArray[np.float64]:
    gradients: NDArray[np.float64] = np.full(
        (functions.shape[-1], realization_gradients.shape[-1]),
        np.nan,
        dtype=np.float64,
    )

    if aggregator_indices is None:
        aggregator_indices = (0,) * functions.shape[1]

    for index, aggregator in enumerate(realization_aggregators):
        mask = np.array([item == index for item in aggregator_indices])
        for idx in np.where(mask)[0]:
            successful_count = int(np.count_nonzero(weights[:, idx]))
            if successful_count < minimum_success:
                message = (
                    f"{function_kind} {idx} has {successful_count} successful "
                    f"weighted realizations; minimum is {minimum_success}"
                )
                raise TooFewRealizations(message)
            if not np.any(weights[:, idx]):
                continue
            gradients[idx, ...] = aggregator.calculate_gradient(
                functions[:, idx],
                (
                    realization_gradients[idx, :]
                    if pool_realizations
                    else realization_gradients[:, idx, :]
                ),
                weights[:, idx],
            )

    return gradients
