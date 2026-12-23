"""Abstract base class for realization filter implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ropt.config._realization_filter_config import RealizationFilterConfig
    from ropt.plugins import MethodSpec


class RealizationFilter(ABC):
    """Abstract base class for realization filter implementations.

    See [Realization Filters](../optimizer_setup/realization_filters.md) for examples
    and further guidance.
    """

    methods: ClassVar[MethodSpec]
    """The filter methods this class provides.

    Either a set of names, which the registry matches case-insensitively, or a
    predicate for classes that cannot enumerate them. Include `"default"` in the
    set if this class has one. See [`MethodSpec`][ropt.plugins.MethodSpec].
    """

    @abstractmethod
    def __init__(self, filter_config: RealizationFilterConfig) -> None:
        """Create a new realization filter instance.

        Store the configuration and pre-compute any method-specific state.

        Args:
            filter_config: The realization filter configuration.
        """

    @abstractmethod
    def get_realization_weights(  # ruff: ignore[too-many-parameters]
        self,
        objectives: NDArray[np.float64],
        constraints: NDArray[np.float64] | None,
        *,
        configured_weights: NDArray[np.float64],
        objective_scales: NDArray[np.float64],
        maximize: NDArray[np.bool_],
        objective_weights: NDArray[np.float64],
        constraint_lower_bounds: NDArray[np.float64] | None,
        constraint_upper_bounds: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        """Compute one weight per realization from current evaluation results.

        Called once per function evaluation in which at least one realization
        succeeded, and only if at least one objective or nonlinear constraint
        refers to this filter. The weights returned by a single call are applied
        to all of them, and are reused for the gradients derived from that
        evaluation.

        `objectives` and `constraints` are two-dimensional arrays with one row
        per realization and one column per objective or per nonlinear
        constraint, in the order in which they are configured:
        `objectives[i, j]` is the value of objective `j` for realization `i`.
        The number of realizations is therefore `objectives.shape[0]`. The
        values are as the evaluator returned them: neither scaled nor negated
        for maximization, since both apply to aggregates and these are
        per-realization. A filter that ranks by what the optimizer minimizes
        should apply `objective_scales` and `maximize` itself.

        The constraint bounds are given in the same domain as `constraints`, so
        a filter that ranks by constraint violation can subtract them directly.
        A constraint is violated below `constraint_lower_bounds` and above
        `constraint_upper_bounds`; equal bounds make it an equality. Both are
        `None` when no nonlinear constraints are configured.

        A realization that failed to evaluate carries `nan` values. The filter
        should check for these and handle them, for instance by assigning such
        realizations a weight of zero.

        `configured_weights` contains the realization weights configured in
        the `realizations` section, normalized to sum to one. A filter can use a copy as its starting weights, then
        reweight or exclude realizations. Realizations with zero configured
        weight were not evaluated and have zero-valued rows. The filter must
        give these realizations a weight of zero.

        The returned weights replace, rather than multiply, the weights
        configured in the `realizations` section, and are normalized to sum
        to one before use. If no realization can be given a positive weight, raise
        [`TooFewRealizations`][ropt.exceptions.TooFewRealizations] to record
        the evaluation as failed.

        `objective_scales` is passed on every call because auto-scaling only
        fixes the scales after the first batch.

        Args:
            objectives:              Objectives, shape `(n_realizations, n_objectives)`.
            constraints:             Constraints, shape `(n_realizations, n_constraints)`.
            configured_weights:      The configured realization weights, shape `(n_realizations,)`.
            objective_scales:        The scale applied to each objective.
            maximize:                Which objectives are maximized.
            objective_weights:       The configured weight of each objective.
            constraint_lower_bounds: The lower bound of each constraint.
            constraint_upper_bounds: The upper bound of each constraint.

        Returns:
            The non-negative weights, shape `(n_realizations,)`.
        """
