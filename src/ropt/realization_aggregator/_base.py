"""Abstract base class for realization aggregator implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ropt.config import RealizationAggregatorConfig
    from ropt.plugins import MethodSpec


class RealizationAggregator(ABC):
    """Abstract base class for realization aggregator implementations.

    See [Realization Aggregators](../optimizer_setup/realization_aggregators.md) for examples
    and further guidance.
    """

    methods: ClassVar[MethodSpec]
    """The aggregator methods this class provides.

    Either a set of names, which the registry matches case-insensitively, or a
    predicate for classes that cannot enumerate them. Include `"default"` in the
    set if this class has one. See [`MethodSpec`][ropt.plugins.MethodSpec].
    """

    @abstractmethod
    def __init__(self, aggregator_config: RealizationAggregatorConfig) -> None:
        """Create a new realization aggregator instance.

        Store the configuration; keep initialization lightweight.
        Setup that depends on the optimization belongs in `init`.

        Args:
            aggregator_config: The aggregator configuration.
        """

    @abstractmethod
    def init(self, *, pool_realizations: bool) -> None:
        """Finalize initialization before the optimization starts.

        Called once after configuration is finalized. Use for validation
        (for example compatibility with `pool_realizations`) and precomputation.
        `pool_realizations` is described under `calculate_gradient`.

        Args:
            pool_realizations: Whether gradients arrive pooled across realizations.
        """

    @abstractmethod
    def calculate_function(
        self, functions: NDArray[np.float64], weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Aggregate function values across realizations.

        The values arrive as the evaluator returned them. Scales are applied to
        the aggregate this method produces, so an implementation does not need
        to account for them.

        Args:
            functions: Per-realization values of shape `(n_realizations,)`.
            weights:   Realization weights of shape `(n_realizations,)`.

        Returns:
            Aggregated value (scalar or 1-D array).
        """

    @abstractmethod
    def calculate_gradient(
        self,
        functions: NDArray[np.float64],
        gradient: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Aggregate gradients across realizations.

        When `pool_realizations` is `False` (default), `gradient` has shape
        `(n_realizations, n_variables)` and must be combined using `weights`.
        When `True`, a single pooled gradient of shape `(n_variables,)` is
        passed instead. This works only for aggregators that compute a simple
        weighted combination (for example the mean). Aggregators that need each
        realization's own gradient (for example standard deviation, via the chain
        rule) are incompatible with pooling and should raise `ValueError` from
        `init`.

        Args:
            functions: Per-realization values of shape `(n_realizations,)`.
            gradient:  Shape `(n_realizations, n_variables)`, or `(n_variables,)`.
            weights:   Realization weights of shape `(n_realizations,)`.

        Returns:
            1-D array of shape `(n_variables,)`.
        """
