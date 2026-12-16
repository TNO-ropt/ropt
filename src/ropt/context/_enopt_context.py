"""The `EnOptContext` configuration class."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    ModelWrapValidatorHandler,
    PrivateAttr,
    model_validator,
)

from ropt._scaling import scale
from ropt._utils import immutable_array, update_fields
from ropt.config import (
    GradientConfig,
    LinearConstraintsConfig,
    NonlinearConstraintsConfig,
    ObjectiveFunctionsConfig,
    OptimizerConfig,
    RealizationAggregatorConfig,
    RealizationsConfig,
    SamplerConfig,
    VariablesConfig,
)
from ropt.exceptions import WorkflowError
from ropt.plugins import get_plugin

from ._validated_types import (  # ruff: ignore[typing-only-first-party-import]
    BackendInstance,
    RealizationAggregatorInstances,
    RealizationFilterInstances,
    SamplerInstances,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Module-global rather than per-instance: a lock stored on the model would make
# the context unpicklable, and the external backend pickles it to the child.
_global_lock = threading.Lock()


def _equality_flags(
    lower_bounds: NDArray[np.float64], upper_bounds: NDArray[np.float64]
) -> NDArray[np.bool_]:
    eps = 1e-15
    # Read from the configured bounds, **before** anything is scaled:
    return immutable_array(np.abs(upper_bounds - lower_bounds) < eps, dtype=np.bool_)


class EnOptContext(BaseModel):
    """The validated configuration of a single optimization run.

    Holds the variables, objectives, constraints, realizations, gradient
    settings, samplers, filters, optimizer and backend that a run needs. It is
    built from plain dictionaries or configuration objects and validated on
    creation.

    See [Configuration](../optimizer_setup/configuration.md).

    Warning:
        Construction scales several settings in a way that cannot be undone.
        Treat a context as read-only afterwards, and do not rebuild one from
        serialized field values; persist the raw input dictionaries instead.

    Attributes:
        variables:                       Variable settings, with scaled bounds and perturbation magnitudes.
        objectives:                      Objective function settings, with normalized weights.
        linear_constraints:              Optional linear constraint settings, rewritten for the scaled variables.
        nonlinear_constraints:           Optional nonlinear constraint settings.
        realizations:                    Ensemble realization settings, with normalized weights.
        optimizer:                       Optimizer settings.
        backend:                         Backend plugin instance that runs the optimization algorithm.
        gradient:                        Gradient estimation settings.
        realization_filter:              Realization filter instances, selected by index.
        realization_aggregator:          Realization aggregator instances, selected by index.
        sampler:                         Sampler instances, selected by index.
        names:                           Optional mapping of axis names to label sequences.
    """

    variables: VariablesConfig
    objectives: ObjectiveFunctionsConfig = ObjectiveFunctionsConfig.model_validate({})
    linear_constraints: LinearConstraintsConfig | None = None
    nonlinear_constraints: NonlinearConstraintsConfig | None = None
    realizations: RealizationsConfig = RealizationsConfig.model_validate({})
    optimizer: OptimizerConfig = OptimizerConfig.model_validate({})
    backend: BackendInstance = {}  # type: ignore[assignment]
    gradient: GradientConfig = GradientConfig.model_validate({})
    realization_filter: RealizationFilterInstances = ()
    realization_aggregator: RealizationAggregatorInstances = ()
    sampler: SamplerInstances = ()
    names: dict[str, tuple[str | int, ...]] = {}

    _locked: bool = PrivateAttr(default=False)

    # The scales that are actually applied: the configured `scales`, multiplied
    # by an estimated factor once auto-scaling has run.
    _objective_scales: NDArray[np.float64] = PrivateAttr()
    _constraint_scales: NDArray[np.float64] | None = PrivateAttr()
    _auto_scales_set: bool = PrivateAttr(default=False)

    _nonlinear_equality: NDArray[np.bool_] | None = PrivateAttr()
    _linear_equality: NDArray[np.bool_] | None = PrivateAttr()
    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
    )

    def get_objective_scales(self) -> NDArray[np.float64]:
        """Return the scale applied to each objective.

        Objectives are divided by their scale before they reach the optimizer,
        and multiplied by it again before they are reported. The scales are the
        configured `scales`, multiplied by an estimated factor if auto-scaling
        is enabled and has run.

        Returns:
            The objective scales.
        """
        return self._objective_scales

    def get_constraint_scales(self) -> NDArray[np.float64] | None:
        """Return the scale applied to each nonlinear constraint.

        Returns:
            The constraint scales, or `None` if there are no constraints.
        """
        return self._constraint_scales

    def get_objective_offsets(self) -> NDArray[np.float64]:
        """Return the offset applied to each objective.

        Objectives have their offset subtracted before they are divided by their
        scale, and it is added back before they are reported.

        Returns:
            The objective offsets.
        """
        return self.objectives.offsets

    def get_nonlinear_constraint_bounds(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Return the scaled nonlinear constraint bounds.

        The bounds are transformed together with the constraint values, so that
        the configured constraint is the constraint that is solved. Scales are
        positive, so the bounds keep their order.

        Returns:
            The lower and upper bounds, or `None` if there are no constraints.
        """
        if self.nonlinear_constraints is None:
            return None
        scales = self._constraint_scales
        assert scales is not None
        return (
            scale(self.nonlinear_constraints.lower_bounds, scales),
            scale(self.nonlinear_constraints.upper_bounds, scales),
        )

    def _needs_auto_scales(self) -> bool:
        return not self._auto_scales_set and (
            self.objectives.auto_scale
            or (
                self.nonlinear_constraints is not None
                and bool(self.nonlinear_constraints.auto_scale.any())
            )
        )

    def _set_auto_scales(
        self,
        objectives: NDArray[np.float64] | None,
        constraints: NDArray[np.float64] | None,
    ) -> None:
        # The estimated factors are filled in once and then fixed for the rest
        # of the run, so that every batch is scaled the same way and results
        # stay comparable.
        if self._auto_scales_set:
            msg = "The estimated scales have already been set."
            raise RuntimeError(msg)
        if objectives is not None:
            self._objective_scales = immutable_array(
                self._objective_scales * objectives
            )
        if constraints is not None:
            assert self._constraint_scales is not None
            self._constraint_scales = immutable_array(
                self._constraint_scales * constraints
            )
        self._auto_scales_set = True

    @model_validator(mode="after")
    def _check_linear_constraints(self) -> Self:
        if self.linear_constraints is not None and (
            self.linear_constraints.coefficients.shape[0] > 0
            and self.linear_constraints.coefficients.shape[1]
            != self.variables.variable_count
        ):
            msg = f"the coefficients matrix should have {self.variables.variable_count} columns"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _defaults(self) -> Self:
        updates: dict[str, Any] = {}
        if not self.realization_aggregator:
            realization_aggregator_config = RealizationAggregatorConfig.model_validate(
                {}
            )
            updates["realization_aggregator"] = (
                get_plugin(
                    "realization_aggregator",
                    method=realization_aggregator_config.method,
                )(realization_aggregator_config),
            )
        if not self.sampler:
            sampler_config = SamplerConfig.model_validate({})
            updates["sampler"] = (
                get_plugin("sampler", method=sampler_config.method)(sampler_config),
            )
        if updates:
            update_fields(self, **updates)
        return self

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        # Pairs of (index field in the section, top-level component field):
        sections = [
            ("variables", self.variables, (("samplers", "sampler"),)),
            (
                "objectives",
                self.objectives,
                (
                    ("realization_filters", "realization_filter"),
                    ("realization_aggregators", "realization_aggregator"),
                ),
            ),
        ]
        if self.nonlinear_constraints is not None:
            sections.append(
                (
                    "nonlinear_constraints",
                    self.nonlinear_constraints,
                    (
                        ("realization_filters", "realization_filter"),
                        ("realization_aggregators", "realization_aggregator"),
                    ),
                )
            )
        for section, config, fields in sections:
            for field, component in fields:
                defined = getattr(self, component)
                for index in getattr(config, field):
                    if index is not None and not 0 <= index < len(defined):
                        known = (
                            "defined indices are "
                            + ", ".join(str(item) for item in range(len(defined)))
                            if defined
                            else "no indices are defined"
                        )
                        msg = f"{section}.{field}: unknown index {index!r}; {known}"
                        raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _create_scales(self) -> Self:
        self._objective_scales = immutable_array(self.objectives.scales)
        self._constraint_scales = (
            None
            if self.nonlinear_constraints is None
            else immutable_array(self.nonlinear_constraints.scales)
        )
        return self

    @model_validator(mode="after")
    def _classify_constraints(self) -> Self:
        self._nonlinear_equality = (
            None
            if self.nonlinear_constraints is None
            else _equality_flags(
                self.nonlinear_constraints.lower_bounds,
                self.nonlinear_constraints.upper_bounds,
            )
        )
        self._linear_equality = (
            None
            if self.linear_constraints is None
            else _equality_flags(
                self.linear_constraints.lower_bounds,
                self.linear_constraints.upper_bounds,
            )
        )
        return self

    @model_validator(mode="after")
    def _scale_variables_and_constraints(self) -> Self:
        scales = self.variables.scales
        offsets = self.variables.offsets

        updated_variables = self.variables.model_copy(
            update={
                "lower_bounds": immutable_array(
                    scale(self.variables.lower_bounds, scales, offsets)
                ),
                "upper_bounds": immutable_array(
                    scale(self.variables.upper_bounds, scales, offsets)
                ),
                "perturbation_magnitudes": immutable_array(
                    self.variables.perturbation_magnitudes / scales
                ),
            }
        )
        update_fields(self, variables=updated_variables)

        if self.linear_constraints is not None:
            update_fields(
                self,
                linear_constraints=_scale_linear_constraints(
                    self.linear_constraints, scales, offsets, self.variables.mask
                ),
            )

        return self

    @model_validator(mode="wrap")
    @classmethod
    def _pass_context_unchanged(
        cls,
        value: Any,  # ruff: ignore[any-type]
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        # Validating a built context again would run the after-validators a
        # second time, and the scaling they apply is not idempotent.
        if isinstance(value, cls):
            return value
        return handler(value)

    def lock(self) -> None:
        """Lock the object to prevent sharing and re-use.

        Raises:
            WorkflowError: If the object is already locked.
        """
        with _global_lock:
            if self._locked:
                msg = "The EnOptContext object has already been used."
                raise WorkflowError(msg)
            self._locked = True


def _scale_linear_constraints(
    config: LinearConstraintsConfig,
    scales: NDArray[np.float64],
    offsets: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> LinearConstraintsConfig:
    # Substituting x = scale * y + offset is a change of variables rather than a
    # rescaling: it leaves the distance from a point to each bound unchanged.
    coefficients = config.coefficients * scales
    shift = np.matmul(config.coefficients, offsets)
    lower_bounds = config.lower_bounds - shift
    upper_bounds = config.upper_bounds - shift

    # Scaling the equations is a separate step, and it comes second: the
    # estimate below is only meaningful once the change of variables has been
    # made.
    row_scales = (
        config.scales * _estimate_equation_scales(coefficients, mask)
        if config.auto_scale
        else config.scales
    )

    return config.model_copy(
        update={
            "coefficients": immutable_array(coefficients / row_scales[:, np.newaxis]),
            "lower_bounds": immutable_array(lower_bounds / row_scales),
            "upper_bounds": immutable_array(upper_bounds / row_scales),
            "scales": immutable_array(row_scales),
        }
    )


def _estimate_equation_scales(
    coefficients: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    largest = np.max(np.abs(coefficients[:, mask]), axis=-1, initial=0.0)
    return np.where(largest > 0.0, largest, 1.0)
