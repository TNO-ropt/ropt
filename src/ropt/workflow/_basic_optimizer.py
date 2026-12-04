"""This module defines a basic optimization object."""

from __future__ import annotations

import importlib
import json
import sysconfig
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ropt._evaluation import BatchResult
from ropt._handlers import CallbackHandler, ResultsHandler
from ropt._running._run_optimizer import run_optimization
from ropt.context import EnOptContext
from ropt.enums import EnOptEventType, ExitCode

from ._evaluation import EvaluationBatchContext, EvaluationBatchResult
from ._legacy_config import translate_legacy_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import ArrayLike, NDArray

    from ropt._evaluation import BatchContext, BatchEvaluator
    from ropt._handlers import EventHandler
    from ropt.events import EnOptEvent
    from ropt.results import FunctionResults

    from ._evaluation import EvaluationBatchCallback


class BasicOptimizer:
    r"""A simple interface for single optimization runs.

    Wraps the workflow components into a run-once interface with built-in result
    tracking. Passing a configuration dictionary and an evaluator is enough to
    run an optimization and retrieve the best result. Internally it:

    1. validates `config` into an [`EnOptContext`][ropt.context.EnOptContext],
       first moving a legacy `gradient.evaluation_policy` key to the
       `optimizer` section, renaming a legacy `gradient.merge_realizations`
       key to `pool_realizations`, renaming the legacy top-level
       `realization_filters` and `samplers` keys to their singular form,
       and renaming the legacy `function_estimators` keys to
       `realization_aggregator` at the top level and to
       `realization_aggregators` in the `objectives` and
       `nonlinear_constraints` sections;
    2. wraps the
       [`EvaluationBatchCallback`][ropt.workflow.EvaluationBatchCallback] to
       adapt the internal batches and check its return type;
    3. attaches a
       [`ResultsHandler`][ropt.ResultsHandler] to
       remember the best result;
    4. runs the optimization, exposing the best
       [`FunctionResults`][ropt.results.FunctionResults] via
       [`results`][ropt.workflow.BasicOptimizer.results].

    Progress can be monitored by registering a callback with
    [`set_results_callback`][ropt.workflow.BasicOptimizer.set_results_callback].

    **Injecting event handlers into every run.** Extra event handlers can be
    added to *every* `BasicOptimizer` run without changing any call site, for
    example to add logging, telemetry, or a custom results store. On start-up
    `BasicOptimizer` reads a JSON file at `<prefix>/share/ropt/options.json`,
    where `<prefix>` is the Python installation's data prefix (the value of
    `sysconfig.get_paths()["data"]`). Handlers are listed under
    `basic_optimizer.event_handlers` as `module.ClassName` strings:

    ```json
    {
        "basic_optimizer": {
            "event_handlers": ["mypackage.MyHandler"]
        }
    }
    ```

    Each referenced class must be importable from the active environment and must
    subclass [`EventHandler`][ropt.EventHandler] with no
    required constructor arguments; it is instantiated and attached to every run.
    Entries whose module cannot be imported are skipped, and a missing or
    malformed file is ignored.
    """

    def __init__(
        self,
        config: dict[str, Any],
        evaluator: EvaluationBatchCallback,
        *,
        constraint_tolerance: float = 1e-10,
    ) -> None:
        """Initialize a `BasicOptimizer` object.

        Args:
            config:               The configuration for the optimization.
            evaluator:            An
                [`EvaluationBatchCallback`][ropt.workflow.EvaluationBatchCallback]
                callable that evaluates a batch of variable vectors.
            constraint_tolerance: The constraint violation tolerance; a
                constraint within this tolerance is considered satisfied.
                Violations are compared in the domain the optimizer works in,
                so a scale applies to them as well.
        """
        self._context = EnOptContext.model_validate(translate_legacy_config(config))
        self._constraint_tolerance = constraint_tolerance
        self._evaluator = evaluator
        self._observers: list[tuple[EnOptEventType, Callable[[EnOptEvent], None]]] = []
        self._results: FunctionResults | None

    @property
    def results(self) -> FunctionResults | None:
        """The optimal result found during the optimization.

        Returns:
            The optimal result, or `None` if none was found yet.
        """
        return self._results

    def run(self, initial_values: ArrayLike) -> ExitCode:
        """Run the optimization process.

        Args:
            initial_values: The variable vector to start the optimization from.

        Returns:
            The exit code returned by the optimization workflow.
        """
        result_handler = ResultsHandler(constraint_tolerance=self._constraint_tolerance)
        handlers: list[EventHandler] = [result_handler]
        for event_type, function in self._observers:
            handlers.append(
                CallbackHandler(event_types={event_type}, callback=function)
            )
        handlers.extend(handler() for handler in _custom_event_handlers())

        exit_code = run_optimization(
            variables=np.asarray(initial_values, dtype=np.float64),
            context=self._context,
            evaluator=_adapt_evaluator(self._evaluator, self._context),
            handlers=handlers,
        )
        self._results = result_handler["results"]
        return exit_code

    def set_results_callback(self, callback: Callable[..., None]) -> None:
        """Set a callback to report new results.

        Invoked with a `tuple[FunctionResults, ...]` whenever new results
        become available:

        ```python
        def callback(results: tuple[FunctionResults, ...]) -> None:
            ...
        ```

        Args:
            callback: The callable that will be invoked to report new results.
        """

        def _results_callback(event: EnOptEvent) -> None:
            callback(event.results)

        self._observers.append((EnOptEventType.FINISHED_EVALUATION, _results_callback))


def _custom_event_handlers() -> Iterator[Any]:
    handlers = _get_option("event_handlers")
    for handler in handlers:
        module_path, class_name = handler.rsplit(".", 1)
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError:
            continue
        yield getattr(module, class_name)


def _adapt_evaluator(
    callback: EvaluationBatchCallback, context: EnOptContext
) -> BatchEvaluator:
    def _evaluate(variables: NDArray[np.float64], batch: BatchContext) -> BatchResult:
        evaluator_context = EvaluationBatchContext(
            context=context,
            active=batch.active,
            realizations=batch.realizations,
            perturbations=batch.perturbations,
            function_ids=batch.function_ids,
            metadata=batch.metadata,
        )
        result = callback(variables, evaluator_context)
        # The protocol is untyped at the boundary, so a wrong return value is
        # caught here rather than deep in the ensemble code.
        assert isinstance(result, EvaluationBatchResult)
        return BatchResult(
            objectives=result.objectives,
            constraints=result.constraints,
            batch_id=result.batch_id,
            metadata=result.metadata,
        )

    return _evaluate


@cache
def _get_option(option: str) -> list[str]:
    data_path = Path(sysconfig.get_paths()["data"])
    path = data_path / "share" / "ropt" / "options.json"
    with (
        suppress(OSError, json.JSONDecodeError),
        path.open("r", encoding="utf-8") as file_obj,
    ):
        return list(json.load(file_obj).get("basic_optimizer", {}).get(option, []))
    return []
