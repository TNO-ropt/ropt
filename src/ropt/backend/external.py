"""This module implements an optimization plugin that employs an external processes."""

from __future__ import annotations

import contextlib
import multiprocessing
import queue
import traceback
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, override

from ropt._logging import get_logger
from ropt._serialize import CANNOT_DESERIALIZE, CANNOT_SERIALIZE, dumps, loads
from ropt.backend import Backend
from ropt.exceptions import ExecutionError, OptimizerStop
from ropt.plugins import get_plugin, get_plugin_name, register_plugin

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from ropt.backend import (
        OptimizationProblem,
        OptimizerCallback,
        OptimizerCallbackResult,
    )
    from ropt.config import BackendConfig
    from ropt.plugins import MethodSpec

_logger = get_logger(__name__)

_PROCESS_TIMEOUT: Final = 10
_QUEUE_POLL_INTERVAL: Final = 1.0


class _DriverStopped(Exception):  # ruff: ignore[exception-class-without-error-suffix]
    """Unwinds the child optimizer after a driver-side evaluation failure.

    Swallowed in the child and never reported back; the driver re-raises the
    real exception.
    """


def _delegate_exists(method: str) -> bool:
    # Passed on verbatim: the delegate owns its own casing.
    return get_plugin_name("backend", method) is not None


class ExternalBackend(Backend):
    """Backend implementation that runs an optimizer in a separate process.

    Implements the [`Backend`][ropt.backend.Backend] interface by spawning a
    child process to run a delegate backend. The child process performs the
    optimization independently and communicates back through queues to request
    function evaluations, report optimizer states, and propagate errors.

    **Method naming**

    Unlike other backends, the `method` field of
    [`BackendConfig`][ropt.config.BackendConfig] must include both the plugin
    and method name in one of these forms:

    - `external/plugin-name/method-name`
    - `external/method-name`

    The `external/` prefix is stripped before the remainder is forwarded to
    the delegate plugin. Standard `plugin-name/method-name` resolution without
    the prefix is not supported by this backend.

    Note:
        The problem is sent to the child process by serializing it, so
        everything the delegate needs must be serializable, including the
        delegate class itself. The standard library can send anything that can
        be looked up by name, which covers the built-in plugins and any plugin
        class at the top level of a module or of the script you ran. Installing
        the optional `cloudpickle` extra lifts that restriction, so plugins and
        plugin instances of classes defined inside a function or a notebook can
        be sent as well.
    """

    # A predicate, not a set: what this backend can proxy is whatever else is
    # registered, which is not knowable in advance. It consults the registry by
    # name, so it must never be discoverable itself, or every lookup would
    # match it as well as the real plugin.
    methods: ClassVar[MethodSpec] = staticmethod(_delegate_exists)
    discoverable: ClassVar[bool] = False

    def __init__(self, backend_config: BackendConfig) -> None:
        """Initialize the external backend.

        The `method` field of the configuration must be prefixed with
        `external/`.

        Args:
            backend_config: The backend configuration.
        """
        self._backend_config = backend_config.model_copy(
            update={"method": backend_config.method.split("/", maxsplit=1)[1]}
        )
        method = self._backend_config.method
        self._delegate_cls = get_plugin("backend", method=method)
        self._delegate_name = get_plugin_name("backend", method)

    @override
    def start(
        self,
        problem: OptimizationProblem,
        optimizer_callback: OptimizerCallback,
        *,
        evaluation_policy: Literal["speculative", "separate", "auto"],
        output_dir: Path | None,
    ) -> None:
        """Run the delegate backend in a child process until it finishes."""
        self._optimizer_callback = optimizer_callback
        payload = self._serialize(problem, evaluation_policy, output_dir)

        context = multiprocessing.get_context("spawn")
        request_queue = context.Queue()
        result_queue = context.Queue()

        process = context.Process(
            target=_run,
            args=(payload, request_queue, result_queue),
        )

        result: OptimizerCallbackResult | None
        exception: Exception | None = None

        _logger.info("Starting external optimization in subprocess")
        process.start()
        try:
            while exception is None:
                try:
                    request = request_queue.get(timeout=_QUEUE_POLL_INTERVAL)
                except queue.Empty:
                    if not process.is_alive():
                        _logger.warning(
                            "External backend subprocess died unexpectedly (exit code %s)",
                            process.exitcode,
                        )
                        exception = RuntimeError(
                            "External backend subprocess died unexpectedly "
                            f"(exit code {process.exitcode})"
                        )
                        break
                    continue
                if request is None:
                    break
                outcome = _handle_request(request)
                if isinstance(outcome, Exception):
                    exception = outcome
                    break
                try:
                    result = self._optimizer_callback(
                        outcome["variables"],
                        return_functions=outcome["return_functions"],
                        return_gradients=outcome["return_gradients"],
                    )
                except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
                    result = None
                    exception = exc
                result_queue.put(result)
        finally:
            _shutdown(process, request_queue, result_queue)
            # The raise below pins this frame in a traceback, and closing a
            # queue does not free its semaphores; only dropping it does.
            del process, request_queue, result_queue

        if exception is not None:
            raise exception

    @property
    @override
    def bypasses_python_output(self) -> bool:
        """Whether the optimizer prints outside `sys.stdout`: always."""
        # The delegate prints from a child process, which writes to the file
        # descriptors it inherits, whatever the delegate itself declares.
        return True

    @override
    def validate_options(
        self,
    ) -> None:
        """Check the options by asking the delegate backend to validate them."""
        self._delegate_cls(self._backend_config).validate_options()

    def _serialize(
        self,
        problem: OptimizationProblem,
        evaluation_policy: Literal["speculative", "separate", "auto"],
        output_dir: Path | None,
    ) -> bytes:
        try:
            return dumps(
                {
                    "config": self._backend_config,
                    "delegate_name": self._delegate_name,
                    "delegate_cls": self._delegate_cls,
                    "problem": problem,
                    "evaluation_policy": evaluation_policy,
                    "output_dir": output_dir,
                }
            )
        except Exception as exc:
            msg = (
                "The optimization could not be sent to an external process: "
                f"{CANNOT_SERIALIZE}."
            )
            raise ExecutionError(msg) from exc


def _shutdown(
    process: BaseProcess,
    request_queue: multiprocessing.Queue[dict[str, Any] | None],
    result_queue: multiprocessing.Queue[OptimizerCallbackResult | None],
) -> None:
    process.join(_PROCESS_TIMEOUT)
    if process.is_alive():
        process.terminate()
        process.join(_PROCESS_TIMEOUT)
        if process.is_alive():
            try:
                process.kill()
                process.join(_PROCESS_TIMEOUT)
            except AttributeError:
                pass
    request_queue.close()
    request_queue.join_thread()
    result_queue.close()
    result_queue.join_thread()


def _run(
    data: bytes,
    request_queue: multiprocessing.Queue[dict[str, Any] | None],
    result_queue: multiprocessing.Queue[OptimizerCallbackResult | None],
) -> None:
    try:
        backend, problem, evaluation_policy, output_dir = _prepare(data)
        # Suppressed rather than handled, and deliberately not spanning
        # `_prepare`: this arm reports nothing while the `finally` queues the
        # sentinel either way, so letting it cover setup would turn a setup
        # failure into a run that ends with no error and no result.
        # `backend.start` is also the only place it is raised from.
        with contextlib.suppress(_DriverStopped):
            backend.start(
                problem,
                partial(
                    _callback, request_queue=request_queue, result_queue=result_queue
                ),
                evaluation_policy=evaluation_policy,
                output_dir=output_dir,
            )
    except OptimizerStop as exc:
        request_queue.put({"stop": True, "exit_code": exc.exit_code})
    except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
        request_queue.put(_encode_child_exception(exc))
    finally:
        request_queue.put(None)


def _register_delegate(name: str, plugin: type[Any], method: str) -> None:
    # A new process rebuilds its registry from entry points, which cannot see a
    # delegate the parent registered by hand. An installed name may not be
    # registered over, so add the class only when the method does not resolve.
    if get_plugin_name("backend", method) is None:
        register_plugin("backend", name, plugin)


def _prepare(
    data: bytes,
) -> tuple[
    Backend,
    OptimizationProblem,
    Literal["speculative", "separate", "auto"],
    Path | None,
]:
    try:
        data_dict = loads(data)
    except Exception as exc:
        exc.add_note(f"Could not rebuild the optimization: {CANNOT_DESERIALIZE}.")
        raise

    config = data_dict["config"]
    _register_delegate(
        data_dict["delegate_name"], data_dict["delegate_cls"], config.method
    )
    backend = get_plugin("backend", method=config.method)(config)
    return (
        backend,
        data_dict["problem"],
        data_dict["evaluation_policy"],
        data_dict["output_dir"],
    )


def _callback(
    variables: NDArray[np.float64],
    *,
    return_functions: bool,
    return_gradients: bool,
    request_queue: multiprocessing.Queue[dict[str, Any] | None],
    result_queue: multiprocessing.Queue[OptimizerCallbackResult | None],
) -> OptimizerCallbackResult:
    request_queue.put(
        {
            "variables": variables,
            "return_functions": return_functions,
            "return_gradients": return_gradients,
        },
    )
    result = result_queue.get()
    if result is None:
        # The evaluation callback failed. The driver re-raises the exception.
        raise _DriverStopped
    return result


def _handle_request(
    request: dict[str, Any],
) -> Exception | dict[str, Any]:
    if "stop" in request:
        return OptimizerStop(request["exit_code"])
    if "exception" in request:
        return _decode_child_exception(request)
    if "error" in request:
        return _wrap_with_traceback(
            f"External backend subprocess raised {request['error']}: {request['message']}",
            request["traceback"],
        )
    return request


def _encode_child_exception(exc: BaseException) -> dict[str, Any]:
    tb_str = traceback.format_exc()
    try:
        pickled = dumps(exc)
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]
        notes = "".join(f"\n{note}" for note in getattr(exc, "__notes__", []))
        return {
            "error": type(exc).__name__,
            "message": f"{exc}{notes}",
            "traceback": tb_str,
        }
    return {"exception": pickled, "traceback": tb_str}


def _decode_child_exception(request: dict[str, Any]) -> Exception:
    tb_str = request.get("traceback", "")
    try:
        original = loads(request["exception"])
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]
        return _wrap_with_traceback(
            "External backend exception could not be deserialized", tb_str
        )

    if not isinstance(original, Exception):
        return _wrap_with_traceback(
            f"External backend subprocess raised {type(original).__name__}: {original!r}",
            tb_str,
        )

    if tb_str:
        original.add_note(f"External backend child traceback:\n{tb_str}")
    return original


def _wrap_with_traceback(message: str, tb_str: str) -> RuntimeError:
    err = RuntimeError(message)
    if tb_str:
        err.add_note(f"Child traceback:\n{tb_str}")
    return err
