"""Translation of legacy configuration dictionaries to the current format."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError
from pydantic_core import InitErrorDetails, PydanticCustomError


def translate_legacy_config(config: Mapping[str, Any]) -> dict[str, Any]:
    translated = dict(config)
    _move_evaluation_policy(translated)
    _rename_section_key(
        translated, "gradient", "merge_realizations", "pool_realizations"
    )
    for section in ("objectives", "nonlinear_constraints"):
        _rename_section_key(
            translated, section, "function_estimators", "realization_aggregators"
        )
    for old, new in _RENAMED_KEYS:
        _rename_key(translated, old, new)
    return translated


_RENAMED_KEYS = (
    ("realization_filters", "realization_filter"),
    ("function_estimators", "realization_aggregator"),
    ("samplers", "sampler"),
)


def _rename_key(config: dict[str, Any], old: str, new: str) -> None:
    if old not in config:
        return
    if new in config:
        _raise_conflict((old,), (new,))
    config[new] = config.pop(old)


def _rename_section_key(
    config: dict[str, Any], section: str, old: str, new: str
) -> None:
    values = config.get(section)
    if not isinstance(values, Mapping) or old not in values:
        return
    if new in values:
        _raise_conflict((section, old), (section, new))
    values = dict(values)
    values[new] = values.pop(old)
    config[section] = values


def _move_evaluation_policy(config: dict[str, Any]) -> None:
    gradient = config.get("gradient")
    optimizer = config.get("optimizer", {})
    if not isinstance(gradient, Mapping) or "evaluation_policy" not in gradient:
        return
    # Leave anything else alone, so that validation rejects it:
    if not isinstance(optimizer, Mapping):
        return
    if "evaluation_policy" in optimizer:
        _raise_conflict(
            ("gradient", "evaluation_policy"), ("optimizer", "evaluation_policy")
        )
    gradient = dict(gradient)
    config["optimizer"] = {
        **optimizer,
        "evaluation_policy": gradient.pop("evaluation_policy"),
    }
    config["gradient"] = gradient


def _raise_conflict(old: tuple[str, ...], new: tuple[str, ...]) -> None:
    title = "EnOptContext"
    message = f"Use {'.'.join(new)} instead of {'.'.join(old)}, not both"
    raise ValidationError.from_exception_data(
        title,
        [
            InitErrorDetails(
                type=PydanticCustomError("legacy_conflict", message),
                loc=old,
                input=".".join(old),
            )
        ],
    )
