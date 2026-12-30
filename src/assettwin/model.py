"""Asset register, configuration and input validation.

Condition is recorded on a five-state scale: 1 = as new, 2 = good, 3 = fair,
4 = poor, 5 = failed / unserviceable.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

N_STATES = 5
STATE_LABELS = ("as new", "good", "fair", "poor", "failed")

REQUIRED_ASSET_COLUMNS = (
    "asset_id",
    "type",
    "quantity",
    "condition_state",
    "age_years",
    "replacement_cost",
    "criticality_weight",
)


class ValidationError(ValueError):
    """Raised when an input file is not valid."""


@dataclass(frozen=True)
class Treatment:
    """A maintenance, rehabilitation or replacement action.

    Its cost for an asset is ``unit_cost * quantity + cost_fraction *
    replacement_cost``.  The condition after treatment is either the fixed
    ``resulting_state`` or ``max(1, state - state_improvement)``.
    """

    name: str
    applicable_states: tuple[int, ...]
    resulting_state: int | None = None
    state_improvement: int | None = None
    unit_cost: float = 0.0
    cost_fraction: float = 0.0

    def result(self, state: int) -> int:
        """Condition state immediately after applying the treatment."""
        if self.resulting_state is not None:
            return self.resulting_state
        return max(1, state - int(self.state_improvement or 0))


@dataclass
class AssetType:
    """Deterioration model, costs and treatments of one asset type."""

    name: str
    transition_matrix: np.ndarray
    agency_cost_per_unit: np.ndarray
    user_cost_per_unit: np.ndarray
    terminal_cost_fraction: np.ndarray
    treatments: list[Treatment]
    threshold_policy: dict[int, str] = field(default_factory=dict)
    unit: str = "unit"

    def treatment(self, name: str) -> Treatment:
        """Look up a treatment by name."""
        for t in self.treatments:
            if t.name == name:
                return t
        raise KeyError(name)


@dataclass
class Config:
    """Planning parameters shared by the whole network."""

    discount_rate: float
    horizon_years: int
    annual_budget: float | None
    asset_types: dict[str, AssetType]
    worst_first_min_state: int = 4
    note: str = ""


@dataclass(frozen=True)
class Asset:
    """One row of the asset register."""

    asset_id: str
    type: str
    quantity: float
    condition_state: int
    age_years: float
    replacement_cost: float
    criticality_weight: float
    name: str = ""
    unit: str = ""


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{label} must be a number, got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a number, got {value!r}.") from None
    if not math.isfinite(number):
        raise ValidationError(f"{label} must be finite, got {value!r}.")
    if minimum is not None and number < minimum:
        raise ValidationError(f"{label} must be >= {minimum:g}, got {number:g}.")
    return number


def _state(value: Any, label: str) -> int:
    number = _number(value, label)
    if number != int(number) or not 1 <= int(number) <= N_STATES:
        raise ValidationError(f"{label} must be an integer from 1 to {N_STATES}, got {value!r}.")
    return int(number)


def validate_transition_matrix(matrix: Any, label: str = "transition_matrix") -> np.ndarray:
    """Check that ``matrix`` is a square row-stochastic matrix and return it."""
    try:
        array = np.array(matrix, dtype=float)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a rectangular list of numbers.") from None
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] < 2:
        raise ValidationError(f"{label} must be a square matrix, got shape {array.shape}.")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValidationError(f"{label} must contain finite, non-negative probabilities.")
    sums = array.sum(axis=1)
    bad = np.where(np.abs(sums - 1.0) > 1e-6)[0]
    if bad.size:
        row = int(bad[0])
        raise ValidationError(
            f"{label}: row {row + 1} sums to {sums[row]:.6f}; every row must sum to 1."
        )
    return array / sums[:, None]


def _cost_vector(raw: Any, label: str, default: float | None = None) -> np.ndarray:
    if raw is None:
        if default is None:
            raise ValidationError(f"{label} is required (a list of {N_STATES} numbers).")
        return np.full(N_STATES, default)
    if not isinstance(raw, list) or len(raw) != N_STATES:
        raise ValidationError(f"{label} must be a list of {N_STATES} numbers (one per state).")
    return np.array([_number(v, f"{label}[{i + 1}]", minimum=0.0) for i, v in enumerate(raw)])


def _parse_treatment(raw: Any, type_name: str) -> Treatment:
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValidationError(f"Asset type {type_name!r}: each treatment needs a 'name'.")
    name = str(raw["name"])
    label = f"Asset type {type_name!r}, treatment {name!r}"
    if name == "none":
        raise ValidationError(f"{label}: 'none' is reserved for the do-nothing action.")
    states = raw.get("applicable_states")
    if not isinstance(states, list) or not states:
        raise ValidationError(f"{label}: 'applicable_states' must be a non-empty list.")
    applicable = tuple(sorted({_state(s, f"{label}: applicable state") for s in states}))
    resulting = raw.get("resulting_state")
    improvement = raw.get("state_improvement")
    if (resulting is None) == (improvement is None):
        raise ValidationError(
            f"{label}: give exactly one of 'resulting_state' or 'state_improvement'."
        )
    if resulting is not None:
        resulting = _state(resulting, f"{label}: resulting_state")
    else:
        improvement = int(_number(improvement, f"{label}: state_improvement", minimum=1))
    treatment = Treatment(
        name=name,
        applicable_states=applicable,
        resulting_state=resulting,
        state_improvement=improvement,
        unit_cost=_number(raw.get("unit_cost", 0.0), f"{label}: unit_cost", minimum=0.0),
        cost_fraction=_number(raw.get("cost_fraction", 0.0), f"{label}: cost_fraction", minimum=0.0),
    )
    if treatment.unit_cost == 0.0 and treatment.cost_fraction == 0.0:
        raise ValidationError(f"{label}: give a positive 'unit_cost' and/or 'cost_fraction'.")
    for s in applicable:
        if treatment.result(s) >= s:
            raise ValidationError(
                f"{label}: applied in state {s} it would not improve the condition."
            )
    return treatment


def _parse_type(name: str, raw: Any) -> AssetType:
    if not isinstance(raw, dict):
        raise ValidationError(f"Asset type {name!r} must be a JSON object.")
    label = f"Asset type {name!r}"
    matrix = validate_transition_matrix(raw.get("transition_matrix"), f"{label}: transition_matrix")
    if matrix.shape[0] != N_STATES:
        raise ValidationError(f"{label}: transition_matrix must be {N_STATES}x{N_STATES}.")
    raw_treatments = raw.get("treatments", [])
    if not isinstance(raw_treatments, list):
        raise ValidationError(f"{label}: 'treatments' must be a list.")
    treatments = [_parse_treatment(t, name) for t in raw_treatments]
    names = [t.name for t in treatments]
    if len(set(names)) != len(names):
        raise ValidationError(f"{label}: treatment names must be unique.")
    policy: dict[int, str] = {}
    raw_policy = raw.get("threshold_policy", {})
    if not isinstance(raw_policy, dict):
        raise ValidationError(f"{label}: 'threshold_policy' must map states to treatment names.")
    for key, treatment_name in raw_policy.items():
        state = _state(key, f"{label}: threshold_policy state")
        if treatment_name not in names:
            raise ValidationError(
                f"{label}: threshold_policy refers to unknown treatment {treatment_name!r}."
            )
        chosen = next(t for t in treatments if t.name == treatment_name)
        if state not in chosen.applicable_states:
            raise ValidationError(
                f"{label}: threshold_policy applies {treatment_name!r} in state {state}, "
                f"but it is only applicable in states {list(chosen.applicable_states)}."
            )
        policy[state] = treatment_name
    return AssetType(
        name=name,
        transition_matrix=matrix,
        agency_cost_per_unit=_cost_vector(raw.get("agency_cost_per_unit"), f"{label}: agency_cost_per_unit", 0.0),
        user_cost_per_unit=_cost_vector(raw.get("user_cost_per_unit"), f"{label}: user_cost_per_unit", 0.0),
        terminal_cost_fraction=_cost_vector(
            raw.get("terminal_cost_fraction"), f"{label}: terminal_cost_fraction", 0.0
        ),
        treatments=treatments,
        threshold_policy=policy,
        unit=str(raw.get("unit", "unit")),
    )


def parse_config(data: Any) -> Config:
    """Build a :class:`Config` from a decoded JSON document, validating it."""
    if not isinstance(data, dict):
        raise ValidationError("The configuration must be a JSON object.")
    types = data.get("asset_types")
    if not isinstance(types, dict) or not types:
        raise ValidationError("'asset_types' must be a non-empty object keyed by type name.")
    rate = _number(data.get("discount_rate", 0.0), "discount_rate", minimum=0.0)
    horizon = _number(data.get("horizon_years", 20), "horizon_years", minimum=1)
    if horizon != int(horizon):
        raise ValidationError("horizon_years must be a whole number of years.")
    budget = data.get("annual_budget")
    if budget is not None:
        budget = _number(budget, "annual_budget", minimum=0.0)
    worst = _state(data.get("worst_first_min_state", 4), "worst_first_min_state")
    return Config(
        discount_rate=rate,
        horizon_years=int(horizon),
        annual_budget=budget,
        asset_types={str(k): _parse_type(str(k), v) for k, v in types.items()},
        worst_first_min_state=worst,
        note=str(data.get("note", "")),
    )


def _read(path: str | Path) -> tuple[Path, str]:
    file = Path(path)
    try:
        return file, file.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValidationError(f"Cannot read {str(file)!r}: {exc.strerror}.") from exc


def load_config(path: str | Path) -> Config:
    """Read and validate a configuration JSON file."""
    file, text = _read(path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{file.name} is not valid JSON: {exc}.") from exc
    return parse_config(data)


def read_csv_rows(path: str | Path, required: tuple[str, ...]) -> list[tuple[int, dict[str, str]]]:
    """Read a CSV file; lines starting with ``#`` are comments.

    Returns ``(line number, row)`` pairs and checks the required columns.
    """
    file, text = _read(path)
    numbered = [
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not numbered:
        raise ValidationError(f"{file.name} is empty.")
    reader = csv.reader([line for _, line in numbered])
    header = [h.strip() for h in next(reader)]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValidationError(
            f"{file.name} is missing required column(s): {', '.join(missing)}. "
            f"Found: {', '.join(header)}."
        )
    rows = []
    for (number, _), values in zip(numbered[1:], reader):
        if len(values) != len(header):
            raise ValidationError(
                f"{file.name}, line {number}: expected {len(header)} fields, got {len(values)}."
            )
        rows.append((number, {h: v.strip() for h, v in zip(header, values)}))
    if not rows:
        raise ValidationError(f"{file.name} has a header but no data rows.")
    return rows


def load_assets(path: str | Path, config: Config | None = None) -> list[Asset]:
    """Read and validate the asset inventory CSV.

    If ``config`` is given, every asset type must be defined in it.
    """
    name = Path(path).name
    assets: list[Asset] = []
    seen: set[str] = set()
    for number, row in read_csv_rows(path, REQUIRED_ASSET_COLUMNS):
        where = f"{name}, line {number}"
        asset_id = row["asset_id"]
        if not asset_id:
            raise ValidationError(f"{where}: asset_id is empty.")
        if asset_id in seen:
            raise ValidationError(f"{where}: duplicate asset_id {asset_id!r}.")
        seen.add(asset_id)
        if config is not None and row["type"] not in config.asset_types:
            raise ValidationError(
                f"{where}: asset type {row['type']!r} is not defined in the configuration "
                f"(defined: {', '.join(config.asset_types)})."
            )
        unit = row.get("unit", "")
        if not unit and config is not None:
            unit = config.asset_types[row["type"]].unit
        assets.append(
            Asset(
                asset_id=asset_id,
                type=row["type"],
                quantity=_number(row["quantity"], f"{where}: quantity", minimum=0.0),
                condition_state=_state(row["condition_state"], f"{where}: condition_state"),
                age_years=_number(row["age_years"], f"{where}: age_years", minimum=0.0),
                replacement_cost=_number(row["replacement_cost"], f"{where}: replacement_cost", minimum=0.0),
                criticality_weight=_number(
                    row["criticality_weight"], f"{where}: criticality_weight", minimum=0.0
                ),
                name=row.get("name", ""),
                unit=unit,
            )
        )
    return assets
