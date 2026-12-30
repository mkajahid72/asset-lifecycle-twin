"""Markov-chain condition forecasting, remaining service life and estimation
of transition matrices from inspection records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .model import N_STATES, ValidationError, read_csv_rows, validate_transition_matrix


def state_vector(state: int, n_states: int = N_STATES) -> np.ndarray:
    """Probability vector with all mass on ``state`` (1-based)."""
    if not 1 <= state <= n_states:
        raise ValidationError(f"state must be within 1..{n_states}, got {state}.")
    vector = np.zeros(n_states)
    vector[state - 1] = 1.0
    return vector


def forecast_distribution(matrix: np.ndarray, initial: np.ndarray, years: int) -> np.ndarray:
    """Condition-state distribution for years 0..``years`` with no intervention.

    Row ``t`` of the result is ``initial @ P**t``.
    """
    matrix = validate_transition_matrix(matrix)
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (matrix.shape[0],):
        raise ValidationError("initial distribution has the wrong length.")
    if years < 0:
        raise ValidationError("years must be >= 0.")
    result = np.empty((years + 1, matrix.shape[0]))
    result[0] = initial
    for t in range(years):
        result[t + 1] = result[t] @ matrix
    return result


def condition_index(distribution: np.ndarray) -> float | np.ndarray:
    """Condition index on a 0-100 scale: 100 = all as new, 0 = all failed.

    ``CI = 100 * (n - E[state]) / (n - 1)`` for an ``n``-state scale; accepts a
    single distribution or an array of distributions (one per row).
    """
    distribution = np.asarray(distribution, dtype=float)
    n = distribution.shape[-1]
    mean_state = distribution @ np.arange(1, n + 1)
    return 100.0 * (n - mean_state) / (n - 1)


def expected_remaining_life(matrix: np.ndarray, failed_state: int | None = None) -> np.ndarray:
    """Expected years until the failed state is first reached, per start state.

    Treating the failed state as absorbing and writing ``Q`` for the
    transition matrix restricted to the other (transient) states, the
    fundamental matrix is ``N = (I - Q)^-1`` and the expected time to
    absorption is ``t = N 1``.  The entry for the failed state itself is 0,
    and it is ``inf`` for states from which failure is not certain.
    """
    matrix = validate_transition_matrix(matrix)
    n = matrix.shape[0]
    failed = (failed_state or n) - 1
    if not 0 <= failed < n:
        raise ValidationError(f"failed_state must be within 1..{n}.")
    others = [s for s in range(n) if s != failed]

    # States that can reach the failed state at all.
    can_reach = {failed}
    changed = True
    while changed:
        changed = False
        for s in others:
            if s not in can_reach and any(matrix[s, k] > 0 for k in can_reach):
                can_reach.add(s)
                changed = True
    # Failure is certain only if every state reachable on the way can still fail.
    finite: list[int] = []
    for s in others:
        seen, stack = {s}, [s]
        while stack:
            current = stack.pop()
            if current == failed:
                continue
            for k in range(n):
                if matrix[current, k] > 0 and k not in seen:
                    seen.add(k)
                    stack.append(k)
        if seen <= can_reach:
            finite.append(s)

    result = np.full(n, np.inf)
    result[failed] = 0.0
    if finite:
        q = matrix[np.ix_(finite, finite)]
        result[finite] = np.linalg.solve(np.eye(len(finite)) - q, np.ones(len(finite)))
    return result


@dataclass
class EstimationResult:
    """Transition matrix estimated from paired inspections."""

    matrix: np.ndarray
    counts: np.ndarray
    #: States (1-based) with no observations; their row is set to "stay".
    unobserved_states: list[int]
    #: Pairs dropped because the condition improved (assumed treated).
    excluded_improvements: int = 0


def estimate_transition_matrix(
    pairs: Iterable[tuple[int, int]],
    n_states: int = N_STATES,
    drop_improvements: bool = True,
) -> EstimationResult:
    """Maximum-likelihood transition matrix from one-year inspection pairs.

    With ``n_ij`` the number of observed transitions from state ``i`` to state
    ``j`` one year later, the MLE is ``p_ij = n_ij / sum_k n_ik``.

    Parameters
    ----------
    pairs:
        ``(state_from, state_to)`` tuples, states numbered from 1.
    drop_improvements:
        Exclude pairs whose condition improved, on the assumption that the
        asset was treated between inspections.
    """
    counts = np.zeros((n_states, n_states))
    excluded = 0
    for index, (a, b) in enumerate(pairs):
        if not (1 <= a <= n_states and 1 <= b <= n_states) or a != int(a) or b != int(b):
            raise ValidationError(
                f"Inspection pair #{index + 1}: states must be integers in 1..{n_states}, "
                f"got ({a}, {b})."
            )
        if drop_improvements and b < a:
            excluded += 1
            continue
        counts[int(a) - 1, int(b) - 1] += 1
    if counts.sum() == 0:
        raise ValidationError("No usable inspection pairs were provided.")
    matrix = np.eye(n_states)
    unobserved = []
    for i in range(n_states):
        total = counts[i].sum()
        if total > 0:
            matrix[i] = counts[i] / total
        else:
            unobserved.append(i + 1)
    return EstimationResult(matrix, counts, unobserved, excluded)


def estimate_from_csv(
    path: str | Path, drop_improvements: bool = True
) -> tuple[dict[str, EstimationResult], int]:
    """Estimate one matrix per asset type from an inspections CSV.

    Required columns: ``state_from`` and ``state_to``.  Optional: ``type``
    (default ``all``), and ``year_from`` / ``year_to``; pairs that are not
    exactly one year apart are skipped.  Returns the results per type and the
    number of skipped pairs.
    """
    name = Path(path).name
    by_type: dict[str, list[tuple[int, int]]] = {}
    skipped = 0
    for number, row in read_csv_rows(path, ("state_from", "state_to")):
        try:
            pair = (int(row["state_from"]), int(row["state_to"]))
        except ValueError:
            raise ValidationError(
                f"{name}, line {number}: state_from and state_to must be integers."
            ) from None
        if not all(1 <= s <= N_STATES for s in pair):
            raise ValidationError(
                f"{name}, line {number}: states must be within 1..{N_STATES}, got {pair}."
            )
        if row.get("year_from") and row.get("year_to"):
            try:
                gap = float(row["year_to"]) - float(row["year_from"])
            except ValueError:
                raise ValidationError(
                    f"{name}, line {number}: year_from and year_to must be numbers."
                ) from None
            if abs(gap - 1.0) > 1e-9:
                skipped += 1
                continue
        by_type.setdefault(row.get("type") or "all", []).append(pair)
    if not by_type:
        raise ValidationError(f"{name}: no inspection pairs exactly one year apart.")
    return (
        {t: estimate_transition_matrix(p, N_STATES, drop_improvements) for t, p in by_type.items()},
        skipped,
    )
