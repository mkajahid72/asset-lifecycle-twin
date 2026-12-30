"""Per-asset lifecycle cost: policy evaluation and dynamic-programming optimum.

Timing convention for year ``t = 0 .. H-1`` (``H`` = horizon):

1. the asset is observed in state ``s``;
2. an action ``a`` is chosen (``none`` or an applicable treatment) and paid
   for, moving the asset to state ``s'``;
3. the annual agency and user cost of state ``s'`` is incurred;
4. the asset deteriorates to next year's state with probabilities ``P[s', .]``.

All costs of year ``t`` are discounted by ``1 / (1 + r) ** t``.  At the end of
the horizon a terminal cost ``terminal_cost_fraction[s] * replacement_cost``
represents the liability handed on in state ``s``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .model import N_STATES, Asset, AssetType, ValidationError

NO_ACTION = "none"


@dataclass
class AssetModel:
    """Numerical decision model of one asset."""

    asset: Asset
    actions: list[str]  # index 0 is always "none"
    action_cost: np.ndarray  # (A,)
    next_state: np.ndarray  # (S, A) zero-based state after action, -1 if not applicable
    annual_cost: np.ndarray  # (S,) agency + weighted user cost per year
    terminal_cost: np.ndarray  # (S,)
    transition: np.ndarray  # (S, S)


@dataclass
class DPResult:
    """Finite-horizon optimum for one asset."""

    value: np.ndarray  # (H + 1, S) optimal cost-to-go in year-t money
    q: np.ndarray  # (H, S, A) cost of taking action a now, then acting optimally
    policy: np.ndarray  # (H, S) optimal action index


@dataclass
class PolicyEvaluation:
    """Expected discounted cost of one asset under a given policy."""

    npv: float
    treatment_npv: float
    distribution: np.ndarray  # (H + 1, S) state distribution at the start of each year
    treatment_cost: np.ndarray  # (H,) expected undiscounted treatment spend


def build_model(asset: Asset, asset_type: AssetType) -> AssetModel:
    """Combine an asset with its type's deterioration and cost parameters."""
    actions = [NO_ACTION] + [t.name for t in asset_type.treatments]
    cost = np.zeros(len(actions))
    nxt = np.full((N_STATES, len(actions)), -1, dtype=int)
    nxt[:, 0] = np.arange(N_STATES)
    for k, treatment in enumerate(asset_type.treatments, start=1):
        cost[k] = (
            treatment.unit_cost * asset.quantity + treatment.cost_fraction * asset.replacement_cost
        )
        for s in treatment.applicable_states:
            nxt[s - 1, k] = treatment.result(s) - 1
    annual = asset.quantity * (
        asset_type.agency_cost_per_unit + asset.criticality_weight * asset_type.user_cost_per_unit
    )
    return AssetModel(
        asset=asset,
        actions=actions,
        action_cost=cost,
        next_state=nxt,
        annual_cost=annual,
        terminal_cost=asset_type.terminal_cost_fraction * asset.replacement_cost,
        transition=asset_type.transition_matrix,
    )


def _check(horizon: int, rate: float) -> float:
    if horizon < 1:
        raise ValidationError("horizon must be at least 1 year.")
    if rate < 0:
        raise ValidationError("discount rate must be >= 0.")
    return 1.0 / (1.0 + rate)


def solve_dp(model: AssetModel, horizon: int, rate: float) -> DPResult:
    """Minimise expected discounted cost by backward induction.

    With ``beta = 1 / (1 + r)``::

        V_H(s)   = terminal(s)
        Q_t(s,a) = c(a) + g(s') + beta * sum_k P[s', k] * V_{t+1}(k),   s' = result(s, a)
        V_t(s)   = min_a Q_t(s, a)

    The optimal lifecycle cost of the asset is ``V_0(current state)``.
    """
    beta = _check(horizon, rate)
    n_actions = len(model.actions)
    value = np.zeros((horizon + 1, N_STATES))
    q = np.full((horizon, N_STATES, n_actions), np.inf)
    policy = np.zeros((horizon, N_STATES), dtype=int)
    value[horizon] = model.terminal_cost
    for t in range(horizon - 1, -1, -1):
        continuation = model.annual_cost + beta * (model.transition @ value[t + 1])  # by s'
        for s in range(N_STATES):
            for a in range(n_actions):
                target = model.next_state[s, a]
                if target >= 0:
                    q[t, s, a] = model.action_cost[a] + continuation[target]
        policy[t] = np.argmin(q[t], axis=1)  # ties -> lowest index, i.e. prefer "none"
        value[t] = q[t][np.arange(N_STATES), policy[t]]
    return DPResult(value=value, q=q, policy=policy)


def stationary_policy(model: AssetModel, rule: Mapping[int, str]) -> np.ndarray:
    """Turn ``{state: treatment name}`` into an action index per state.

    States that are not mentioned get the do-nothing action.
    """
    policy = np.zeros(N_STATES, dtype=int)
    for state, name in rule.items():
        if name not in model.actions:
            raise ValidationError(
                f"Asset {model.asset.asset_id!r}: unknown treatment {name!r} in policy."
            )
        action = model.actions.index(name)
        if model.next_state[state - 1, action] < 0:
            raise ValidationError(
                f"Asset {model.asset.asset_id!r}: treatment {name!r} is not applicable in "
                f"state {state}."
            )
        policy[state - 1] = action
    return policy


def worst_first_rule(model: AssetModel, min_state: int) -> np.ndarray:
    """Action per state for the worst-first policy.

    In every state at or above ``min_state`` the treatment that restores the
    best condition is chosen (the cheapest one if several tie); better states
    are left alone.
    """
    policy = np.zeros(N_STATES, dtype=int)
    for s in range(min_state - 1, N_STATES):
        options = [a for a in range(1, len(model.actions)) if model.next_state[s, a] >= 0]
        if options:
            policy[s] = min(options, key=lambda a: (model.next_state[s, a], model.action_cost[a]))
    return policy


def evaluate_policy(
    model: AssetModel,
    policy: np.ndarray,
    horizon: int,
    rate: float,
    initial_state: int | None = None,
) -> PolicyEvaluation:
    """Exact expected discounted cost of following ``policy`` (no budget limit).

    ``policy`` is an action index per state, shape ``(S,)`` for a stationary
    policy or ``(H, S)`` for a time-dependent one.
    """
    beta = _check(horizon, rate)
    policy = np.asarray(policy, dtype=int)
    if policy.ndim == 1:
        policy = np.tile(policy, (horizon, 1))
    if policy.shape != (horizon, N_STATES):
        raise ValidationError(f"policy must have shape ({N_STATES},) or ({horizon}, {N_STATES}).")
    state = model.asset.condition_state if initial_state is None else initial_state
    dist = np.zeros((horizon + 1, N_STATES))
    dist[0, state - 1] = 1.0
    spend = np.zeros(horizon)
    npv = treatment_npv = 0.0
    for t in range(horizon):
        after = np.zeros(N_STATES)
        cost = 0.0
        for s in range(N_STATES):
            if dist[t, s] == 0.0:
                continue
            a = policy[t, s]
            target = model.next_state[s, a]
            if target < 0:
                raise ValidationError(
                    f"Asset {model.asset.asset_id!r}: action {model.actions[a]!r} is not "
                    f"applicable in state {s + 1}."
                )
            spend[t] += dist[t, s] * model.action_cost[a]
            cost += dist[t, s] * (model.action_cost[a] + model.annual_cost[target])
            after[target] += dist[t, s]
        npv += beta**t * cost
        treatment_npv += beta**t * spend[t]
        dist[t + 1] = after @ model.transition
    npv += beta**horizon * float(dist[horizon] @ model.terminal_cost)
    return PolicyEvaluation(npv=float(npv), treatment_npv=float(treatment_npv),
                            distribution=dist, treatment_cost=spend)
