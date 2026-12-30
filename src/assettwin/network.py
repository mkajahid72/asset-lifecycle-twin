"""Network-level analysis: do-nothing forecast, policy comparison under an
annual budget, and the budget-constrained work program."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .lifecycle import (
    AssetModel,
    DPResult,
    build_model,
    evaluate_policy,
    solve_dp,
    stationary_policy,
    worst_first_rule,
)
from .markov import condition_index, expected_remaining_life, forecast_distribution, state_vector
from .model import N_STATES, Asset, Config, ValidationError

POLICIES = ("do-nothing", "worst-first", "threshold", "optimal")


@dataclass
class Forecast:
    """Do-nothing condition forecast of the network."""

    years: int
    #: Value-weighted state distribution by year, per type and for the network.
    distribution_by_type: dict[str, np.ndarray]
    network_distribution: np.ndarray
    condition_index: np.ndarray
    condition_index_by_type: dict[str, np.ndarray]
    #: Expected years to failure per starting state, per type.
    remaining_life_by_type: dict[str, np.ndarray]
    #: Expected years to failure of every asset from its current state.
    remaining_life: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        def clean(values: np.ndarray) -> list:
            return [None if not np.isfinite(v) else float(v) for v in values]

        return {
            "years": self.years,
            "network_condition_index": self.condition_index.tolist(),
            "network_distribution": self.network_distribution.tolist(),
            "condition_index_by_type": {k: v.tolist() for k, v in self.condition_index_by_type.items()},
            "distribution_by_type": {k: v.tolist() for k, v in self.distribution_by_type.items()},
            "expected_years_to_failure_by_type_and_state": {
                k: clean(v) for k, v in self.remaining_life_by_type.items()
            },
            "expected_years_to_failure_by_asset": {
                k: (None if not np.isfinite(v) else float(v)) for k, v in self.remaining_life.items()
            },
        }


def _check_assets(assets: list[Asset], config: Config) -> None:
    if not assets:
        raise ValidationError("The asset inventory is empty.")
    for asset in assets:
        if asset.type not in config.asset_types:
            raise ValidationError(
                f"Asset {asset.asset_id!r} has type {asset.type!r}, which is not defined in "
                "the configuration."
            )
    if sum(a.replacement_cost for a in assets) <= 0:
        raise ValidationError("Total replacement cost of the inventory must be positive.")


def forecast_network(assets: list[Asset], config: Config, years: int | None = None) -> Forecast:
    """Forecast condition with no intervention.

    Each asset's state vector is propagated with its type's transition matrix;
    network and type distributions are weighted by replacement cost.
    """
    _check_assets(assets, config)
    years = config.horizon_years if years is None else years
    if years < 1:
        raise ValidationError("years must be at least 1.")
    by_type: dict[str, np.ndarray] = {}
    weight_by_type: dict[str, float] = {}
    network = np.zeros((years + 1, N_STATES))
    life_by_type = {
        name: expected_remaining_life(t.transition_matrix) for name, t in config.asset_types.items()
    }
    remaining: dict[str, float] = {}
    for asset in assets:
        matrix = config.asset_types[asset.type].transition_matrix
        dist = forecast_distribution(matrix, state_vector(asset.condition_state), years)
        by_type[asset.type] = by_type.get(asset.type, 0.0) + asset.replacement_cost * dist
        weight_by_type[asset.type] = weight_by_type.get(asset.type, 0.0) + asset.replacement_cost
        network += asset.replacement_cost * dist
        remaining[asset.asset_id] = float(life_by_type[asset.type][asset.condition_state - 1])
    network /= sum(weight_by_type.values())
    for name in by_type:
        if weight_by_type[name] > 0:
            by_type[name] = by_type[name] / weight_by_type[name]
    return Forecast(
        years=years,
        distribution_by_type=by_type,
        network_distribution=network,
        condition_index=np.asarray(condition_index(network)),
        condition_index_by_type={k: np.asarray(condition_index(v)) for k, v in by_type.items()},
        remaining_life_by_type={k: v for k, v in life_by_type.items() if k in by_type},
        remaining_life=remaining,
    )


@dataclass(frozen=True)
class ProgramItem:
    """One candidate treatment in the work program."""

    rank: int
    asset_id: str
    name: str
    type: str
    condition_state: int
    treatment: str
    cost: float
    benefit: float
    bcr: float
    funded: bool


@dataclass
class PolicyOutcome:
    """Simulated network performance of one policy under the annual budget."""

    policy: str
    npv_mean: float
    npv_std: float
    condition_index: np.ndarray  # (H + 1,) mean network condition index
    poor_share: np.ndarray  # (H + 1,) mean value share in states 4-5
    spend: np.ndarray  # (H,) mean treatment spend
    backlog: np.ndarray  # (H,) mean cost of treatments the policy wanted but could not fund
    max_annual_spend: float


@dataclass
class Plan:
    """Result of :func:`plan_network`."""

    budget: float | None
    horizon: int
    discount_rate: float
    runs: int
    seed: int | None
    unconstrained_npv: dict[str, float]
    unconstrained_treatment_npv: dict[str, float]
    outcomes: dict[str, PolicyOutcome]
    program: list[ProgramItem]
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def funded(self) -> list[ProgramItem]:
        """Program items that fit within the budget."""
        return [item for item in self.program if item.funded]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "annual_budget": self.budget,
            "horizon_years": self.horizon,
            "discount_rate": self.discount_rate,
            "simulation_runs": self.runs,
            "seed": self.seed,
            "unconstrained_expected_npv": self.unconstrained_npv,
            "unconstrained_expected_treatment_npv": self.unconstrained_treatment_npv,
            "budget_constrained": {
                name: {
                    "npv_mean": o.npv_mean,
                    "npv_std": o.npv_std,
                    "condition_index_by_year": o.condition_index.tolist(),
                    "poor_or_failed_value_share_by_year": o.poor_share.tolist(),
                    "mean_spend_by_year": o.spend.tolist(),
                    "mean_unfunded_backlog_by_year": o.backlog.tolist(),
                    "max_annual_spend": o.max_annual_spend,
                }
                for name, o in self.outcomes.items()
            },
            "year_1_work_program": [item.__dict__ for item in self.program],
        }


def fund_in_order(order: np.ndarray, costs: np.ndarray, budget: float | None) -> np.ndarray:
    """Greedy selection: walk ``order`` and fund every item that still fits.

    Returns a boolean array aligned with ``costs``.  The total funded cost
    never exceeds ``budget`` (``None`` means unlimited).
    """
    funded = np.zeros(len(costs), dtype=bool)
    remaining = np.inf if budget is None else float(budget)
    for i in order:
        if costs[i] <= remaining + 1e-9:
            funded[i] = True
            remaining -= costs[i]
    return funded


class Network:
    """All assets with their decision models, ready for planning."""

    def __init__(self, assets: list[Asset], config: Config) -> None:
        _check_assets(assets, config)
        self.assets = assets
        self.config = config
        self.horizon = config.horizon_years
        self.rate = config.discount_rate
        self.models: list[AssetModel] = [build_model(a, config.asset_types[a.type]) for a in assets]
        self.dps: list[DPResult] = [solve_dp(m, self.horizon, self.rate) for m in self.models]

        n, h = len(assets), self.horizon
        n_actions = max(len(m.actions) for m in self.models)
        self.cost = np.zeros((n, n_actions))
        self.next_state = np.full((n, N_STATES, n_actions), -1, dtype=int)
        self.annual = np.array([m.annual_cost for m in self.models])
        self.terminal = np.array([m.terminal_cost for m in self.models])
        self.cumulative = np.cumsum(np.array([m.transition for m in self.models]), axis=2)
        self.value = np.array([a.replacement_cost for a in assets])
        self.criticality = np.array([a.criticality_weight for a in assets])
        self.initial = np.array([a.condition_state - 1 for a in assets])

        self.rules: dict[str, np.ndarray] = {
            "do-nothing": np.zeros((h, n, N_STATES), dtype=int),
            "worst-first": np.zeros((h, n, N_STATES), dtype=int),
            "threshold": np.zeros((h, n, N_STATES), dtype=int),
            "optimal": np.zeros((h, n, N_STATES), dtype=int),
        }
        self.bcr = np.zeros((h, n, N_STATES))
        self.benefit = np.zeros((h, n, N_STATES))
        for i, (model, dp) in enumerate(zip(self.models, self.dps)):
            k = len(model.actions)
            self.cost[i, :k] = model.action_cost
            self.next_state[i, :, :k] = model.next_state
            self.rules["worst-first"][:, i, :] = worst_first_rule(model, config.worst_first_min_state)
            self.rules["threshold"][:, i, :] = stationary_policy(
                model, config.asset_types[model.asset.type].threshold_policy
            )
            self.rules["optimal"][:, i, :] = dp.policy
            for t in range(h):
                for s in range(N_STATES):
                    a = dp.policy[t, s]
                    if a > 0:
                        gain = dp.q[t, s, 0] - dp.q[t, s, a]
                        self.benefit[t, i, s] = gain
                        self.bcr[t, i, s] = gain / model.action_cost[a]

    # ------------------------------------------------------------------ #
    def _candidates(self, policy: str, year: int, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Wanted action per asset and the funding priority order."""
        index = np.arange(len(states))
        actions = self.rules[policy][year, index, states]
        wanted = np.nonzero(actions)[0]
        if policy == "optimal":
            keys = (wanted, -self.bcr[year, wanted, states[wanted]])
        else:  # worst condition first, then most critical
            keys = (wanted, -self.criticality[wanted], -states[wanted])
        return actions, wanted[np.lexsort(keys)]

    def unconstrained(self, policy: str) -> tuple[float, float]:
        """Exact expected NPV (total, treatments only) with no budget limit."""
        total = treatments = 0.0
        for i, model in enumerate(self.models):
            result = evaluate_policy(model, self.rules[policy][:, i, :], self.horizon, self.rate)
            total += result.npv
            treatments += result.treatment_npv
        return total, treatments

    def work_program(self, budget: float | None, year: int = 0,
                     states: np.ndarray | None = None) -> list[ProgramItem]:
        """Budget-constrained work program for one year.

        Candidates are the assets for which the dynamic-programming optimum
        prescribes a treatment in their current state.  For each, with ``Q``
        the DP action values::

            benefit = Q_t(s, none) - Q_t(s, a*)      (saving from acting now
                                                      instead of deferring a year)
            BCR     = benefit / cost(a*)

        Candidates are ranked by BCR and funded greedily while they fit in
        the budget.
        """
        states = self.initial if states is None else states
        actions, order = self._candidates("optimal", year, states)
        index = np.arange(len(states))
        costs = self.cost[index, actions]
        funded = fund_in_order(order, costs, budget)
        items = []
        for rank, i in enumerate(order, start=1):
            asset = self.assets[i]
            items.append(
                ProgramItem(
                    rank=rank,
                    asset_id=asset.asset_id,
                    name=asset.name,
                    type=asset.type,
                    condition_state=int(states[i]) + 1,
                    treatment=self.models[i].actions[actions[i]],
                    cost=float(costs[i]),
                    benefit=float(self.benefit[year, i, states[i]]),
                    bcr=float(self.bcr[year, i, states[i]]),
                    funded=bool(funded[i]),
                )
            )
        return items

    def simulate(self, policy: str, budget: float | None, runs: int = 200,
                 seed: int | None = None) -> PolicyOutcome:
        """Monte Carlo simulation of the network under ``policy`` and ``budget``.

        Each year every asset's wanted treatment is determined by the policy,
        treatments are funded in the policy's priority order until the budget
        is used up, costs are accrued and each asset then deteriorates by a
        random draw from its transition matrix.  All policies use the same
        random numbers for a given seed (common random numbers).
        """
        if policy not in POLICIES:
            raise ValidationError(f"Unknown policy {policy!r}; choose from {', '.join(POLICIES)}.")
        if runs < 1:
            raise ValidationError("runs must be at least 1.")
        n, h = len(self.assets), self.horizon
        beta = 1.0 / (1.0 + self.rate)
        index = np.arange(n)
        total_value = self.value.sum()
        draws = np.random.default_rng(seed).random((runs, h, n))
        ci = np.zeros(h + 1)
        poor = np.zeros(h + 1)
        spend = np.zeros(h)
        backlog = np.zeros(h)
        npv = np.zeros(runs)
        max_spend = 0.0

        def record(t: int, states: np.ndarray) -> None:
            ci[t] += 100.0 * (N_STATES - 1 - (self.value @ states) / total_value) / (N_STATES - 1)
            poor[t] += self.value[states >= 3].sum() / total_value

        for r in range(runs):
            states = self.initial.copy()
            for t in range(h):
                record(t, states)
                actions, order = self._candidates(policy, t, states)
                costs = self.cost[index, actions]
                funded = fund_in_order(order, costs, budget)
                year_spend = float(costs[funded].sum())
                spend[t] += year_spend
                backlog[t] += float(costs.sum()) - year_spend
                max_spend = max(max_spend, year_spend)
                after = states.copy()
                after[funded] = self.next_state[index[funded], states[funded], actions[funded]]
                npv[r] += beta**t * (year_spend + self.annual[index, after].sum())
                moved = (draws[r, t][:, None] > self.cumulative[index, after, :]).sum(axis=1)
                states = np.minimum(moved, N_STATES - 1)
            record(h, states)
            npv[r] += beta**h * self.terminal[index, states].sum()
        return PolicyOutcome(
            policy=policy,
            npv_mean=float(npv.mean()),
            npv_std=float(npv.std(ddof=1)) if runs > 1 else 0.0,
            condition_index=ci / runs,
            poor_share=poor / runs,
            spend=spend / runs,
            backlog=backlog / runs,
            max_annual_spend=max_spend,
        )


def plan_network(
    assets: list[Asset],
    config: Config,
    budget: float | None = None,
    runs: int = 200,
    seed: int | None = 1,
    unlimited: bool = False,
) -> Plan:
    """Compare policies and build the year-1 work program.

    ``budget`` overrides ``config.annual_budget``; ``unlimited=True`` removes
    the budget constraint altogether.
    """
    if budget is not None and budget < 0:
        raise ValidationError("budget must be >= 0.")
    budget = None if unlimited else (config.annual_budget if budget is None else budget)
    network = Network(assets, config)
    npv: dict[str, float] = {}
    treatment_npv: dict[str, float] = {}
    for policy in POLICIES:
        npv[policy], treatment_npv[policy] = network.unconstrained(policy)
    outcomes = {policy: network.simulate(policy, budget, runs, seed) for policy in POLICIES}
    return Plan(
        budget=budget,
        horizon=config.horizon_years,
        discount_rate=config.discount_rate,
        runs=runs,
        seed=seed,
        unconstrained_npv=npv,
        unconstrained_treatment_npv=treatment_npv,
        outcomes=outcomes,
        program=network.work_program(budget),
    )
