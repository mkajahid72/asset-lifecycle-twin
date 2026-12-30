"""Tests for assettwin, including hand-computed Markov and discounting cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from assettwin import (
    Asset,
    Network,
    ValidationError,
    build_model,
    condition_index,
    estimate_from_csv,
    estimate_transition_matrix,
    evaluate_policy,
    expected_remaining_life,
    forecast_distribution,
    forecast_network,
    fund_in_order,
    load_assets,
    load_config,
    parse_config,
    plan_network,
    solve_dp,
    state_vector,
    stationary_policy,
    worst_first_rule,
)
from assettwin.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ASSETS, CONFIG, INSPECTIONS = (EXAMPLES / n for n in ("assets.csv", "config.json", "inspections.csv"))


@pytest.fixture(scope="module")
def example():
    config = load_config(CONFIG)
    return load_assets(ASSETS, config), config


def simple_config(**overrides):
    data = {
        "discount_rate": 0.05,
        "horizon_years": 3,
        "asset_types": {
            "thing": {
                "transition_matrix": np.eye(5).tolist(),
                "agency_cost_per_unit": [1, 2, 3, 4, 5],
                "user_cost_per_unit": [0, 0, 0, 0, 10],
                "treatments": [
                    {"name": "fix", "unit_cost": 7, "applicable_states": [3, 4, 5], "resulting_state": 1}
                ],
                "threshold_policy": {"5": "fix"},
            }
        },
    }
    data.update(overrides)
    return data


def thing(state=3, quantity=10.0, weight=2.0):
    return Asset("T1", "thing", quantity, state, 5, 1000.0, weight)


# ----------------------------------------------------------------- Markov
def test_forecast_equals_matrix_power(example):
    _, config = example
    matrix = config.asset_types["pavement"].transition_matrix
    start = state_vector(2)
    forecast = forecast_distribution(matrix, start, 12)
    for n in (0, 1, 5, 12):
        assert forecast[n] == pytest.approx(start @ np.linalg.matrix_power(matrix, n))
    assert forecast.sum(axis=1) == pytest.approx(np.ones(13))


def test_remaining_life_three_state_chain_by_hand():
    # From state 2: geometric with p = 0.5 -> 2 years. From state 1: 2 + 2 = 4 years.
    simple = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]
    assert expected_remaining_life(simple) == pytest.approx([4.0, 2.0, 0.0])
    # t2 = 1 / 0.2 = 5;  t1 = 1 + 0.6 t1 + 0.3 t2  ->  t1 = 2.5 / 0.4 = 6.25
    skipping = [[0.6, 0.3, 0.1], [0.0, 0.8, 0.2], [0.0, 0.0, 1.0]]
    assert expected_remaining_life(skipping) == pytest.approx([6.25, 5.0, 0.0])


def test_remaining_life_is_infinite_when_failure_is_not_certain():
    trapped = [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    life = expected_remaining_life(trapped)
    assert np.isinf(life[0]) and np.isinf(life[1]) and life[2] == 0.0


def test_condition_index_scale():
    assert condition_index(state_vector(1)) == pytest.approx(100.0)
    assert condition_index(state_vector(5)) == pytest.approx(0.0)
    assert condition_index(np.array([0.5, 0.0, 0.0, 0.0, 0.5])) == pytest.approx(50.0)


def test_estimated_matrix_counts_and_rows_sum_to_one():
    pairs = [(1, 1)] * 3 + [(1, 2)] + [(2, 2), (2, 3), (3, 3), (3, 4), (3, 4), (3, 1)]
    result = estimate_transition_matrix(pairs)
    assert result.matrix.sum(axis=1) == pytest.approx(np.ones(5))
    assert result.matrix[0, :2] == pytest.approx([0.75, 0.25])
    assert result.matrix[1, 1:3] == pytest.approx([0.5, 0.5])
    assert result.matrix[2, 2:4] == pytest.approx([1 / 3, 2 / 3])  # (3, 1) excluded as treated
    assert result.excluded_improvements == 1
    assert result.unobserved_states == [4, 5]
    assert result.matrix[3, 3] == 1.0 and result.matrix[4, 4] == 1.0
    kept = estimate_transition_matrix(pairs, drop_improvements=False)
    assert kept.matrix[2] == pytest.approx([0.25, 0, 0.25, 0.5, 0])
    with pytest.raises(ValidationError):
        estimate_transition_matrix([(0, 2)])


def test_estimation_recovers_generating_matrix(example):
    _, config = example
    results, skipped = estimate_from_csv(INSPECTIONS)
    assert skipped == 0 and set(results) == set(config.asset_types)
    for name, result in results.items():
        assert result.matrix.sum(axis=1) == pytest.approx(np.ones(5))
        assert np.abs(result.matrix - config.asset_types[name].transition_matrix).max() < 0.12


# -------------------------------------------------------- lifecycle cost
def test_do_nothing_npv_matches_annuity_formula():
    config = parse_config(simple_config())
    model = build_model(thing(state=3), config.asset_types["thing"])
    result = evaluate_policy(model, np.zeros(5, dtype=int), 3, 0.05)
    beta = 1 / 1.05
    assert result.npv == pytest.approx(10 * 3 * (1 + beta + beta**2))  # 30 per year, 3 years
    assert result.treatment_npv == 0.0
    failed = build_model(thing(state=5), config.asset_types["thing"])
    # agency 5 + weight 2 x user 10 = 25 per unit, 10 units
    assert evaluate_policy(failed, np.zeros(5, dtype=int), 3, 0.0).npv == pytest.approx(750.0)


def test_dp_one_year_horizon_by_hand():
    data = simple_config(horizon_years=1)
    data["asset_types"]["thing"]["terminal_cost_fraction"] = [0, 0, 0.1, 0.2, 0.5]
    config = parse_config(data)
    model = build_model(thing(state=5), config.asset_types["thing"])
    dp = solve_dp(model, 1, 0.05)
    # none: 250 this year + 500 terminal / 1.05;  fix: 70 + 10 this year + 0 terminal
    assert dp.q[0, 4, 0] == pytest.approx(250 + 500 / 1.05)
    assert dp.q[0, 4, 1] == pytest.approx(80.0)
    assert dp.value[0, 4] == pytest.approx(80.0) and model.actions[dp.policy[0, 4]] == "fix"
    # state 3: none = 30 + 100/1.05 = 125.2 ; fix = 70 + 10 = 80
    assert dp.value[0, 2] == pytest.approx(80.0)
    # state 1: nothing to do, 10 this year
    assert dp.value[0, 0] == pytest.approx(10.0) and dp.policy[0, 0] == 0
    assert np.isinf(dp.q[0, 0, 1])  # "fix" not applicable in state 1


def test_dp_cost_never_exceeds_any_fixed_policy(example):
    assets, config = example
    h, r = config.horizon_years, config.discount_rate
    for asset in assets:
        atype = config.asset_types[asset.type]
        model = build_model(asset, atype)
        dp = solve_dp(model, h, r)
        optimum = dp.value[0, asset.condition_state - 1]
        assert evaluate_policy(model, dp.policy, h, r).npv == pytest.approx(optimum)
        fixed = [
            np.zeros(5, dtype=int),
            stationary_policy(model, atype.threshold_policy),
            worst_first_rule(model, 4),
            worst_first_rule(model, 3),
        ]
        # also every "apply treatment k wherever applicable" policy
        for k in range(1, len(model.actions)):
            fixed.append(np.where(model.next_state[:, k] >= 0, k, 0))
        for policy in fixed:
            assert optimum <= evaluate_policy(model, policy, h, r).npv + 1e-6


def test_plan_orders_unconstrained_costs(example):
    assets, config = example
    plan = plan_network(assets, config, runs=5, seed=0)
    npv = plan.unconstrained_npv
    assert npv["optimal"] <= min(npv["do-nothing"], npv["worst-first"], npv["threshold"]) + 1e-6
    assert plan.unconstrained_treatment_npv["do-nothing"] == 0.0


# ------------------------------------------------------------- budgeting
def test_fund_in_order_is_greedy_and_respects_budget():
    costs = np.array([50.0, 70.0, 30.0, 10.0])
    funded = fund_in_order(np.array([0, 1, 2, 3]), costs, 100.0)
    assert funded.tolist() == [True, False, True, True]  # 70 skipped, cheaper ones still fit
    assert costs[funded].sum() <= 100.0
    assert fund_in_order(np.array([0, 1, 2, 3]), costs, None).all()
    assert not fund_in_order(np.array([0, 1]), costs[:2], 0.0).any()


@pytest.mark.parametrize("budget", [0, 150_000, 500_000, 2_000_000, 10_000_000])
def test_work_program_never_exceeds_budget(example, budget):
    assets, config = example
    plan = plan_network(assets, config, budget=budget, runs=20, seed=3)
    assert sum(item.cost for item in plan.funded) <= budget + 1e-6
    bcrs = [item.bcr for item in plan.program]
    assert bcrs == sorted(bcrs, reverse=True)
    assert all(item.benefit > 0 and item.cost > 0 for item in plan.program)
    for outcome in plan.outcomes.values():
        assert outcome.max_annual_spend <= budget + 1e-6
        assert np.all(outcome.spend <= budget + 1e-6)
    if budget == 0:
        assert plan.funded == []
        assert plan.outcomes["optimal"].npv_mean == pytest.approx(plan.outcomes["do-nothing"].npv_mean)


def test_simulation_agrees_with_exact_results(example):
    assets, config = example
    network = Network(assets, config)
    forecast = forecast_network(assets, config)
    nothing = network.simulate("do-nothing", budget=None, runs=400, seed=5)
    assert np.abs(nothing.condition_index - forecast.condition_index).max() < 2.0
    assert nothing.npv_mean == pytest.approx(network.unconstrained("do-nothing")[0], rel=0.02)
    assert np.all(nothing.spend == 0) and np.all(nothing.backlog == 0)
    # with no budget limit the simulated optimal policy reproduces the DP value
    optimal = network.simulate("optimal", budget=None, runs=400, seed=5)
    assert optimal.npv_mean == pytest.approx(network.unconstrained("optimal")[0], rel=0.03)
    assert np.all(optimal.backlog == 0)
    again = network.simulate("optimal", budget=None, runs=400, seed=5)
    assert again.npv_mean == optimal.npv_mean  # seeded


def test_forecast_network_weights_and_remaining_life(example):
    assets, config = example
    forecast = forecast_network(assets, config, years=10)
    assert forecast.network_distribution.sum(axis=1) == pytest.approx(np.ones(11))
    total = sum(a.replacement_cost for a in assets)
    share_failed = sum(a.replacement_cost for a in assets if a.condition_state == 5) / total
    assert forecast.network_distribution[0, 4] == pytest.approx(share_failed)
    assert np.all(np.diff(forecast.condition_index) < 0)  # deteriorates every year
    assert forecast.remaining_life["PV-10"] == pytest.approx(1 / 0.30)  # state 4, p(fail) = 0.30
    assert forecast.remaining_life["PV-06"] == 0.0


# ------------------------------------------------------------ validation
def _broken(mutate):
    data = simple_config()
    mutate(data)
    return data


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d["asset_types"]["thing"].update(transition_matrix=[[0.5, 0.4], [0, 1]]), "sums to"),
        (lambda d: d["asset_types"]["thing"].update(transition_matrix=np.eye(4).tolist()), "5x5"),
        (lambda d: d["asset_types"]["thing"].update(agency_cost_per_unit=[1, 2]), "list of 5"),
        (lambda d: d["asset_types"]["thing"]["treatments"][0].update(applicable_states=[1]),
         "would not improve"),
        (lambda d: d["asset_types"]["thing"].update(threshold_policy={"5": "magic"}), "unknown treatment"),
        (lambda d: d["asset_types"]["thing"].update(threshold_policy={"2": "fix"}), "only applicable"),
        (lambda d: d.update(discount_rate=-0.1), ">= 0"),
        (lambda d: d.update(asset_types={}), "non-empty"),
    ],
)
def test_config_validation_errors_are_helpful(mutate, fragment):
    with pytest.raises(ValidationError) as info:
        parse_config(_broken(mutate))
    assert fragment in str(info.value)


def test_asset_csv_validation(tmp_path, example):
    _, config = example
    header = "asset_id,type,quantity,condition_state,age_years,replacement_cost,criticality_weight\n"
    cases = {
        "asset_id,type\nA,pavement\n": "missing required column",
        header + "A,pavement,10,7,1,100,1\n": "integer from 1 to 5",
        header + "A,pavement,10,2,1,100,1\nA,pavement,10,2,1,100,1\n": "duplicate asset_id",
        header + "A,tunnel,10,2,1,100,1\n": "not defined in the configuration",
        header + "A,pavement,lots,2,1,100,1\n": "must be a number",
    }
    for index, (text, fragment) in enumerate(cases.items()):
        path = tmp_path / f"bad{index}.csv"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValidationError) as info:
            load_assets(path, config)
        assert fragment in str(info.value)


# -------------------------------------------------------------------- CLI
def test_cli_forecast_plan_and_estimate(tmp_path, capsys):
    forecast_json, plan_json, program_csv, estimate_json = (
        tmp_path / n for n in ("forecast.json", "plan.json", "program.csv", "estimate.json")
    )
    assert main(["forecast", str(ASSETS), "--config", str(CONFIG), "--json", str(forecast_json)]) == 0
    assert "EXPECTED YEARS UNTIL FAILED STATE" in capsys.readouterr().out
    assert len(json.loads(forecast_json.read_text())["network_condition_index"]) == 21

    code = main(["plan", str(ASSETS), "--config", str(CONFIG), "--budget", "2000000", "--runs", "10",
                 "--csv", str(program_csv), "--json", str(plan_json)])
    assert code == 0
    assert "WORK PROGRAM" in capsys.readouterr().out
    with program_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and sum(float(r["cost"]) for r in rows if r["funded"] == "yes") <= 2_000_000
    exported = json.loads(plan_json.read_text())
    assert set(exported["budget_constrained"]) == {"do-nothing", "worst-first", "threshold", "optimal"}

    assert main(["estimate", str(INSPECTIONS), "--json", str(estimate_json)]) == 0
    assert "maximum likelihood" in capsys.readouterr().out
    matrix = json.loads(estimate_json.read_text())["types"]["bridge"]["transition_matrix"]
    assert np.array(matrix).sum(axis=1) == pytest.approx(np.ones(5), abs=1e-5)


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    assert main(["forecast", str(tmp_path / "none.csv"), "--config", str(CONFIG)]) == 2
    assert "error:" in capsys.readouterr().err
