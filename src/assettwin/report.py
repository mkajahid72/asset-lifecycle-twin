"""Text reports, work-program CSV and JSON export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .markov import EstimationResult
from .model import N_STATES, STATE_LABELS, Asset, Config
from .network import POLICIES, Forecast, Plan

RULE = "=" * 92
LINE = "-" * 92


def _years_to_show(years: int) -> list[int]:
    """Every year up to 5, then every fifth year, plus the final year."""
    shown = [t for t in range(years + 1) if t <= 5 or t % 5 == 0]
    if years not in shown:
        shown.append(years)
    return shown


def _money(value: float) -> str:
    return f"{value:,.0f}"


def _life(value: float) -> str:
    return "   never" if not np.isfinite(value) else f"{value:8.1f}"


def _header(title: str, assets: list[Asset], config: Config) -> list[str]:
    total = sum(a.replacement_cost for a in assets)
    lines = [RULE, title, RULE]
    if config.note:
        lines.append(f"Note    : {config.note}")
    lines.append(
        f"Network : {len(assets)} assets, {len({a.type for a in assets})} types, "
        f"replacement value {_money(total)}"
    )
    return lines


def format_forecast(forecast: Forecast, assets: list[Asset], config: Config) -> str:
    """Text report of the do-nothing forecast."""
    out = _header("ASSET CONDITION FORECAST - no intervention (Markov deterioration)", assets, config)
    out.append("States  : " + ", ".join(f"{i + 1} = {label}" for i, label in enumerate(STATE_LABELS)))

    out += ["", "1. NETWORK CONDITION BY YEAR (share of replacement value in each state)", LINE]
    out.append(f"{'Year':>4}" + "".join(f"{'S' + str(s + 1):>8}" for s in range(N_STATES))
               + f"{'Poor+failed':>13}{'Condition index':>17}")
    for t in _years_to_show(forecast.years):
        d = forecast.network_distribution[t]
        out.append(
            f"{t:>4}" + "".join(f"{100 * p:7.1f}%" for p in d)
            + f"{100 * (d[3] + d[4]):12.1f}%{forecast.condition_index[t]:17.1f}"
        )

    out += ["", "2. CONDITION INDEX BY ASSET TYPE (100 = as new, 0 = failed)", LINE]
    names = list(forecast.condition_index_by_type)
    out.append(f"{'Year':>4}" + "".join(f"{name[:14]:>16}" for name in names))
    for t in _years_to_show(forecast.years):
        out.append(f"{t:>4}" + "".join(f"{forecast.condition_index_by_type[n][t]:16.1f}" for n in names))

    out += ["", "3. EXPECTED YEARS UNTIL FAILED STATE, BY STARTING STATE", LINE]
    out.append(f"{'Type':<16}" + "".join(f"{'from S' + str(s + 1):>10}" for s in range(N_STATES)))
    for name, life in forecast.remaining_life_by_type.items():
        out.append(f"{name[:15]:<16}" + "".join(f"  {_life(v)}" for v in life))

    out += ["", "4. ASSETS CLOSEST TO FAILURE (expected remaining service life, years)", LINE]
    out.append(f"{'Asset':<8}{'Name':<34}{'Type':<14}{'State':>6}{'Age':>6}{'Remaining':>11}")
    ranked = sorted(assets, key=lambda a: (forecast.remaining_life[a.asset_id], a.asset_id))
    for asset in ranked[:10]:
        out.append(
            f"{asset.asset_id[:7]:<8}{asset.name[:33]:<34}{asset.type[:13]:<14}"
            f"{asset.condition_state:>6}{asset.age_years:>6.0f}   {_life(forecast.remaining_life[asset.asset_id])}"
        )
    if len(ranked) > 10:
        out.append(f"... {len(ranked) - 10} more assets in the JSON export")
    out.append("")
    return "\n".join(out)


def format_plan(plan: Plan, assets: list[Asset], config: Config) -> str:
    """Text report of the policy comparison and work program."""
    out = _header("LIFECYCLE COST PLAN - policy comparison and work program", assets, config)
    budget = "unlimited" if plan.budget is None else _money(plan.budget) + " per year"
    out.append(
        f"Settings: horizon {plan.horizon} years, discount rate {100 * plan.discount_rate:.1f}%, "
        f"treatment budget {budget}"
    )

    out += ["", "1. EXPECTED LIFECYCLE COST WITHOUT A BUDGET LIMIT (exact, discounted NPV)", LINE]
    out.append(f"{'Policy':<14}{'Total NPV':>16}{'of which treatments':>22}{'vs do-nothing':>16}")
    base = plan.unconstrained_npv["do-nothing"]
    for policy in POLICIES:
        npv = plan.unconstrained_npv[policy]
        out.append(
            f"{policy:<14}{_money(npv):>16}{_money(plan.unconstrained_treatment_npv[policy]):>22}"
            f"{100 * (npv / base - 1) if base else 0.0:15.1f}%"
        )
    out.append("  optimal = per-asset finite-horizon dynamic programme; it is a lower bound for the others.")

    seed = "none" if plan.seed is None else str(plan.seed)
    out += ["", f"2. WITH THE ANNUAL BUDGET (Monte Carlo, {plan.runs} runs, seed {seed})", LINE]
    out.append(
        f"{'Policy':<14}{'Mean NPV':>16}{'Std dev':>13}{'Avg spend/yr':>15}{'Avg backlog/yr':>16}"
        f"{'Final CI':>10}{'Final poor':>12}"
    )
    for policy in POLICIES:
        o = plan.outcomes[policy]
        out.append(
            f"{policy:<14}{_money(o.npv_mean):>16}{_money(o.npv_std):>13}{_money(o.spend.mean()):>15}"
            f"{_money(o.backlog.mean()):>16}{o.condition_index[-1]:10.1f}{100 * o.poor_share[-1]:11.1f}%"
        )
    out.append("  backlog = cost of treatments the policy called for but the budget could not fund;")
    out.append("  CI = value-weighted condition index (100 = as new); poor = value share in states 4-5.")

    out += ["", "3. NETWORK CONDITION INDEX BY YEAR UNDER EACH POLICY (with the annual budget)", LINE]
    out.append(f"{'Year':>4}" + "".join(f"{p:>14}" for p in POLICIES))
    for t in _years_to_show(plan.horizon):
        out.append(f"{t:>4}" + "".join(f"{plan.outcomes[p].condition_index[t]:14.1f}" for p in POLICIES))

    funded = plan.funded
    deferred = [item for item in plan.program if not item.funded]
    out += ["", "4. RECOMMENDED YEAR-1 WORK PROGRAM (optimal policy, ranked by benefit-cost ratio)", LINE]
    if not plan.program:
        out.append("No treatment is economically justified in year 1.")
    else:
        out.append(
            f"{'Rank':>4} {'Asset':<8}{'Name':<30}{'State':>5}  {'Treatment':<16}{'Cost':>12}"
            f"{'Benefit':>13}{'BCR':>7}  Funded"
        )
        for item in plan.program:
            out.append(
                f"{item.rank:>4} {item.asset_id[:7]:<8}{item.name[:29]:<30}{item.condition_state:>5}  "
                f"{item.treatment[:15]:<16}{_money(item.cost):>12}{_money(item.benefit):>13}"
                f"{item.bcr:7.2f}  {'yes' if item.funded else 'no'}"
            )
        out.append("")
        out.append(
            f"Funded: {len(funded)} treatments, {_money(sum(i.cost for i in funded))}"
            + ("" if plan.budget is None else f" of {_money(plan.budget)} budget")
            + f".  Deferred (backlog): {len(deferred)} treatments, "
            f"{_money(sum(i.cost for i in deferred))}."
        )
        out.append("  benefit = expected NPV saved by treating now rather than a year later, net of its cost.")
    out.append("")
    return "\n".join(out)


def format_estimate(results: dict[str, EstimationResult], skipped: int = 0) -> str:
    """Text report of estimated transition matrices."""
    out = [RULE, "TRANSITION MATRIX ESTIMATION - count-based maximum likelihood", RULE]
    if skipped:
        out.append(f"Skipped {skipped} pair(s) that were not exactly one year apart.")
    for name, result in results.items():
        out += ["", f"Type: {name}   ({int(result.counts.sum())} one-year inspection pairs used"
                + (f", {result.excluded_improvements} improving pairs excluded as treated)"
                   if result.excluded_improvements else ")")]
        out.append(f"{'from/to':>9}" + "".join(f"{'S' + str(s + 1):>8}" for s in range(N_STATES))
                   + f"{'pairs':>9}")
        for i in range(N_STATES):
            out.append(
                f"{'S' + str(i + 1):>9}" + "".join(f"{p:8.3f}" for p in result.matrix[i])
                + f"{int(result.counts[i].sum()):>9}"
            )
        if result.unobserved_states:
            states = ", ".join(f"S{s}" for s in result.unobserved_states)
            out.append(f"  warning: no observations from {states}; row set to 'stay in state'.")
    out.append("")
    return "\n".join(out)


def estimate_to_dict(results: dict[str, EstimationResult], skipped: int = 0) -> dict[str, Any]:
    """JSON-serialisable estimation results."""
    return {
        "skipped_pairs": skipped,
        "types": {
            name: {
                "transition_matrix": [[round(float(p), 6) for p in row] for row in r.matrix],
                "counts": r.counts.astype(int).tolist(),
                "unobserved_states": r.unobserved_states,
                "excluded_improvements": r.excluded_improvements,
            }
            for name, r in results.items()
        },
    }


def write_program_csv(plan: Plan, path: str | Path) -> None:
    """Write the year-1 work program to a CSV file."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["rank", "asset_id", "name", "type", "condition_state", "treatment", "cost",
             "benefit", "benefit_cost_ratio", "funded"]
        )
        for item in plan.program:
            writer.writerow(
                [item.rank, item.asset_id, item.name, item.type, item.condition_state,
                 item.treatment, f"{item.cost:.2f}", f"{item.benefit:.2f}", f"{item.bcr:.4f}",
                 "yes" if item.funded else "no"]
            )


def write_json(data: dict[str, Any], path: str | Path) -> None:
    """Write ``data`` to ``path`` as indented JSON."""
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
