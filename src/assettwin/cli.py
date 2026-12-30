"""Command-line interface: ``assettwin forecast | plan | estimate``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .markov import estimate_from_csv
from .model import ValidationError, load_assets, load_config
from .network import forecast_network, plan_network
from .report import (
    estimate_to_dict,
    format_estimate,
    format_forecast,
    format_plan,
    write_json,
    write_program_csv,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="assettwin",
        description="Asset register with condition forecasting and lifecycle-cost planning.",
    )
    parser.add_argument("--version", action="version", version=f"assettwin {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    forecast = sub.add_parser("forecast", help="do-nothing condition forecast and remaining life")
    forecast.add_argument("assets", help="asset inventory CSV")
    forecast.add_argument("--config", required=True, help="configuration JSON")
    forecast.add_argument("--years", type=int, default=None,
                          help="forecast length (default: horizon_years from the configuration)")
    forecast.add_argument("--json", metavar="FILE", default=None, help="write full results as JSON")

    plan = sub.add_parser("plan", help="compare policies and build the work program")
    plan.add_argument("assets", help="asset inventory CSV")
    plan.add_argument("--config", required=True, help="configuration JSON")
    plan.add_argument("--budget", type=float, default=None,
                      help="annual treatment budget (overrides the configuration)")
    plan.add_argument("--runs", type=int, default=200, help="Monte Carlo runs (default 200)")
    plan.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    plan.add_argument("--csv", metavar="FILE", default=None, help="write the work program as CSV")
    plan.add_argument("--json", metavar="FILE", default=None, help="write full results as JSON")

    estimate = sub.add_parser("estimate", help="estimate transition matrices from inspections")
    estimate.add_argument("inspections", help="CSV of paired inspection records")
    estimate.add_argument("--keep-improvements", action="store_true",
                          help="keep pairs whose condition improved (default: exclude as treated)")
    estimate.add_argument("--json", metavar="FILE", default=None, help="write the matrices as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "estimate":
            results, skipped = estimate_from_csv(args.inspections, not args.keep_improvements)
            print(format_estimate(results, skipped))
            if args.json:
                write_json(estimate_to_dict(results, skipped), args.json)
                print(f"JSON results written to {args.json}")
            return 0

        config = load_config(args.config)
        assets = load_assets(args.assets, config)
        if args.command == "forecast":
            forecast = forecast_network(assets, config, args.years)
            print(format_forecast(forecast, assets, config))
            if args.json:
                write_json(forecast.to_dict(), args.json)
                print(f"JSON results written to {args.json}")
        else:
            plan = plan_network(assets, config, budget=args.budget, runs=args.runs, seed=args.seed)
            print(format_plan(plan, assets, config))
            if args.csv:
                write_program_csv(plan, args.csv)
                print(f"Work program written to {args.csv}")
            if args.json:
                write_json(plan.to_dict(), args.json)
                print(f"JSON results written to {args.json}")
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
