"""Generate the SYNTHETIC inspection records in ``inspections.csv``.

The records are random draws from the illustrative transition matrices in
``config.json`` (plus a few "improved" pairs that mimic treated assets), so
that ``assettwin estimate`` has something to recover.  They are not real
inspection data.

Usage (from the repository root)::

    python examples/generate_inspections.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS_PER_TYPE = 60
YEARS = range(2018, 2026)  # eight annual inspections -> seven pairs per asset
TREATED_SHARE = 0.02


def main() -> None:
    """Write ``inspections.csv`` next to this script."""
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(2026)
    rows = []
    for type_name, spec in config["asset_types"].items():
        matrix = np.array(spec["transition_matrix"])
        for k in range(ASSETS_PER_TYPE):
            asset_id = f"{type_name[:2].upper()}-S{k + 1:03d}"
            state = int(rng.integers(1, 4))  # start in state 1-3
            for year in list(YEARS)[:-1]:
                if state > 1 and rng.random() < TREATED_SHARE:
                    new_state = 1  # treated between inspections
                else:
                    new_state = int(rng.choice(5, p=matrix[state - 1])) + 1
                rows.append([asset_id, type_name, year, state, year + 1, new_state])
                state = new_state
    with (HERE / "inspections.csv").open("w", newline="", encoding="utf-8") as handle:
        handle.write(
            "# SYNTHETIC, ILLUSTRATIVE DATA ONLY - random draws from the example transition "
            "matrices; not real inspection records.\n"
        )
        writer = csv.writer(handle)
        writer.writerow(["asset_id", "type", "year_from", "state_from", "year_to", "state_to"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
