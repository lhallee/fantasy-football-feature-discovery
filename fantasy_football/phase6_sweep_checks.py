"""Describe two patterns the adjacent-strategy sweep saw but did not select.

    python -m fantasy_football.phase6_sweep_checks

Betting against the stacked learner's totals and betting against the team with
more projected points inactive both stayed above break-even in development and
held-out seasons. These checks ask whether a plain lean (unders, favorites)
explains either one. They were chosen after the held-out results were seen, so
they describe the patterns and test nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CURRENT_SEASON
from .phase6_data import FIRST_ACTIVE_LIST_SEASON, build_weekly_table, load_schedule
from .phase6_runner import forecasts_by_seed
from .phase6_stack import game_frame, load_injury_probabilities, team_features
from .phase6_sweep import (
    Outcomes,
    Unit,
    build_units,
    outcomes,
    strategy_gaps,
    unit_profit,
)
from .phase6_sweep_runner import DEVELOPMENT_SEASONS, injury_run, master_frame

TOTAL_UNITS = ("fade_stack_ridge:total", "fade_sum_ols:total")
ABSENCE_UNITS = ("absences_against:spread", "absences_against:moneyline")


def record(profit: np.ndarray, placed: np.ndarray) -> dict[str, float]:
    """Return bets, record, return on stake, and its standard error."""
    settled = profit[placed]
    bets = len(settled)
    spread = settled.std(ddof=1) / np.sqrt(bets) if bets > 1 else float("nan")
    return {
        "bets": bets,
        "wins": int((settled > 0).sum()),
        "losses": int((settled < 0).sum()),
        "return_on_stake": float(settled.mean()) if bets else float("nan"),
        "standard_error": float(spread),
    }


def variant(unit: Unit, side: np.ndarray) -> Unit:
    """Return the unit's market with another set of sides."""
    return Unit(unit.strategy, unit.family, unit.market, side, unit.threshold)


def total_variants(unit: Unit) -> dict[str, np.ndarray]:
    """Return the sides that separate a totals fade from a lean to one side."""
    side = unit.side
    every = np.ones_like(side)
    return {
        "all bets": side,
        "bets on the under": np.where(side < 0, side, 0.0),
        "bets on the over": np.where(side > 0, side, 0.0),
        "under on every game": -every,
        "over on every game": every,
        "under on games not bet": np.where(side == 0, -1.0, 0.0),
    }


def spread_variants(unit: Unit, spread_line: np.ndarray) -> dict[str, np.ndarray]:
    """Return the sides that separate an absence bet from a lean to favorites."""
    side = unit.side
    favorite = np.sign(spread_line)
    on_favorite = (side != 0) & (side == favorite)
    return {
        "all bets": side,
        "bets on the favorite": np.where(on_favorite, side, 0.0),
        "bets on the underdog": np.where((side != 0) & ~on_favorite, side, 0.0),
        "favorite on every game": favorite,
        "favorite on the same games": np.where(side != 0, favorite, 0.0),
    }


def check_table(
    units: dict[str, Unit],
    played: Outcomes,
    groups: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Return every variant's record in every group of games."""
    rows = []
    everything = np.ones(len(played.spread_line), dtype=bool)
    for name in (*TOTAL_UNITS, *ABSENCE_UNITS):
        unit = units[name]
        if unit.market == "total":
            sides = total_variants(unit)
        else:
            sides = spread_variants(unit, played.spread_line)
        for label, side in sides.items():
            profit = unit_profit(variant(unit, side), played, everything)
            for group, mask in groups.items():
                facts = record(profit, mask & (side != 0))
                rows.append({"unit": name, "variant": label, "group": group, **facts})
    return pd.DataFrame(rows)


def saved_gaps(path: Path, games: pd.Series) -> dict[str, tuple[np.ndarray, ...]]:
    """Read the forecast gaps the sweep saved, aligned to ``games``."""
    frame = pd.read_csv(path)
    gaps = {}
    for name, group in frame.groupby("strategy"):
        aligned = group.set_index("game_id").reindex(games)
        if aligned["margin_gap"].isna().all() and aligned["total_gap"].isna().all():
            raise ValueError(f"No saved gaps match the games for {name}.")
        gaps[str(name)] = (
            aligned["margin_gap"].to_numpy("float64"),
            aligned["total_gap"].to_numpy("float64"),
        )
    return gaps


def main() -> None:
    """Rebuild the two units from saved forecasts and write the check table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--season", type=int, default=CURRENT_SEASON)
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    season = arguments.season
    artifacts = root / "experiments" / "phase6" / "artifacts"

    table = build_weekly_table(root, season)
    schedule = load_schedule(root / "data" / "raw", FIRST_ACTIVE_LIST_SEASON, season)
    predictions = pd.read_parquet(artifacts / "player_predictions.parquet")
    current = predictions[predictions["season"] == season]
    first = pd.concat(
        [
            predictions[predictions["season"] < season],
            current[current["seed"] == current["seed"].min()],
        ]
    )
    injury = load_injury_probabilities(injury_run(root))
    reference = forecasts_by_seed(predictions, table, schedule, season, "active")[0]
    games = game_frame(team_features(first, table, injury), schedule)
    master = master_frame(reference, games)

    gaps = saved_gaps(artifacts / "adjacent_forecast_gaps.csv", master["game_id"])
    years = master["season"].to_numpy()
    development = (years >= DEVELOPMENT_SEASONS[0]) & (years <= DEVELOPMENT_SEASONS[1])
    no_upsets = pd.DataFrame({"learner": [], "game_id": []})
    built = build_units(master, strategy_gaps(master, gaps), no_upsets, development)
    units = {unit.name: unit for unit in built}

    groups = {"development": development}
    for year in sorted(np.unique(years[years > DEVELOPMENT_SEASONS[1]])):
        groups[str(year)] = years == year
    groups["holdout"] = years > DEVELOPMENT_SEASONS[1]
    groups["all"] = np.ones(len(master), dtype=bool)
    checks = check_table(units, outcomes(master), groups)
    checks.to_csv(
        artifacts / "adjacent_posthoc_checks.csv", index=False, float_format="%.5f"
    )
    shown = checks[checks["group"].isin(["development", "holdout", "all"])]
    print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
