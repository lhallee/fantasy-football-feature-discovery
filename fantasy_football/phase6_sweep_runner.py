"""Run the stacked learners and adjacent strategies of ``plan_v2_adjacent``.

    python -m fantasy_football.phase6_sweep_runner

It reads the weekly player projections that ``phase6_runner`` writes, refits
every game learner before each week, scores every strategy on development and
held-out seasons, and runs the Monte Carlo for the two selected learners.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CURRENT_SEASON
from .phase6_analysis import null_error_pool, run_monte_carlo
from .phase6_data import FIRST_ACTIVE_LIST_SEASON, build_weekly_table, load_schedule
from .phase6_figures import (
    development_versus_holdout,
    learner_accuracy,
    return_distribution,
    strategy_holdout,
)
from .phase6_montecarlo import season_arrays
from .phase6_runner import FIRST_BET_SEASON, NULL_POOL_FIRST_SEASON, forecasts_by_seed
from .phase6_stack import (
    COVER_LEARNERS,
    MISS_LEARNERS,
    SCORE_LEARNERS,
    cover_forecasts,
    game_frame,
    line_error_scales,
    load_injury_probabilities,
    miss_forecasts,
    score_forecasts,
    stack_frame,
    team_feature_names,
    team_features,
    upset_forecasts,
)
from .phase6_sweep import (
    BLEND_MEMBERS,
    FORECASTERS,
    MINIMUM_DEVELOPMENT_BETS,
    MINIMUM_HOLDOUT_BETS,
    STRATEGY_LABELS,
    build_units,
    decide,
    evaluate_units,
    forecast_accuracy_table,
    forecast_gaps,
    markets_of,
    pooled_strategy_table,
    strategy_gaps,
)

DEVELOPMENT_SEASONS = (2021, 2024)
SWEEP_SEED = 20261220
MONTE_CARLO_FAMILIES = ("stack", "line_aware")
BASE_LEARNERS = {
    "stack_blend": BLEND_MEMBERS,
    "stack_ridge_rescaled": ("stack_ridge",),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fantasy_football.phase6_sweep_runner"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--season", type=int, default=CURRENT_SEASON)
    parser.add_argument("--draws", type=int, default=250_000)
    parser.add_argument("--baseline-draws", type=int, default=100_000)
    parser.add_argument("--history-draws", type=int, default=50_000)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--null-draws", type=int, default=20_000)
    parser.add_argument("--skip-monte-carlo", action="store_true")
    parser.add_argument(
        "--redraw",
        action="store_true",
        help="redraw figures 07-09 from the saved tables without refitting",
    )
    return parser


def injury_run(root: Path) -> Path:
    """Return the Phase 4 run directory that holds the injury predictions."""
    runs = sorted((root / "experiments" / "phase4" / "runs").glob("*final-ranking-v2"))
    if not runs:
        raise FileNotFoundError("No Phase 4 final-ranking-v2 run directory found.")
    return runs[-1]


def learner_forecasts(
    predictions: pd.DataFrame,
    table: pd.DataFrame,
    schedule: pd.DataFrame,
    injury: pd.DataFrame,
    first_period: int,
    only: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit the game learners from one set of player projections.

    Returns the long forecast frame and the one-row-per-game feature frame.
    ``only`` restricts the fit to the named base learners.
    """
    features = team_features(predictions, table, injury)
    games = game_frame(features, schedule)
    pick = lambda group: {
        name: factory for name, factory in group.items() if only is None or name in only
    }
    parts = []
    if pick(SCORE_LEARNERS):
        frame = stack_frame(features, schedule)
        parts.append(score_forecasts(frame, first_period, pick(SCORE_LEARNERS), print))
    if pick(MISS_LEARNERS):
        parts.append(miss_forecasts(games, first_period, pick(MISS_LEARNERS), print))
    if pick(COVER_LEARNERS):
        parts.append(cover_forecasts(games, first_period, pick(COVER_LEARNERS), print))
    return pd.concat(parts, ignore_index=True), games


def master_frame(reference: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Return played games with the reference forecast and the absence inputs."""
    names = [
        f"{side}_{name}" for side in ("home", "away") for name in team_feature_names()
    ]
    absences = [name for name in names if "_out_" in name]
    frame = reference.merge(games.loc[:, ["game_id", *absences]], on="game_id")
    frame = frame[frame["played"]].sort_values(["period", "game_id"])
    return frame.reset_index(drop=True)


def engine_frame(
    master: pd.DataFrame, gap: tuple[np.ndarray, np.ndarray], scales: pd.DataFrame
) -> pd.DataFrame:
    """Return a forecast frame in the layout the Monte Carlo engine reads."""
    frame = master.drop(columns=["margin_sd", "total_sd"]).merge(scales, on="period")
    frame = frame.sort_values(["period", "game_id"]).reset_index(drop=True)
    if not frame["game_id"].equals(master["game_id"]):
        raise ValueError("Games moved while attaching the line error scales.")
    frame["model_margin"] = frame["spread_line"] + gap[0]
    frame["model_total"] = frame["total_line"] + gap[1]
    return frame


def monte_carlo_for(
    strategy: str,
    units: list,
    seed_gaps: list[tuple[np.ndarray, np.ndarray]],
    masters: list[pd.DataFrame],
    scales: pd.DataFrame,
    development: np.ndarray,
    errors: np.ndarray,
    arguments: argparse.Namespace,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run the plan_v1 Monte Carlo on one strategy's forecasts."""
    season = arguments.season
    frames = [engine_frame(m, gap, scales) for m, gap in zip(masters, seed_gaps)]
    current = season_arrays([frame[frame["season"] == season] for frame in frames])
    first = frames[0]
    history = {
        int(year): season_arrays([first[first["season"] == year]])
        for year in sorted(first.loc[first["season"] < season, "season"].unique())
    }
    by_market = {unit.market: unit.threshold for unit in markets_of(units, strategy)}
    margin_gap, total_gap = (np.abs(gap[development]) for gap in seed_gaps[0])
    thresholds = {
        "spread": by_market["spread"],
        "total": by_market["total"],
        "spread_max": float(np.quantile(margin_gap, 0.85)),
        "total_max": float(np.quantile(total_gap, 0.85)),
    }
    summary, inputs = run_monte_carlo(
        current,
        history,
        None,
        errors,
        thresholds,
        arguments.draws,
        arguments.baseline_draws,
        arguments.history_draws,
        SWEEP_SEED,
    )
    summary["thresholds"] = thresholds
    return summary, inputs


def draw_figures(
    unit_table: pd.DataFrame,
    pooled: pd.DataFrame,
    accuracy: pd.DataFrame,
    decision: dict,
    evaluation: dict,
    spans: tuple[str, str],
    figures: Path,
) -> float:
    """Draw the three sweep figures and return the average no-edge return."""
    note = (
        f"Learners refit before every week; closing lines from nflverse. Held out: "
        f"{evaluation['holdout_games']} games through {evaluation['last_game']}. "
        f"Past results do not predict future returns."
    )
    held = pooled[pooled["group"] == "holdout"]
    wide = unit_table.pivot(index="unit", columns="group", values="return_on_stake")
    bets = unit_table.pivot(index="unit", columns="group", values="bets")
    facts = unit_table[unit_table["group"] == "holdout"].set_index("unit")
    eligible = (bets["development"] >= MINIMUM_DEVELOPMENT_BETS) & (
        bets["holdout"] >= MINIMUM_HOLDOUT_BETS
    )
    scatter = pd.DataFrame(
        {
            "unit": wide.index,
            "development": wide["development"].to_numpy(),
            "holdout": wide["holdout"].to_numpy(),
            "blind": facts.loc[wide.index, "blind"].to_numpy(),
            "label": [
                f"{STRATEGY_LABELS[facts.loc[name, 'strategy']]}, "
                f"{facts.loc[name, 'market']}"
                for name in wide.index
            ],
        }
    )[eligible.loc[wide.index].to_numpy()]
    settled = facts[facts["bets"] > 0]
    no_edge = float(np.average(settled["no_edge_mean"], weights=settled["bets"]))
    strategy_holdout(held, no_edge, spans[1], note, figures / "07_adjacent_holdout.png")
    development_versus_holdout(
        scatter, decision, spans, note, figures / "08_development_vs_holdout.png"
    )
    learner_accuracy(
        accuracy[accuracy["group"].isin(["development", "holdout"])],
        spans,
        note,
        figures / "09_learner_accuracy.png",
    )
    return no_edge


def redraw(artifacts: Path, figures: Path) -> None:
    """Redraw the sweep figures from the saved tables and refresh the summary."""
    summary = json.loads((artifacts / "adjacent_summary.json").read_text("utf-8"))
    evaluation = summary["evaluation"]
    spans = (
        f"{DEVELOPMENT_SEASONS[0]}\u2013{DEVELOPMENT_SEASONS[1]}",
        f"{DEVELOPMENT_SEASONS[1] + 1}\u2013{evaluation['season']}",
    )
    summary["no_edge_average_return_on_stake"] = draw_figures(
        pd.read_csv(artifacts / "adjacent_units.csv"),
        pd.read_csv(artifacts / "adjacent_strategies.csv"),
        pd.read_csv(artifacts / "adjacent_accuracy.csv"),
        summary["decision"],
        evaluation,
        spans,
        figures,
    )
    (artifacts / "adjacent_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Fit every learner, score every strategy, and write tables and figures."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    season = arguments.season
    raw_dir = root / "data" / "raw"
    output = root / "experiments" / "phase6"
    artifacts = output / "artifacts"
    figures = output / "figures"
    if arguments.redraw:
        redraw(artifacts, figures)
        return
    rng = np.random.default_rng(SWEEP_SEED)

    table = build_weekly_table(root, season)
    schedule = load_schedule(raw_dir, FIRST_ACTIVE_LIST_SEASON, season)
    predictions = pd.read_parquet(artifacts / "player_predictions.parquet")
    injury = load_injury_probabilities(injury_run(root))
    references = forecasts_by_seed(predictions, table, schedule, season, "active")
    past = predictions[predictions["season"] < season]
    current = predictions[predictions["season"] == season]
    seeds = sorted(current["seed"].unique())
    first_period = FIRST_BET_SEASON * 100

    first_seed = pd.concat([past, current[current["seed"] == seeds[0]]])
    forecasts, games = learner_forecasts(
        first_seed, table, schedule, injury, first_period
    )
    upsets = upset_forecasts(games, first_period, progress=print)
    master = master_frame(references[0], games)
    gaps = forecast_gaps(master, forecasts)
    strategies = strategy_gaps(master, gaps)
    years = master["season"].to_numpy()
    development = (years >= DEVELOPMENT_SEASONS[0]) & (years <= DEVELOPMENT_SEASONS[1])
    holdout = years > DEVELOPMENT_SEASONS[1]
    groups = {"development": development}
    groups.update({str(y): years == y for y in sorted(np.unique(years[holdout]))})
    groups["holdout"] = holdout
    spans = (
        f"{DEVELOPMENT_SEASONS[0]}\u2013{DEVELOPMENT_SEASONS[1]}",
        f"{DEVELOPMENT_SEASONS[1] + 1}\u2013{season}",
    )

    units = build_units(master, strategies, upsets, development)
    errors = null_error_pool(raw_dir, NULL_POOL_FIRST_SEASON, DEVELOPMENT_SEASONS[1])
    unit_table, null_returns = evaluate_units(
        units, master, groups, errors, rng, arguments.resamples, arguments.null_draws
    )
    decision = decide(unit_table, null_returns["holdout"], "development", "holdout")
    pooled = pooled_strategy_table(units, master, groups, rng, arguments.resamples)
    accuracy = forecast_accuracy_table(master, gaps, groups)
    accuracy.insert(1, "label", accuracy["strategy"].map(STRATEGY_LABELS))

    gap_rows = [
        pd.DataFrame(
            {
                "game_id": master["game_id"],
                "season": master["season"],
                "week": master["week"],
                "strategy": name,
                "margin_gap": margin,
                "total_gap": total,
            }
        )
        for name, (margin, total) in gaps.items()
    ]
    pd.concat(gap_rows).to_csv(
        artifacts / "adjacent_forecast_gaps.csv", index=False, float_format="%.4f"
    )
    unit_table.to_csv(
        artifacts / "adjacent_units.csv", index=False, float_format="%.5f"
    )
    pooled.to_csv(
        artifacts / "adjacent_strategies.csv", index=False, float_format="%.5f"
    )
    accuracy.to_csv(
        artifacts / "adjacent_accuracy.csv", index=False, float_format="%.4f"
    )

    evaluation = {
        "season": season,
        "games": len(master),
        "development_games": int(development.sum()),
        "holdout_games": int(holdout.sum()),
        "last_game": str(master["gameday"].max().date()),
        "strategies": len(strategies) + int(upsets["learner"].nunique()) + 2,
        "units": len(units),
        "null_error_pool_games": len(errors),
    }
    no_edge = draw_figures(
        unit_table, pooled, accuracy, decision, evaluation, spans, figures
    )

    chosen = {}
    dev_pool = pooled[pooled["group"] == "development"].set_index("strategy")
    for family in MONTE_CARLO_FAMILIES:
        members = [name for name, kind in FORECASTERS.items() if kind == family]
        chosen[family] = max(members, key=lambda n: dev_pool.loc[n, "return_on_stake"])
    summary: dict[str, object] = {
        "evaluation": evaluation,
        "no_edge_average_return_on_stake": no_edge,
        "decision": decision,
        "monte_carlo_selection": chosen,
        "monte_carlo": {},
    }

    if not arguments.skip_monte_carlo:
        needed = set()
        for name in chosen.values():
            needed.update(BASE_LEARNERS.get(name, (name,)))
        season_start = season * 100
        earlier = forecasts[
            forecasts["game_id"].isin(
                schedule.loc[schedule["period"] < season_start, "game_id"]
            )
        ]
        masters, seed_gaps = [master], [gaps]
        for position, seed in enumerate(seeds[1:], start=1):
            combined = pd.concat([past, current[current["seed"] == seed]])
            fresh, seed_games = learner_forecasts(
                combined, table, schedule, injury, season_start, needed
            )
            seed_master = master_frame(references[position], seed_games)
            wanted = earlier[earlier["learner"].isin(needed)]
            masters.append(seed_master)
            seed_gaps.append(forecast_gaps(seed_master, pd.concat([wanted, fresh])))
        scales = line_error_scales(games, first_period)
        engine_errors = null_error_pool(raw_dir, NULL_POOL_FIRST_SEASON, season - 1)
        for position, (family, name) in enumerate(chosen.items()):
            result, inputs = monte_carlo_for(
                name,
                units,
                [seed[name] for seed in seed_gaps],
                masters,
                scales,
                development,
                engine_errors,
                arguments,
            )
            summary["monte_carlo"][name] = result
            engine_note = (
                f"{STRATEGY_LABELS[name]} refit before every week; bets settled at "
                f"nflverse closing lines. {season} covers "
                f"{int((years == season).sum())} games through "
                f"{evaluation['last_game']}. Past results do not predict future returns."
            )
            return_distribution(
                inputs,
                result,
                arguments.draws,
                engine_note,
                figures / f"{10 + position}_{family}_return_distribution.png",
                subject=STRATEGY_LABELS[name],
            )

    (artifacts / "adjacent_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"evaluation": evaluation, "decision": decision}, indent=2))
    print(json.dumps({"monte_carlo_selection": chosen}, indent=2))


if __name__ == "__main__":
    main()
