"""Run the Phase 6 weekly retraining and game-market betting study.

    python -m fantasy_football.phase6_runner
    python -m fantasy_football.phase6_runner --reuse-predictions

The first form refits the model before every week (about 40 minutes on four
threads). The second reuses ``experiments/phase6/artifacts/player_predictions
.parquet`` and reruns the forecasts, simulations, and figures in a few minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CURRENT_SEASON
from .models import RANDOM_SEED
from .phase6_analysis import (
    bet_ledger,
    ledger_summary,
    line_profile,
    null_error_pool,
    run_monte_carlo,
    signal_buckets,
    signal_slope,
)
from .phase6_backtest import (
    forecast_accuracy,
    game_forecasts,
    player_accuracy,
    team_projections,
    walk_forward_predictions,
)
from .phase6_data import (
    FIRST_ACTIVE_LIST_SEASON,
    build_weekly_table,
    download_phase6_sources,
    load_schedule,
    write_manifest,
)
from .phase6_figures import (
    bankroll_fan,
    edge_by_gap,
    luck_check,
    market_comparison,
    return_distribution,
    season_comparison,
    summary_card,
)
from .phase6_montecarlo import PRICING, STAKING, season_arrays

BASELINE_SPREAD_THRESHOLD = 3.0
BASELINE_TOTAL_THRESHOLD = 2.0
SPREAD_THRESHOLD_MAX = 6.6
TOTAL_THRESHOLD_MAX = 4.7
FIRST_PREDICTION_SEASON = 2020
FIRST_BET_SEASON = 2021
NULL_POOL_FIRST_SEASON = 2010
MONTE_CARLO_SEED = 20261219
PREDICTION_COLUMNS = [
    "season",
    "period",
    "game_id",
    "team",
    "opponent",
    "player_id",
    "full_name",
    "position",
    "status",
    "played",
    "points",
    "prediction",
    "seed",
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fantasy_football.phase6_runner")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--season", type=int, default=CURRENT_SEASON)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--draws", type=int, default=250_000)
    parser.add_argument("--baseline-draws", type=int, default=100_000)
    parser.add_argument("--history-draws", type=int, default=50_000)
    parser.add_argument("--reuse-predictions", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    return parser


def fit_predictions(table: pd.DataFrame, season: int, seeds: int) -> pd.DataFrame:
    """Refit before every week: one seed for history, several for the season."""
    periods = sorted(table["period"].unique())
    history = [p for p in periods if FIRST_PREDICTION_SEASON <= p // 100 < season]
    current = [p for p in periods if p // 100 == season]
    frames = [walk_forward_predictions(table, history, RANDOM_SEED, print)]
    for offset in range(seeds):
        frames.append(
            walk_forward_predictions(table, current, RANDOM_SEED + offset, print)
        )
    predictions = pd.concat(frames, ignore_index=True).loc[:, PREDICTION_COLUMNS]
    predictions["prediction"] = predictions["prediction"].astype("float32")
    return predictions


def forecasts_by_seed(
    predictions: pd.DataFrame,
    table: pd.DataFrame,
    schedule: pd.DataFrame,
    season: int,
    view: str,
) -> list[pd.DataFrame]:
    """Return one all-season forecast frame per current-season seed."""
    history = predictions[predictions["season"] < season]
    current = predictions[predictions["season"] == season]
    frames = []
    for seed in sorted(current["seed"].unique()):
        combined = pd.concat([history, current[current["seed"] == seed]])
        projections = team_projections(combined, table, view)
        frames.append(game_forecasts(projections, schedule, FIRST_BET_SEASON * 100))
    return frames


def _week_labels(forecasts: pd.DataFrame) -> list[str]:
    weeks = sorted(forecasts.loc[forecasts["played"], "week"].unique())
    return ["Start", *[str(int(week)) for week in weeks]]


def _draw_sample(inputs: dict, size: int, seed: int) -> pd.DataFrame:
    """Return a random sample of strategy draws with their realized outcomes."""
    plans = inputs["plans"]
    realized = inputs["realized"]
    rng = np.random.default_rng(seed)
    total = len(plans["seed"])
    rows = np.sort(rng.choice(total, size=min(size, total), replace=False))
    frame = pd.DataFrame({name: values[rows] for name, values in plans.items()})
    frame["staking"] = np.array(STAKING)[frame["staking"]]
    frame["pricing"] = np.array(PRICING)[frame["pricing"]]
    frame["season_return"] = realized["season_return"][rows]
    frame["staked"] = realized["staked"].sum(axis=1)[rows]
    frame["bets"] = realized["bets"].sum(axis=1)[rows]
    frame["max_drawdown"] = realized["max_drawdown"][rows]
    frame["season_return_resampled"] = inputs["resampled_returns"][rows]
    frame["season_return_no_edge"] = inputs["null_returns"][rows]
    return frame


def main() -> None:
    """Run downloads, refits, forecasts, simulations, and figures."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    season = arguments.season
    raw_dir = root / "data" / "raw"
    output = root / "experiments" / "phase6"
    artifacts = output / "artifacts"
    figures = output / "figures"
    artifacts.mkdir(parents=True, exist_ok=True)

    manifest = download_phase6_sources(raw_dir, season, arguments.force_download)
    write_manifest(manifest, output / "data_manifest.json")
    table = build_weekly_table(root, season)
    schedule = load_schedule(raw_dir, FIRST_ACTIVE_LIST_SEASON, season)

    prediction_path = artifacts / "player_predictions.parquet"
    if arguments.reuse_predictions and prediction_path.is_file():
        predictions = pd.read_parquet(prediction_path)
    else:
        predictions = fit_predictions(table, season, arguments.seeds)
        predictions.to_parquet(prediction_path, index=False)

    active = forecasts_by_seed(predictions, table, schedule, season, "active")
    roster = forecasts_by_seed(predictions, table, schedule, season, "roster")[0]
    base = active[0]
    played = base[base["played"]]
    current_games = played[played["season"] == season]
    history_games = played[played["season"] < season]
    history_seasons = sorted(history_games["season"].unique())
    history_label = f"{history_seasons[0]}\u2013{history_seasons[-1]}"

    accuracy = pd.concat(
        [
            forecast_accuracy(base).assign(view="active"),
            forecast_accuracy(roster).assign(view="roster"),
        ]
    )
    accuracy.to_csv(artifacts / "forecast_accuracy.csv", index=False)
    player_accuracy(predictions, table).to_csv(
        artifacts / "player_accuracy.csv", index=False, float_format="%.4f"
    )
    forecast_columns = [
        "game_id",
        "season",
        "week",
        "gameday",
        "away_team",
        "home_team",
        "away_score",
        "home_score",
        "result",
        "total",
        "spread_line",
        "total_line",
        "home_spread_odds",
        "away_spread_odds",
        "over_odds",
        "under_odds",
        "home_moneyline",
        "away_moneyline",
        "home_projection",
        "away_projection",
        "model_margin",
        "model_total",
        "margin_sd",
        "total_sd",
        "played",
    ]
    base.loc[:, forecast_columns].to_csv(
        artifacts / "game_forecasts.csv", index=False, float_format="%.4f"
    )
    seed_frames = [
        frame.loc[
            frame["season"] == season, ["game_id", "model_margin", "model_total"]
        ].assign(seed_index=index)
        for index, frame in enumerate(active)
    ]
    pd.concat(seed_frames).to_csv(
        artifacts / "game_forecasts_current_by_seed.csv",
        index=False,
        float_format="%.4f",
    )

    buckets = pd.concat(
        [
            signal_buckets(history_games, history_label),
            signal_buckets(current_games, str(season)),
        ]
    )
    buckets.to_csv(artifacts / "signal_buckets.csv", index=False)
    ledger = bet_ledger(played, BASELINE_SPREAD_THRESHOLD, BASELINE_TOTAL_THRESHOLD)
    ledger[ledger["season"] == season].to_csv(
        artifacts / f"baseline_bets_{season}.csv", index=False, float_format="%.4f"
    )
    by_season = ledger_summary(ledger, ["season", "market"])
    by_season.to_csv(
        artifacts / "baseline_by_season.csv", index=False, float_format="%.4f"
    )

    current = season_arrays([f[f["season"] == season] for f in active])
    history = {
        int(year): season_arrays([base[base["season"] == year]])
        for year in history_seasons
    }
    roster_view = season_arrays([roster[roster["season"] == season]])
    errors = null_error_pool(raw_dir, NULL_POOL_FIRST_SEASON, season - 1)
    thresholds = {
        "spread": BASELINE_SPREAD_THRESHOLD,
        "total": BASELINE_TOTAL_THRESHOLD,
        "spread_max": SPREAD_THRESHOLD_MAX,
        "total_max": TOTAL_THRESHOLD_MAX,
    }
    summary, inputs = run_monte_carlo(
        current,
        history,
        roster_view,
        errors,
        thresholds,
        arguments.draws,
        arguments.baseline_draws,
        arguments.history_draws,
        MONTE_CARLO_SEED,
    )

    season_ledger = ledger[ledger["season"] == season]
    for market, group in season_ledger.groupby("market"):
        engine = summary["baseline"][market]
        if engine["bets"] != len(group) or not np.isclose(
            engine["return_on_bankroll"], 0.01 * group["profit_units"].sum()
        ):
            raise RuntimeError(f"Ledger and simulation disagree on {market}.")

    summary["evaluation"] = {
        "season": season,
        "games": len(current_games),
        "first_game": str(current_games["gameday"].min().date()),
        "last_game": str(current_games["gameday"].max().date()),
        "last_week": int(current_games["week"].max()),
        "model_seeds": len(active),
        "null_error_pool_games": len(errors),
        "thresholds": thresholds,
    }
    summary["signal"] = {
        history_label: signal_slope(history_games),
        str(season): signal_slope(current_games),
        "pooled": signal_slope(played),
    }
    summary["line_profile"] = {
        history_label: line_profile(history_games, BASELINE_SPREAD_THRESHOLD),
        str(season): line_profile(current_games, BASELINE_SPREAD_THRESHOLD),
    }
    (artifacts / "monte_carlo_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    labels = _week_labels(current_games)
    paths = pd.DataFrame(
        inputs["path_quantiles"].T - 1.0,
        columns=["p05", "p25", "median", "p75", "p95"],
    )
    paths.insert(0, "week", labels)
    paths["baseline"] = inputs["baseline_path"] - 1.0
    paths.to_csv(
        artifacts / "weekly_path_quantiles.csv", index=False, float_format="%.5f"
    )
    _draw_sample(inputs, 20_000, MONTE_CARLO_SEED).to_parquet(
        artifacts / "strategy_draws_sample.parquet", index=False
    )

    evaluation = summary["evaluation"]
    draws = arguments.draws
    note = (
        f"Fantasy-points model refit before every week; bets settled at nflverse "
        f"closing lines. {season} covers {evaluation['games']} games through "
        f"{evaluation['last_game']}. Past results do not predict future returns."
    )
    realized = summary["realized"]
    baseline = summary["baseline"]
    bankroll_fan(inputs, labels, draws, note, figures / "01_bankroll_by_week.png")
    return_distribution(
        inputs, summary, draws, note, figures / "02_return_distribution.png"
    )
    luck_check(
        inputs, summary, arguments.baseline_draws, note, figures / "03_luck_check.png"
    )
    edge_by_gap(buckets, season, history_label, note, figures / "04_edge_by_gap.png")
    season_comparison(inputs, summary, season, note, figures / "05_by_season.png")
    market_comparison(inputs, note, figures / "06_by_market.png")
    overall = baseline["all"]
    tiles = [
        (
            "Median plan",
            f"{100 * realized['median']:+.1f}%".replace("-", "\u2212"),
            "return on starting bankroll",
        ),
        (
            "Plans that made money",
            f"{100 * realized['share_profitable']:.0f}%",
            f"of {arguments.draws:,} simulated plans",
        ),
        (
            "Baseline plan",
            f"{100 * overall['return_on_bankroll']:+.1f}%".replace("-", "\u2212"),
            f"{overall['bets']} bets at 1% flat stakes",
        ),
        (
            "Luck check",
            f"{100 * summary['baseline_percentile_in_null']:.0f}%",
            "of no-edge seasons did worse",
        ),
    ]
    headline = f"Betting the fantasy model on NFL games, {season} season to date"
    summary_card(tiles, headline, note, figures / "00_summary.png")
    print(json.dumps(summary["evaluation"], indent=2))
    print(json.dumps({"baseline": baseline, "realized": realized}, indent=2))


if __name__ == "__main__":
    main()
