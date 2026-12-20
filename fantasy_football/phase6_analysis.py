"""Bet ledgers, signal diagnostics, and Monte Carlo orchestration for Phase 6."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .phase6_montecarlo import (
    MARKETS,
    PRICING,
    STAKING,
    SeasonArrays,
    american_to_net,
    baseline_strategy,
    pooled_arrays,
    repeat_strategy,
    sample_strategies,
    settle,
    simulate,
    summarize,
)

MARGIN_BUCKETS = (0.0, 1.5, 3.0, 5.0, np.inf)
TOTAL_BUCKETS = (0.0, 1.0, 2.0, 3.5, np.inf)
MARKET_SETS = {
    "Spread": (1, 0, 0),
    "Total": (0, 1, 0),
    "Moneyline": (0, 0, 1),
    "Spread + total": (1, 1, 0),
    "Spread + moneyline": (1, 0, 1),
    "Total + moneyline": (0, 1, 1),
    "All three": (1, 1, 1),
}


def bet_ledger(
    forecasts: pd.DataFrame, spread_threshold: float, total_threshold: float
) -> pd.DataFrame:
    """List every baseline bet on played games with its settlement."""
    played = forecasts[forecasts["played"]]
    rows = []
    for game in played.itertuples(index=False):
        margin_gap = game.model_margin - game.spread_line
        total_gap = game.model_total - game.total_line
        home = margin_gap > 0
        team = game.home_team if home else game.away_team
        side = 1.0 if home else -1.0
        handicap = -side * game.spread_line
        common = {
            "season": game.season,
            "week": game.week,
            "game_id": game.game_id,
            "gameday": game.gameday,
        }
        if abs(margin_gap) >= spread_threshold:
            rows.append(
                {
                    **common,
                    "market": "spread",
                    "pick": f"{team} {handicap:+.1f}",
                    "odds": game.home_spread_odds if home else game.away_spread_odds,
                    "model": game.model_margin,
                    "line": game.spread_line,
                    "gap": abs(margin_gap),
                    "cover": side * (game.result - game.spread_line),
                }
            )
            rows.append(
                {
                    **common,
                    "market": "moneyline",
                    "pick": f"{team} to win",
                    "odds": game.home_moneyline if home else game.away_moneyline,
                    "model": game.model_margin,
                    "line": game.spread_line,
                    "gap": abs(margin_gap),
                    "cover": side * game.result,
                }
            )
        if abs(total_gap) >= total_threshold:
            over = total_gap > 0
            rows.append(
                {
                    **common,
                    "market": "total",
                    "pick": f"{'Over' if over else 'Under'} {game.total_line:.1f}",
                    "odds": game.over_odds if over else game.under_odds,
                    "model": game.model_total,
                    "line": game.total_line,
                    "gap": abs(total_gap),
                    "cover": (1.0 if over else -1.0) * (game.total - game.total_line),
                }
            )
    ledger = pd.DataFrame(rows)
    ledger["profit_units"] = settle(
        ledger["cover"].to_numpy(), american_to_net(ledger["odds"].to_numpy())
    )
    ledger["outcome"] = np.select(
        [ledger["cover"] > 0, ledger["cover"] < 0], ["win", "loss"], "push"
    )
    return ledger.sort_values(["season", "week", "game_id", "market"]).reset_index(
        drop=True
    )


def ledger_summary(ledger: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return record, units won, and return on stake for one-unit bets."""
    grouped = ledger.groupby(keys)
    table = grouped.agg(
        bets=("profit_units", "size"),
        wins=("outcome", lambda values: int((values == "win").sum())),
        losses=("outcome", lambda values: int((values == "loss").sum())),
        pushes=("outcome", lambda values: int((values == "push").sum())),
        profit_units=("profit_units", "sum"),
    ).reset_index()
    table["win_rate"] = table["wins"] / (table["wins"] + table["losses"])
    table["return_on_stake"] = table["profit_units"] / table["bets"]
    return table


def signal_slope(forecasts: pd.DataFrame) -> dict[str, float]:
    """Regress the closing-line error on the model gap through the origin.

    A slope near one means the model's disagreement with the line is real; a
    slope near zero means the line already holds everything the model knows.
    """
    played = forecasts[forecasts["played"]]
    output: dict[str, float] = {"games": len(played)}
    pairs = {
        "margin": (
            played["model_margin"] - played["spread_line"],
            played["result"] - played["spread_line"],
        ),
        "total": (
            played["model_total"] - played["total_line"],
            played["total"] - played["total_line"],
        ),
    }
    for name, (gap, error) in pairs.items():
        slope = float((gap * error).sum() / (gap**2).sum())
        residual = error - slope * gap
        variance = float((residual**2).sum() / (len(gap) - 1) / (gap**2).sum())
        output[f"{name}_slope"] = slope
        output[f"{name}_slope_se"] = float(np.sqrt(variance))
    return output


def line_profile(forecasts: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Describe how the model's margins sit against the closing spreads.

    A slope of the model margin on the spread below one means the model rates
    favorites lower than the market does, so its spread bets lean to underdogs.
    """
    played = forecasts[forecasts["played"]]
    margin, spread = played["model_margin"], played["spread_line"]
    gap = margin - spread
    bets = gap.abs() >= threshold
    on_underdog = bets & (np.sign(gap) != np.sign(spread)) & (spread != 0)
    return {
        "games": len(played),
        "model_margin_sd": float(margin.std()),
        "spread_sd": float(spread.std()),
        "model_total_sd": float(played["model_total"].std()),
        "total_line_sd": float(played["total_line"].std()),
        "slope_of_model_margin_on_spread": float(margin.cov(spread) / spread.var()),
        "spread_bets": int(bets.sum()),
        "share_of_spread_bets_on_underdog": float(on_underdog.sum() / bets.sum()),
    }


def _wilson(wins: int, decided: int) -> tuple[float, float]:
    if decided == 0:
        return float("nan"), float("nan")
    z = 1.959964
    rate = wins / decided
    center = (rate + z**2 / (2 * decided)) / (1 + z**2 / decided)
    spread = z * np.sqrt(rate * (1 - rate) / decided + z**2 / (4 * decided**2))
    spread /= 1 + z**2 / decided
    return center - spread, center + spread


def signal_buckets(forecasts: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return the model side's win rate by size of its disagreement with the line."""
    played = forecasts[forecasts["played"]]
    markets = {
        "spread": (
            played["model_margin"] - played["spread_line"],
            played["result"] - played["spread_line"],
            MARGIN_BUCKETS,
        ),
        "total": (
            played["model_total"] - played["total_line"],
            played["total"] - played["total_line"],
            TOTAL_BUCKETS,
        ),
    }
    rows = []
    for market, (gap, error, edges) in markets.items():
        cover = np.sign(gap) * error
        for low, high in pairwise(edges):
            inside = (gap.abs() >= low) & (gap.abs() < high)
            wins = int((cover[inside] > 0).sum())
            losses = int((cover[inside] < 0).sum())
            lower, upper = _wilson(wins, wins + losses)
            name = f"{low:g}+" if np.isinf(high) else f"{low:g} to {high:g}"
            rows.append(
                {
                    "sample": label,
                    "market": market,
                    "bucket": name,
                    "bucket_low": low,
                    "wins": wins,
                    "losses": losses,
                    "win_rate": wins / max(wins + losses, 1),
                    "ci_low": lower,
                    "ci_high": upper,
                }
            )
    return pd.DataFrame(rows)


def null_error_pool(raw_dir: Path, first_season: int, last_season: int) -> np.ndarray:
    """Return historical closing-line errors for margin and total."""
    columns = ["season", "game_type", "result", "total", "spread_line", "total_line"]
    games = pd.read_csv(raw_dir / "games.csv", usecols=columns)
    keep = (
        (games["game_type"] == "REG")
        & games["season"].between(first_season, last_season)
        & games["result"].notna()
        & games["spread_line"].notna()
        & games["total_line"].notna()
    )
    games = games[keep]
    return np.column_stack(
        [games["result"] - games["spread_line"], games["total"] - games["total_line"]]
    )  # (m, 2)


def _return_on_stake(output: dict[str, np.ndarray]) -> np.ndarray:
    staked = output["staked"].sum(axis=1)
    profit = output["profit"].sum(axis=1)
    return np.divide(profit, staked, out=np.full_like(profit, np.nan), where=staked > 0)


def describe(output: dict[str, np.ndarray]) -> dict[str, float]:
    """Summarize season return, return on stake, volume, and drawdown."""
    summary = summarize(output["season_return"])
    stake_return = _return_on_stake(output)
    summary["median_return_on_stake"] = float(np.nanmedian(stake_return))
    summary["mean_return_on_stake"] = float(np.nanmean(stake_return))
    summary["median_bets"] = float(np.median(output["bets"].sum(axis=1)))
    summary["median_max_drawdown"] = float(np.median(output["max_drawdown"]))
    summary["p95_max_drawdown"] = float(np.quantile(output["max_drawdown"], 0.95))
    return summary


def describe_baseline(output: dict[str, np.ndarray]) -> dict[str, object]:
    """Report the single baseline season by market and in total."""
    report: dict[str, object] = {}
    for position, market in enumerate(MARKETS):
        bets = float(output["bets"][0, position])
        wins = float(output["wins"][0, position])
        losses = float(output["losses"][0, position])
        staked = float(output["staked"][0, position])
        profit = float(output["profit"][0, position])
        report[market] = {
            "bets": int(bets),
            "wins": int(wins),
            "losses": int(losses),
            "pushes": int(bets - wins - losses),
            "return_on_bankroll": profit,
            "return_on_stake": profit / staked if staked else float("nan"),
        }
    report["all"] = {
        "bets": int(output["bets"][0].sum()),
        "return_on_bankroll": float(output["season_return"][0]),
        "return_on_stake": float(_return_on_stake(output)[0]),
        "max_drawdown": float(output["max_drawdown"][0]),
    }
    return report


def _group_summaries(
    output: dict[str, np.ndarray], plans: dict[str, np.ndarray]
) -> dict[str, dict[str, dict[str, float]]]:
    returns = output["season_return"]
    used = np.stack(
        [plans["use_spread"], plans["use_total"], plans["use_moneyline"]], axis=1
    )
    groups: dict[str, dict[str, dict[str, float]]] = {"markets": {}}
    for name, pattern in MARKET_SETS.items():
        mask = (used == np.array(pattern, dtype=bool)).all(axis=1)
        groups["markets"][name] = summarize(returns[mask])
    groups["staking"] = {
        name: summarize(returns[plans["staking"] == code])
        for code, name in enumerate(STAKING)
    }
    groups["pricing"] = {
        name: summarize(returns[plans["pricing"] == code])
        for code, name in enumerate(PRICING)
    }
    return groups


def run_monte_carlo(
    current: SeasonArrays,
    history: dict[int, SeasonArrays],
    roster_view: SeasonArrays | None,
    errors: np.ndarray,
    thresholds: dict[str, float],
    draws: int,
    baseline_draws: int,
    history_draws: int,
    random_seed: int,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run every simulation in the plan; return the summary and figure inputs.

    ``roster_view`` is the sensitivity season without late injury information;
    pass ``None`` to skip it.
    """
    rng = np.random.default_rng(random_seed)
    seeds = current.model_margin.shape[0]
    spread_max = thresholds["spread_max"]
    total_max = thresholds["total_max"]
    base = baseline_strategy(thresholds["spread"], thresholds["total"])
    plans = sample_strategies(rng, draws, seeds, spread_max, total_max)

    realized = simulate(current, plans, rng)
    resampled = simulate(current, plans, rng, resample="within_week")
    null = simulate(current, plans, rng, null_errors=errors)

    baseline = simulate(current, base, rng)
    by_market = {
        market: simulate(
            current,
            baseline_strategy(thresholds["spread"], thresholds["total"], (market,)),
            rng,
        )
        for market in MARKETS
    }
    by_seed = []
    for seed in range(seeds):
        plan = dict(base)
        plan["seed"] = np.array([seed])
        by_seed.append(float(simulate(current, plan, rng)["season_return"][0]))
    repeated = repeat_strategy(base, baseline_draws)
    baseline_resampled = simulate(current, repeated, rng, resample="within_week")
    baseline_null = simulate(current, repeated, rng, null_errors=errors)
    actual = float(baseline["season_return"][0])
    percentile = float((baseline_null["season_return"] <= actual).mean())

    seasons: dict[str, object] = {}
    season_draws: dict[int, np.ndarray] = {}
    for season, arrays in history.items():
        season_plans = sample_strategies(rng, history_draws, 1, spread_max, total_max)
        output = simulate(arrays, season_plans, rng)
        season_draws[season] = output["season_return"]
        seasons[str(season)] = {
            "games": len(arrays.game_id),
            "baseline": describe_baseline(simulate(arrays, base, rng)),
            "strategies": describe(output),
        }

    pooled = pooled_arrays([*history.values(), current])
    pooled_plans = sample_strategies(rng, draws, 1, spread_max, total_max)
    long_run = simulate(pooled, pooled_plans, rng, resample="pooled", week=current.week)
    pooled_baseline = simulate(pooled, base, rng, limit_to_bankroll=False)
    pooled_resampled = simulate(
        pooled, repeated, rng, resample="within_week", limit_to_bankroll=False
    )
    pooled_stake_return = _return_on_stake(pooled_resampled)
    long_run_baseline = simulate(
        pooled, repeated, rng, resample="pooled", week=current.week
    )

    sensitivity: dict[str, object] = {}
    if roster_view is not None:
        roster_plans = sample_strategies(rng, history_draws, 1, spread_max, total_max)
        roster_output = describe(simulate(roster_view, roster_plans, rng))
        sensitivity = {
            "baseline": describe_baseline(simulate(roster_view, base, rng)),
            "strategies": roster_output,
        }

    summary: dict[str, object] = {
        "draws": {
            "realized": draws,
            "resampled": draws,
            "no_edge_null": draws,
            "long_run": draws,
            "baseline_resampled": baseline_draws,
            "baseline_null": baseline_draws,
            "pooled_baseline_resampled": baseline_draws,
            "long_run_baseline": baseline_draws,
            "per_history_season": history_draws,
            "roster_view": history_draws if sensitivity else 0,
            "total_simulated_seasons": 4 * draws
            + 4 * baseline_draws
            + (len(history) + bool(sensitivity)) * history_draws,
        },
        "baseline": describe_baseline(baseline),
        "baseline_single_market_runs": {
            market: describe_baseline(output)[market]
            for market, output in by_market.items()
        },
        "baseline_return_by_seed": by_seed,
        "baseline_resampled": describe(baseline_resampled),
        "baseline_null": describe(baseline_null),
        "baseline_percentile_in_null": percentile,
        "realized": describe(realized),
        "realized_groups": _group_summaries(realized, plans),
        "resampled": describe(resampled),
        "no_edge_null": describe(null),
        "seasons": seasons,
        "pooled_baseline": describe_baseline(pooled_baseline),
        "pooled_baseline_return_on_stake_interval": [
            float(np.quantile(pooled_stake_return, 0.025)),
            float(np.quantile(pooled_stake_return, 0.975)),
        ],
        "long_run": describe(long_run),
        "long_run_baseline": describe(long_run_baseline),
        "roster_view": sensitivity,
    }
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    used = np.stack(
        [plans["use_spread"], plans["use_total"], plans["use_moneyline"]], axis=1
    )
    figure_inputs: dict[str, object] = {
        "path_quantiles": np.quantile(realized["path"], quantiles, axis=0),
        "baseline_path": baseline["path"][0],
        "realized_returns": realized["season_return"],
        "resampled_returns": resampled["season_return"],
        "null_returns": null["season_return"],
        "baseline_null_returns": baseline_null["season_return"],
        "baseline_resampled_returns": baseline_resampled["season_return"],
        "long_run_returns": long_run["season_return"],
        "long_run_baseline_returns": long_run_baseline["season_return"],
        "season_returns": {**season_draws, "current": realized["season_return"]},
        "market_sets": {
            name: realized["season_return"][
                (used == np.array(pattern, dtype=bool)).all(axis=1)
            ]
            for name, pattern in MARKET_SETS.items()
        },
        "plans": plans,
        "realized": realized,
    }
    return summary, figure_inputs
