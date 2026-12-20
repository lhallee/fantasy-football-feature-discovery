"""Adjacent betting strategies scored against the closing line.

A strategy turns forecasts into a side per game. A unit is one strategy in one
market, settled with one-unit flat stakes at closing prices. Units are chosen
on development seasons and judged on later seasons they did not see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .phase6_montecarlo import (
    MARKETS,
    american_to_net,
    fair_home_probability,
    no_edge_results,
    ranked_margin_errors,
    settle,
    within_week_resample,
)
from .phase6_stack import SLOTS

FORECASTERS = {
    "sum_ols": "reference",
    "stack_ridge": "stack",
    "stack_boost_shallow": "stack",
    "stack_boost_deep": "stack",
    "stack_trees": "stack",
    "stack_blend": "stack",
    "stack_ridge_rescaled": "stack",
    "sum_ols_rescaled": "rescaled_reference",
    "miss_ridge": "line_aware",
    "miss_boost": "line_aware",
    "cover_logit": "line_aware",
    "cover_boost": "line_aware",
}
BLEND_MEMBERS = ("stack_ridge", "stack_boost_shallow", "stack_trees")
STRATEGY_LABELS = {
    "sum_ols": "Summed projections (original)",
    "sum_ols_rescaled": "Summed projections, rescaled",
    "stack_ridge": "Stacked ridge",
    "stack_boost_shallow": "Stacked boosting, shallow",
    "stack_boost_deep": "Stacked boosting, deep",
    "stack_trees": "Stacked extra trees",
    "stack_blend": "Stacked blend",
    "stack_ridge_rescaled": "Stacked ridge, rescaled",
    "miss_ridge": "Line-miss ridge",
    "miss_boost": "Line-miss boosting",
    "cover_logit": "Cover classifier, logistic",
    "cover_boost": "Cover classifier, boosting",
    "fade_sum_ols": "Fade summed projections",
    "fade_stack_ridge": "Fade stacked ridge",
    "agree": "Both models agree",
    "favorites_only": "Favorites only",
    "absences_against": "Against the more injured team",
    "absences_with": "With the more injured team",
    "upset_logit": "Upset classifier, logistic",
    "upset_boost": "Upset classifier, boosting",
    "upset_sum_ols": "Upsets called by summed projections",
    "upset_stack_ridge": "Upsets called by stacked ridge",
}
SEEN = frozenset(
    {
        "sum_ols",
        "sum_ols_rescaled",
        "fade_sum_ols",
        "agree",
        "favorites_only",
        "upset_sum_ols",
    }
)
UPSET_MARGIN = 0.05
RESCALE_MINIMUM_GAMES = 64
MINIMUM_DEVELOPMENT_BETS = 100
MINIMUM_HOLDOUT_BETS = 50
SELECTED_UNITS = 3
NULL_BATCH = 2000


@dataclass(frozen=True, slots=True)
class Unit:
    """One strategy in one market; ``side`` is +1 home or over, -1 away or under."""

    strategy: str
    family: str
    market: str
    side: np.ndarray  # (g,) in {-1, 0, 1}
    threshold: float

    @property
    def name(self) -> str:
        """Return the strategy and market as one label."""
        return f"{self.strategy}:{self.market}"

    @property
    def blind(self) -> bool:
        """Return whether no result of this strategy was seen before the plan."""
        return self.strategy not in SEEN


def rescale_to_lines(
    forecast: np.ndarray, line: np.ndarray, period: np.ndarray, played: np.ndarray
) -> np.ndarray:
    """Stretch a forecast to the closing line's mean and spread in earlier games."""
    output = forecast.copy()
    for value in np.unique(period):
        earlier = (period < value) & played & np.isfinite(forecast)
        if earlier.sum() < RESCALE_MINIMUM_GAMES:
            continue
        current = period == value
        ratio = line[earlier].std() / forecast[earlier].std()
        centred = forecast[current] - forecast[earlier].mean()
        output[current] = line[earlier].mean() + ratio * centred
    return output


def forecast_gaps(
    games: pd.DataFrame, forecasts: pd.DataFrame
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return each forecasting strategy's margin and total gap to the line.

    ``games`` holds one row per game with the closing lines and the
    ``sum_ols`` forecast; ``forecasts`` is long with one row per game and
    learner. Gaps are aligned to ``games``; a missing forecast is NaN.
    """
    index = games["game_id"]
    spread = games["spread_line"].to_numpy("float64")
    total_line = games["total_line"].to_numpy("float64")
    period = games["period"].to_numpy()
    played = games["played"].to_numpy(bool)
    raw = {
        "sum_ols": (
            games["model_margin"].to_numpy("float64"),
            games["model_total"].to_numpy("float64"),
        )
    }
    for learner, group in forecasts.groupby("learner"):
        aligned = group.set_index("game_id").reindex(index)
        raw[str(learner)] = (
            aligned["model_margin"].to_numpy("float64"),
            aligned["model_total"].to_numpy("float64"),
        )
    if all(name in raw for name in BLEND_MEMBERS):
        raw["stack_blend"] = tuple(
            np.mean([raw[name][axis] for name in BLEND_MEMBERS], axis=0)
            for axis in range(2)
        )
    for name in ("stack_ridge", "sum_ols"):
        if name in raw:
            raw[f"{name}_rescaled"] = (
                rescale_to_lines(raw[name][0], spread, period, played),
                rescale_to_lines(raw[name][1], total_line, period, played),
            )
    return {
        name: (margin - spread, total - total_line)
        for name, (margin, total) in raw.items()
    }


def strategy_gaps(
    games: pd.DataFrame, gaps: dict[str, tuple[np.ndarray, np.ndarray]]
) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """Add contrarian and filter strategies; return family, margin gap, total gap."""
    empty = np.full(len(games), np.nan)
    spread = games["spread_line"].to_numpy("float64")
    output = {
        name: (FORECASTERS[name], margin, total)
        for name, (margin, total) in gaps.items()
    }
    for name in ("sum_ols", "stack_ridge"):
        margin, total = gaps[name]
        output[f"fade_{name}"] = ("contrarian", -margin, -total)
    first, second = gaps["sum_ols"], gaps["stack_ridge"]
    agreed = [
        np.where(np.sign(a) == np.sign(b), (a + b) / 2.0, np.nan)
        for a, b in zip(first, second)
    ]
    output["agree"] = ("filter", agreed[0], agreed[1])
    with_favorite = np.sign(first[0]) == np.sign(spread)
    output["favorites_only"] = (
        "filter",
        np.where(with_favorite, first[0], np.nan),
        empty,
    )
    out = {
        side: sum(games[f"{side}_out_{p.lower()}"].to_numpy("float64") for p in SLOTS)
        for side in ("home", "away")
    }
    against = -(out["home"] - out["away"])
    output["absences_against"] = ("filter", against, empty)
    output["absences_with"] = ("filter", -against, empty)
    return output


def build_units(
    games: pd.DataFrame,
    strategies: dict[str, tuple[str, np.ndarray, np.ndarray]],
    upsets: pd.DataFrame,
    development: np.ndarray,
) -> list[Unit]:
    """Turn gaps into bets with thresholds set on development games only."""
    units = []
    spread = games["spread_line"].to_numpy("float64")
    for strategy, (family, margin, total) in strategies.items():
        for market, gap in (
            ("spread", margin),
            ("total", total),
            ("moneyline", margin),
        ):
            live = np.isfinite(gap) & (gap != 0)
            if not (live & development).any():
                continue
            threshold = float(np.median(np.abs(gap[live & development])))
            chosen = live & (np.abs(gap) >= threshold)
            side = np.where(chosen, np.sign(gap), 0.0)
            units.append(Unit(strategy, family, market, side, threshold))
    for learner, group in upsets.groupby("learner"):
        aligned = group.set_index("game_id").reindex(games["game_id"])
        edge = (aligned["model_dog"] - aligned["fair_dog"]).to_numpy("float64")
        dog = np.where(aligned["dog_is_home"].to_numpy("float64") == 1.0, 1.0, -1.0)
        side = np.where(np.isfinite(edge) & (edge >= UPSET_MARGIN), dog, 0.0)
        units.append(Unit(str(learner), "upset", "moneyline", side, UPSET_MARGIN))
    for name in ("sum_ols", "stack_ridge"):
        margin = strategies[name][1] + spread  # the strategy's forecast margin
        outright = (
            np.isfinite(margin) & (spread != 0) & (np.sign(margin) == -np.sign(spread))
        )
        side = np.where(outright, np.sign(margin), 0.0)
        units.append(Unit(f"upset_{name}", "upset", "moneyline", side, 0.0))
    return units


@dataclass(frozen=True, slots=True)
class Outcomes:
    """Closing lines, prices, and results for a set of games."""

    spread_line: np.ndarray  # (g,)
    total_line: np.ndarray  # (g,)
    net_odds: np.ndarray  # (6, g): home and away spread, over, under, home and away win
    result: np.ndarray  # (..., g)
    total: np.ndarray  # (..., g)
    winner: np.ndarray  # (..., g) positive when the home team wins


def outcomes(games: pd.DataFrame) -> Outcomes:
    """Return the realized outcomes of played games."""
    names = ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds")
    names += ("home_moneyline", "away_moneyline")
    result = games["result"].to_numpy("float64")
    return Outcomes(
        spread_line=games["spread_line"].to_numpy("float64"),
        total_line=games["total_line"].to_numpy("float64"),
        net_odds=np.stack([american_to_net(games[name]) for name in names]),
        result=result,
        total=games["total"].to_numpy("float64"),
        winner=result,
    )


def unit_profit(unit: Unit, played: Outcomes, rows: np.ndarray) -> np.ndarray:
    """Return profit per game for one-unit stakes; zero where no bet is placed.

    ``rows`` selects the games of ``unit.side`` that ``played`` describes.
    """
    side = unit.side[rows]  # (g,)
    if unit.market == "spread":
        cover = side * (played.result - played.spread_line)
        price = np.where(side > 0, played.net_odds[0], played.net_odds[1])
    elif unit.market == "total":
        cover = side * (played.total - played.total_line)
        price = np.where(side > 0, played.net_odds[2], played.net_odds[3])
    else:
        cover = side * played.winner
        price = np.where(side > 0, played.net_odds[4], played.net_odds[5])
    return np.where(side != 0, settle(cover, price), 0.0)


def unit_record(unit: Unit, played: Outcomes, rows: np.ndarray) -> dict[str, float]:
    """Return bets, record, and return on stake for one unit on realized games."""
    profit = unit_profit(unit, played, rows)
    placed = unit.side[rows] != 0
    bets = int(placed.sum())
    return {
        "bets": bets,
        "wins": int((profit[placed] > 0).sum()),
        "losses": int((profit[placed] < 0).sum()),
        "pushes": int((profit[placed] == 0).sum()),
        "return_on_stake": float(profit.sum() / bets) if bets else float("nan"),
    }


def resampled_returns(
    unit: Unit,
    played: Outcomes,
    rows: np.ndarray,
    week: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    """Return on stake with games redrawn with replacement inside each week."""
    profit = unit_profit(unit, played, rows)
    placed = (unit.side[rows] != 0).astype("float64")
    index = within_week_resample(rng, week, draws)  # (n, g)
    staked = placed[index].sum(axis=1)
    return np.divide(
        profit[index].sum(axis=1), staked, out=np.full(draws, np.nan), where=staked > 0
    )


def no_edge_returns(
    units: list[Unit],
    played: Outcomes,
    rows: np.ndarray,
    errors: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    """Return on stake of every unit in shared no-edge replays of the games.

    All units face the same simulated results in a draw, so the best of many
    units can be compared with the best under no edge.
    """
    games = len(played.spread_line)
    fair_home = fair_home_probability(played.net_odds[4], played.net_odds[5])
    ranked = ranked_margin_errors(errors)
    bets = np.array([(unit.side[rows] != 0).sum() for unit in units], dtype="float64")
    returns = np.full((draws, len(units)), np.nan)
    for start in range(0, draws, NULL_BATCH):
        stop = min(start + NULL_BATCH, draws)
        shape = (stop - start, games)
        result, total, winner = no_edge_results(
            rng,
            np.broadcast_to(played.spread_line, shape),
            np.broadcast_to(played.total_line, shape),
            fair_home,
            errors,
            ranked,
        )
        simulated = Outcomes(
            played.spread_line,
            played.total_line,
            played.net_odds,
            result,
            total,
            winner,
        )
        for position, unit in enumerate(units):
            if bets[position]:
                profit = unit_profit(unit, simulated, rows).sum(axis=1)
                returns[start:stop, position] = profit / bets[position]
    return returns  # (n, u)


def forecast_accuracy_table(
    games: pd.DataFrame,
    gaps: dict[str, tuple[np.ndarray, np.ndarray]],
    groups: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compare each forecasting strategy with the closing line by group."""
    spread = games["spread_line"].to_numpy("float64")
    total_line = games["total_line"].to_numpy("float64")
    result = games["result"].to_numpy("float64")
    total = games["total"].to_numpy("float64")
    rows = []
    for strategy, (margin_gap, total_gap) in gaps.items():
        for group, mask in groups.items():
            keep = mask & np.isfinite(margin_gap) & np.isfinite(total_gap)
            margin = spread[keep] + margin_gap[keep]
            design = np.column_stack([np.ones(keep.sum()), spread[keep], margin])
            weights, *_ = np.linalg.lstsq(design, result[keep], rcond=None)
            residual = result[keep] - design @ weights
            covariance = residual @ residual / (keep.sum() - 3)
            covariance = covariance * np.linalg.inv(design.T @ design)
            error = result[keep] - spread[keep]
            slope = float(
                (margin_gap[keep] * error).sum() / (margin_gap[keep] ** 2).sum()
            )
            rows.append(
                {
                    "strategy": strategy,
                    "family": FORECASTERS[strategy],
                    "group": group,
                    "games": int(keep.sum()),
                    "model_margin_mae": float(np.abs(result[keep] - margin).mean()),
                    "line_margin_mae": float(np.abs(error).mean()),
                    "model_total_mae": float(
                        np.abs(total[keep] - total_line[keep] - total_gap[keep]).mean()
                    ),
                    "line_total_mae": float(
                        np.abs(total[keep] - total_line[keep]).mean()
                    ),
                    "margin_gap_sd": float(margin_gap[keep].std()),
                    "margin_error_slope_on_gap": slope,
                    "model_weight_beside_spread": float(weights[2]),
                    "model_weight_se": float(np.sqrt(covariance[2, 2])),
                }
            )
    return pd.DataFrame(rows)


def evaluate_units(
    units: list[Unit],
    games: pd.DataFrame,
    groups: dict[str, np.ndarray],
    errors: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
    null_draws: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score every unit by group; return the table and the no-edge draws.

    The no-edge draws use the last group in ``groups``, which is the holdout.
    """
    records = []
    null_returns: dict[str, np.ndarray] = {}
    for group, mask in groups.items():
        rows = np.flatnonzero(mask)
        played = outcomes(games.iloc[rows])
        week = pd.factorize(games["period"].to_numpy()[rows], sort=True)[0]
        simulated = no_edge_returns(units, played, rows, errors, rng, null_draws)
        null_returns[group] = simulated
        for position, unit in enumerate(units):
            record = unit_record(unit, played, rows)
            observed = record["return_on_stake"]
            draws = np.full(resamples, observed)
            if record["bets"]:
                draws = resampled_returns(unit, played, rows, week, rng, resamples)
                draws = draws[np.isfinite(draws)]
            record.update(
                {
                    "unit": unit.name,
                    "strategy": unit.strategy,
                    "family": unit.family,
                    "market": unit.market,
                    "blind": unit.blind,
                    "threshold": unit.threshold,
                    "group": group,
                    "interval_low": float(np.quantile(draws, 0.025)),
                    "interval_high": float(np.quantile(draws, 0.975)),
                    "no_edge_mean": float(simulated[:, position].mean()),
                    "no_edge_p_value": float(
                        (simulated[:, position] >= observed).mean()
                    ),
                }
            )
            records.append(record)
    return pd.DataFrame(records), null_returns


def decide(
    table: pd.DataFrame,
    null_returns: np.ndarray,
    development: str,
    holdout: str,
) -> dict[str, object]:
    """Apply the plan's selection and test; return the decision record.

    ``null_returns`` holds the holdout no-edge draws in the unit order of
    ``table`` within a group.
    """
    order = table[table["group"] == holdout]["unit"].tolist()
    wide = table.pivot(index="unit", columns="group", values="return_on_stake")
    bets = table.pivot(index="unit", columns="group", values="bets")
    facts = table[table["group"] == holdout].set_index("unit")
    eligible = (bets[development] >= MINIMUM_DEVELOPMENT_BETS) & (
        bets[holdout] >= MINIMUM_HOLDOUT_BETS
    )
    names = [name for name in order if eligible[name]]
    blind = [name for name in names if facts.loc[name, "blind"]]
    ranked = sorted(blind, key=lambda name: wide.loc[name, development], reverse=True)
    selected = [n for n in ranked[:SELECTED_UNITS] if wide.loc[n, development] > 0]
    level = 0.05 / SELECTED_UNITS
    tests = []
    for name in selected:
        row = facts.loc[name]
        tests.append(
            {
                "unit": name,
                "development_return_on_stake": float(wide.loc[name, development]),
                "holdout_return_on_stake": float(row["return_on_stake"]),
                "holdout_bets": int(row["bets"]),
                "holdout_interval": [
                    float(row["interval_low"]),
                    float(row["interval_high"]),
                ],
                "no_edge_p_value": float(row["no_edge_p_value"]),
                "passes": bool(row["no_edge_p_value"] < level),
            }
        )
    columns = [order.index(name) for name in names]
    best_null = np.nanmax(null_returns[:, columns], axis=1)
    best_name = max(names, key=lambda name: wide.loc[name, holdout])
    best_value = float(wide.loc[best_name, holdout])
    correlation = spearmanr(wide.loc[names, development], wide.loc[names, holdout])
    return {
        "eligible_units": len(names),
        "eligible_blind_units": len(blind),
        "selected": tests,
        "test_level": level,
        "evidence_of_edge": any(test["passes"] for test in tests),
        "development_positive_units": int((wide.loc[names, development] > 0).sum()),
        "holdout_positive_units": int((wide.loc[names, holdout] > 0).sum()),
        "positive_in_both": int(
            ((wide.loc[names, development] > 0) & (wide.loc[names, holdout] > 0)).sum()
        ),
        "rank_correlation": float(correlation.statistic),
        "rank_correlation_p_value": float(correlation.pvalue),
        "best_holdout_unit": best_name,
        "best_holdout_return_on_stake": best_value,
        "best_holdout_unit_blind": bool(facts.loc[best_name, "blind"]),
        "best_of_all_no_edge_median": float(np.median(best_null)),
        "best_of_all_no_edge_p95": float(np.quantile(best_null, 0.95)),
        "best_of_all_p_value": float((best_null >= best_value).mean()),
    }


def pooled_strategy_table(
    units: list[Unit],
    games: pd.DataFrame,
    groups: dict[str, np.ndarray],
    rng: np.random.Generator,
    resamples: int,
) -> pd.DataFrame:
    """Return each strategy's return on stake pooled over its units, by group."""
    names = list(dict.fromkeys(unit.strategy for unit in units))
    records = []
    for group, mask in groups.items():
        rows = np.flatnonzero(mask)
        played = outcomes(games.iloc[rows])
        week = pd.factorize(games["period"].to_numpy()[rows], sort=True)[0]
        index = within_week_resample(rng, week, resamples)  # (n, g)
        for name in names:
            members = [unit for unit in units if unit.strategy == name]
            profit = sum(unit_profit(unit, played, rows) for unit in members)
            placed = sum((unit.side[rows] != 0).astype("float64") for unit in members)
            staked = placed[index].sum(axis=1)
            draws = np.divide(
                profit[index].sum(axis=1),
                staked,
                out=np.full(resamples, np.nan),
                where=staked > 0,
            )
            bets = float(placed.sum())
            if not bets:
                continue
            draws = draws[np.isfinite(draws)]
            records.append(
                {
                    "strategy": name,
                    "label": STRATEGY_LABELS[name],
                    "family": members[0].family,
                    "blind": members[0].blind,
                    "group": group,
                    "bets": int(bets),
                    "return_on_stake": float(profit.sum() / bets),
                    "interval_low": float(np.quantile(draws, 0.025)),
                    "interval_high": float(np.quantile(draws, 0.975)),
                }
            )
    return pd.DataFrame(records)


def markets_of(units: list[Unit], strategy: str) -> list[Unit]:
    """Return a strategy's units in the engine's market order."""
    found = {unit.market: unit for unit in units if unit.strategy == strategy}
    return [found[market] for market in MARKETS if market in found]
