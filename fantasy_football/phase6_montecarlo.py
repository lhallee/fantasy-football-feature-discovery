"""Bet settlement and Monte Carlo over strategies, execution, and outcomes.

A simulated season is one draw of a staking plan applied to the model's weekly
signals. Three outcome modes share one engine: the realized results, a
within-week resample of the realized games, and a no-edge null in which every
result is the closing line plus a historical line error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

MARKETS = ("spread", "total", "moneyline")
STAKING = ("flat", "proportional", "kelly")
PRICING = ("closing", "flat_110", "reduced")
KELLY_CAP = 0.05
EXCHANGE_COMMISSION = 0.02
ODDS_COLUMNS = (
    "home_spread_odds",
    "away_spread_odds",
    "over_odds",
    "under_odds",
    "home_moneyline",
    "away_moneyline",
)


def american_to_net(odds: np.ndarray | float) -> np.ndarray:
    """Convert American odds to profit per unit staked."""
    odds = np.asarray(odds, dtype="float64")
    return np.where(odds < 0, 100.0 / np.abs(odds), odds / 100.0)


def settle(cover: np.ndarray, net_odds: np.ndarray) -> np.ndarray:
    """Return profit per unit staked: a win pays the odds, a push returns zero."""
    return np.where(cover > 0, net_odds, np.where(cover < 0, -1.0, 0.0))


def fair_home_probability(home_net: np.ndarray, away_net: np.ndarray) -> np.ndarray:
    """Return the home win probability implied by moneylines with the vig removed."""
    home = 1.0 / (1.0 + home_net)
    return home / (home + 1.0 / (1.0 + away_net))


def ranked_margin_errors(null_errors: np.ndarray) -> np.ndarray:
    """Return the sorted margin errors of the pool with both signs."""
    return np.sort(np.concatenate([null_errors[:, 0], -null_errors[:, 0]]))


def no_edge_results(
    rng: np.random.Generator,
    spread_line: np.ndarray,
    total_line: np.ndarray,
    fair_home: np.ndarray,
    null_errors: np.ndarray,
    ranked: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw results for a bettor with no information beyond the closing line.

    Margin and total are the closing line plus a historical line error with a
    random margin sign. The winner follows the vig-free moneyline through the
    quantile of the same margin error, so every market loses only its margin.
    """
    shape = spread_line.shape  # (n, g)
    error = null_errors[rng.integers(0, len(null_errors), shape)]
    sign = rng.choice([-1.0, 1.0], size=shape)
    margin_error = sign * error[..., 0]
    below = np.searchsorted(ranked, margin_error, side="left")
    ties = np.searchsorted(ranked, margin_error, side="right") - below
    quantile = (below + ties * rng.random(shape)) / len(ranked)
    winner = np.where(quantile > 1.0 - fair_home, 1.0, -1.0)
    return spread_line + margin_error, total_line + error[..., 1], winner


def kelly_fraction(probability: np.ndarray, net_odds: np.ndarray) -> np.ndarray:
    """Return the full-Kelly stake fraction, zero when the bet has no edge."""
    edge = probability * net_odds - (1.0 - probability)
    return np.clip(edge / net_odds, 0.0, None)


@dataclass(frozen=True, slots=True)
class SeasonArrays:
    """Game-level inputs; model arrays carry a leading retraining-seed axis."""

    game_id: np.ndarray  # (g,)
    week: np.ndarray  # (g,) zero-based betting-week index
    spread_line: np.ndarray  # (g,) points the home team is favored by
    total_line: np.ndarray  # (g,)
    result: np.ndarray  # (g,) home score minus away score
    total: np.ndarray  # (g,)
    margin_sd: np.ndarray  # (g,)
    total_sd: np.ndarray  # (g,)
    net_odds: np.ndarray  # (6, g) in ODDS_COLUMNS order
    model_margin: np.ndarray  # (s, g)
    model_total: np.ndarray  # (s, g)

    @property
    def weeks(self) -> int:
        """Return the number of betting weeks."""
        return int(self.week.max()) + 1


def season_arrays(forecasts: list[pd.DataFrame]) -> SeasonArrays:
    """Stack one forecast frame per seed into aligned arrays of played games."""
    frames = [
        frame[frame["played"]].sort_values(["period", "game_id"]).reset_index(drop=True)
        for frame in forecasts
    ]
    first = frames[0]
    for frame in frames[1:]:
        if not frame["game_id"].equals(first["game_id"]):
            raise ValueError("Seeds do not cover the same games.")
    week = pd.factorize(first["period"], sort=True)[0]
    return SeasonArrays(
        game_id=first["game_id"].to_numpy(),
        week=week.astype("int64"),
        spread_line=first["spread_line"].to_numpy("float64"),
        total_line=first["total_line"].to_numpy("float64"),
        result=first["result"].to_numpy("float64"),
        total=first["total"].to_numpy("float64"),
        margin_sd=first["margin_sd"].to_numpy("float64"),
        total_sd=first["total_sd"].to_numpy("float64"),
        net_odds=np.stack([american_to_net(first[name]) for name in ODDS_COLUMNS]),
        model_margin=np.stack([f["model_margin"].to_numpy("float64") for f in frames]),
        model_total=np.stack([f["model_total"].to_numpy("float64") for f in frames]),
    )


def baseline_strategy(
    spread_threshold: float, total_threshold: float, markets: tuple[str, ...] = MARKETS
) -> dict[str, np.ndarray]:
    """Return the predeclared flat one-percent plan at closing prices."""
    return {
        "seed": np.array([0]),
        "use_spread": np.array(["spread" in markets]),
        "use_total": np.array(["total" in markets]),
        "use_moneyline": np.array(["moneyline" in markets]),
        "spread_threshold": np.array([spread_threshold]),
        "total_threshold": np.array([total_threshold]),
        "weekly_cap": np.array([np.inf]),
        "staking": np.array([0]),
        "unit": np.array([0.01]),
        "kelly_multiplier": np.array([0.25]),
        "shrink": np.array([0.25]),
        "pricing": np.array([0]),
        "slip_rate": np.array([0.0]),
        "miss_rate": np.array([0.0]),
    }


def sample_strategies(
    rng: np.random.Generator,
    draws: int,
    seeds: int,
    spread_threshold_max: float,
    total_threshold_max: float,
) -> dict[str, np.ndarray]:
    """Draw staking plans a careful recreational bettor could plausibly run."""
    subsets = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ],
        dtype=bool,
    )
    chosen = subsets[rng.integers(0, len(subsets), draws)]  # (n, 3)
    caps = np.array([np.inf, np.inf, 3.0, 5.0, 8.0])
    return {
        "seed": rng.integers(0, seeds, draws),
        "use_spread": chosen[:, 0],
        "use_total": chosen[:, 1],
        "use_moneyline": chosen[:, 2],
        "spread_threshold": rng.uniform(0.0, spread_threshold_max, draws),
        "total_threshold": rng.uniform(0.0, total_threshold_max, draws),
        "weekly_cap": caps[rng.integers(0, len(caps), draws)],
        "staking": rng.choice(3, size=draws, p=[0.5, 0.25, 0.25]),
        "unit": rng.uniform(0.005, 0.03, draws),
        "kelly_multiplier": rng.uniform(0.1, 0.5, draws),
        "shrink": rng.uniform(0.1, 0.5, draws),
        "pricing": rng.choice(3, size=draws, p=[0.5, 0.25, 0.25]),
        "slip_rate": rng.uniform(0.0, 0.5, draws),
        "miss_rate": rng.uniform(0.0, 0.15, draws),
    }


def within_week_resample(
    rng: np.random.Generator, week: np.ndarray, draws: int
) -> np.ndarray:
    """Resample games with replacement inside each week."""
    index = np.empty((draws, len(week)), dtype="int64")  # (n, g)
    for value in np.unique(week):
        positions = np.flatnonzero(week == value)
        picks = rng.integers(0, len(positions), (draws, len(positions)))
        index[:, positions] = positions[picks]
    return index


def _prices(arrays: SeasonArrays, pricing: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Return net odds per draw, side, and game under each pricing regime."""
    # index: (n, g) -> (n, 6, g)
    recorded = arrays.net_odds[:, index].transpose(1, 0, 2)
    implied = 1.0 / (1.0 + recorded[:, 4:6])  # (n, 2, g)
    fair = implied / implied.sum(axis=1, keepdims=True)
    exchange = (1.0 - fair) / fair * (1.0 - EXCHANGE_COMMISSION)
    prices = recorded.copy()
    flat = pricing == 1
    prices[flat, 0:4] = 100.0 / 110.0
    reduced = pricing == 2
    prices[reduced, 0:4] = 100.0 / 105.0
    prices[reduced, 4:6] = exchange[reduced]
    return prices


def _capped(selected: np.ndarray, strength: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Keep each draw's strongest signals up to its weekly cap."""
    # selected, strength: (n, k); cap: (n,)
    score = np.where(selected, strength, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(score.shape[1])[None, :], axis=1)
    return selected & (rank < cap[:, None])


def simulate(
    arrays: SeasonArrays,
    strategies: dict[str, np.ndarray],
    rng: np.random.Generator,
    resample: str = "none",
    week: np.ndarray | None = None,
    null_errors: np.ndarray | None = None,
    batch: int = 4000,
    limit_to_bankroll: bool = True,
) -> dict[str, np.ndarray]:
    """Run every strategy draw through a season and return bankroll outcomes.

    ``resample`` selects the games behind each simulated slot: ``"none"`` keeps
    the season as played, ``"within_week"`` redraws games with replacement
    inside each week, and ``"pooled"`` fills the ``week`` template with games
    drawn from every game in ``arrays``. ``null_errors`` is a ``(m, 2)`` pool of
    historical closing-line errors for margin and total; when given, results
    are redrawn as the line plus a random error with a random margin sign, and
    the winner follows the vig-free closing moneyline through the same error.
    A week's stakes never exceed the bankroll left at its start; pass
    ``limit_to_bankroll=False`` to measure return on stake over a span of
    games without a bankroll, as the pooled multi-season baseline does.
    """
    draws = len(strategies["seed"])
    week = arrays.week if week is None else week
    slots = len(week)
    weeks = int(week.max()) + 1
    outputs: dict[str, list[np.ndarray]] = {}
    ranked = None
    if null_errors is not None:
        ranked = ranked_margin_errors(null_errors)
    for start in range(0, draws, batch):
        stop = min(start + batch, draws)
        part = {name: values[start:stop] for name, values in strategies.items()}
        size = stop - start
        if resample == "none":
            index = np.broadcast_to(np.arange(slots), (size, slots))
        elif resample == "within_week":
            index = within_week_resample(rng, week, size)
        elif resample == "pooled":
            index = rng.integers(0, len(arrays.game_id), (size, slots))
        else:
            raise ValueError(f"Unknown resample mode: {resample!r}")
        result = _simulate_batch(
            arrays,
            part,
            rng,
            index,
            week,
            weeks,
            null_errors,
            ranked,
            limit_to_bankroll,
        )
        for name, values in result.items():
            outputs.setdefault(name, []).append(values)
    return {name: np.concatenate(values) for name, values in outputs.items()}


def _simulate_batch(
    arrays: SeasonArrays,
    part: dict[str, np.ndarray],
    rng: np.random.Generator,
    index: np.ndarray,
    week: np.ndarray,
    weeks: int,
    null_errors: np.ndarray | None,
    ranked: np.ndarray | None,
    limit_to_bankroll: bool,
) -> dict[str, np.ndarray]:
    size, slots = index.shape
    column = lambda values: values[:, None]
    spread_line = arrays.spread_line[index]  # (n, g)
    total_line = arrays.total_line[index]
    margin_sd = arrays.margin_sd[index]
    total_sd = arrays.total_sd[index]
    model_margin = arrays.model_margin[column(part["seed"]), index]
    model_total = arrays.model_total[column(part["seed"]), index]
    if null_errors is None or ranked is None:
        result = arrays.result[index]
        total = arrays.total[index]
        winner = result
    else:
        result, total, winner = no_edge_results(
            rng,
            spread_line,
            total_line,
            fair_home_probability(arrays.net_odds[4][index], arrays.net_odds[5][index]),
            null_errors,
            ranked,
        )

    prices = _prices(arrays, part["pricing"], index)  # (n, 6, g)
    margin_gap = model_margin - spread_line
    total_gap = model_total - total_line
    home = margin_gap > 0
    over = total_gap > 0
    side = np.where(home, 1.0, -1.0)
    slip_values = np.array([-0.5, 0.0, 0.5])
    half = column(part["slip_rate"]) / 2.0
    uniform = rng.random((2, size, slots))
    slip = slip_values[(uniform > half).astype(int) + (uniform > 1.0 - half)]
    noise = rng.normal(0.0, 1.0, (size, slots)) * 0.1 * column(part["slip_rate"])

    signal = np.stack([np.abs(margin_gap), np.abs(total_gap), np.abs(margin_gap)], 1)
    cover = np.stack(
        [
            side * (result - spread_line) + slip[0],
            np.where(over, 1.0, -1.0) * (total - total_line) + slip[1],
            side * winner,
        ],
        axis=1,
    )  # (n, 3, g)
    net = np.stack(
        [
            np.where(home, prices[:, 0], prices[:, 1]),
            np.where(over, prices[:, 2], prices[:, 3]),
            np.where(home, prices[:, 4], prices[:, 5]) * np.exp(noise),
        ],
        axis=1,
    )
    scale = np.stack([margin_sd, total_sd, margin_sd], axis=1)
    use = np.stack([part["use_spread"], part["use_total"], part["use_moneyline"]], 1)
    threshold = np.stack(
        [part["spread_threshold"], part["total_threshold"], part["spread_threshold"]],
        axis=1,
    )
    placed = rng.random((size, 3, slots)) >= part["miss_rate"][:, None, None]
    selected = use[:, :, None] & (signal >= threshold[:, :, None]) & placed

    shrink = part["shrink"][:, None]
    probability = np.stack(
        [
            ndtr(shrink * signal[:, 0] / margin_sd),
            ndtr(shrink * signal[:, 1] / total_sd),
            ndtr((side * spread_line + shrink * signal[:, 2]) / margin_sd),
        ],
        axis=1,
    )
    kelly = part["kelly_multiplier"][:, None, None] * kelly_fraction(probability, net)
    kelly = np.minimum(kelly, KELLY_CAP)
    is_kelly = (part["staking"] == 2)[:, None, None]
    fraction = np.where(is_kelly, kelly, part["unit"][:, None, None])
    selected &= fraction > 0

    unit_profit = settle(cover, net)
    compounding = part["staking"] != 0
    bankroll = np.ones(size)
    path = np.ones((size, weeks + 1))
    staked = np.zeros((size, 3))
    profit = np.zeros((size, 3))
    bets = np.zeros((size, 3))
    wins = np.zeros((size, 3))
    losses = np.zeros((size, 3))
    strength = signal / scale
    for number in range(weeks):
        columns = np.flatnonzero(week == number)
        chosen = selected[:, :, columns]
        flat_shape = (size, 3 * len(columns))
        chosen = _capped(
            chosen.reshape(flat_shape),
            strength[:, :, columns].reshape(flat_shape),
            part["weekly_cap"],
        ).reshape(size, 3, len(columns))
        available = np.clip(bankroll, 0.0, None)
        base = np.where(compounding, available, 1.0)
        stake = np.where(chosen, fraction[:, :, columns], 0.0) * base[:, None, None]
        if limit_to_bankroll:
            wanted = stake.sum(axis=(1, 2))
            affordable = np.divide(
                available, wanted, out=np.ones_like(wanted), where=wanted > available
            )
            stake = stake * affordable[:, None, None]
        gain = stake * unit_profit[:, :, columns]
        outcome = cover[:, :, columns]
        staked += stake.sum(axis=2)
        profit += gain.sum(axis=2)
        bets += (stake > 0).sum(axis=2)
        wins += ((stake > 0) & (outcome > 0)).sum(axis=2)
        losses += ((stake > 0) & (outcome < 0)).sum(axis=2)
        bankroll = bankroll + gain.sum(axis=(1, 2))
        path[:, number + 1] = bankroll
    peak = np.maximum.accumulate(path, axis=1)
    return {
        "season_return": bankroll - 1.0,
        "path": path,
        "max_drawdown": (1.0 - path / peak).max(axis=1),
        "staked": staked,
        "profit": profit,
        "bets": bets,
        "wins": wins,
        "losses": losses,
    }


def repeat_strategy(
    strategy: dict[str, np.ndarray], draws: int
) -> dict[str, np.ndarray]:
    """Repeat a single plan so outcome draws can vary around it."""
    return {name: np.repeat(values, draws) for name, values in strategy.items()}


def pooled_arrays(seasons: list[SeasonArrays]) -> SeasonArrays:
    """Concatenate seasons on the game axis, keeping each season's first seed."""
    offsets = np.cumsum([0, *[season.weeks for season in seasons[:-1]]])
    join = lambda name: np.concatenate([getattr(s, name) for s in seasons])
    return SeasonArrays(
        game_id=join("game_id"),
        week=np.concatenate([s.week + o for s, o in zip(seasons, offsets)]),
        spread_line=join("spread_line"),
        total_line=join("total_line"),
        result=join("result"),
        total=join("total"),
        margin_sd=join("margin_sd"),
        total_sd=join("total_sd"),
        net_odds=np.concatenate([s.net_odds for s in seasons], axis=1),
        model_margin=np.concatenate([s.model_margin[:1] for s in seasons], axis=1),
        model_total=np.concatenate([s.model_total[:1] for s in seasons], axis=1),
    )


def summarize(values: np.ndarray) -> dict[str, float]:
    """Return the distribution summary reported for a set of season returns."""
    quantiles = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "draws": len(values),
        "mean": float(values.mean()),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "share_profitable": float((values > 0).mean()),
        "share_down_10pct_or_more": float((values <= -0.10).mean()),
        "share_down_50pct_or_more": float((values <= -0.50).mean()),
        "share_up_10pct_or_more": float((values >= 0.10).mean()),
    }
