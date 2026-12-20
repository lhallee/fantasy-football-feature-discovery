"""Tests for bet settlement, staking, and the Monte Carlo engine."""

import numpy as np
import pandas as pd
import pytest

from fantasy_football.phase6_data import _as_of, _player_states
from fantasy_football.phase6_montecarlo import (
    SeasonArrays,
    american_to_net,
    baseline_strategy,
    kelly_fraction,
    pooled_arrays,
    repeat_strategy,
    sample_strategies,
    settle,
    simulate,
    within_week_resample,
)


def _arrays(
    result: list[float],
    total: list[float],
    model_margin: list[float],
    model_total: list[float],
    week: list[int] | None = None,
) -> SeasonArrays:
    games = len(result)
    odds = np.array([-110.0, -110.0, -110.0, -110.0, -150.0, 130.0])
    return SeasonArrays(
        game_id=np.array([f"g{i}" for i in range(games)]),
        week=np.array(week or [0] * games),
        spread_line=np.full(games, 3.0),
        total_line=np.full(games, 44.5),
        result=np.array(result),
        total=np.array(total),
        margin_sd=np.full(games, 13.0),
        total_sd=np.full(games, 13.0),
        net_odds=np.repeat(american_to_net(odds)[:, None], games, axis=1),
        model_margin=np.array([model_margin]),
        model_total=np.array([model_total]),
    )


def test_american_odds_convert_to_profit_per_unit() -> None:
    assert american_to_net(-110.0) == pytest.approx(100.0 / 110.0)
    assert american_to_net(150.0) == pytest.approx(1.5)
    assert american_to_net(100.0) == pytest.approx(1.0)


def test_settle_pays_wins_refunds_pushes_and_loses_the_stake() -> None:
    cover = np.array([2.0, 0.0, -0.5])
    assert settle(cover, np.full(3, 0.9)).tolist() == [0.9, 0.0, -1.0]


def test_kelly_fraction_is_zero_without_an_edge() -> None:
    net = american_to_net(-110.0)
    assert kelly_fraction(np.array([0.5]), net)[0] == 0.0
    expected = (0.55 * net - 0.45) / net
    assert kelly_fraction(np.array([0.55]), net)[0] == pytest.approx(expected)


def test_flat_spread_bets_settle_against_the_closing_line() -> None:
    # Home favored by 3. Game 0: model likes home, home wins by 7 (cover).
    # Game 1: model likes away, home wins by 3 (push). Game 2: model likes
    # home, home wins by 1 (loss). Game 3: gap below threshold (no bet).
    arrays = _arrays(
        result=[7.0, 3.0, 1.0, 10.0],
        total=[40.0, 40.0, 40.0, 40.0],
        model_margin=[6.0, 0.0, 6.0, 3.5],
        model_total=[44.5, 44.5, 44.5, 44.5],
    )
    plan = baseline_strategy(2.0, 2.0, markets=("spread",))
    out = simulate(arrays, plan, np.random.default_rng(0))
    assert out["bets"][0].tolist() == [3.0, 0.0, 0.0]
    assert out["wins"][0, 0] == 1.0
    assert out["losses"][0, 0] == 1.0
    assert out["season_return"][0] == pytest.approx(0.01 * (100.0 / 110.0 - 1.0))


def test_total_and_moneyline_follow_the_model_side() -> None:
    # Model total 50 against 44.5 bets the over; 60 points wins.
    # Model margin -2 against a line of 3 takes the away side at +130; the
    # away team wins outright by 4.
    arrays = _arrays(
        result=[-4.0], total=[60.0], model_margin=[-2.0], model_total=[50.0]
    )
    plan = baseline_strategy(2.0, 2.0, markets=("total", "moneyline"))
    out = simulate(arrays, plan, np.random.default_rng(0))
    assert out["profit"][0, 1] == pytest.approx(0.01 * 100.0 / 110.0)
    assert out["profit"][0, 2] == pytest.approx(0.01 * 1.3)
    assert out["bets"][0, 0] == 0.0


def test_proportional_staking_compounds_across_weeks() -> None:
    arrays = _arrays(
        result=[10.0, 10.0],
        total=[40.0, 40.0],
        model_margin=[8.0, 8.0],
        model_total=[44.5, 44.5],
        week=[0, 1],
    )
    plan = baseline_strategy(2.0, 2.0, markets=("spread",))
    plan["staking"] = np.array([1])
    plan["unit"] = np.array([0.1])
    out = simulate(arrays, plan, np.random.default_rng(0))
    growth = 1.0 + 0.1 * 100.0 / 110.0
    assert out["path"][0].tolist() == pytest.approx([1.0, growth, growth**2])


def test_weekly_cap_keeps_the_strongest_signals() -> None:
    arrays = _arrays(
        result=[10.0, 10.0, 10.0],
        total=[40.0, 40.0, 40.0],
        model_margin=[5.5, 9.0, 7.0],
        model_total=[44.5, 44.5, 44.5],
    )
    plan = baseline_strategy(2.0, 2.0, markets=("spread",))
    plan["weekly_cap"] = np.array([2.0])
    out = simulate(arrays, plan, np.random.default_rng(0))
    assert out["bets"][0, 0] == 2.0


def test_no_edge_null_loses_about_the_bookmaker_margin() -> None:
    rng = np.random.default_rng(7)
    games = 200
    arrays = _arrays(
        result=[0.0] * games,
        total=[0.0] * games,
        model_margin=list(rng.normal(3.0, 4.0, games)),
        model_total=[44.5] * games,
        week=list(np.repeat(np.arange(10), 20)),
    )
    plan = baseline_strategy(0.0, 0.0, markets=("spread",))
    plans = repeat_strategy(plan, 4000)
    errors = np.column_stack([rng.normal(0, 13, 5000) + 0.25, rng.normal(0, 13, 5000)])
    out = simulate(arrays, plans, rng, null_errors=errors)
    expected = 0.01 * games * (0.5 * 100.0 / 110.0 - 0.5)
    assert out["season_return"].mean() == pytest.approx(expected, abs=0.004)


def test_within_week_resample_stays_inside_each_week() -> None:
    week = np.array([0, 0, 0, 1, 1, 2])
    index = within_week_resample(np.random.default_rng(1), week, 50)
    assert (week[index] == week[None, :]).all()


def test_sampled_strategies_always_use_a_market() -> None:
    plans = sample_strategies(np.random.default_rng(3), 500, 4, 5.0, 5.0)
    used = plans["use_spread"] | plans["use_total"] | plans["use_moneyline"]
    assert used.all()
    assert plans["seed"].max() <= 3


def test_player_form_excludes_the_target_week() -> None:
    stats = pd.DataFrame(
        {
            "player_id": ["a", "a", "a"],
            "season": [2024, 2024, 2024],
            "period": [202401, 202402, 202403],
            "points": [10.0, 20.0, 60.0],
            "attempts": 0.0,
            "passing_yards": 0.0,
            "passing_tds": 0.0,
            "carries": 0.0,
            "rushing_yards": 0.0,
            "rushing_tds": 0.0,
            "targets": 0.0,
            "receptions": 0.0,
            "receiving_yards": 0.0,
            "receiving_tds": 0.0,
            "receiving_air_yards": 0.0,
        }
    )
    dates = pd.Series(
        pd.to_datetime(["2024-09-08", "2024-09-15", "2024-09-22"]),
        index=[202401, 202402, 202403],
    )
    rows = pd.DataFrame({"player_id": ["a", "a"], "period": [202401, 202403]})
    merged = _as_of(rows, _player_states(stats, dates), "player_id")
    merged = merged.set_index("period")
    assert np.isnan(merged.loc[202401, "roll3_points"])
    assert merged.loc[202403, "roll3_points"] == pytest.approx(15.0)
    assert merged.loc[202403, "last1_points"] == 20.0


def test_resampling_modes_keep_the_season_shape() -> None:
    arrays = _arrays(
        result=[10.0, 10.0, -10.0, 10.0],
        total=[40.0] * 4,
        model_margin=[8.0] * 4,
        model_total=[44.5] * 4,
        week=[0, 0, 1, 1],
    )
    plans = repeat_strategy(baseline_strategy(2.0, 2.0, markets=("spread",)), 300)
    rng = np.random.default_rng(5)
    inside = simulate(arrays, plans, rng, resample="within_week")
    assert set(np.round(inside["wins"][:, 0])) == {2.0, 3.0, 4.0}
    pooled = pooled_arrays([arrays, arrays])
    assert pooled.week.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    drawn = simulate(pooled, plans, rng, resample="pooled", week=arrays.week)
    assert drawn["path"].shape == (300, 3)
    assert (drawn["bets"][:, 0] == 4.0).all()


def test_stakes_never_exceed_the_remaining_bankroll() -> None:
    arrays = _arrays(
        result=[-10.0, -10.0, 10.0],
        total=[40.0] * 3,
        model_margin=[8.0] * 3,
        model_total=[44.5] * 3,
        week=[0, 0, 1],
    )
    plan = baseline_strategy(2.0, 2.0, markets=("spread",))
    plan["unit"] = np.array([0.8])
    out = simulate(arrays, plan, np.random.default_rng(0))
    assert out["path"][0].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert out["staked"][0, 0] == pytest.approx(1.0)
    assert out["bets"][0, 0] == 2.0
    free = simulate(arrays, plan, np.random.default_rng(0), limit_to_bankroll=False)
    assert free["staked"][0, 0] == pytest.approx(2.4)
    assert free["bets"][0, 0] == 3.0
    assert free["path"][0, 1] == pytest.approx(-0.6)


def test_no_edge_null_prices_moneylines_at_the_vig_free_probability() -> None:
    rng = np.random.default_rng(11)
    games = 200
    arrays = _arrays(
        result=[0.0] * games,
        total=[0.0] * games,
        model_margin=[9.0] * games,
        model_total=[44.5] * games,
        week=list(np.repeat(np.arange(10), 20)),
    )
    plans = repeat_strategy(baseline_strategy(0.0, 0.0, markets=("moneyline",)), 4000)
    errors = np.column_stack([rng.normal(0, 13, 5000), rng.normal(0, 13, 5000)])
    out = simulate(arrays, plans, rng, null_errors=errors)
    home, away = 1 / (1 + 100 / 150), 1 / (1 + 1.3)
    fair = home / (home + away)
    expected = 0.01 * games * (fair * (1 + 100 / 150) - 1)
    assert out["season_return"].mean() == pytest.approx(expected, abs=0.004)
