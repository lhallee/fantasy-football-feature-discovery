"""Tests for the stacked game learners and the adjacent-strategy scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fantasy_football.phase6_stack import (
    SCORE_LEARNERS,
    score_forecasts,
    stack_feature_names,
    stack_frame,
    team_feature_names,
    team_features,
    upset_frame,
)
from fantasy_football.phase6_sweep import (
    Unit,
    build_units,
    decide,
    no_edge_returns,
    outcomes,
    rescale_to_lines,
    unit_profit,
    unit_record,
)
from fantasy_football.phase6_sweep_checks import (
    record,
    spread_variants,
    total_variants,
)


def _player(
    team: str, position: str, status: str, prediction: float, name: str
) -> dict:
    return {
        "season": 2024,
        "period": 202401,
        "game_id": "g1",
        "team": team,
        "opponent": "BBB" if team == "AAA" else "AAA",
        "player_id": name,
        "position": position,
        "status": status,
        "played": True,
        "prediction": prediction,
    }


def _team_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    players = [
        _player("AAA", "QB", "ACT", 18.0, "q1"),
        _player("AAA", "QB", "ACT", 2.0, "q2"),
        _player("AAA", "RB", "ACT", 12.0, "r1"),
        _player("AAA", "RB", "ACT", 6.0, "r2"),
        _player("AAA", "RB", "ACT", 3.0, "r3"),
        _player("AAA", "WR", "ACT", 14.0, "w1"),
        _player("AAA", "WR", "INA", 11.0, "w2"),
        _player("AAA", "TE", "INA", 5.0, "t1"),
        _player("BBB", "QB", "ACT", 20.0, "q9"),
    ]
    predictions = pd.DataFrame(players)
    table = pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "team": ["AAA", "BBB"],
            "is_home": [1.0, 0.0],
            "team_score_for_ewm": [24.0, 20.0],
            "team_off_points_ewm": [90.0, 80.0],
            "opp_def_points_ewm": [85.0, 88.0],
            "opp_score_against_ewm": [22.0, 23.0],
        }
    )
    injury = pd.DataFrame(
        {
            "season": [2024, 2024],
            "player_id": ["q1", "r1"],
            "injury_probability": [0.2, 0.5],
        }
    )
    return predictions, table, injury


def test_team_features_rank_active_players_and_total_the_absences() -> None:
    features = team_features(*_team_inputs()).set_index("team")
    home = features.loc["AAA"]
    assert (home["qb1"], home["qb_rest"]) == (18.0, 2.0)
    assert (home["rb1"], home["rb2"], home["rb_rest"]) == (12.0, 6.0, 3.0)
    assert (home["wr1"], home["wr2"], home["wr3"]) == (14.0, 0.0, 0.0)
    assert home["active_total"] == 55.0
    assert (home["out_wr"], home["out_te"], home["out_qb"]) == (11.0, 5.0, 0.0)
    assert (home["out_top"], home["out_count"]) == (11.0, 2.0)
    assert home["injury_risk"] == pytest.approx((18 * 0.2 + 12 * 0.5) / 30)
    assert home["injury_risk_qb"] == pytest.approx(0.2)
    assert np.isnan(features.loc["BBB", "injury_risk"])
    assert features.loc["BBB", "out_count"] == 0.0


def test_stack_frame_pairs_each_team_with_its_opponent() -> None:
    features = team_features(*_team_inputs())
    schedule = pd.DataFrame(
        {
            "game_id": ["g1"],
            "home_team": ["AAA"],
            "away_team": ["BBB"],
            "home_score": [27.0],
            "away_score": [17.0],
        }
    )
    frame = stack_frame(features, schedule).set_index("team")
    assert frame.loc["AAA", "vs_qb1"] == 20.0
    assert frame.loc["BBB", "vs_qb1"] == 18.0
    assert frame.loc["BBB", "vs_out_wr"] == 11.0
    assert (frame.loc["AAA", "score"], frame.loc["BBB", "score"]) == (27.0, 17.0)
    assert len(stack_feature_names()) == 2 * len(team_feature_names()) + 1


def _stack_rows(rng: np.random.Generator, weeks: int, games: int) -> pd.DataFrame:
    names = stack_feature_names()
    rows = []
    for week in range(1, weeks + 1):
        for game in range(games):
            for home in (1.0, 0.0):
                values = dict(zip(names, rng.normal(0, 1, len(names))))
                values.update(
                    {
                        "period": 202400 + week,
                        "game_id": f"w{week}g{game}",
                        "is_home": home,
                        "score": 21.0 + 3.0 * values["qb1"] + rng.normal(0, 2),
                    }
                )
                rows.append(values)
    return pd.DataFrame(rows)


def test_weekly_refit_ignores_results_from_the_forecast_week_onward() -> None:
    frame = _stack_rows(np.random.default_rng(3), weeks=6, games=8)
    learners = {"stack_ridge": SCORE_LEARNERS["stack_ridge"]}
    first = score_forecasts(frame, 202404, learners)
    changed = frame.copy()
    later = changed["period"] >= 202404
    changed.loc[later, "score"] = changed.loc[later, "score"] + 50.0
    second = score_forecasts(changed, 202404, learners)
    week_four = first["game_id"].str.startswith("w4")
    assert week_four.sum() == 8
    np.testing.assert_allclose(
        first.loc[week_four, "model_margin"], second.loc[week_four, "model_margin"]
    )
    assert not np.allclose(
        first.loc[~week_four, "model_total"], second.loc[~week_four, "model_total"]
    )


def _games() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["a", "b", "c", "d"],
            "season": [2024, 2024, 2025, 2025],
            "period": [202401, 202401, 202501, 202501],
            "played": [True] * 4,
            "spread_line": [3.0, -2.5, 7.0, 3.0],
            "total_line": [44.0, 41.5, 47.0, 40.0],
            "result": [10.0, -2.5, 3.0, -4.0],
            "total": [50.0, 30.0, 47.0, 41.0],
            "home_spread_odds": [-110.0] * 4,
            "away_spread_odds": [-110.0] * 4,
            "over_odds": [-105.0] * 4,
            "under_odds": [-115.0] * 4,
            "home_moneyline": [-160.0, 120.0, -300.0, -150.0],
            "away_moneyline": [140.0, -140.0, 250.0, 130.0],
        }
    )


def test_units_settle_each_market_at_its_own_price() -> None:
    games = _games()
    played = outcomes(games)
    rows = np.arange(4)
    home = np.array([1.0, 1.0, -1.0, 0.0])
    spread = unit_profit(Unit("s", "stack", "spread", home, 1.0), played, rows)
    np.testing.assert_allclose(spread, [100 / 110, 0.0, 100 / 110, 0.0])
    total = unit_profit(Unit("s", "stack", "total", home, 1.0), played, rows)
    np.testing.assert_allclose(total, [100 / 105, -1.0, 0.0, 0.0])
    winner = unit_profit(Unit("s", "stack", "moneyline", home, 1.0), played, rows)
    np.testing.assert_allclose(winner, [100 / 160, -1.0, -1.0, 0.0])
    record = unit_record(Unit("s", "stack", "spread", home, 1.0), played, rows)
    assert (record["bets"], record["wins"], record["pushes"]) == (3, 2, 1)
    assert record["return_on_stake"] == pytest.approx(2 * (100 / 110) / 3)


def test_thresholds_come_from_development_games_only() -> None:
    games = _games()
    empty = np.full(4, np.nan)
    margin = np.array([1.0, -3.0, 2.5, 40.0])
    strategies = {
        "sum_ols": ("reference", margin, empty),
        "stack_ridge": ("stack", margin, empty),
    }
    upsets = pd.DataFrame(
        {
            "game_id": ["a", "b", "c", "d"],
            "learner": ["upset_logit"] * 4,
            "dog_is_home": [0.0, 1.0, 0.0, 0.0],
            "fair_dog": [0.4, 0.45, 0.25, 0.42],
            "model_dog": [0.44, 0.52, 0.31, 0.2],
        }
    )
    development = games["season"].to_numpy() == 2024
    units = {
        unit.name: unit for unit in build_units(games, strategies, upsets, development)
    }
    spread = units["stack_ridge:spread"]
    assert spread.threshold == pytest.approx(2.0)
    np.testing.assert_array_equal(spread.side, [0.0, -1.0, 1.0, 1.0])
    assert "stack_ridge:total" not in units
    np.testing.assert_array_equal(units["upset_logit:moneyline"].side, [0, 1, -1, 0])
    # the model margin is spread plus gap: 4.0, -5.5, 9.5, 43.0; no underdog wins outright
    np.testing.assert_array_equal(units["upset_stack_ridge:moneyline"].side, [0] * 4)
    assert not units["sum_ols:spread"].blind
    assert units["stack_ridge:spread"].blind


def test_upset_frame_orients_rows_to_the_underdog() -> None:
    names = team_feature_names()
    games = _games().assign(fair_home=[0.6, 0.45, 0.75, 0.58])
    for name in names:
        games[f"home_{name}"] = 1.0
        games[f"away_{name}"] = 2.0
    frame = upset_frame(games)
    np.testing.assert_array_equal(frame["dog_is_home"], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(frame["fair_dog"], [0.4, 0.45, 0.25, 0.42])
    np.testing.assert_array_equal(frame["dog_qb1"], [2.0, 1.0, 2.0, 2.0])
    np.testing.assert_array_equal(frame["dog_won"], [0.0, 0.0, 0.0, 1.0])


def test_rescaling_uses_earlier_games_only() -> None:
    rng = np.random.default_rng(5)
    period = np.repeat(np.arange(1, 9), 16)
    line = rng.normal(0, 6, len(period))
    forecast = 0.5 * line + rng.normal(0, 1, len(period))
    played = np.ones(len(period), dtype=bool)
    scaled = rescale_to_lines(forecast, line, period, played)
    np.testing.assert_array_equal(scaled[period <= 4], forecast[period <= 4])
    changed = forecast.copy()
    changed[period == 8] += 100.0
    again = rescale_to_lines(changed, line, period, played)
    np.testing.assert_allclose(again[period == 7], scaled[period == 7])
    assert scaled[period == 8].std() > 1.4 * forecast[period == 8].std()


def test_no_edge_replays_lose_the_bookmakers_margin() -> None:
    games = pd.concat([_games()] * 40, ignore_index=True)
    played = outcomes(games)
    rows = np.arange(len(games))
    side = np.ones(len(games))
    units = [
        Unit("a", "stack", "spread", side, 0.0),
        Unit("a", "stack", "moneyline", side, 0.0),
    ]
    rng = np.random.default_rng(9)
    errors = np.column_stack([rng.normal(0, 13, 4000), rng.normal(0, 13, 4000)])
    returns = no_edge_returns(units, played, rows, errors, rng, 3000)
    assert returns.shape == (3000, 2)
    assert returns[:, 0].mean() == pytest.approx(0.5 * (100 / 110) - 0.5, abs=0.006)
    assert -0.06 < returns[:, 1].mean() < -0.02


def test_decision_tests_only_the_best_development_units() -> None:
    names = ["a:spread", "b:spread", "c:spread", "sum_ols:spread", "e:spread"]
    development = [0.06, 0.04, -0.02, 0.20, 0.01]
    holdout = [0.30, -0.05, 0.10, 0.25, 0.02]
    rows = []
    for name, dev, held in zip(names, development, holdout):
        for group, value, bets in (("development", dev, 400), ("holdout", held, 120)):
            rows.append(
                {
                    "unit": name,
                    "strategy": name.split(":")[0],
                    "group": group,
                    "return_on_stake": value,
                    "bets": bets,
                    "blind": name != "sum_ols:spread",
                    "interval_low": value - 0.1,
                    "interval_high": value + 0.1,
                    "no_edge_p_value": 0.001 if name == "a:spread" else 0.4,
                }
            )
    table = pd.DataFrame(rows)
    null = np.random.default_rng(1).normal(-0.04, 0.09, (5000, len(names)))
    decision = decide(table, null, "development", "holdout")
    assert [test["unit"] for test in decision["selected"]] == [
        "a:spread",
        "b:spread",
        "e:spread",
    ]
    assert decision["evidence_of_edge"]
    assert decision["best_holdout_unit"] == "a:spread"
    assert decision["positive_in_both"] == 3
    assert 0.0 <= decision["best_of_all_p_value"] < 0.05


def test_spread_checks_separate_the_bet_from_a_lean_to_favorites() -> None:
    unit = Unit("absences", "filter", "spread", np.array([1.0, -1.0, 0.0, 1.0]), 1.0)
    spread_line = np.array([3.0, 3.0, -2.5, -1.0])  # positive when home is favored

    sides = spread_variants(unit, spread_line)

    assert sides["bets on the favorite"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert sides["bets on the underdog"].tolist() == [0.0, -1.0, 0.0, 1.0]
    assert sides["favorite on the same games"].tolist() == [1.0, 1.0, 0.0, -1.0]
    assert sides["favorite on every game"].tolist() == [1.0, 1.0, -1.0, -1.0]


def test_total_checks_separate_the_bet_from_a_lean_to_unders() -> None:
    unit = Unit("fade", "contrarian", "total", np.array([1.0, -1.0, 0.0]), 1.0)

    sides = total_variants(unit)

    assert sides["bets on the under"].tolist() == [0.0, -1.0, 0.0]
    assert sides["bets on the over"].tolist() == [1.0, 0.0, 0.0]
    assert sides["under on every game"].tolist() == [-1.0, -1.0, -1.0]
    assert sides["under on games not bet"].tolist() == [0.0, 0.0, -1.0]


def test_check_record_counts_only_placed_bets() -> None:
    profit = np.array([1.0, -1.0, 0.5, 9.0])
    placed = np.array([True, True, True, False])

    facts = record(profit, placed)

    assert (facts["bets"], facts["wins"], facts["losses"]) == (3, 2, 1)
    assert facts["return_on_stake"] == pytest.approx(0.5 / 3)
    assert facts["standard_error"] == pytest.approx(
        np.std([1.0, -1.0, 0.5], ddof=1) / 3**0.5
    )
