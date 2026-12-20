"""Weekly player table for the in-season retraining and betting study (Phase 6).

Every feature on a row for week ``w`` is computed from games that finished before
week ``w``. The only target-week facts are the ones a bettor has at kickoff: the
schedule, the game-day active list, and the announced starting quarterback.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .constants import GAME_COLUMNS, MODEL_POSITION, NFLVERSE_RELEASE_ROOT
from .scoring import ScoringProfile, load_scoring_profile, score_player_games

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
FIRST_ACTIVE_LIST_SEASON = 2019
WEEKLY_POSITIONS = ("QB", "RB", "WR", "TE")
TEAM_ALIASES = {
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LA",
    "SL": "LA",
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
}
STAT_COLUMNS = (
    "points",
    "attempts",
    "passing_yards",
    "passing_tds",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "receiving_air_yards",
)
USAGE_COLUMNS = ("points", "attempts", "carries", "targets")
TEAM_STATE_COLUMNS = (
    "off_points",
    "off_targets",
    "off_carries",
    "off_attempts",
    "score_for",
    "def_points",
    "def_points_QB",
    "def_points_RB",
    "def_points_WR",
    "def_points_TE",
    "score_against",
)
SCHEDULE_COLUMNS = (
    "game_id",
    "season",
    "game_type",
    "week",
    "gameday",
    "away_team",
    "away_score",
    "home_team",
    "home_score",
    "result",
    "total",
    "away_moneyline",
    "home_moneyline",
    "spread_line",
    "away_spread_odds",
    "home_spread_odds",
    "total_line",
    "under_odds",
    "over_odds",
    "away_qb_id",
    "home_qb_id",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_phase6_sources(
    raw_dir: Path, current_season: int, force: bool = False
) -> dict[str, object]:
    """Fetch the schedule with closing lines, current stats, and weekly rosters."""
    stats_name = f"stats_player_week_{current_season}.parquet"
    targets = [
        ("schedule", None, GAMES_URL, raw_dir / "games.csv"),
        (
            "weekly_player_stats",
            current_season,
            f"{NFLVERSE_RELEASE_ROOT}/stats_player/{stats_name}",
            raw_dir / "stats" / stats_name,
        ),
    ]
    for season in range(FIRST_ACTIVE_LIST_SEASON, current_season + 1):
        name = f"roster_weekly_{season}.parquet"
        targets.append(
            (
                "weekly_rosters",
                season,
                f"{NFLVERSE_RELEASE_ROOT}/weekly_rosters/{name}",
                raw_dir / "rosters" / name,
            )
        )

    records = []
    for dataset, season, url, destination in targets:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if force or not destination.is_file():
            response = requests.get(url, timeout=(15, 120))
            response.raise_for_status()
            destination.write_bytes(response.content)
        records.append(
            {
                "dataset": dataset,
                "season": season,
                "url": url,
                "path": destination.relative_to(raw_dir).as_posix(),
                "size_bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
            }
        )
    return {
        "manifest_version": 1,
        "verified_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "current_season": current_season,
        "files": records,
    }


def write_manifest(manifest: dict[str, object], path: Path) -> None:
    """Write the source manifest as stable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_schedule(raw_dir: Path, first_season: int, last_season: int) -> pd.DataFrame:
    """Return regular-season games with results and closing lines."""
    games = pd.read_csv(raw_dir / "games.csv", usecols=list(SCHEDULE_COLUMNS))
    keep = (
        (games["game_type"] == "REG")
        & (games["season"] >= first_season)
        & (games["season"] <= last_season)
    )
    games = games[keep].drop(columns="game_type").copy()  # (n_games, c_schedule)
    for column in ("home_team", "away_team"):
        games[column] = games[column].replace(TEAM_ALIASES)
    games["gameday"] = pd.to_datetime(games["gameday"])
    games["played"] = games["result"].notna()
    games["period"] = games["season"] * 100 + games["week"]
    return games.sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def team_games(schedule: pd.DataFrame) -> pd.DataFrame:
    """Return one row per team and game with its opponent and starter."""
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            pd.DataFrame(
                {
                    "game_id": schedule["game_id"],
                    "season": schedule["season"],
                    "week": schedule["week"],
                    "period": schedule["period"],
                    "gameday": schedule["gameday"],
                    "played": schedule["played"],
                    "team": schedule[f"{side}_team"],
                    "opponent": schedule[f"{other}_team"],
                    "is_home": float(side == "home"),
                    "score_for": schedule[f"{side}_score"],
                    "score_against": schedule[f"{other}_score"],
                    "starter_qb_id": schedule[f"{side}_qb_id"],
                }
            )
        )
    return pd.concat(sides, ignore_index=True)  # (2 * n_games, c_team_game)


def load_weekly_stats(root: Path, current_season: int) -> pd.DataFrame:
    """Return scored regular-season player games through the current season."""
    profile: ScoringProfile = load_scoring_profile(
        root / "config" / "scoring_espn_full_ppr_2026.json"
    )
    history = pd.read_parquet(root / "data" / "processed" / "player_games.parquet")
    history = history[history["season"] < current_season]
    path = (
        root / "data" / "raw" / "stats" / f"stats_player_week_{current_season}.parquet"
    )
    current = pd.read_parquet(path)
    for column in GAME_COLUMNS:
        if column not in current:
            current[column] = np.nan
    current = score_player_games(current.loc[:, list(GAME_COLUMNS)], profile)
    current = current[current["player_id"].notna()]
    stats = pd.concat([history, current], ignore_index=True)  # (n_player_games, c)
    stats = stats[stats["season_type"] == "REG"].copy()
    stats["team"] = stats["team"].replace(TEAM_ALIASES)
    stats = stats.rename(columns={"target_points": "points"})
    for column in STAT_COLUMNS:
        stats[column] = pd.to_numeric(stats[column], errors="coerce").fillna(0.0)
    stats["period"] = stats["season"] * 100 + stats["week"]
    stats = stats.sort_values(["player_id", "period"])
    stats = stats.drop_duplicates(["player_id", "period"], keep="first")
    columns = ["player_id", "season", "week", "period", "team", *STAT_COLUMNS]
    return stats.loc[:, columns].reset_index(drop=True)


def load_universe(
    raw_dir: Path, games_by_team: pd.DataFrame, current_season: int
) -> pd.DataFrame:
    """Return game-week roster rows for players at the modeled positions."""
    columns = [
        "season",
        "week",
        "game_type",
        "team",
        "position",
        "status",
        "full_name",
        "gsis_id",
        "birth_date",
        "years_exp",
        "draft_number",
    ]
    frames = []
    for season in range(FIRST_ACTIVE_LIST_SEASON, current_season + 1):
        path = raw_dir / "rosters" / f"roster_weekly_{season}.parquet"
        frames.append(pd.read_parquet(path, columns=columns))
    roster = pd.concat(frames, ignore_index=True)
    roster["position"] = roster["position"].map(MODEL_POSITION)
    keep = (
        (roster["game_type"] == "REG")
        & roster["status"].isin(["ACT", "INA"])
        & roster["position"].isin(WEEKLY_POSITIONS)
        & roster["gsis_id"].notna()
    )
    roster = roster[keep].drop(columns="game_type")
    roster = roster.rename(columns={"gsis_id": "player_id"})
    roster["team"] = roster["team"].replace(TEAM_ALIASES)
    roster = roster.sort_values(["season", "week", "player_id", "status"])
    roster = roster.drop_duplicates(["season", "week", "player_id"], keep="first")
    universe = roster.merge(games_by_team, on=["season", "week", "team"], how="inner")
    return universe.reset_index(drop=True)  # (n_rows, c_universe)


def _player_states(stats: pd.DataFrame, stat_dates: pd.Series) -> pd.DataFrame:
    """Return each player's form after every game with a box-score line."""
    stats = stats.sort_values(["player_id", "period"]).reset_index(drop=True)
    grouped = stats.groupby("player_id", sort=False)
    state = stats.loc[:, ["player_id", "period", "season"]].copy()
    state = state.rename(columns={"season": "state_season"})
    state["state_date"] = stat_dates.reindex(stats["period"]).to_numpy()
    for column in USAGE_COLUMNS:
        state[f"last1_{column}"] = stats[column]
    stat_list = list(STAT_COLUMNS)
    for window in (3, 8):
        rolled = grouped[stat_list].rolling(window, min_periods=1).mean()
        rolled = rolled.reset_index(level=0, drop=True).sort_index()
        for column in STAT_COLUMNS:
            state[f"roll{window}_{column}"] = rolled[column]
    smoothed = grouped[list(USAGE_COLUMNS)].ewm(halflife=6).mean()
    smoothed = smoothed.reset_index(level=0, drop=True).sort_index()
    for column in USAGE_COLUMNS:
        state[f"ewm_{column}"] = smoothed[column]
    state["career_games"] = grouped.cumcount() + 1.0
    by_season = stats.groupby(["player_id", "season"], sort=False)
    to_date = by_season[list(USAGE_COLUMNS)].expanding().mean()
    to_date = to_date.reset_index(level=[0, 1], drop=True).sort_index()
    for column in USAGE_COLUMNS:
        state[f"std_{column}"] = to_date[column]
    state["std_games"] = by_season.cumcount() + 1.0
    return state


def _previous_season(stats: pd.DataFrame) -> pd.DataFrame:
    """Return per-game means and totals keyed to the following season."""
    grouped = stats.groupby(["player_id", "season"])
    means = grouped[list(STAT_COLUMNS)].mean().add_prefix("prev_")
    means["prev_games"] = grouped.size().astype("float64")
    means["prev_total_points"] = grouped["points"].sum()
    means = means.reset_index()
    means["season"] = means["season"] + 1
    return means


def _team_states(universe: pd.DataFrame, games_by_team: pd.DataFrame) -> pd.DataFrame:
    """Return each team's offense and defense form after every played game."""
    active = universe[(universe["status"] == "ACT") & universe["played"]]
    offense = active.groupby(["game_id", "team"]).agg(
        off_points=("points", "sum"),
        off_targets=("targets", "sum"),
        off_carries=("carries", "sum"),
        off_attempts=("attempts", "sum"),
    )
    by_position = active.pivot_table(
        index=["game_id", "team"], columns="position", values="points", aggfunc="sum"
    )
    by_position = by_position.reindex(columns=list(WEEKLY_POSITIONS)).fillna(0.0)
    by_position.columns = [f"off_points_{name}" for name in by_position.columns]
    offense = offense.join(by_position).reset_index()

    played = games_by_team[games_by_team["played"]]
    table = played.merge(offense, on=["game_id", "team"], how="inner")
    allowed = offense.rename(columns={"team": "opponent"})
    allowed = allowed.rename(
        columns={
            "off_points": "def_points",
            **{f"off_points_{p}": f"def_points_{p}" for p in WEEKLY_POSITIONS},
        }
    )
    allowed = allowed.drop(columns=["off_targets", "off_carries", "off_attempts"])
    table = table.merge(allowed, on=["game_id", "opponent"], how="inner")
    table = table.sort_values(["team", "period"]).reset_index(drop=True)

    grouped = table.groupby("team", sort=False)
    columns = list(TEAM_STATE_COLUMNS)
    rolled = grouped[columns].rolling(8, min_periods=1).mean()
    rolled = rolled.reset_index(level=0, drop=True).sort_index()
    smoothed = grouped[columns].ewm(halflife=6).mean()
    smoothed = smoothed.reset_index(level=0, drop=True).sort_index()
    state = table.loc[:, ["team", "period"]].copy()
    for column in columns:
        state[f"{column}_roll8"] = rolled[column]
        state[f"{column}_ewm"] = smoothed[column]
    return state


def _as_of(
    rows: pd.DataFrame, states: pd.DataFrame, key: str, right_key: str | None = None
) -> pd.DataFrame:
    """Attach the latest state strictly before each row's period."""
    right_key = right_key or key
    left = rows.astype({"period": "int64"}).sort_values("period")
    right = states.astype({"period": "int64"}).sort_values("period")
    merged = pd.merge_asof(
        left,
        right,
        on="period",
        left_by=key,
        right_by=right_key,
        allow_exact_matches=False,
    )
    if right_key != key:
        merged = merged.drop(columns=right_key)
    return merged


def feature_columns() -> list[str]:
    """Return the model input names in a fixed order."""
    names = ["age", "years_exp", "draft_number", "is_home", "is_starting_qb", "week"]
    names += [f"pos_{position}" for position in WEEKLY_POSITIONS]
    names += [f"last1_{column}" for column in USAGE_COLUMNS]
    names += [f"roll3_{column}" for column in STAT_COLUMNS]
    names += [f"roll8_{column}" for column in STAT_COLUMNS]
    names += [f"ewm_{column}" for column in USAGE_COLUMNS]
    names += [f"std_{column}" for column in USAGE_COLUMNS]
    names += ["std_games", "career_games", "weeks_since_game"]
    names += [f"prev_{column}" for column in STAT_COLUMNS]
    names += ["prev_games", "prev_total_points"]
    names += ["share8_targets", "share8_carries", "share8_attempts"]
    names += [
        "team_off_points_roll8",
        "team_off_points_ewm",
        "team_score_for_roll8",
        "team_score_for_ewm",
        "opp_def_points_roll8",
        "opp_def_points_ewm",
        "opp_def_position_roll8",
        "opp_def_position_ewm",
        "opp_score_against_roll8",
        "opp_score_against_ewm",
        "starter_qb_ewm_points",
        "starter_qb_roll8_attempts",
        "starter_qb_career_games",
    ]
    return names


def build_weekly_table(root: Path, current_season: int) -> pd.DataFrame:
    """Return roster rows from 2019 with leakage-controlled weekly features."""
    raw_dir = root / "data" / "raw"
    schedule = load_schedule(raw_dir, FIRST_ACTIVE_LIST_SEASON, current_season)
    games_by_team = team_games(schedule)
    stats = load_weekly_stats(root, current_season)
    universe = load_universe(raw_dir, games_by_team, current_season)

    stat_values = stats.drop(columns=["season", "week", "team"])
    universe = universe.merge(stat_values, on=["player_id", "period"], how="left")
    counted = (universe["status"] == "ACT") & universe["played"]
    for column in STAT_COLUMNS:
        universe[column] = universe[column].where(~counted, universe[column].fillna(0))
        universe.loc[~counted, column] = np.nan

    every_game = pd.read_csv(
        raw_dir / "games.csv", usecols=["season", "week", "gameday"]
    )
    every_game["period"] = every_game["season"] * 100 + every_game["week"]
    stat_dates = pd.to_datetime(every_game.groupby("period")["gameday"].min())
    played_periods = set(schedule.loc[schedule["played"], "period"])
    is_history = (stats["season"] < FIRST_ACTIVE_LIST_SEASON) | stats["period"].isin(
        played_periods
    )
    history = stats[is_history]

    table = _as_of(universe, _player_states(history, stat_dates), "player_id")
    same_season = table["state_season"] == table["season"]
    for column in USAGE_COLUMNS:
        table.loc[~same_season, f"std_{column}"] = np.nan
    table["std_games"] = table["std_games"].where(same_season, 0.0)
    table["career_games"] = table["career_games"].fillna(0.0)
    gap_days = (table["gameday"] - table["state_date"]).dt.days
    table["weeks_since_game"] = (gap_days / 7.0).clip(upper=60.0)
    table = table.merge(
        _previous_season(history), on=["player_id", "season"], how="left"
    )

    team_state = _team_states(universe, games_by_team)
    own = team_state.loc[
        :,
        [
            "team",
            "period",
            "off_points_roll8",
            "off_points_ewm",
            "off_targets_roll8",
            "off_carries_roll8",
            "off_attempts_roll8",
            "score_for_roll8",
            "score_for_ewm",
        ],
    ].add_prefix("team_")
    own = own.rename(columns={"team_team": "team", "team_period": "period"})
    table = _as_of(table, own, "team")
    defense_names = [
        name for name in team_state if name.startswith(("def_", "score_a"))
    ]
    defense = team_state.loc[:, ["team", "period", *defense_names]].add_prefix("opp_")
    defense = defense.rename(columns={"opp_team": "state_team", "opp_period": "period"})
    table = _as_of(table, defense, "opponent", "state_team")

    table = table.copy()
    for suffix in ("roll8", "ewm"):
        values = np.full(len(table), np.nan)  # (n_rows,)
        for position in WEEKLY_POSITIONS:
            mask = (table["position"] == position).to_numpy()
            values[mask] = table.loc[mask, f"opp_def_points_{position}_{suffix}"]
        table[f"opp_def_position_{suffix}"] = values
    for column in ("targets", "carries", "attempts"):
        denominator = table[f"team_off_{column}_roll8"].where(lambda v: v > 0)
        table[f"share8_{column}"] = table[f"roll8_{column}"] / denominator

    table["is_starting_qb"] = (
        (table["player_id"] == table["starter_qb_id"]) & (table["position"] == "QB")
    ).astype("float64")
    starters = table.loc[
        table["is_starting_qb"] == 1.0,
        ["game_id", "team", "ewm_points", "roll8_attempts", "career_games"],
    ].drop_duplicates(["game_id", "team"])
    starters = starters.rename(
        columns={
            "ewm_points": "starter_qb_ewm_points",
            "roll8_attempts": "starter_qb_roll8_attempts",
            "career_games": "starter_qb_career_games",
        }
    )
    table = table.merge(starters, on=["game_id", "team"], how="left")

    birth = pd.to_datetime(table["birth_date"], errors="coerce")
    table["age"] = (table["gameday"] - birth).dt.days / 365.25
    table["years_exp"] = pd.to_numeric(table["years_exp"], errors="coerce")
    table["draft_number"] = pd.to_numeric(table["draft_number"], errors="coerce")
    table["draft_number"] = table["draft_number"].fillna(300.0)
    for position in WEEKLY_POSITIONS:
        table[f"pos_{position}"] = (table["position"] == position).astype("float64")
    table["week"] = table["week"].astype("float64")

    keys = [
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
    ]
    ordered = table.loc[:, [*keys, *feature_columns()]]
    ordered = ordered.sort_values(["period", "game_id", "team", "player_id"])
    return ordered.reset_index(drop=True)  # (n_rows, c_keys + d)
