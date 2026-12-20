"""Stacked game learners on player projections, absences, and injury risk.

Every learner is refit before each week on games that ended earlier. Its
inputs are weekly player projections that were themselves made before those
games, so no forecast for a week uses a result from that week or later.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .models import MAX_CPU_THREADS, RANDOM_SEED
from .phase6_montecarlo import american_to_net, fair_home_probability

SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}
INJURY_LEARNER = "extra_trees_all_leaf50"
CONTEXT_COLUMNS = (
    "team_score_for_ewm",
    "team_off_points_ewm",
    "opp_def_points_ewm",
    "opp_score_against_ewm",
)
PROBABILITY_CLIP = 0.02
Progress = Callable[[str], None] | None
Factory = Callable[[], BaseEstimator]


def load_injury_probabilities(run_dir: Path) -> pd.DataFrame:
    """Return the preseason missed-time probability per player and season.

    Development and audit predictions were each made for a season the model
    had not seen. No prediction was stored for 2025; those rows stay missing.
    """
    frames = []
    for name in ("injury_development_predictions", "injury_audit_predictions"):
        frame = pd.read_parquet(run_dir / f"{name}.parquet")
        frame = frame[frame["learner"] == INJURY_LEARNER]
        frames.append(frame.rename(columns={"probability": "injury_probability"}))
    frames.append(pd.read_parquet(run_dir / "injury_predictions_2026.parquet"))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.rename(columns={"target_season": "season"})
    combined = combined.drop_duplicates(["season", "player_id"])
    return combined.loc[:, ["season", "player_id", "injury_probability"]]


def team_feature_names() -> list[str]:
    """Return the per-team inputs in a fixed order."""
    names = []
    for position, depth in SLOTS.items():
        names += [f"{position.lower()}{slot}" for slot in range(1, depth + 1)]
        names.append(f"{position.lower()}_rest")
    names.append("active_total")
    names += [f"out_{position.lower()}" for position in SLOTS]
    names += ["out_top", "out_count", "injury_risk", "injury_risk_qb"]
    return [*names, *CONTEXT_COLUMNS]


def team_features(
    predictions: pd.DataFrame, table: pd.DataFrame, injury: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per team and game.

    Active players fill ranked slots by position (the best quarterback, the
    two best backs, the three best receivers, the best tight end, and the sum
    of the rest). Inactive players give the projected points sitting out.
    Injury risk is the preseason probability weighted by projection.
    """
    key = ["game_id", "team"]
    rows = predictions.merge(injury, on=["season", "player_id"], how="left")
    rows = rows.sort_values(["game_id", "team", "prediction"], ascending=False)
    rows["rank"] = rows.groupby([*key, "status", "position"]).cumcount() + 1
    active = rows[rows["status"] == "ACT"]
    absent = rows[rows["status"] == "INA"]
    parts: dict[str, pd.Series] = {}
    for position, depth in SLOTS.items():
        label = position.lower()
        group = active[active["position"] == position]
        for slot in range(1, depth + 1):
            chosen = group[group["rank"] == slot]
            parts[f"{label}{slot}"] = chosen.groupby(key)["prediction"].sum()
        rest = group[group["rank"] > depth]
        parts[f"{label}_rest"] = rest.groupby(key)["prediction"].sum()
        out = absent[absent["position"] == position]
        parts[f"out_{label}"] = out.groupby(key)["prediction"].sum()
    parts["active_total"] = active.groupby(key)["prediction"].sum()
    parts["out_top"] = absent.groupby(key)["prediction"].max()
    parts["out_count"] = absent.groupby(key).size().astype("float64")
    known = active[active["injury_probability"].notna()]
    weighted = known["prediction"] * known["injury_probability"]
    risk = weighted.groupby([known["game_id"], known["team"]]).sum()
    parts["injury_risk"] = risk / known.groupby(key)["prediction"].sum()
    starter = active[(active["position"] == "QB") & (active["rank"] == 1)]
    parts["injury_risk_qb"] = starter.set_index(key)["injury_probability"]

    identity = ["season", "period", "game_id", "team", "opponent", "played"]
    frame = rows.drop_duplicates(key).loc[:, identity].set_index(key)
    for name, values in parts.items():
        frame[name] = values
    counted = [name for name in parts if not name.startswith("injury_")]
    frame[counted] = frame[counted].fillna(0.0)
    context = table.drop_duplicates(key).set_index(key)
    frame = frame.join(context.loc[:, ["is_home", *CONTEXT_COLUMNS]])
    return frame.reset_index()  # (n_team_games, c_identity + d_team + 1)


def stack_feature_names() -> list[str]:
    """Return the team-score inputs: own block, opponent block, home field."""
    names = team_feature_names()
    return [*names, *[f"vs_{name}" for name in names], "is_home"]


def stack_frame(features: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Join each team-game with its opponent's block and the team's score."""
    names = team_feature_names()
    other = features.loc[:, ["game_id", "team", *names]]
    other = other.rename(columns={name: f"vs_{name}" for name in names})
    other = other.rename(columns={"team": "opponent"})
    frame = features.merge(other, on=["game_id", "opponent"], how="inner")
    scores = pd.concat(
        [
            schedule.loc[:, ["game_id", f"{side}_team", f"{side}_score"]].set_axis(
                ["game_id", "team", "score"], axis=1
            )
            for side in ("home", "away")
        ]
    )
    return frame.merge(scores, on=["game_id", "team"], how="left")


def game_feature_names() -> list[str]:
    """Return the line-aware inputs: both team blocks and the closing lines."""
    names = team_feature_names()
    blocks = [f"{side}_{name}" for side in ("home", "away") for name in names]
    return [*blocks, "spread_line", "total_line", "fair_home"]


def game_frame(features: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Return one row per game with both team blocks and the closing lines."""
    names = team_feature_names()
    sides = {}
    for side, flag in (("home", 1.0), ("away", 0.0)):
        block = features.loc[features["is_home"] == flag, ["game_id", *names]]
        sides[side] = block.rename(columns={name: f"{side}_{name}" for name in names})
    frame = schedule.merge(sides["home"], on="game_id").merge(
        sides["away"], on="game_id"
    )
    frame["fair_home"] = fair_home_probability(
        american_to_net(frame["home_moneyline"]),
        american_to_net(frame["away_moneyline"]),
    )
    return frame.sort_values(["period", "game_id"]).reset_index(drop=True)


def _linear() -> BaseEstimator:
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-1, 4, 16)),
    )


def _boosted(depth: int, rate: float, rounds: int, leaf: int) -> BaseEstimator:
    return HistGradientBoostingRegressor(
        max_depth=depth,
        learning_rate=rate,
        max_iter=rounds,
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


def _trees() -> BaseEstimator:
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=15,
            max_features=0.5,
            n_jobs=MAX_CPU_THREADS,
            random_state=RANDOM_SEED,
        ),
    )


def _logistic() -> BaseEstimator:
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-4, 0, 9), cv=5, scoring="neg_log_loss", max_iter=2000
        ),
    )


def _boosted_classifier() -> BaseEstimator:
    return HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


SCORE_LEARNERS: dict[str, Factory] = {
    "stack_ridge": _linear,
    "stack_boost_shallow": lambda: _boosted(2, 0.05, 150, 30),
    "stack_boost_deep": lambda: _boosted(3, 0.03, 300, 20),
    "stack_trees": _trees,
}
MISS_LEARNERS: dict[str, Factory] = {
    "miss_ridge": _linear,
    "miss_boost": lambda: _boosted(2, 0.05, 150, 30),
}
COVER_LEARNERS: dict[str, Factory] = {
    "cover_logit": _logistic,
    "cover_boost": _boosted_classifier,
}
UPSET_LEARNERS: dict[str, Factory] = {
    "upset_logit": _logistic,
    "upset_boost": _boosted_classifier,
}


def _periods(frame: pd.DataFrame, first_period: int) -> list[int]:
    return sorted(int(p) for p in frame["period"].unique() if p >= first_period)


def score_forecasts(
    frame: pd.DataFrame,
    first_period: int,
    learners: dict[str, Factory] | None = None,
    progress: Progress = None,
) -> pd.DataFrame:
    """Refit team-score learners before every week; return margin and total.

    Output is long: one row per game and learner.
    """
    learners = SCORE_LEARNERS if learners is None else learners
    columns = stack_feature_names()
    rows = []
    for period in _periods(frame, first_period):
        train = frame[(frame["period"] < period) & frame["score"].notna()]
        test = frame[frame["period"] == period]
        if train.empty or test.empty:
            continue
        for name, factory in learners.items():
            model = factory()
            with threadpool_limits(limits=MAX_CPU_THREADS):
                model.fit(train.loc[:, columns], train["score"].to_numpy("float64"))
                fitted = model.predict(test.loc[:, columns])  # (n_test,)
            sides = test.assign(fitted=fitted).pivot(
                index="game_id", columns="is_home", values="fitted"
            )
            sides = sides.dropna()  # (n_games, 2): away then home
            rows.append(
                pd.DataFrame(
                    {
                        "game_id": sides.index,
                        "learner": name,
                        "model_margin": (sides[1.0] - sides[0.0]).to_numpy(),
                        "model_total": (sides[1.0] + sides[0.0]).to_numpy(),
                    }
                )
            )
        if progress is not None:
            progress(f"score learners period {period} train_rows {len(train)}")
    return pd.concat(rows, ignore_index=True)


def line_error_scales(games: pd.DataFrame, first_period: int) -> pd.DataFrame:
    """Return the closing line's error spread in games before each week."""
    played = games[games["played"]]
    rows = []
    for period in _periods(games, first_period):
        train = played[played["period"] < period]
        rows.append(
            {
                "period": period,
                "margin_sd": float((train["result"] - train["spread_line"]).std()),
                "total_sd": float((train["total"] - train["total_line"]).std()),
            }
        )
    return pd.DataFrame(rows)


def miss_forecasts(
    games: pd.DataFrame,
    first_period: int,
    learners: dict[str, Factory] | None = None,
    progress: Progress = None,
) -> pd.DataFrame:
    """Refit learners that predict how far the closing line will miss.

    The forecast is the closing line plus the predicted miss, so its gap to
    the line is the learner's claim about where the market is wrong.
    """
    learners = MISS_LEARNERS if learners is None else learners
    columns = game_feature_names()
    played = games[games["played"]]
    rows = []
    for period in _periods(games, first_period):
        train = played[played["period"] < period]
        test = games[games["period"] == period]
        if train.empty or test.empty:
            continue
        targets = {
            "model_margin": ("spread_line", train["result"] - train["spread_line"]),
            "model_total": ("total_line", train["total"] - train["total_line"]),
        }
        for name, factory in learners.items():
            output = {"game_id": test["game_id"].to_numpy(), "learner": name}
            for column, (line, target) in targets.items():
                model = factory()
                with threadpool_limits(limits=MAX_CPU_THREADS):
                    model.fit(train.loc[:, columns], target.to_numpy("float64"))
                    miss = model.predict(test.loc[:, columns])  # (n_test,)
                output[column] = test[line].to_numpy("float64") + miss
            rows.append(pd.DataFrame(output))
        if progress is not None:
            progress(f"miss learners period {period} train_games {len(train)}")
    return pd.concat(rows, ignore_index=True)


def cover_forecasts(
    games: pd.DataFrame,
    first_period: int,
    learners: dict[str, Factory] | None = None,
    progress: Progress = None,
) -> pd.DataFrame:
    """Refit classifiers for the home cover and the over.

    A probability becomes a gap in points through the closing line's error
    spread, so one betting rule covers regressors and classifiers alike.
    """
    learners = COVER_LEARNERS if learners is None else learners
    columns = game_feature_names()
    played = games[games["played"]]
    rows = []
    for period in _periods(games, first_period):
        train = played[played["period"] < period]
        test = games[games["period"] == period]
        if train.empty or test.empty:
            continue
        targets = {
            "model_margin": ("spread_line", train["result"] - train["spread_line"]),
            "model_total": ("total_line", train["total"] - train["total_line"]),
        }
        for name, factory in learners.items():
            output = {"game_id": test["game_id"].to_numpy(), "learner": name}
            for column, (line, error) in targets.items():
                decided = error != 0
                model = factory()
                with threadpool_limits(limits=MAX_CPU_THREADS):
                    model.fit(
                        train.loc[decided, columns], (error[decided] > 0).astype(int)
                    )
                    chance = model.predict_proba(test.loc[:, columns])[:, 1]
                chance = np.clip(chance, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
                gap = float(error.std()) * ndtri(chance)  # (n_test,)
                output[column] = test[line].to_numpy("float64") + gap
            rows.append(pd.DataFrame(output))
        if progress is not None:
            progress(f"cover learners period {period} train_games {len(train)}")
    return pd.concat(rows, ignore_index=True)


def upset_feature_names() -> list[str]:
    """Return the upset inputs: underdog block, favorite block, and prices."""
    names = team_feature_names()
    blocks = [f"{side}_{name}" for side in ("dog", "fav") for name in names]
    return [*blocks, "dog_is_home", "abs_spread", "total_line", "fair_dog_logit"]


def upset_frame(games: pd.DataFrame) -> pd.DataFrame:
    """Re-orient game rows to underdog and favorite; pick'em games are dropped."""
    names = team_feature_names()
    frame = games[games["spread_line"] != 0].copy()
    dog_home = (frame["spread_line"] < 0).to_numpy()
    for name in names:
        home, away = frame[f"home_{name}"].to_numpy(), frame[f"away_{name}"].to_numpy()
        frame[f"dog_{name}"] = np.where(dog_home, home, away)
        frame[f"fav_{name}"] = np.where(dog_home, away, home)
    fair_dog = np.where(dog_home, frame["fair_home"], 1.0 - frame["fair_home"])
    frame["dog_is_home"] = dog_home.astype("float64")
    frame["abs_spread"] = frame["spread_line"].abs()
    frame["fair_dog"] = fair_dog
    frame["fair_dog_logit"] = np.log(fair_dog / (1.0 - fair_dog))
    dog_margin = np.where(dog_home, frame["result"], -frame["result"])
    frame["dog_won"] = np.where(
        dog_margin > 0, 1.0, np.where(dog_margin < 0, 0.0, np.nan)
    )
    return frame.reset_index(drop=True)


def upset_forecasts(
    games: pd.DataFrame,
    first_period: int,
    learners: dict[str, Factory] | None = None,
    progress: Progress = None,
) -> pd.DataFrame:
    """Refit classifiers for an outright underdog win, given the market price."""
    learners = UPSET_LEARNERS if learners is None else learners
    columns = upset_feature_names()
    frame = upset_frame(games)
    decided = frame[frame["played"] & frame["dog_won"].notna()]
    rows = []
    for period in _periods(frame, first_period):
        train = decided[decided["period"] < period]
        test = frame[frame["period"] == period]
        if train.empty or test.empty:
            continue
        for name, factory in learners.items():
            model = factory()
            with threadpool_limits(limits=MAX_CPU_THREADS):
                model.fit(train.loc[:, columns], train["dog_won"].astype(int))
                chance = model.predict_proba(test.loc[:, columns])[:, 1]
            rows.append(
                pd.DataFrame(
                    {
                        "game_id": test["game_id"].to_numpy(),
                        "learner": name,
                        "dog_is_home": test["dog_is_home"].to_numpy(),
                        "fair_dog": test["fair_dog"].to_numpy(),
                        "model_dog": chance,
                    }
                )
            )
        if progress is not None:
            progress(f"upset learners period {period} train_games {len(train)}")
    return pd.concat(rows, ignore_index=True)
