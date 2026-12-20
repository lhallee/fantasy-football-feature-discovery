"""Weekly walk-forward retraining and game forecasts for the betting study."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .models import MAX_CPU_THREADS
from .phase4_modeling import points_learner_grid
from .phase6_data import feature_columns

TRAINING_WINDOW_SEASONS = 6
ROSTER_VIEWS = {"active": ("ACT",), "roster": ("ACT", "INA")}


def weekly_regressor(seed: int) -> Pipeline:
    """Return the Phase 4 Extra Trees configuration with a chosen seed."""
    learner = next(
        item for item in points_learner_grid() if item.identifier == "ext_et_all"
    )
    parameters = dict(learner.parameters)
    model = ExtraTreesRegressor(
        n_estimators=int(parameters.pop("n_estimators")),
        n_jobs=MAX_CPU_THREADS,
        random_state=seed,
        **parameters,
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    return Pipeline([("imputer", imputer), ("model", model)])


def walk_forward_predictions(
    table: pd.DataFrame,
    periods: Sequence[int],
    seed: int,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Refit before every listed week and predict that week's roster rows."""
    # table: (n_rows, c_keys + d)
    columns = feature_columns()
    trainable = (table["status"] == "ACT") & table["played"]
    outputs = []
    for period in periods:
        season = period // 100
        in_window = table["season"] >= season - TRAINING_WINDOW_SEASONS
        train = table[trainable & in_window & (table["period"] < period)]
        test = table[table["period"] == period]
        if train.empty or test.empty:
            continue
        pipeline = weekly_regressor(seed)
        with threadpool_limits(limits=MAX_CPU_THREADS):
            pipeline.fit(train.loc[:, columns], train["points"].to_numpy("float64"))
            predicted = pipeline.predict(test.loc[:, columns])  # (n_test,)
        keys = ["season", "period", "game_id", "team", "opponent", "player_id"]
        keys += ["full_name", "position", "status", "played", "points"]
        output = test.loc[:, keys].copy()
        output["prediction"] = np.clip(predicted, 0.0, None)
        output["train_rows"] = len(train)
        output["seed"] = seed
        outputs.append(output)
        if progress is not None:
            progress(f"seed {seed} period {period} train_rows {len(train)}")
    return pd.concat(outputs, ignore_index=True)  # (n_predicted, c_prediction)


def team_projections(
    predictions: pd.DataFrame, table: pd.DataFrame, view: str = "active"
) -> pd.DataFrame:
    """Sum player forecasts to one projected offense total per team and game."""
    statuses = ROSTER_VIEWS[view]
    rows = predictions[predictions["status"].isin(statuses)]
    keys = ["season", "period", "game_id", "team", "opponent"]
    projected = rows.groupby(keys, as_index=False).agg(
        projection=("prediction", "sum"), played=("played", "first")
    )
    context = table.drop_duplicates(["game_id", "team"]).loc[
        :, ["game_id", "team", "is_home", "opp_def_points_ewm"]
    ]
    return projected.merge(context, on=["game_id", "team"], how="left")


def _design(frame: pd.DataFrame) -> np.ndarray:
    columns = ["projection", "opp_def_points_ewm", "is_home"]
    values = frame.loc[:, columns].to_numpy("float64")  # (n, 3)
    return np.column_stack([np.ones(len(frame)), values])  # (n, 4)


def game_forecasts(
    projections: pd.DataFrame, schedule: pd.DataFrame, first_period: int
) -> pd.DataFrame:
    """Map team projections to margin and total forecasts, refit every week.

    The team-points regression for a week uses only team-games from earlier
    weeks whose projections were themselves produced before those games.
    """
    scores = pd.concat(
        [
            schedule.loc[:, ["game_id", "home_team", "home_score"]].set_axis(
                ["game_id", "team", "score"], axis=1
            ),
            schedule.loc[:, ["game_id", "away_team", "away_score"]].set_axis(
                ["game_id", "team", "score"], axis=1
            ),
        ]
    )
    frame = projections.merge(scores, on=["game_id", "team"], how="left")
    frame = frame.dropna(subset=["projection", "opp_def_points_ewm"])
    rows = []
    for period in sorted(p for p in frame["period"].unique() if p >= first_period):
        train = frame[(frame["period"] < period) & frame["score"].notna()]
        test = frame[frame["period"] == period]
        coefficients, *_ = np.linalg.lstsq(
            _design(train), train["score"].to_numpy("float64"), rcond=None
        )
        train_points = train.assign(fitted=_design(train) @ coefficients)
        test_points = test.assign(fitted=_design(test) @ coefficients)
        margin_sd, total_sd = _residual_scales(train_points)
        home = test_points[test_points["is_home"] == 1.0].set_index("game_id")
        away = test_points[test_points["is_home"] == 0.0].set_index("game_id")
        both = home.index.intersection(away.index)
        rows.append(
            pd.DataFrame(
                {
                    "game_id": both,
                    "model_margin": (
                        home.loc[both, "fitted"] - away.loc[both, "fitted"]
                    ),
                    "model_total": (
                        home.loc[both, "fitted"] + away.loc[both, "fitted"]
                    ),
                    "home_projection": home.loc[both, "projection"],
                    "away_projection": away.loc[both, "projection"],
                    "margin_sd": margin_sd,
                    "total_sd": total_sd,
                    "points_per_projection": coefficients[1],
                }
            ).reset_index(drop=True)
        )
    forecasts = pd.concat(rows, ignore_index=True)
    return schedule.merge(forecasts, on="game_id", how="inner")  # (n_games, c)


def _residual_scales(team_points: pd.DataFrame) -> tuple[float, float]:
    """Return game-level residual standard deviations for margin and total."""
    signed = np.where(team_points["is_home"] == 1.0, 1.0, -1.0)  # (n,)
    residual = team_points["score"] - team_points["fitted"]  # (n,)
    by_game = pd.DataFrame(
        {
            "game_id": team_points["game_id"],
            "margin": signed * residual,
            "total": residual,
        }
    )
    counts = by_game.groupby("game_id")["total"].transform("size")
    summed = by_game[counts == 2].groupby("game_id").sum()
    return float(summed["margin"].std()), float(summed["total"].std())


def forecast_accuracy(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Compare model and closing-line errors by season on played games."""
    played = forecasts[forecasts["played"]].copy()
    played["model_margin_error"] = played["result"] - played["model_margin"]
    played["line_margin_error"] = played["result"] - played["spread_line"]
    played["model_total_error"] = played["total"] - played["model_total"]
    played["line_total_error"] = played["total"] - played["total_line"]
    played["margin_gap"] = played["model_margin"] - played["spread_line"]
    played["total_gap"] = played["model_total"] - played["total_line"]

    def summarize(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "games": len(group),
                "model_margin_mae": group["model_margin_error"].abs().mean(),
                "line_margin_mae": group["line_margin_error"].abs().mean(),
                "model_total_mae": group["model_total_error"].abs().mean(),
                "line_total_mae": group["line_total_error"].abs().mean(),
                "margin_correlation_with_line": group["model_margin"].corr(
                    group["spread_line"]
                ),
                "total_correlation_with_line": group["model_total"].corr(
                    group["total_line"]
                ),
                "median_abs_margin_gap": group["margin_gap"].abs().median(),
                "median_abs_total_gap": group["total_gap"].abs().median(),
            }
        )

    by_season = played.groupby("season").apply(summarize, include_groups=False)
    return by_season.reset_index()


def player_accuracy(predictions: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Score active-player predictions by season against a recency average.

    The reference is the player's exponentially weighted points before the
    game, with zero for a player who has no earlier game. Seasons refit under
    several seeds are scored on the first seed.
    """
    first_seed = predictions.groupby("season")["seed"].transform("min")
    rows = predictions[
        (predictions["status"] == "ACT") & (predictions["seed"] == first_seed)
    ]
    keys = ["period", "player_id"]
    reference = table.loc[:, [*keys, "ewm_points"]]
    rows = rows.merge(reference, on=keys, how="left", validate="many_to_one")
    rows["recency"] = rows["ewm_points"].fillna(0.0)

    def summarize(group: pd.DataFrame) -> pd.Series:
        error = group["prediction"] - group["points"]
        return pd.Series(
            {
                "player_games": len(group),
                "model_mae": error.abs().mean(),
                "recency_mae": (group["recency"] - group["points"]).abs().mean(),
                "model_bias": error.mean(),
                "model_spearman": group["prediction"].corr(
                    group["points"], method="spearman"
                ),
                "recency_spearman": group["recency"].corr(
                    group["points"], method="spearman"
                ),
            }
        )

    by_season = rows.groupby("season").apply(summarize, include_groups=False)
    return by_season.reset_index()
