"""Static figures for the Phase 6 betting study.

One visual system across every figure: a single blue for the result of
interest, gray for context, orange for a second named series, and blue or
red only where the sign of a return is the point. Text stays in ink colors.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MultipleLocator

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
BLUE = "#257de0"
BLUE_DARK = "#0f4a96"
BLUE_BAND = "#9dc8f7"
BLUE_WASH = "#cce3fd"
ORANGE = "#f47230"
RED = "#ec4647"
GRAY = "#c2c2c2"
GRAY_DARK = "#8f8f8f"
BREAK_EVEN_RATE = 110.0 / 210.0
DPI = 200


def _font() -> str:
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    return "Inter" if "Inter" in available else "DejaVu Sans"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": _font(),
            "font.size": 10.5,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": MUTED,
            "axes.linewidth": 1.0,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )


def _figure(
    title: str,
    subtitle: str,
    note: str,
    size: tuple[float, float] = (10.0, 5.8),
    columns: int = 1,
) -> tuple[Figure, list[Axes]]:
    """Create a titled figure with quiet axes and a source note."""
    _style()
    figure, axes = plt.subplots(1, columns, figsize=size, sharey=columns > 1)
    axes = [axes] if columns == 1 else list(axes)
    figure.subplots_adjust(left=0.085, right=0.955, top=0.8, bottom=0.17, wspace=0.08)
    figure.text(0.045, 0.945, title, fontsize=16, fontweight="bold", va="top")
    figure.text(0.045, 0.882, subtitle, fontsize=10.5, color=MUTED, va="top")
    figure.text(0.045, 0.03, note, fontsize=8.2, color=MUTED, va="bottom")
    for axis in axes:
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.grid(axis="y", color=GRID, linewidth=1.0)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9.5, pad=6)
    return figure, axes


def _percent(value: float, digits: int = 1) -> str:
    text = f"{100 * value:+.{digits}f}%"
    return text.replace("-", "\u2212")


def _percent_axis(axis: Axes, which: str = "y", digits: int = 0) -> None:
    formatter = plt.FuncFormatter(
        lambda value, _: (
            f"{100 * value:+.{digits}f}%".replace("-", "\u2212")
            if abs(value) > 1e-12
            else "0%"
        )
    )
    getattr(axis, f"{which}axis").set_major_formatter(formatter)


def _reference(
    axis: Axes, value: float, label: str, vertical: bool = False, end: str = "left"
) -> None:
    """Draw a dashed reference line that ends in its name."""
    style = {"color": MUTED, "linewidth": 1.5, "dashes": (6, 4), "zorder": 2}
    if vertical:
        axis.axvline(value, **style)
        axis.annotate(
            label,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=MUTED,
        )
    else:
        axis.axhline(value, **style)
        axis.annotate(
            label,
            xy=(0.0 if end == "left" else 1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(4 if end == "left" else -4, 4),
            textcoords="offset points",
            ha=end,
            va="bottom",
            fontsize=9,
            color=MUTED,
        )


def _save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI)
    plt.close(figure)
    return path


def _histogram(
    values: np.ndarray, low: float, high: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return bin centers, the share of all draws per bin, and the bin width."""
    width = 0.02 if high - low > 0.7 else 0.01
    low = np.floor(low / width) * width
    high = np.ceil(high / width) * width
    edges = np.arange(low, high + width / 2, width)
    counts, _ = np.histogram(values, bins=edges)
    return (edges[:-1] + edges[1:]) / 2, counts / len(values), width


def _share_axis(axis: Axes, label: str) -> None:
    axis.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{100 * value:.1f}%")
    )
    axis.set_ylabel(label, fontsize=9.5)


def bankroll_fan(
    inputs: dict, labels: list[str], draws: int, note: str, path: Path
) -> Path:
    """Weekly bankroll: spread of sampled strategies with the baseline plan."""
    quantiles = inputs["path_quantiles"] - 1.0  # (5, weeks + 1)
    baseline = inputs["baseline_path"] - 1.0
    weeks = np.arange(quantiles.shape[1])
    final_median = quantiles[2, -1]
    direction = "down" if final_median < 0 else "up"
    title = (
        f"The median betting plan was {direction} "
        f"{abs(100 * final_median):.1f}% by Week {labels[-1]}"
    )
    subtitle = (
        f"2026 bankroll change by week. Bands cover {draws:,} simulated staking "
        "plans settled on actual results."
    )
    figure, (axis,) = _figure(title, subtitle, note)
    figure.subplots_adjust(right=0.8)
    axis.fill_between(weeks, quantiles[0], quantiles[4], color=BLUE_WASH, linewidth=0)
    axis.fill_between(weeks, quantiles[1], quantiles[3], color=BLUE_BAND, linewidth=0)
    axis.plot(weeks, quantiles[2], color=BLUE_DARK, linewidth=2, solid_capstyle="round")
    axis.plot(weeks, baseline, color=ORANGE, linewidth=2, solid_capstyle="round")
    _reference(axis, 0.0, "Break-even")
    ends = [
        (quantiles[2, -1], BLUE_DARK, f"Median plan {_percent(final_median)}"),
        (baseline[-1], ORANGE, f"Baseline plan {_percent(baseline[-1])}"),
    ]
    ends.sort(key=lambda item: item[0])
    span = quantiles[4].max() - quantiles[0].min()
    if ends[1][0] - ends[0][0] < 0.07 * span:
        middle = (ends[0][0] + ends[1][0]) / 2
        positions = [middle - 0.035 * span, middle + 0.035 * span]
    else:
        positions = [ends[0][0], ends[1][0]]
    for (value, color, text), position in zip(ends, positions):
        axis.plot(
            weeks[-1],
            value,
            "o",
            markersize=8,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=5,
            clip_on=False,
        )
        axis.annotate(
            text,
            xy=(weeks[-1], value),
            xytext=(weeks[-1] + 0.45, position),
            fontsize=9.5,
            va="center",
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 1},
        )
    axis.set_xticks(weeks)
    axis.set_xticklabels(labels)
    axis.set_xlim(0, weeks[-1])
    _percent_axis(axis)
    axis.legend(
        handles=[
            Patch(color=BLUE_BAND, label="Middle 50% of plans"),
            Patch(color=BLUE_WASH, label="Middle 90% of plans"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handlelength=1.2,
    )
    axis.set_xlabel("NFL week", fontsize=9.5)
    return _save(figure, path)


def return_distribution(
    inputs: dict,
    summary: dict,
    draws: int,
    note: str,
    path: Path,
    subject: str = "",
) -> Path:
    """Histogram of realized season returns across sampled strategies.

    ``subject`` names the signal in front of the title when it is not the
    reference model.
    """
    values = inputs["realized_returns"]
    realized = summary["realized"]
    baseline = summary["baseline"]["all"]["return_on_bankroll"]
    low, high = np.quantile(values, [0.005, 0.995])
    low, high = min(low, baseline - 0.02), max(high, baseline + 0.02)
    share = realized["share_profitable"]
    title = (
        f"{100 * (1 - share):.0f}% of betting plans have lost money so far"
        if share < 0.5
        else f"{100 * share:.0f}% of betting plans have made money so far"
    )
    if subject:
        title = f"{subject}: {title}"
    subtitle = (
        f"2026 season-to-date return on starting bankroll across {draws:,} "
        "simulated staking plans, actual results. Outer 1% of plans not shown."
    )
    figure, (axis,) = _figure(title, subtitle, note)
    centers, frequency, width = _histogram(values, low, high)
    colors = np.where(centers < 0, RED, BLUE)
    axis.bar(
        centers, frequency, width=width, color=colors, edgecolor=SURFACE, linewidth=1.2
    )
    _reference(axis, realized["median"], f"Median {_percent(realized['median'])}", True)
    top = frequency.max()
    axis.set_ylim(0, top * 1.22)
    label = f"Baseline plan {_percent(baseline)}"
    if abs(baseline - realized["median"]) < 0.12 * (high - low):
        # The two markers sit together, so the label moves clear of the median line.
        after = baseline >= realized["median"]
        axis.plot([baseline, baseline], [0, top * 1.14], color=INK, linewidth=1.5)
        axis.annotate(
            label,
            xy=(baseline, top * 1.12),
            xytext=(6 if after else -6, 0),
            textcoords="offset points",
            ha="left" if after else "right",
            va="center",
            fontsize=9,
            color=INK,
        )
    else:
        axis.annotate(
            label,
            xy=(baseline, 0),
            xytext=(baseline, top * 1.12),
            ha="center",
            fontsize=9,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 1.5},
        )
    axis.legend(
        handles=[
            Patch(color=RED, label=f"Lost money: {100 * (1 - share):.0f}% of plans"),
            Patch(color=BLUE, label=f"Made money: {100 * share:.0f}% of plans"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handlelength=1.2,
    )
    _percent_axis(axis, "x")
    _share_axis(axis, "Share of plans")
    axis.set_xlabel("Season return on starting bankroll", fontsize=9.5)
    axis.set_xlim(centers[0] - width, centers[-1] + width)
    return _save(figure, path)


def luck_check(inputs: dict, summary: dict, draws: int, note: str, path: Path) -> Path:
    """Place the actual baseline season inside seasons simulated with no edge."""
    null = inputs["baseline_null_returns"]
    actual = summary["baseline"]["all"]["return_on_bankroll"]
    percentile = summary["baseline_percentile_in_null"]
    expected = float(null.mean())
    low = min(np.quantile(null, 0.002), actual - 0.03)
    high = max(np.quantile(null, 0.998), actual + 0.03)
    title = "2026 fell inside the range a bettor with no edge should expect"
    if percentile > 0.975:
        title = "2026 beat almost every season a no-edge bettor would see"
    elif percentile < 0.025:
        title = "2026 was worse than almost any season a no-edge bettor would see"
    subtitle = (
        f"Baseline plan in {draws:,} simulated seasons where every game lands on "
        "the closing line plus a random historical miss."
    )
    figure, (axis,) = _figure(title, subtitle, note)
    centers, frequency, width = _histogram(null, low, high)
    axis.bar(
        centers, frequency, width=width, color=GRAY, edgecolor=SURFACE, linewidth=1.2
    )
    top = frequency.max()
    axis.set_ylim(0, top * 1.25)
    _reference(axis, expected, f"No-edge average {_percent(expected)}", True)
    axis.plot([actual, actual], [0, top * 1.05], color=BLUE, linewidth=2)
    axis.plot(
        actual,
        top * 1.05,
        "o",
        markersize=9,
        color=BLUE,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
    )
    side = "left" if actual > expected else "right"
    offset = 8 if side == "left" else -8
    axis.annotate(
        f"Actual 2026: {_percent(actual)}\n"
        f"better than {100 * percentile:.0f}% of no-edge seasons",
        xy=(actual, top * 1.05),
        xytext=(offset, 0),
        textcoords="offset points",
        ha=side,
        va="center",
        fontsize=9.5,
    )
    _percent_axis(axis, "x")
    _share_axis(axis, "Share of simulated seasons")
    axis.set_xlabel("Season return on starting bankroll", fontsize=9.5)
    axis.set_xlim(centers[0] - width, centers[-1] + width)
    return _save(figure, path)


def edge_by_gap(
    buckets: pd.DataFrame, season: int, history_label: str, note: str, path: Path
) -> Path:
    """Model-side win rate by how far the model disagrees with the line."""
    title = "No size of disagreement with the line reliably beat break-even"
    if (buckets["ci_low"] > BREAK_EVEN_RATE).any():
        title = "Some sizes of disagreement with the line beat break-even"
    subtitle = (
        "Share of decided bets won by the model's side, by size of the gap "
        "between the model and the closing line."
    )
    figure, axes = _figure(title, subtitle, note, columns=2)
    figure.subplots_adjust(top=0.7)
    samples = [(history_label, GRAY_DARK, -0.14), (str(season), BLUE, 0.14)]
    names = {"spread": "Point spread", "total": "Over/under total"}
    for axis, market in zip(axes, ("spread", "total")):
        rows = buckets[buckets["market"] == market]
        order = rows.drop_duplicates("bucket").sort_values("bucket_low")["bucket"]
        positions = np.arange(len(order))
        for label, color, shift in samples:
            part = rows[rows["sample"] == label].set_index("bucket").loc[order]
            axis.vlines(
                positions + shift,
                part["ci_low"],
                part["ci_high"],
                color=color,
                linewidth=2,
                alpha=0.55,
            )
            axis.plot(
                positions + shift,
                part["win_rate"],
                "o",
                markersize=9,
                color=color,
                markeredgecolor=SURFACE,
                markeredgewidth=2,
                zorder=4,
            )
        axis.axhline(BREAK_EVEN_RATE, color=MUTED, linewidth=1.5, dashes=(6, 4))
        axis.set_xticks(positions)
        axis.set_xticklabels(order)
        axis.set_xlim(-0.6, len(order) - 0.4)
        axis.set_title(names[market], fontsize=10.5, loc="left", color=INK, pad=10)
        axis.set_xlabel("Gap between model and line, points", fontsize=9.5)
        axis.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{100 * value:.0f}%")
        )
    axes[0].set_ylabel("Win rate, with 95% interval", fontsize=9.5)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=color, markersize=8)
        for _, color, _ in samples
    ]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.5, dashes=(6, 4)))
    figure.legend(
        handles,
        [*[label for label, _, _ in samples], "Break-even at \u2212110 odds: 52.4%"],
        loc="upper left",
        bbox_to_anchor=(0.037, 0.845),
        ncols=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handletextpad=0.5,
        columnspacing=1.8,
    )
    return _save(figure, path)


def season_comparison(
    inputs: dict, summary: dict, season: int, note: str, path: Path
) -> Path:
    """Spread of strategy returns in each season, with the baseline plan."""
    draws = inputs["season_returns"]
    seasons = [key for key in draws if key != "current"]
    labels = [*map(str, seasons), str(season)]
    series = [*(draws[key] for key in seasons), draws["current"]]
    baselines = [
        summary["seasons"][str(key)]["baseline"]["all"]["return_on_bankroll"]
        for key in seasons
    ]
    baselines.append(summary["baseline"]["all"]["return_on_bankroll"])
    losing = sum(float(np.median(values)) < 0 for values in series)
    title = f"The median plan lost money in {losing} of {len(series)} seasons"
    subtitle = (
        "Season return on starting bankroll across simulated staking plans, with "
        "the baseline plan for reference."
    )
    figure, (axis,) = _figure(title, subtitle, note)
    figure.subplots_adjust(top=0.74)
    for position, (values, baseline) in enumerate(zip(series, baselines)):
        current = position == len(series) - 1
        low, q1, median, q3, high = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
        thin, thick = (BLUE_BAND, BLUE) if current else (GRAY, GRAY_DARK)
        axis.vlines(position, low, high, color=thin, linewidth=3, capstyle="round")
        axis.vlines(position, q1, q3, color=thick, linewidth=14, capstyle="butt")
        axis.hlines(
            median, position - 0.09, position + 0.09, color=SURFACE, linewidth=2
        )
        axis.plot(
            position + 0.24,
            baseline,
            "o",
            markersize=9,
            color=INK,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
        axis.annotate(
            _percent(baseline),
            xy=(position + 0.24, baseline),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9,
            va="center",
        )
    _reference(axis, 0.0, "Break-even", end="right")
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.set_xlim(-0.6, len(labels) - 0.3)
    _percent_axis(axis)
    figure.legend(
        handles=[
            plt.Line2D([], [], color=GRAY_DARK, linewidth=8),
            plt.Line2D([], [], color=GRAY, linewidth=3),
            plt.Line2D([], [], marker="o", linestyle="", color=INK, markersize=8),
        ],
        labels=[
            "Middle 50% of plans (white line: median)",
            "Middle 90% of plans",
            "Baseline plan",
        ],
        loc="upper left",
        bbox_to_anchor=(0.037, 0.845),
        ncols=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        columnspacing=1.8,
    )
    return _save(figure, path)


def market_comparison(inputs: dict, note: str, path: Path) -> Path:
    """Spread of 2026 strategy returns by the markets a plan bets."""
    sets = inputs["market_sets"]
    names = list(sets)[::-1]
    medians = {name: float(np.median(sets[name])) for name in names}
    best = max(medians, key=medians.get)
    worst = min(medians, key=medians.get)
    title = f"{best} plans held up best; {worst.lower()} plans did worst"
    if max(medians.values()) < 0:
        title = f"Every market mix lost at the median; {best.lower()} lost least"
    subtitle = (
        "2026 season return on starting bankroll by the markets a plan bets. "
        "Dot is the median plan; bars cover the middle 50% and 90%."
    )
    figure, (axis,) = _figure(title, subtitle, note, size=(10.0, 5.4))
    figure.subplots_adjust(left=0.2, right=0.87)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=1.0)
    for position, name in enumerate(names):
        low, q1, median, q3, high = np.quantile(
            sets[name], [0.05, 0.25, 0.5, 0.75, 0.95]
        )
        axis.hlines(position, low, high, color=BLUE_BAND, linewidth=3)
        axis.hlines(position, q1, q3, color=BLUE, linewidth=12)
        axis.plot(
            median,
            position,
            "o",
            markersize=9,
            color=BLUE_DARK,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
        axis.annotate(
            _percent(median),
            xy=(1.0, position),
            xycoords=("axes fraction", "data"),
            xytext=(52, 0),
            textcoords="offset points",
            fontsize=9.5,
            va="center",
            ha="right",
            annotation_clip=False,
        )
    axis.annotate(
        "Median",
        xy=(1.0, 1.0),
        xycoords="axes fraction",
        xytext=(52, 4),
        textcoords="offset points",
        fontsize=9,
        color=MUTED,
        va="bottom",
        ha="right",
        annotation_clip=False,
    )
    _reference(axis, 0.0, "Break-even", vertical=True)
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(names, color=INK, fontsize=10)
    axis.set_ylim(-0.6, len(names) - 0.4)
    axis.spines["bottom"].set_visible(False)
    _percent_axis(axis, "x")
    return _save(figure, path)


def summary_card(
    tiles: list[tuple[str, str, str]], headline: str, note: str, path: Path
) -> Path:
    """A row of stat tiles with the headline finding."""
    _style()
    figure = plt.figure(figsize=(10.0, 4.4))
    figure.text(0.045, 0.9, headline, fontsize=16, fontweight="bold", va="top")
    figure.text(0.045, 0.045, note, fontsize=8.2, color=MUTED, va="bottom")
    width = (0.91 - 0.02 * (len(tiles) - 1)) / len(tiles)
    for position, (label, value, detail) in enumerate(tiles):
        left = 0.045 + position * (width + 0.02)
        axis = figure.add_axes((left, 0.2, width, 0.5))
        axis.set_axis_off()
        axis.add_patch(
            FancyBboxPatch(
                (0, 0),
                1,
                1,
                boxstyle="round,pad=0,rounding_size=0.04",
                transform=axis.transAxes,
                facecolor="#f9f9f9",
                edgecolor=GRID,
                linewidth=1,
            )
        )
        axis.text(0.08, 0.82, label, fontsize=9.5, color=MUTED, va="center")
        axis.text(0.08, 0.5, value, fontsize=26, fontweight="semibold", va="center")
        axis.text(0.08, 0.18, detail, fontsize=9, color=MUTED, va="center")
    return _save(figure, path)


def _tall(figure: Figure, height: float, left: float, right: float) -> None:
    """Keep the title block and note at fixed distances on a taller figure."""
    title, subtitle, note = figure.texts[:3]
    title.set_y(1.0 - 0.32 / height)
    subtitle.set_y(1.0 - 0.685 / height)
    note.set_y(0.174 / height)
    figure.subplots_adjust(
        left=left, right=right, top=1.0 - 1.3 / height, bottom=0.95 / height
    )


def _row_axis(axis: Axes, labels: list[str]) -> None:
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=1.0)
    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels(labels, color=INK, fontsize=9.5)
    axis.set_ylim(-0.7, len(labels) - 0.3)
    axis.spines["bottom"].set_visible(False)


def strategy_holdout(
    pooled: pd.DataFrame, no_edge: float, span: str, note: str, path: Path
) -> Path:
    """Held-out return on stake of every strategy with its resampling interval."""
    rows = pooled.sort_values("return_on_stake").reset_index(drop=True)
    clear = int((rows["interval_low"] > 0).sum())
    ahead = int((rows["return_on_stake"] > 0).sum())
    title = f"None of {len(rows)} strategies clearly beat break-even in {span}"
    if clear:
        title = f"{clear} of {len(rows)} strategies clearly beat break-even in {span}"
    subtitle = (
        f"Return per dollar staked in {span}, flat stakes at closing prices. Bars are "
        f"95% intervals; {ahead} of {len(rows)} finished above zero."
    )
    height = 2.6 + 0.3 * len(rows)
    figure, (axis,) = _figure(title, subtitle, note, size=(10.0, height))
    _tall(figure, height, 0.33, 0.83)
    _row_axis(axis, rows["label"].tolist())
    for position, row in rows.iterrows():
        dark, light = (BLUE_DARK, BLUE_BAND) if row["blind"] else (GRAY_DARK, GRAY)
        axis.hlines(
            position,
            row["interval_low"],
            row["interval_high"],
            color=light,
            linewidth=4,
        )
        axis.plot(
            row["return_on_stake"],
            position,
            "o",
            markersize=8,
            color=dark,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
        axis.annotate(
            f"{_percent(row['return_on_stake'])}  \u00b7  {int(row['bets']):,} bets",
            xy=(1.0, position),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9,
            va="center",
            ha="left",
            annotation_clip=False,
        )
    axis.axvline(0.0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=2)
    axis.axvline(no_edge, color=GRAY_DARK, linewidth=1.5, dashes=(1, 2), zorder=2)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE_DARK, markersize=7),
        plt.Line2D([], [], marker="o", linestyle="", color=GRAY_DARK, markersize=7),
        plt.Line2D([], [], color=MUTED, linewidth=1.5, dashes=(6, 4)),
        plt.Line2D([], [], color=GRAY_DARK, linewidth=1.5, dashes=(1, 2)),
    ]
    figure.legend(
        handles,
        [
            "New strategy",
            "Built on the original signal, whose results were known",
            "Break-even",
            f"Betting with no edge ({_percent(no_edge)})",
        ],
        loc="upper left",
        bbox_to_anchor=(0.037, 1.0 - 0.86 / height),
        ncols=4,
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    _percent_axis(axis, "x")
    return _save(figure, path)


def development_versus_holdout(
    units: pd.DataFrame, decision: dict, spans: tuple[str, str], note: str, path: Path
) -> Path:
    """Each unit's return in the seasons used to choose against the held-out ones."""
    selected = decision["selected"]
    title = f"No strategy made money in {spans[0]}, so none reached the test"
    if decision["evidence_of_edge"]:
        title = f"A strategy chosen on {spans[0]} kept its edge in {spans[1]}"
    elif selected and all(test["holdout_return_on_stake"] < 0 for test in selected):
        title = f"The best strategies of {spans[0]} lost money in {spans[1]}"
    elif selected:
        title = f"The best strategies of {spans[0]} did not beat chance in {spans[1]}"
    both = decision["positive_in_both"]
    subtitle = (
        f"Return per dollar staked for {len(units)} strategy-market pairs. "
        f"{decision['development_positive_units']} made money in {spans[0]}; "
        f"{both} of those also did in {spans[1]}."
    )
    figure, (axis,) = _figure(title, subtitle, note)
    figure.subplots_adjust(top=0.74, right=0.76)
    axis.grid(axis="x", color=GRID, linewidth=1.0)
    for blind, color in ((False, GRAY_DARK), (True, BLUE)):
        part = units[units["blind"] == blind]
        axis.plot(
            part["development"],
            part["holdout"],
            "o",
            markersize=8,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            alpha=0.9,
            zorder=3 + blind,
        )
    names = {test["unit"] for test in selected}
    chosen = units[units["unit"].isin(names)]
    chosen = chosen.sort_values("development", ascending=False)
    axis.plot(
        chosen["development"],
        chosen["holdout"],
        "o",
        markersize=11,
        color=ORANGE,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        zorder=6,
    )
    low, high = axis.get_ylim()
    level = high
    for _, row in chosen.iterrows():
        level = min(row["holdout"], level - 0.16 * (high - low))
        strategy, _, market = row["label"].rpartition(", ")
        axis.annotate(
            f"{strategy},\n{market}: {_percent(row['holdout'])}",
            xy=(row["development"], row["holdout"]),
            xytext=(1.02, level),
            textcoords=("axes fraction", "data"),
            fontsize=9.5,
            ha="left",
            va="center",
            linespacing=1.25,
            arrowprops={
                "arrowstyle": "-",
                "color": MUTED,
                "linewidth": 0.8,
                "shrinkA": 3,
                "shrinkB": 7,
                "connectionstyle": "angle,angleA=0,angleB=90,rad=0",
            },
            annotation_clip=False,
            zorder=5,
        )
    axis.axhline(0.0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=2)
    axis.axvline(0.0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=2)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=8),
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=7),
        plt.Line2D([], [], marker="o", linestyle="", color=GRAY_DARK, markersize=7),
        plt.Line2D([], [], color=MUTED, linewidth=1.5, dashes=(6, 4)),
    ]
    figure.legend(
        handles,
        [
            f"Chosen on {spans[0]}",
            "Other new strategies",
            "Built on the original signal",
            "Break-even",
        ],
        loc="upper left",
        bbox_to_anchor=(0.037, 0.845),
        ncols=4,
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handletextpad=0.3,
        columnspacing=1.6,
    )
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.yaxis.set_major_locator(MultipleLocator(0.05))
    _percent_axis(axis, "x")
    _percent_axis(axis, "y")
    axis.set_xlabel(f"{spans[0]} return on stake (used to choose)", fontsize=9.5)
    axis.set_ylabel(f"{spans[1]} return on stake (held out)", fontsize=9.5)
    return _save(figure, path)


def learner_accuracy(
    accuracy: pd.DataFrame, spans: tuple[str, str], note: str, path: Path
) -> Path:
    """How far each learner's margin error sits from the closing spread's."""
    frame = accuracy.assign(
        excess=accuracy["model_margin_mae"] - accuracy["line_margin_mae"]
    )
    wide = frame.pivot(index="label", columns="group", values="excess")
    wide = wide.sort_values("holdout", ascending=False)
    better = int((wide["holdout"] < 0).sum())
    title = "No learner predicted the final margin better than the closing spread"
    if better:
        title = (
            f"{better} of {len(wide)} learners beat the closing spread on the margin"
        )
    subtitle = (
        "Extra points of average error in the final margin compared with the closing "
        "spread. Zero means as accurate as the market."
    )
    height = 2.6 + 0.34 * len(wide)
    figure, (axis,) = _figure(title, subtitle, note, size=(10.0, height))
    _tall(figure, height, 0.3, 0.9)
    _row_axis(axis, wide.index.tolist())
    positions = np.arange(len(wide))
    axis.hlines(
        positions, wide["development"], wide["holdout"], color=GRID, linewidth=2.5
    )
    for column, color in (("development", GRAY_DARK), ("holdout", BLUE)):
        axis.plot(
            wide[column],
            positions,
            "o",
            markersize=9,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
    for position, value in enumerate(wide["holdout"]):
        axis.annotate(
            f"{value:+.2f}".replace("-", "\u2212"),
            xy=(1.0, position),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9,
            va="center",
            ha="left",
            annotation_clip=False,
        )
    axis.axvline(0.0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=2)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=color, markersize=7)
        for color in (GRAY_DARK, BLUE)
    ]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.5, dashes=(6, 4)))
    figure.legend(
        handles,
        [spans[0], f"{spans[1]} (value at right)", "Closing spread"],
        loc="upper left",
        bbox_to_anchor=(0.037, 1.0 - 0.86 / height),
        ncols=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=MUTED,
        handletextpad=0.3,
        columnspacing=1.8,
    )
    axis.set_xlabel("Points of extra error per game", fontsize=9.5)
    return _save(figure, path)
