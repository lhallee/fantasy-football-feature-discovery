# Phase 6 follow-up: stacked game learners and adjacent betting strategies

## Answer

Question: does any learner or rule built on the weekly player projections, game-day absences, and preseason injury probabilities find bets that beat the closing line? This follows the [first backtest](RESULTS.md), where summed projections lost money.

No. 22 strategies were scored as 55 strategy-market pairs on 1,568 games. The three pairs that did best in 2021–2024 all lost money in 2025–2026: Against the more injured team, moneyline (+6.8% then −1.8%); Stacked extra trees, spread (+5.4% then −5.5%); Line-miss boosting, total (+4.7% then −4.6%). None is distinguishable from betting with no information (smallest p-value 0.37 against a required 0.0167). There is no evidence of a betting edge.

The stacked learners are better forecasters than the summed projections, and still worse than the line. In 2025–2026 the closing spread missed the final margin by 9.57 points on average; summed projections missed by 10.28 and the stacked ridge by 9.94. Stacking closed about half of the gap. Next to the spread, the stacked ridge margin has a weight of −0.01 (standard error 0.21) in predicting the result: it adds nothing the spread does not already contain.

The learners that were shown the line and asked where it is wrong learned to repeat it. The ridge version moves the spread by 0.46 points (standard deviation) and misses the margin by 9.58, against 9.57 for the spread itself. These inputs do not predict the closing line's errors.

For the 2026 season, the Monte Carlo of the first backtest was rerun on the two learners the plan selected. Stacked extra trees: median plan −17.1% of bankroll, 9.9% of plans profitable (summed projections: −17.5%, 9.4%). Line-miss boosting: median plan −1.1%, 41.6% profitable, which matches betting with no information (median −2.6%, 37.8% profitable).

The classifiers built to find games where the model is right and the market is wrong (underdogs to win outright) returned +9.9% on 71 held-out bets (boosting) and −27.5% on 55 (logistic). Those are too few bets to mean anything: when 52 pairs are scored on games with no edge, the best of them beats +9.9% about 77% of the time.

Two patterns stayed above break-even in both periods without being selected by the rule, so they are leads and not findings: betting against the stacked ridge's totals (+3.4% on stake in 2021–2024, +9.3% in 2025–2026) and taking the spread against the team with more projected points inactive (+3.8%, then +2.9%). Neither interval excludes zero. Details are under *Two leads*.

## Method

Plan: [`plan_v2_adjacent.json`](plan_v2_adjacent.json), locked before any learner or strategy here was fit or scored. Code: `fantasy_football/phase6_stack.py`, `phase6_sweep.py`, `phase6_sweep_runner.py`, `phase6_sweep_checks.py`.

1. **Inputs.** The weekly player projections of the first backtest (refit before every week). For each team and game, 23 values: the projection of the best active quarterback, the two best backs, the three best receivers, the best tight end, and the rest of each position; the active total; projected points of game-day inactive players by position, their maximum, and their count; preseason injury probability weighted by projection and for the starting quarterback; and four team-form averages. Injury probabilities were not stored for 2025 and are imputed for that season.
2. **Stacked learners.** Team score from the team's block, the opponent's block, and home field (47 inputs): ridge, two gradient-boosting settings, Extra Trees, their blend, and a version rescaled to the closing lines' spread. Margin and total are the difference and sum of the two team scores.
3. **Line-aware learners.** Shown both blocks plus the closing spread, total, and vig-free win probability (49 inputs), and trained on the closing line's error (ridge, boosting) or on cover and over as yes/no outcomes (logistic, boosting).
4. **Rules.** The side opposite a forecast (fade); bets only when two forecasts agree; favorites only; the spread against or with the team with more projected points inactive; and underdog moneylines picked by a classifier or by a forecast that has the underdog winning.
5. **Walk-forward.** Every learner for week *w* is fit only on games before week *w*. Settings were fixed in the plan and never tuned on results.
6. **Scoring.** One-unit flat stakes at closing lines and prices. A strategy bets a game when its gap to the line is at least its own 2021–2024 median gap. Development: 2021–2024 (1,087 games). Held out: 2025–2026 (481 games through 2026-12-17).
7. **Decision rule.** The three eligible pairs with the highest 2021–2024 return on stake (above zero, at least 100 development and 50 held-out bets, and not derived from the summed-projection signal whose results were already known) are tested on the held-out games against 20,000 no-edge replays of those games. Evidence of an edge needs a one-sided p-value below 0.05 / 3 for at least one.

## Decision

52 of 55 pairs were eligible, 39 of them blind. Selected on 2021–2024:

| Strategy, market | 2021–2024 return on stake | Held-out bets | Held-out return on stake | 95% interval | p-value against no edge |
|:--|--:|--:|--:|--:|--:|
| Against the more injured team, moneyline | +6.8% | 235 | −1.8% | −14.4% to +11.0% | 0.374 |
| Stacked extra trees, spread | +5.4% | 232 | −5.5% | −17.5% to +6.6% | 0.573 |
| Line-miss boosting, total | +4.7% | 204 | −4.6% | −17.2% to +7.7% | 0.478 |

Required p-value: below 0.0167. None passes. Betting the same games with no information returns −4.3% on stake on average, which is the bookmaker's margin.

Across all 52 eligible pairs, 16 made money in 2021–2024 and 7 in 2025–2026; 4 did in both. Development and held-out returns are rank-correlated at 0.47. Much of that is built in: fade strategies mirror the strategies they oppose, and several learners share most of their bets, so the pairs are far from independent.

The best held-out pair of all was Upset classifier, boosting, moneyline at +9.9% on 71 bets. When 52 pairs are scored on games with no edge, the best of them returns +16.3% at the median and +45.3% at the 95th percentile, so a best result this good or better happens 77% of the time by chance.

## Every strategy

Return on stake pooled over the strategy's spread, total, and moneyline bets. Intervals redraw games within each week.

| Strategy | Family | 2021–2024 | Bets | 2025–2026 | Bets | 95% interval, held out |
|:--|:--|--:|--:|--:|--:|--:|
| Upset classifier, boosting | upset | +0.8% | 363 | +9.9% | 71 | −22.7% to +46.0% |
| Against the more injured team | rule | +5.3% | 1,082 | +0.6% | 470 | −10.3% to +11.9% |
| Fade stacked ridge | fade | −0.3% | 1,632 | +0.1% | 618 | −8.4% to +8.4% |
| Line-miss ridge | line-aware | −1.3% | 1,632 | −1.9% | 831 | −8.7% to +5.0% |
| Fade summed projections † | fade | −1.6% | 1,632 | −2.0% | 726 | −9.3% to +5.3% |
| Upsets called by summed projections † | upset | +5.1% | 262 | −3.5% | 119 | −25.5% to +19.2% |
| Line-miss boosting | line-aware | +1.1% | 1,632 | −3.5% | 584 | −12.3% to +5.1% |
| Upsets called by stacked ridge | upset | +2.0% | 200 | −6.5% | 65 | −33.7% to +21.1% |
| Stacked blend | stacked | −4.7% | 1,632 | −6.8% | 657 | −16.7% to +3.4% |
| Cover classifier, boosting | line-aware | +0.1% | 1,632 | −7.7% | 438 | −18.7% to +3.8% |
| Summed projections (original) † | original | −6.3% | 1,632 | −7.9% | 726 | −18.0% to +2.5% |
| Stacked boosting, deep | stacked | −5.6% | 1,632 | −8.4% | 620 | −18.4% to +1.7% |
| Stacked extra trees | stacked | −0.8% | 1,632 | −9.5% | 729 | −18.7% to −0.2% |
| Stacked ridge | stacked | −7.2% | 1,632 | −10.1% | 618 | −20.1% to +0.5% |
| Stacked boosting, shallow | stacked | −2.5% | 1,632 | −10.6% | 674 | −20.3% to −0.9% |
| Stacked ridge, rescaled | stacked | −4.1% | 1,632 | −11.4% | 673 | −20.4% to −2.3% |
| Cover classifier, logistic | line-aware | −6.4% | 1,632 | −12.3% | 108 | −38.1% to +15.6% |
| With the more injured team | rule | −11.4% | 1,082 | −12.7% | 470 | −24.5% to −1.1% |
| Summed projections, rescaled † | original, rescaled | −4.0% | 1,632 | −13.6% | 690 | −22.5% to −4.7% |
| Both models agree † | rule | −7.6% | 1,254 | −14.3% | 509 | −25.6% to −2.7% |
| Favorites only † | rule | +4.0% | 152 | −20.0% | 66 | −47.9% to +8.5% |
| Upset classifier, logistic | upset | −6.6% | 238 | −27.5% | 55 | −64.7% to +15.6% |

† Built on the summed-projection signal, whose 2021–2026 results were known before the plan was written. 0 of 22 held-out intervals lie above zero. Per-market results for all 55 pairs are in `artifacts/adjacent_units.csv`.

## Forecast accuracy against the closing line

Mean absolute error in points. The closing spread's error is 9.76 in 2021–2024 and 9.57 in 2025–2026; the closing total's is 10.29 and 10.47. The last column is the weight the forecast margin earns when the final margin is regressed on it together with the closing spread (held out).

| Learner | Margin error, 2021–2024 | Margin error, 2025–2026 | Worse than spread by | Total error, 2025–2026 | Worse than total line by | Weight beside the spread (SE) |
|:--|--:|--:|--:|--:|--:|--:|
| Cover classifier, logistic | 9.80 | 9.58 | +0.00 | 10.51 | +0.03 | −7.07 (3.11) |
| Line-miss ridge | 9.77 | 9.58 | +0.01 | 10.47 | −0.01 | −1.12 (1.28) |
| Line-miss boosting | 9.99 | 9.68 | +0.11 | 10.60 | +0.13 | −0.05 (0.29) |
| Cover classifier, boosting | 10.25 | 9.90 | +0.33 | 10.77 | +0.30 | −0.32 (0.23) |
| Stacked blend | 10.10 | 9.94 | +0.37 | 10.99 | +0.52 | −0.11 (0.23) |
| Stacked ridge | 10.13 | 9.94 | +0.37 | 11.00 | +0.52 | −0.01 (0.21) |
| Stacked boosting, shallow | 10.17 | 9.96 | +0.38 | 11.06 | +0.59 | −0.05 (0.20) |
| Stacked ridge, rescaled | 10.14 | 9.96 | +0.39 | 11.06 | +0.59 | −0.00 (0.17) |
| Stacked boosting, deep | 10.35 | 10.02 | +0.45 | 11.12 | +0.65 | −0.12 (0.18) |
| Stacked extra trees | 10.12 | 10.03 | +0.45 | 10.99 | +0.52 | −0.25 (0.23) |
| Summed projections (original) | 10.42 | 10.28 | +0.71 | 11.08 | +0.61 | +0.03 (0.25) |
| Summed projections, rescaled | 10.58 | 10.30 | +0.73 | 11.15 | +0.67 | +0.03 (0.14) |

No learner beat the spread on the margin in either period. The two that came within 0.01 points did it by returning the line almost unchanged. Their weights rest on differences of a few tenths of a point from the spread, so they are noisy; neither is positive.

## Two leads

Neither was selected by the rule, and the checks below were chosen after the held-out results were seen (`python -m fantasy_football.phase6_sweep_checks`, table in `artifacts/adjacent_posthoc_checks.csv`). They describe; they do not test.

**Fading the model's totals.** Every stacked learner's total bets lost more than the bookmaker's margin in both periods: −10.7% to −4.2% on stake in 2021–2024 and −20.3% to −14.9% in 2025–2026. Taking the other side of the stacked ridge's totals returned +3.4% and then +9.3% (held-out interval −2.9% to +21.3%; unadjusted p-value 0.017 against no edge, one of 39 blind pairs that could have been looked at). It ranked sixth among blind pairs in development, so the rule did not test it.

| Bets | 2021–2024 | n | 2025 | n | 2026 | n | All (SE) | n |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Against the stacked ridge's total | +3.4% | 544 | +8.5% | 125 | +10.2% | 101 | +5.1% (3.4%) | 770 |
|  of which unders | +9.6% | 401 | +1.7% | 79 | +9.1% | 51 | +8.3% (4.1%) | 531 |
|  of which overs | −13.9% | 143 | +20.3% | 46 | +11.3% | 50 | −2.1% (6.2%) | 239 |
| Under on every game | +1.0% | 1,087 | −8.5% | 272 | −12.3% | 209 | −2.4% (2.4%) | 1,568 |
| Over on every game | −8.4% | 1,087 | −0.3% | 272 | +3.4% | 209 | −5.4% (2.4%) | 1,568 |

The stacked ridge leaned to the over in 2021–2024, when unders happened to win slightly more than half the time, so some of the development result is a plain lean to the under. In 2025 and 2026 unders lost and the fade still won, on both overs and unders. That is the reason to keep watching it. The pooled return is about one and a half standard errors above zero, and the same fade applied to the original summed projections returned +0.7% and +3.1%.

**Against the more injured team.** Taking the spread against the team with more projected points on the inactive list returned +3.8% in 2021–2024 and +2.9% in 2025–2026 (held-out interval −8.7% to +14.4%; p-value 0.116). The same side on the moneyline was the top development pair and returned −1.8% held out. The mirror bet, with the more injured team, returned −10.3% and −12.0%.

| Bets | 2021–2024 | n | 2025 | n | 2026 | n | All (SE) | n |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Spread, against the more injured team | +3.8% | 541 | +1.7% | 131 | +4.5% | 104 | +3.5% (3.4%) | 776 |
|  when that side is the favorite | +5.4% | 285 | −2.4% | 76 | +10.6% | 55 | +4.7% (4.6%) | 416 |
|  when that side is the underdog | +1.9% | 256 | +7.4% | 55 | −2.4% | 49 | +2.2% (5.0%) | 360 |
| Favorite on the same games | −1.0% | 541 | −8.5% | 131 | +2.5% | 104 | −1.8% (3.4%) | 776 |
| Favorite on every game | −4.2% | 1,087 | −7.8% | 272 | −1.1% | 209 | −4.4% (2.4%) | 1,568 |

The bets split about evenly between favorites and underdogs, and blindly taking the favorite in the same games lost money, so this is not a lean to favorites. The pooled return is one standard error above zero. If the pattern is real it says the market under-adjusts for skill-position absences as this model values them; 776 bets cannot show that.

## Monte Carlo for the two selected learners, 2026

The plan selected, within the stacked and the line-aware families, the learner with the highest pooled 2021–2024 return on stake: stacked extra trees and line-miss boosting. Each ran through the engine of the first backtest: 250,000 sampled plans on actual results, the same number with games redrawn within each week and with no edge, ten model refits, 1,650,000 simulated seasons per learner. Baseline thresholds are each learner's 2021–2024 median gaps.

| Learner | Simulation | Median | Mean | 5th | 25th | 75th | 95th | Profitable |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Summed projections (first backtest) | Actual results | −17.5% | −21.5% | −61.7% | −32.6% | −7.2% | +5.0% | 9.4% |
| Summed projections (first backtest) | Games redrawn within week | −17.2% | −20.5% | −73.0% | −36.1% | −3.9% | +20.3% | 18.7% |
| Summed projections (first backtest) | No-edge benchmark | −5.5% | −6.5% | −52.8% | −20.2% | +5.7% | +36.1% | 36.5% |
| Summed projections (first backtest) | Long-run season, 2021–2026 games | −9.1% | −11.2% | −58.9% | −24.8% | +2.2% | +28.9% | 29.2% |
| Stacked extra trees | Actual results | −17.1% | −20.2% | −56.7% | −30.7% | −7.4% | +6.0% | 9.9% |
| Stacked extra trees | Games redrawn within week | −16.8% | −19.6% | −67.2% | −33.6% | −4.9% | +18.7% | 16.1% |
| Stacked extra trees | No-edge benchmark | −4.9% | −6.1% | −46.0% | −17.4% | +4.8% | +29.9% | 36.4% |
| Stacked extra trees | Long-run season, 2021–2026 games | −8.2% | −10.3% | −51.9% | −22.2% | +1.9% | +24.7% | 29.3% |
| Line-miss boosting | Actual results | −1.1% | −0.7% | −17.2% | −5.9% | +3.2% | +17.7% | 41.6% |
| Line-miss boosting | Games redrawn within week | −1.1% | −0.4% | −26.7% | −8.5% | +6.0% | +28.8% | 44.4% |
| Line-miss boosting | No-edge benchmark | −2.6% | −4.4% | −33.0% | −11.1% | +3.3% | +19.0% | 37.8% |
| Line-miss boosting | Long-run season, 2021–2026 games | +0.6% | +1.5% | −30.6% | −8.6% | +10.5% | +36.3% | 52.0% |

Baseline plan (1% flat stakes on every signal), 2026:

| Learner | Bets | Spread | Total | Moneyline | Return on stake | Return on bankroll | Across ten refits | Percentile among no-edge seasons |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Summed projections (first backtest) | 333 | −11.0% | −5.6% | −13.7% | −10.0% | −33.2% | −33.2% to −11.5% | 23rd |
| Stacked extra trees | 311 | −5.5% | −22.4% | +0.6% | −10.2% | −31.8% | −33.3% to −6.7% | 22nd |
| Line-miss boosting | 211 | −3.3% | +7.0% | −5.5% | −0.3% | −0.7% | −4.8% to +14.6% | 70th |

Baseline by season and pooled over 2021–2026 (return on bankroll by season; pooled is return on stake with a 95% interval):

| Learner | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | Pooled bets | Pooled return on stake |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Summed projections (first backtest) | +12.2% | −10.9% | −52.8% | −64.2% | −25.3% | −33.2% | 2,454 | −7.1% (−12.5% to −1.5%) |
| Stacked extra trees | +26.7% | −14.8% | −8.8% | −16.1% | −37.4% | −31.8% | 2,361 | −3.5% (−8.8% to +2.0%) |
| Line-miss boosting | +39.8% | −20.1% | −5.7% | +3.8% | −19.6% | −0.7% | 2,216 | −0.1% (−4.9% to +4.7%) |

Stacked extra trees behaves like the original signal: it places a similar number of bets and loses a similar amount. Line-miss boosting bets smaller disagreements with the line and finishes near break-even: −0.1% on stake over 2,216 bets in six seasons. The interval (−4.9% to +4.7%) includes zero and reaches the bookmaker's margin of about −4.3%, and its 2026 baseline sits at the 70th percentile of no-edge seasons. Both learners had their best season in 2021, when they had only two seasons of games to learn from; without it the pooled returns are −5.7% (1,900 bets) and −2.5% (1,662 bets). A learner that mostly repeats the line loses less than one that disagrees with it. That is not an edge.

## Notes after the lock

The decision rule, units, thresholds, split, and learner settings are as locked. Two things were added afterwards and are recorded in the plan file: the average no-edge return shown in Figure 07 skips one pair that placed no held-out bets (the first draft averaged an undefined value), and the checks under *Two leads* were chosen after the held-out results were seen.

## Limits

- Bets settle at closing lines and prices. Lines earlier in the week differ and were not tested.
- Held-out data is 481 games. A real edge of two or three points of return on stake would not be detectable on this many bets; the result rules out a large edge, not a small one.
- The learners see only skill-position projections, absences, injury risk, and team form. Lines, defense, weather, rest, and travel enter only through the closing line itself in the line-aware learners.
- Injury probabilities are missing for 2025, so the injury inputs carry less information in half of the held-out games.
- The 55 pairs share signals and bets. Counts such as "4 positive in both periods" are descriptive and not independent trials.
- No taxes, limits, account restrictions, or line movement caused by the bets.

## Figures

- [`figures/07_adjacent_holdout.png`](figures/07_adjacent_holdout.png): Held-out return on stake of every strategy with intervals.
- [`figures/08_development_vs_holdout.png`](figures/08_development_vs_holdout.png): Each pair's 2021–2024 return against its held-out return.
- [`figures/09_learner_accuracy.png`](figures/09_learner_accuracy.png): Each learner's margin error beyond the closing spread's.
- [`figures/10_stack_return_distribution.png`](figures/10_stack_return_distribution.png): Season return across sampled plans, stacked extra trees.
- [`figures/11_line_aware_return_distribution.png`](figures/11_line_aware_return_distribution.png): Season return across sampled plans, line-miss boosting.

## Reproduce

```
python -m fantasy_football.phase6_runner --reuse-predictions  # first backtest artifacts, if absent
python -m fantasy_football.phase6_sweep_runner                # every learner and strategy, about 20 minutes
python -m fantasy_football.phase6_sweep_runner --redraw       # figures 07-09 from the saved tables
python -m fantasy_football.phase6_sweep_checks                # the two post hoc checks
```

Outputs are in `experiments/phase6/artifacts/`: `adjacent_units.csv` (every pair by period), `adjacent_strategies.csv` (pooled by strategy), `adjacent_accuracy.csv`, `adjacent_forecast_gaps.csv` (every learner's gap to the line for every game), `adjacent_posthoc_checks.csv`, and `adjacent_summary.json` (decision and both Monte Carlo summaries). Random seed 20261220. Three full runs gave the same table of pairs to every stored digit and the same decision; Monte Carlo quantiles differ only past the twelfth digit, from threaded tree fits.
