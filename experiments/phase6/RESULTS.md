# Phase 6 methods and results: weekly retraining and game-market bets

## Answer

Question: if the fantasy-points model had been refit before every week of the 2026 season and used to bet NFL game markets, what return would a reasonable bettor have seen so far? The record covers 209 games from 2026-09-09 through 2026-12-17 (Weeks 1 to 14 and the Week 15 Thursday game).

The bettor would have lost money. Across 250,000 sampled betting plans settled on the actual results, the median plan returned −17.5% of the starting bankroll (middle half −32.6% to −7.2%; 5th to 95th percentile −61.7% to +5.0%). 9.4% of plans made money, 68% lost at least 10% of the bankroll, and 10% lost at least half. The predeclared baseline (1% flat stakes on every spread, total, and moneyline signal) placed 333 bets and returned −33.2% of the bankroll, −10.0% per dollar staked.

There is no evidence of a betting edge. The plan's rule asks for a positive slope of the closing-line error on the model's disagreement with the line, two standard errors above zero, or a pooled baseline return on stake whose resampling interval is above zero. Over 1,568 games from 2021 to 2026 the slopes are −0.080 (standard error 0.071) for the margin and −0.217 (0.100) for the total, and the pooled baseline returned −7.1% on stake (95% interval −12.5% to −1.5%) over 2,454 bets. The 2026 baseline result sits at the 23rd percentile of seasons in which the bettor has no information beyond the closing line.

## Method

Plan: [`plan_v1.json`](plan_v1.json), locked before any 2026 forecast was scored, with two amendments recorded below. Code: `fantasy_football/phase6_data.py`, `phase6_backtest.py`, `phase6_montecarlo.py`, `phase6_analysis.py`, `phase6_figures.py`, `phase6_runner.py`.

1. **Weekly player model.** The Phase 4 learner (Extra Trees, 180 trees, depth 14, leaf 5) predicts one game of ESPN full-PPR points for every QB, RB, WR, and TE on a team's game-day active list, from 79 lagged inputs. Before each week it is refit on all active-list rows from at most six prior seasons plus the current season to date. No input for week *w* uses a game that ended in week *w*. The active list and the announced starting quarterback are target-week facts that are public before kickoff.
2. **Game forecast.** A team's projection is the sum of its active players' predictions. Team score is regressed on the team projection, the opponent's recent fantasy points allowed, and home field, refit before every week on earlier games only. The difference and sum of the two fitted scores are the model margin and total.
3. **Bets.** Spread: the model's side when the model margin differs from the closing spread by at least a threshold. Total: over or under by the same rule. Moneyline: the spread bet's side to win outright. Bets settle at the closing lines and prices in the nflverse schedule file.
4. **Baseline.** Flat 1% of the starting bankroll, thresholds 3.0 points (spread, moneyline) and 2.0 points (total), which are the median 2021-2025 gaps rounded to a half point; closing prices; every signal placed.
5. **Sampled plans.** Each draw picks a market mix, thresholds, a weekly cap on bets, a staking rule (flat, fixed share of current bankroll, or fractional Kelly), a unit size from 0.5% to 3%, a price source (closing odds, flat −110, or reduced juice), half-point slippage, a rate of missed bets, and one of the ten model refits. Ranges are in the plan.
6. **Monte Carlo.** 1,700,000 simulated seasons in six modes: actual results; games redrawn with replacement inside each week; a no-edge benchmark in which every result is the closing line plus a random 2010-2025 closing-line error (4,175 games); each of 2021-2025 on actual results; long-run seasons drawn from all 2021-2026 games; and a sensitivity run without late injury information. Random seed 20261219.

## 2026 results

Baseline, seed 20260809, settled on actual results:

| Market | Bets | Won | Lost | Push | Return on stake | Return on bankroll |
|:--|--:|--:|--:|--:|--:|--:|
| Spread | 108 | 48 | 56 | 4 | −11.0% | −11.9% |
| Total | 117 | 58 | 59 | 0 | −5.6% | −6.5% |
| Moneyline | 108 | 29 | 79 | 0 | −13.7% | −14.8% |
| All three | 333 | | | | −10.0% | −33.2% |

Maximum drawdown 33.3%. Across the ten refits the baseline returned −33.2% to −11.5% of the bankroll (mean −23.1%), so the model's own randomness moves the result but not its sign.

Season return on starting bankroll across sampled plans:

| Simulation | Draws | Median | Mean | 5th | 25th | 75th | 95th | Profitable |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Actual results | 250,000 | −17.5% | −21.5% | −61.7% | −32.6% | −7.2% | +5.0% | 9.4% |
| Games redrawn within week | 250,000 | −17.2% | −20.5% | −73.0% | −36.1% | −3.9% | +20.3% | 18.7% |
| No-edge benchmark | 250,000 | −5.5% | −6.5% | −52.8% | −20.2% | +5.7% | +36.1% | 36.5% |
| Long-run season, 2021-2026 games | 250,000 | −9.1% | −11.2% | −58.9% | −24.8% | +2.2% | +28.9% | 29.2% |

The median plan placed 72 bets, returned −11.8% per dollar staked, and had a median maximum drawdown of 25.0%.

By market mix (actual results):

| Markets | Draws | Median | 5th | 95th | Profitable |
|:--|--:|--:|--:|--:|--:|
| Spread | 36,003 | −9.8% | −34.9% | −0.5% | 3.8% |
| Total | 35,803 | −19.3% | −47.9% | −4.5% | 0.5% |
| Moneyline | 35,678 | −7.3% | −42.1% | +11.9% | 24.1% |
| Spread + total | 35,793 | −29.6% | −65.3% | −8.6% | 0.1% |
| Spread + moneyline | 35,347 | −8.9% | −67.5% | +18.6% | 29.0% |
| Total + moneyline | 35,778 | −26.3% | −66.5% | −4.5% | 2.0% |
| All three | 35,598 | −25.4% | −80.5% | +1.9% | 6.9% |

By staking rule and price source (actual results):

| Group | Draws | Median | 5th | 95th | Profitable |
|:--|--:|--:|--:|--:|--:|
| Flat stake | 125,200 | −16.5% | −63.3% | +4.5% | 9.4% |
| Fixed share of bankroll | 62,341 | −16.8% | −51.4% | +2.5% | 7.4% |
| Fractional Kelly | 62,459 | −20.8% | −65.7% | +9.1% | 11.6% |
| Closing odds | 124,860 | −18.0% | −62.9% | +4.1% | 8.5% |
| Flat −110 | 62,162 | −17.8% | −62.5% | +4.3% | 9.2% |
| Reduced juice | 62,978 | −16.0% | −58.6% | +7.3% | 11.6% |

## Luck or no edge

A bettor with no information pays the bookmaker's margin and otherwise wins at random. In 100,000 no-edge seasons the baseline's return has median −13.7% and a 5th to 95th percentile range of −55.7% to +30.1%; 23% of those seasons finish at or below the actual −33.2%. Redrawing the 2026 games within each week gives the baseline a 5th to 95th percentile range of −74.1% to +8.8%, with 9.7% of redrawn seasons profitable. One season cannot separate a small negative edge from none.

Baseline by season on actual results (return on stake by market, return on bankroll for all three):

| Season | Games | Spread record | Spread | Total record | Total | Moneyline | All three, bankroll | Median sampled plan |
|:--|--:|:--|--:|:--|--:|--:|--:|--:|
| 2021 | 272 | 82-71-3 | +3.6% | 78-80-2 | −4.5% | +8.9% | +12.2% | +2.9% |
| 2022 | 271 | 74-51-6 | +13.7% | 71-79-2 | −8.0% | −12.7% | −10.9% | −15.5% |
| 2023 | 272 | 53-69-6 | −16.2% | 58-69-1 | −12.6% | −12.5% | −52.8% | −10.1% |
| 2024 | 272 | 64-78-0 | −13.1% | 68-78-1 | −11.0% | −20.8% | −64.2% | −14.6% |
| 2025 | 272 | 73-71-0 | −3.0% | 59-73-0 | −14.7% | −1.1% | −25.3% | −13.0% |
| 2026 | 209 | 48-56-4 | −11.0% | 58-59-0 | −5.6% | −13.7% | −33.2% | −17.5% |
| 2021-2026 | 1,568 | 394-396-19 | −4.0% | 392-438-6 | −9.3% | −8.0% | | |

Slope of the closing-line error on the model's gap to the line (one means the gap is fully real, zero means the line already holds it):

| Sample | Games | Margin slope (SE) | Total slope (SE) |
|:--|--:|--:|--:|
| 2021-2025 | 1,359 | −0.073 (0.076) | −0.182 (0.109) |
| 2026 | 209 | −0.131 (0.187) | −0.388 (0.249) |
| 2021-2026 | 1,568 | −0.080 (0.071) | −0.217 (0.100) |

Share of decided bets won by the model's side, by size of the gap (break-even at −110 is 52.4%):

| Market | Gap, points | 2021-2025 | 2026 |
|:--|:--|--:|--:|
| Spread | 0 to 1.5 | 167-154 (52.0%) | 26-25 (51.0%) |
| Spread | 1.5 to 3 | 160-159 (50.2%) | 19-28 (40.4%) |
| Spread | 3 to 5 | 150-172 (46.6%) | 22-24 (47.8%) |
| Spread | 5+ | 196-168 (53.8%) | 26-32 (44.8%) |
| Total | 0 to 1 | 170-158 (51.8%) | 21-26 (44.7%) |
| Total | 1 to 2 | 153-154 (49.8%) | 21-24 (46.7%) |
| Total | 2 to 3.5 | 162-176 (47.9%) | 22-15 (59.5%) |
| Total | 3.5+ | 172-203 (45.9%) | 36-44 (45.0%) |

Not predeclared: the pooled total slope is 2.2 standard errors below zero, and at gaps of 3.5 points or more the side opposite the model won 247 of 455 decided total bets from 2021 to 2026 (54.3%, 95% interval 49.7% to 58.8%). The interval includes the 52.4% break-even rate and the pattern was found after looking, so it is a question for later seasons and not a result.

## Why the model does not beat the line

The weekly model is a sound fantasy forecaster: in 2026 its mean absolute error per active player-game is 3.68 points against 4.28 for an exponentially weighted average of the player's past games (rank correlation 0.748 against 0.642); in 2020-2025 the figures were 3.64 to 3.94 against 4.33 to 4.47. As a game forecaster it is behind the market:

| Season | Games | Margin error, model | Margin error, closing spread | Total error, model | Total error, closing total | Model-spread correlation |
|:--|--:|--:|--:|--:|--:|--:|
| 2021 | 272 | 11.25 | 10.78 | 11.21 | 10.79 | 0.76 |
| 2022 | 271 | 9.29 | 8.74 | 10.84 | 10.39 | 0.64 |
| 2023 | 272 | 10.79 | 9.90 | 10.52 | 10.24 | 0.70 |
| 2024 | 272 | 10.36 | 9.61 | 10.11 | 9.73 | 0.67 |
| 2025 | 272 | 10.36 | 9.72 | 10.94 | 10.39 | 0.73 |
| 2026 | 209 | 10.17 | 9.37 | 11.27 | 10.58 | 0.67 |

Errors are mean absolute points. The model's margins are also compressed: in 2026 their standard deviation is 3.05 points against 5.84 for the closing spreads, with a slope of 0.35 of model margin on spread (3.41, 6.11, and 0.39 in 2021-2025). A model that rates every favorite lower than the market does bets underdogs: 97% of the 2026 baseline spread bets and 97% of the earlier ones took the underdog. The strategy is therefore close to a blanket bet on underdogs. In the no-edge benchmark the same bets lose 4.0% per dollar staked, which is the bookmaker's margin.

## Sensitivity: no late injury information

With team projections that also count game-day inactive players (a bettor who does not wait for the inactive list), the baseline returned −46.0% of the bankroll on 371 bets (−12.4% on stake), and the median of 50,000 sampled plans was −22.4% with 7.3% profitable.

## Follow-up: stacked learners and adjacent strategies

A second plan ([`plan_v2_adjacent.json`](plan_v2_adjacent.json)) asked whether a richer learner on the same projections, or a rule built next to it, does better: learners stacked on every team's ranked projections, absences, and injury risk; learners trained on the closing line's errors; cover and upset classifiers; and fade, agreement, and absence rules. 22 strategies were chosen on 2021–2024 and judged on 2025–2026. None passed. Results: [`RESULTS_ADJACENT.md`](RESULTS_ADJACENT.md).

## Amendments after the lock

1. In the provisional realized distribution a few flat-stake plans finished below -100% of the starting bankroll: the engine let a plan keep staking a fixed share of the starting bankroll after the bankroll was gone. Within each week the stakes are scaled down together so that they never exceed the bankroll remaining at the start of that week. A plan that reaches zero stops betting. Applies to every bankroll simulation. It changes only plans that would otherwise stake more than they hold; the 2026 baseline and every plan that stays solvent are unchanged. The pooled 2021-2026 baseline, which the interpretation rule reads as return on stake over about 2,450 bets, is settled without the limit so that a single bankroll running out across six seasons does not drop the later bets from the statistic.
2. A check of the no-edge null against 2010-2025 closing moneylines. The plan drew the winner from the closing spread plus a random spread error, which priced underdog moneylines at -7.9%, -1.8%, +1.2%, and -2.0% expected return for spreads of 0.5-3, 3-6.5, 6.5-10, and 10+ points, against -2.8% in every bucket under vig-free closing prices. A no-edge benchmark should lose the bookmaker's margin on every bet. In the no-edge null the winner is drawn at the vig-free closing moneyline probability, tied to the same simulated margin error by its quantile (the home team wins when the quantile exceeds one minus its vig-free probability). Spread and total settlement in the null are unchanged. Applies only to moneyline bets in the no-edge null. Realized, resampled, historical, and long-run results are unaffected.

Both were made after provisional 2026 results from two and four of the ten model refits had been seen. Neither changes which bets are made, how a bet settles on actual results, or the 2026 baseline. The first changes the stake sizes of plans that run out of money; the second changes only the no-edge benchmark.

## Limits

- Bets settle at closing lines and closing prices. Lines available earlier in the week differ, and the model was not tested against them.
- The active list and starting quarterback are known about 90 minutes before kickoff, so the bets assume late placement. The sensitivity run removes the active list.
- The model was built to rank fantasy players, not to price games. Defense, special teams, kickers, weather, rest, and travel enter only through the team-score regression.
- One partial season is 209 games. The no-edge benchmark shows how wide a single season's result is for a bettor with no information.
- Sampled plans share the same model signals, so their returns are correlated: the share of plans that made money is a statement about plan choice in this season, not a probability that the approach is profitable.
- No taxes, limits, account restrictions, or line movement caused by the bets.

## Figures

- [`figures/00_summary.png`](figures/00_summary.png): Headline numbers.
- [`figures/01_bankroll_by_week.png`](figures/01_bankroll_by_week.png): Bankroll by week across sampled plans, with the baseline.
- [`figures/02_return_distribution.png`](figures/02_return_distribution.png): Season return across sampled plans against the no-edge benchmark.
- [`figures/03_luck_check.png`](figures/03_luck_check.png): The baseline's season inside the no-edge distribution.
- [`figures/04_edge_by_gap.png`](figures/04_edge_by_gap.png): Win rate by size of the model's disagreement with the line.
- [`figures/05_by_season.png`](figures/05_by_season.png): Sampled-plan returns for each season from 2021.
- [`figures/06_by_market.png`](figures/06_by_market.png): Sampled-plan returns by market mix.

## Reproduce

```
python -m fantasy_football.phase6_runner                      # refit every week, about 40 minutes
python -m fantasy_football.phase6_runner --reuse-predictions  # forecasts, simulations, figures
```

Outputs are in `experiments/phase6/artifacts/`: player predictions, game forecasts for every seed, the baseline bet ledger, per-season baseline results, the Monte Carlo summary, weekly bankroll quantiles, and a 20,000-draw sample of plans with their outcomes.
