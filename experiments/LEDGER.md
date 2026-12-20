# Experiment ledger

One record of every phase, what it changed, what it measured, and what was discarded. Phases 1 to 3 are summarized from records that were removed during the August 22, 2026 consolidation; their full files remain in git history before commit `62b1e64`'s successors. Phase 4 is the final deliverable. Phase 5 is a negative result.

## Shared contract

- Source: public nflverse Parquet releases frozen 2026-08-10 03:11 UTC (weekly player stats 1999-2025, weekly rosters 2002-2026, players, combine, draft picks, snap counts, depth charts, official injury reports 2009-2024). `data/raw/manifest.json` records URLs, sizes, and SHA-256 digests.
- Target: full regular-season ESPN full-PPR points, including Week 18 since 2021, from `config/scoring_espn_full_ppr_2026.json`. Reconstructed points match the nflverse comparison column on 99.33% of player-games (mean absolute difference 0.015); that column is never an input.
- Forecast origin: 2026-08-09 roster snapshot (2,930 records, 958 fantasy-position players, 951 available for a draft).
- Historical candidates for target season `t`: players on a `t - 1` regular-season roster plus target-year draft or combine entrants. Nonparticipants keep zero points. No historical target-year roster file decides membership.
- Primary points metric: mean within-position-season Spearman. Primary injury metric: pooled ROC AUC with a player-cluster bootstrap interval.
- Every model selection uses earlier development folds only; audits run once on later seasons. Plans are hashed before fitting. Audits are chronological but not analyst-blinded.

## Phase 1 (removed): data build and compact baseline

Built the download, scoring, and processed tables that every later phase uses (`player_games` 475,626 rows, `player_seasons` 66,907, 11,372 players). Selected a five-input Extra Trees offense model (draft number, receiving yards, rushing yards, passing touchdowns, age) with 2024-2025 retrospective Spearman 0.757. Its cohort used a target-year Week 1 roster proxy, which conditions on later participation and does not match the August 9 origin, so the result is not comparable with later phases and the models were retired.

## Phase 2 (production reference, record kept): August-origin points forecast

Two preliminary studies used post-cut Week 1 roster proxies without verified timestamps (248-column Extra Trees, stress-period Spearman 0.766, and a grouped-label null that did not center at zero, mean 0.118 over 11 permutations). They were diagnostics and were removed.

The production study (`experiments/phase2/`, plan `august9_plan_v1.json`) fixed the August 9 origin and the candidate rule above. Discovery on 2016-2021 compared Extra Trees, histogram gradient boosting, XGBoost, and ridge over feature counts 16 to all; the selection rule kept the best mean Spearman within a 0.005 tolerance with fewer columns preferred. Winner: `off_stable_core_et_all`, 228 lagged raw columns, Extra Trees with 180 trees, depth 14, leaf 5. Locked 2022-2025 audit: Spearman 0.751 (0.726 to 0.770) against 0.647 for prior-season points; QB 0.709, RB 0.748, WR 0.759, TE 0.787. Kicker model `k_stable_core_et_32`: 0.625 against 0.600, interval for the gain included zero, labeled low confidence. Null controls scored predictions against permuted labels: 499 fixed-prediction permutations mean 0.0004, 11 end-to-end permutations mean 0.0009.

Kept because Phase 4 uses its audit and 2026 predictions as the comparison reference and as the kicker forecast: the three run directories, `artifacts/` at the repository root, and the plan and manifests. The runner, promotion, and size-guard code were removed; the feature, cohort, and modeling modules remain.

## Phase 3 (superseded, data kept): any-designation injury model

Label: any physical designation on an official regular-season injury or practice report, including Questionable. Calibrated Extra Trees on 500 inputs; 2022-2024 audit AUC 0.868 (0.854 to 0.880), average precision 0.763 at 34.9% prevalence. Prior-year games alone reached 0.772, and the label's prevalence fell from about 45% (2013-2016) to 33% when Probable left the reports, so the model mostly measured exposure under a drifting label. A dated public injury screen (2026-08-14) matched 109 current listings.

Kept: the injury-report files (`experiments/phase3/data/raw`), the screen source and output (`data/current_injuries`, `artifacts/*.csv`, `current_injury_manifest_v1.json`), and the label and feature module `phase3_injury.py`. The model, run, workbook, and result files were removed.

## Phase 4 (final): missed-time label, re-audited points, feature rankings

Plan: `experiments/phase4/plan_v1.json` (with three recorded amendments). Run: `runs/20260822T193048718307Z-final-ranking-v2`. Results: `experiments/phase4/RESULTS.md`.

Inputs: the 500 Phase 3 columns plus roster reserve weeks at offsets one to four and Out or Doubtful report weeks at offsets two to five (512 columns). Label: Out or Doubtful with a physical injury, or an injury-reserve roster week, in the regular season; defined 2013-2024; prevalence 22% to 31% from 2016.

Points track: candidates were the Phase 2 reference, Extra Trees, histogram gradient boosting, and XGBoost on the extended inputs, and equal-weight blends. Discovery 2019-2021 with training from 2017 selected `ext_et_all` (0.7196 against 0.7173 for the reference). Audit 2022-2025: 0.7557 (0.7321 to 0.7751) against 0.7510; paired gain 0.0047 (-0.0001 to 0.0093); MAE 24.69 against 25.25. Adopted by the predeclared rule.

Injury track: grid of age-position logistic, prior-games logistic, elastic net, two Extra Trees, and histogram gradient boosting; base model through `y - 2`, sigmoid calibration on `y - 1`. Development 2017-2021 selected `extra_trees_all_leaf50` (AUC 0.730). Audit 2022-2024: 0.7486 (0.7306 to 0.7672), average precision 0.444, calibration slope 1.019, against 0.586 for age and position and 0.677 for prior-year games; within-season-and-position AUC 0.683. Among players with at least eight prior-year games: 0.625 against 0.518 for prior games alone.

Combination: injury weight 0.20 by the predeclared rule (largest weight within 0.005 Spearman of the best on development folds); it costs 0.004 Spearman on the audit and does not lower the top-k bust rate. The ALL page ranks by points over replacement (QB12, RB24, WR36, TE12, K12) scaled to the board maximum, blended with health relative to the position mean; position pages use the within-position percentile.

Feature rankings: consensus of held-out permutation importance (three learners, 2019-2021 folds for points; the selected learner for injury), discovery-only univariate association, a mutual-information and random-forest filter panel, and FeatureRanker 3.0.4 probe-weighted voting. Participation and receiving usage lead both tracks; injury history first appears at consensus rank 44. Family ablation: removing age, experience, and draft costs 0.0095 Spearman; removing prior-year participation costs 0.0022 AUC.

Amendments, all triggered by evidence recorded in the plan:

1. Training from 2013 failed the points null gate (0.0512 against 0.05). Mean target points drop from about 57 to 40 in 2017 when roster coverage widens, and permuted-target fits learn era proxies (null 0.108 from 2013 against 0.027 from 2017, real skill unchanged). Training now starts in 2017. The pre-amendment run was removed; its numbers are in the plan.
2. FeatureRanker 1.2.2 was too slow; a filter panel was added.
3. FeatureRanker 3.0.4 was installed and rerun; the consensus uses four ranks.

Diagnostic: the injury null is right-shifted when pooled (0.529) because permutation preserves position prevalence; within season and position it is 0.478.

## Phase 5 (negative result): usage shares and per-game rates

Plan: `experiments/phase5/plan_v1.json`. Run: `runs/*usage-features-v1`. Motivation from published fantasy and injury models: prior-season opportunity shares, per-game production, age, and prior injury are the main reported predictors. Twelve lag-1 columns were added: targets, carries, receptions, attempts, receiving yards, rushing yards, passing yards, and offense snaps per game, and the player's share of the final prior-season team's targets, carries, receptions, and attempts.

Points: discovery 0.7197 for the new Extra Trees against 0.7196 for the Phase 4 reference; audit 0.7548 against 0.7557; the best blend 0.7574 was inside tolerance and the rule kept the reference. Injury: see `experiments/phase5/RESULTS.md`. No adoption. The Phase 4 workbook remains final.

## Phase 6 (negative result): weekly retraining and game-market bets

Plan: `experiments/phase6/plan_v1.json` (two recorded amendments). Results: `experiments/phase6/RESULTS.md`. Figures: `experiments/phase6/figures/`. Run: `python -m fantasy_football.phase6_runner`.

Question: what a bettor would have returned in the 2026 season to date by refitting the points learner before every week and betting NFL spreads, totals, and moneylines where the model disagreed with the closing line.

Method: the Phase 4 Extra Trees learner predicts one game of full-PPR points for each QB, RB, WR, and TE on a game-day active list from 79 lagged inputs, refit before every week on at most six prior seasons plus the season to date (walk-forward 2020-2026; ten seeds for 2026). Team projections map to a margin and total through a regression refit weekly on earlier games. Bets settle at nflverse closing lines and prices. The plan fixed a baseline (1% flat stakes, thresholds 3.0 and 2.0 points from 2021-2025 gaps) and the sampling ranges for 250,000 betting plans before any 2026 forecast was scored. 1.7 million seasons were simulated: actual results, games redrawn within weeks, a no-edge benchmark built from 2010-2025 closing-line errors, each of 2021-2025, long-run seasons, and a run without late injury information.

Results for 209 games through 2026-12-17: the median sampled plan returned -17.5% of the starting bankroll (middle half -32.6% to -7.2%, 5th to 95th percentile -61.7% to +5.0%); 9.4% of plans made money. The baseline placed 333 bets (spread 48-56-4, total 58-59, moneyline 29-79) and returned -33.2% of the bankroll, -10.0% on stake, at the 23rd percentile of no-edge seasons; across the ten refits it returned -33.2% to -11.5%. Pooled 2021-2026: slope of closing-line error on the model gap -0.080 (SE 0.071) for the margin and -0.217 (0.100) for the total; baseline return on stake -7.1% (95% interval -12.5% to -1.5%) over 2,454 bets. No evidence of an edge under the predeclared rule.

Diagnosis: the weekly model beats a recency average for players (2026 MAE 3.68 against 4.28 points) but trails the closing spread for games (margin MAE 10.17 against 9.37). Its margins are compressed (SD 3.05 against 5.84 for the spreads), so 97% of baseline spread bets take the underdog.

Amendments after the lock, both made after provisional 2026 results were seen: stakes are limited to the bankroll that remains, and moneyline winners in the no-edge benchmark follow vig-free closing prices. Neither changes a bet or the 2026 baseline.

## Phase 6 follow-up (negative result): stacked game learners and adjacent strategies

Plan: `experiments/phase6/plan_v2_adjacent.json` (two notes recorded after the lock). Results: `experiments/phase6/RESULTS_ADJACENT.md`. Run: `python -m fantasy_football.phase6_sweep_runner`, then `python -m fantasy_football.phase6_sweep_checks`.

Question: whether any learner or rule built on the weekly projections, game-day absences, and preseason injury probabilities finds bets that beat the closing line, after summed projections did not.

Method: per team and game, 23 values (ranked active projections by position, projected points inactive, injury risk, team form). Stacked learners (ridge, two boosting settings, Extra Trees, a blend, a rescaled ridge) predict team score from both teams' blocks. Line-aware learners see the blocks plus the closing lines and predict the line's error or cover and over. Rules: fade, agreement, favorites only, against or with the more injured team, and underdog moneylines from two classifiers and two forecasts. Every learner is refit before each week on earlier games; settings were fixed in the plan. 22 strategies gave 55 strategy-market pairs at one-unit flat stakes and closing prices, each betting when its gap to the line reached its own 2021-2024 median. The plan fixed the rule before any of them was scored: the three eligible blind pairs with the best 2021-2024 return on stake are tested on 2025-2026 (481 games) against 20,000 no-edge replays at p < 0.05 / 3.

Results: the three selected pairs returned -1.8% (against the more injured team, moneyline; +6.8% in development), -5.5% (stacked Extra Trees, spread; +5.4%), and -4.6% (line-miss boosting, total; +4.7%) on stake held out, with p-values 0.374, 0.573, and 0.478. No evidence of an edge. Of 52 eligible pairs, 16 made money in development, 7 held out, 4 in both. The best held-out pair (boosting upset classifier, +9.9% on 71 bets) is beaten by the best of 52 no-edge pairs 77% of the time. No strategy's pooled held-out interval lies above zero.

Accuracy: held-out margin error 9.57 points for the closing spread, 10.28 for summed projections, 9.94 for the stacked ridge; no learner beat the spread in either period, and the stacked ridge's weight beside the spread is -0.01 (SE 0.21). The line-miss ridge moves the spread by 0.46 points and matches it (9.58).

Monte Carlo for 2026 on the two learners the plan selected (250,000 plans each, ten refits): stacked Extra Trees, median plan -17.1% of bankroll, 9.9% profitable; line-miss boosting, median -1.1%, 41.6% profitable, against -2.6% and 37.8% with no edge. Pooled 2021-2026 baselines: -3.5% on stake (95% interval -8.8% to +2.0%) and -0.1% (-4.9% to +4.7%).

Leads, not selected by the rule and checked only after the held-out results were seen: betting against the stacked ridge's totals returned +3.4% in development and +9.3% held out (interval -2.9% to +21.3%; unadjusted p 0.017 among 39 blind pairs), and held in 2025-2026 when blanket unders lost; the spread against the team with more projected points inactive returned +3.8% and +2.9% (interval -8.7% to +14.4%) and is not a lean to favorites. Both pooled returns are within about one and a half standard errors of zero.

## Environment notes

- Hash chains recorded before the consolidation assume LF line endings. `.gitattributes` now normalizes text to LF; on a checkout with `core.autocrlf=true` earlier digests will not match the working files.
- scikit-learn 1.9 deprecated `penalty=`; the injury learners now pass `l1_ratio` and `C=inf` directly, which does not change the fitted models.
