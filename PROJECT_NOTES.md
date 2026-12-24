# US Open (men's tennis) prediction model: project notes

## Goal
Statistical model that predicts US Open outcomes from real historical ATP data, plus a head-to-head
win-probability tool (type two names, get percentages). Built for a sports analytics / finance-recruiting
portfolio context; the user prefers concise, procedural output over conceptual fluff.

## Files
| File | What it is |
|---|---|
| `usopen_model.py` | Full pipeline: download data, build features, walk-forward backtest, bracket simulation, pre-draw forecast, head-to-head export |
| `h2h.html` | Self-contained head-to-head tool (data embedded). Rebuilt automatically when the script runs |
| `predraw_forecast.csv` | Title / SF / final / QF odds for the top 128 active players under random seeded draws |
| `backtest_title_odds.csv` | Per-year (2010-2025) probability each model gave the eventual champion |
| `backtest.png` | Match calibration + champion-probability chart |

Run: `python usopen_model.py` (add `--no-download` to reuse local CSVs, `--draws N` for forecast simulations).
Needs: pandas, numpy, scikit-learn (matplotlib optional for the chart).

## Data
- Source: Jeff Sackmann's `tennis_atp` (CC BY-NC-SA 4.0, **non-commercial use only**, attribution required).
- The upstream GitHub repo returned 404 from the sandbox, so the script pulls from a public mirror:
  `raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp/atp_matches_YYYY.csv`
  (change `BASE_URL` in the script to point at upstream when it is reachable).
- Coverage used: 1995 through Roland Garros 2026 (88,359 tour-level matches). Nothing after that:
  no Wimbledon 2026, no 2026 US Open, no late-2026 results. Refresh before making any real forecast.
- Gotcha: the tournament is named `US Open` through 2019 and `Us Open` from 2020; match case-insensitively.
- Gotcha: `tourney_date` is the tournament START date, so "last date in data" is not the last match played.

## Method
1. One chronological pass builds pre-match features: overall Elo, surface Elo (carpet counted as hard),
   exponentially weighted serve-points-won and return-points-won, log ATP rank, age, height, left-handedness,
   and Elo x best-of-5. New players start from a rank-based Elo. K = 250/(n+5)^0.4.
2. Antisymmetric logistic regression (features are A minus B, no intercept, trained on both orientations).
   Walk-forward: for each US Open it trains only on matches before that tournament starts.
3. Each real bracket is rebuilt from results alone (trace each finalist back through the rounds), and exact
   title odds come from dynamic programming over the bracket. Ratings are frozen at tournament start.
4. Pre-draw forecast: average over random draws with ATP-style seeding (seeds 1-2 at the ends, 3-4 at the
   quarter boundaries, 5-8 in the free half-quarters, 9-32 in free blocks), top 128 active players by rank.

## Results (US Opens 2010-2025, 2,023 matches)
| Model | Accuracy | Log loss |
|---|---|---|
| Higher rank wins / rank-only | 70.2% | 0.559 |
| Elo-only | 71.1% | 0.549 |
| Full model | 72.1% | 0.538 |

- Mean log score on the eventual champion: full 1.73, Elo-only 1.85, rank-only 1.94 (lower is better).
- Title calibration: expected 16.0 champions across 16 tournaments, actual 16. The 25%+ bucket expected 7.4, saw 7
  (only 20 player-years, so extreme probabilities are not well tested).
- The model's #1 pick won only 4 of 16 times; champion was in its top 5 in 14 of 16. Better probabilities, not
  better picks. Big misses: Cilic 2014 (1.6%), Wawrinka 2016 (2.8%), Thiem 2020 (8.9%).
- Pre-draw forecast (ratings through Roland Garros 2026): Sinner 54%, Alcaraz 25%, Djokovic 5%, Zverev 4%.

## Lessons / bugs already fixed
- Loser-side Elo update must subtract K x (1 - p), not K x p. The wrong version made Elo useless and was only
  caught because Elo-only scored worse than rank-only. Always sanity-check baselines.
- Title probabilities are asserted to sum to 1 in the backtest as a check on the bracket DP.

## Known limitations
- No injuries, fatigue, travel, or news. No betting-market comparison has been done.
- Head-to-head records are shown in the tool but are NOT model inputs.
- Static ratings during a tournament (no in-tournament updating of the title odds).
- Men's singles only. The WTA data uses the same format, so a women's version is a small change (best of 3 only).

## Possible next steps
- Refresh data and re-run; build a mode that takes the real draw once released and updates odds round by round.
- Add WTA. Test head-to-head record or fatigue (minutes played in prior rounds) as features, backtested first.
- Compare against closing betting odds if historical lines can be sourced.

## Suggested project instructions (paste into "Set project instructions")
```
This project is a men's tennis prediction model (US Open title odds and head-to-head win probabilities).
Code and results are in the project files; read PROJECT_NOTES.md first. Keep answers concise and procedural.
Before changing the model, state what you will change and backtest it walk-forward (train only on matches
before each tournament) against the current baselines. Sanity-check baselines when a result looks surprising.
Data is Jeff Sackmann's tennis_atp (non-commercial license); mention attribution in anything shared publicly.
Never claim the model beats betting markets unless it was tested against market odds.
```
