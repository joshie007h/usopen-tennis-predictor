# US Open (men's singles) prediction model

Antisymmetric logistic regression on Elo, surface Elo, serve/return strength, rank, age,
height and handedness, with a walk-forward backtest and a head-to-head tool (`h2h.html`).

## Run
    pip install pandas numpy scikit-learn matplotlib
    python usopen_model.py

The script downloads match data into `data/` and writes outputs to `results/`.
It also refreshes the data embedded in `h2h.html`.

## Backtest (US Opens 2010-2025, 2,023 matches, from PROJECT_NOTES.md)
| Model | Accuracy | Log loss |
|---|---|---|
| Rank only | 70.2% | 0.559 |
| Elo only | 71.1% | 0.549 |
| Full model | 72.1% | 0.538 |

Not tested against betting odds.

## Data and attribution
Match data by Jeff Sackmann (`tennis_atp`), CC BY-NC-SA 4.0, non-commercial use only.
Fetched through the mirror `Aneeshers/tennis-sackmann-archive`.
