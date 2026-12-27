# Super Bowl Squares Predictor

A projects that models how valuable each square in a Super Bowl Squares grid really is, using 20+ years of NFL scoring data. Working towards building a predictive, matchup-specific model. 

## What is Super Bowl Squares? 

Players can buy cells (squares) on a 10x10 grid. The rows and columns of the grid are assigned a value from 0-9. Each is a representation of the last digit of a team's score. The assignment occurs randomly after the squares are bought. 

The digits are random, so no single square can be guaranteed to win. But that doesn't mean the squares are equally valuable. Football scores are built from 3s and 7s, so some last-digit combinations occur far more than others. This project quantifies that occurrence and tries to predict it for various matchups. 

## Goals

- Measure how likely each (home digit, away digit) pair is at each scoring checkpoint (Q1, halftime, Q3, final)
- Build a baseline model from historical frequencies
- Engineer pre-game features (betting lines, implied team totals, favorite/underdog, context) and build predictive models for a given matchup
- Evaluate against the baseline with time-based backtesting
- Package it as an app where you pick the matchup and see the corresponding predicted grid

## Data

- Source: [nflverse](https://nflverse.com) via the 'nflreadpy' Python package
- Schedules and final scores: 5,698 games, 2005-2025 seasons (regular season and playoffs), giving 11,396 total team-scores
- Play-by-play data for Q1, halftime, and Q3 checkpoints

## Findings so far

### Final-score last digits are definitely not uniform

![Probability of each last digit](figures/digit_frequency.png)

- Digits **0 (17.0%), 7 (16.6%), 4 (13.7%), and 3 (13.0%)** make up about 60% of all final-score last digits. If the digits were uniformly distributed, these digits would make up 40% of all final-score last digits. 
- Digits **2 and 5** each appear only about 4.4% of the time, so the most common digit is roughly 3.9x as likely as the rarest. 
- Reason: touchdowns (7) and field goals (3) combine into common scores (7, 10, 14, 17, 20, 24...)

### The two teams' digits are not independent

![Comparing observed vs. independence](figures/independence_grid.png)

Comparing the observed 10x10 grid of (home digit, away digit) pairs to what independence would predict (the product of the single-digit frequencies) shows structure: 

- Pairs whose digits differ by **3 or 7** occur more often than independence predicts, which fits the fact that margins of 3 and 7 are common in the NFL. 
- **Same-digit pairs** (0/0, 3/3, 7/7, and so on) occur less often than predicted, since they imply margins of 10, 20, or a tie. That is why the diagonal of the grid is mostly blue. 
- The most extreme cells involve rare digits (2, 5, 8, 9), where sample sizes are small, so individual cells there are noisy. 

This suggests that a square's value depends on how two digits relate to each other, not just on each digit's individual frequency.

### Scoring margins link home and away teams' digits

The last digit of the point differential is the same as the difference between the last two digits (mod 10), so the margin of victory directly affects which squares hit together. 

![Margin of victory](figures/margin_of_victory_props.png)

- A margin of **3** is the most common point differential at 14.6% of games, followed by **7** at 8.8%. Together, these two digits cover about 23% of all games. 
- The next most common margins are built from combinations of 3s and 7s: 6, 10, 14, 17, and so forth.

Comparing the observed frequency of each digit difference (home - away mod 10) to expected independence prediction for each class of difference: 

![Pooled Class Multipliers](figures/pooled_multipliers.png)

- Pairs whose digits differ by **3 or 7** occur about **38% more often** than independence predicts with a multiplier of 1.38
- Pairs with the **same digit** occur about 30% less often (multiplier: 0.70), and pairs differing by 1 or 9 about 26% less often (multiplier: 0.74)
- Classes {2, 8} and {4, 6} are close to 1, within the range of sampling noise, given the number of games. 

Independence uses each digit's frequency but ignores the relationship between the two scores, so it misses this structure. A Super Bowl square's value depends on its two digits' individual frequencies **and** on whether or not they differ by 3 or 7. 

### Modeling the dependence is worth it, multiplier model does better than a full grid

| Model | Test log loss |
|---|---|
| Uniform | 4.6052 |
| Independence | 4.4556 |
| Raw Grid | 4.4426 |
| Multiplier | 4.4279 |

The multiplier model has the lowest mean log loss, beating all the other models, so the dependence structure adds a smaller refinement on top. 

| Multiplier vs. | Mean gain | 95% bootstrap CI | t | p |
|---|---|---|---|---|
| Independence | 0.0277 | [0.0167, 0.0386] | 5.0 | 6.4e-7 |
| Raw grid | 0.0147 | [0.0059, 0.0235] | 3.3 | 0.0012 |

Both intervals include zero, and we have very small p-values, both less than a significance level of 0.05, proving that there is strong evidence to conclude that there the mean gain is statistically significant between the multiplier model and the independence and raw grid models respectively. 

We can see a small improvement by modeling dependence, but it is real and gives us a stronger model to work off of. 

## Roadmap

- [x] Environment setup and data loading
- [x] Pooled last-digit frequencies
- [x] 10x10 final-score grid and heatmap
- [x] Independence comparison (observed vs. expected) 
- [x] Margin-of-victory analysis to explain the digit-difference pattern
- [x] Held-out comparison of uniform, independence, and independence-with-multipliers models
- [ ] Symmetrized baseline grid
- [ ] Grids for Q1, halftime, and Q3 from play-by-play data
- [ ] Feature engineering: betting-line features, implied points, favorite/underdog, weather, team form
- [ ] Predictive models with time-based backtesting against the baseline
- [ ] Scoring-event simulation model (touchdowns and field goals)
- [ ] Streamlit app for matchup selection

## Methodology notes
 
- Grids are built from cumulative score at each checkpoint, which is how most pools pay out. Check your own pool's rules, since some use end of regulation instead of the final score.
- Model evaluation will use time-based train/test splits (train on earlier seasons, test on later ones) to avoid leaking future information, and compare against the pooled-frequency baseline using log loss and calibration checks.
- Features must be available before kickoff.
## Setup
 
Requires Python 3.
 
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
 
Then open `squares.ipynb` in VS Code or Jupyter and select the `.venv` kernel.
 
## Project structure
 
```
.
├── 01_final_digit_eda.ipynb           # EDA using frequency, grid, independence plots
├── 02_margins_and_multipliers.ipynb   # margin of victory, digit-difference analysis
├── 03_model_comparison.ipynb          # Comparing the  
├── quarter_checkpoints.ipynb          # play_by_play + Q1/halftime/Q3/Final grids
├── squares_utilities.ipynb            # holds reusable utility functions
├── figures/                           # saved charts
├── requirements.txt
└── README.md
```
 
## Limitations
 
- Final scores include overtime.
- Historical frequencies are pooled across seasons and teams; scoring environments change over time, which is one reason the project moves toward matchup-specific models.
- Digit outcomes are high-variance, so any model will improve on the baseline only modestly. Results will be reported with their backtest evidence either way.
 
