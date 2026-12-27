import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import nflreadpy as nfl


def load_games(first=2005, last=2026):
    """Load schedules, drop DNPs, add last-digit columns."""
    
    games = nfl.load_schedules(seasons=list(range(first, last))).to_pandas()
    games = games.dropna(subset=['home_score', 'away_score'])
    games['home_digit'] = games['home_score'] % 10
    games['away_digit'] = games['away_score'] % 10
    games[['away_team','away_score','away_digit','home_team','home_score','home_digit']]

    return games

def digit_frequencies(games):
    """Pooled home/away digit proportions, indexed from 0 to 9"""
    # concatenating the home and away digits, pooled together
    all_digits = pd.concat([games['home_digit'], games['away_digit']])
    # count and normalize the digits, checking how frequent a digit is
    freq = all_digits.value_counts(normalize=True).sort_index().reindex(range(10), fill_value=0)

    return freq

def make_grid(home_digits, away_digits, symmetrize=False):
    """10x10 grid of digit pair proportions (rows=home, cols=away)"""
    
    grid = pd.crosstab(home_digits, away_digits, normalize=True)
    grid = grid.reindex(index=range(10), columns=range(10), fill_value=0)
    if symmetrize:
        grid = (grid + grid.T) / 2
    assert np.isclose(grid.values.sum(), 1)
    return grid

def independence_grid(freq):
    """Expected grid assuming independence between home and away digits"""
    return pd.DataFrame(np.outer(freq,freq), index=range(10), columns=range(10))

def plot_grid(grid, title, ax=None, cmap="Blues", fmt=".1%", vmax=None):
    """10x10 heatmap of digit-pair probabilities"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9,7))
    sns.heatmap(
        grid, annot=True, fmt=fmt, annot_kws={"size": 8}, cmap=cmap,
        square=True, linewidths=0.5, linecolor="white", 
        cbar_kws={"label": "Probability"}, ax=ax
    )
    ax.set_xlabel("Away team last digit")
    ax.set_ylabel("Home team last digit")
    ax.set_title(title)
    ax.tick_params(axis="y", rotation=0)

    return ax

def plot_ratio_grid(grid, expected, title, ax=None, clip=None):
    """Heatmap of observed vs. expected. Color=log2 ratio, labels=plain ratio"""
    ratio = grid / expected
    log_ratio = np.log2(ratio.where(ratio > 0))
    lim = clip if clip is not None else np.nanmax(np.abs(log_ratio.values))
    if ax is None:
        fig, ax = plt.subplots(figsize=(9,7))
    sns.heatmap(
        log_ratio, annot=ratio.values, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-lim, vmax=lim, square=True,
        linewidths=0.5, linecolor="white", annot_kws={"size": 8}, 
        ax=ax,
    )

    ax.set_xlabel("Away team last digit")
    ax.set_ylabel("Home team last digit")
    ax.set_title(title)

    return ax

D = (np.arange(10)[:, None] - np.arange(10)[None, :]) % 10
CLS = np.minimum(D, 10 - D)
def fit_multipliers(grid, expected):
    """Calculates 6 digit-difference class multipliers: observed mass / expected mass in each class"""
    m = np.zeros(6)
    for c in range(6):
        mask = (CLS == c)
        obs_mass = grid.values[mask].sum()
        exp_mass = expected.values[mask].sum()
        m[c] = obs_mass / exp_mass
    return m
