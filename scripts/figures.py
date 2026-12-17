"""Draw the study's README figure from saved, measured result tables.

Run: python scripts/figures.py
Only summary.csv and paired_fold_gains.csv supply plotted values. Whiskers show
initialization standard deviation, not confidence intervals or fold uncertainty.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['mean', 'ridge', 'rf_shallow', 'rf_deep', 'mlp_small', 'mlp_large', 'rf_hybrid', 'gnn']
LABELS = ['Training mean', 'Ridge regression', 'Forest, depth 4', 'Forest, uncapped depth',
          'Small MLP, 897 parameters', 'Large MLP, 9,729 parameters',
          'Forest + fingerprints', 'Graph network']
DESIGNS = [('random', 'Random groups', '#0072B2', 'o'),
           ('scaffold', 'Whole scaffolds', '#E69F00', 's'),
           ('similarity', 'Similarity separated', '#009E73', 'D')]
INK = '#172B3A'
MUTED = '#52616B'
GRID = '#E6EBEF'


def draw(results: Path, output: Path):
    summary = pd.read_csv(results / 'summary.csv')
    gains = pd.read_csv(results / 'paired_fold_gains.csv')
    required = {'design', 'model', 'rmse', 'rmse_seed_sd', 'n_seeds', 'n_molecules'}
    if not required.issubset(summary):
        raise ValueError('Summary is missing required RMSE or sample-size fields')
    if summary.duplicated(['design', 'model']).any():
        raise ValueError('Summary contains duplicate model/design rows')
    table = summary.set_index(['design', 'model'])
    for design, _, _, _ in DESIGNS:
        if set(table.loc[design].index) != set(MODELS):
            raise ValueError(f'Expected exactly eight models for {design}')
    selected = gains[(gains.design == 'similarity') & (gains.reference == 'mlp_small')
                     & (gains.comparison == 'mlp_large')].sort_values('fold')
    if len(selected) != 5 or set(selected.fold) != set(range(5)):
        raise ValueError('Expected five distinct similarity-fold MLP comparisons')
    if not np.isfinite(summary[['rmse', 'rmse_seed_sd']].to_numpy()).all():
        raise ValueError('RMSE values and standard deviations must be finite')
    n = int(summary.n_molecules.iloc[0])
    if not (summary.n_molecules == n).all():
        raise ValueError('This figure expects a common molecular evaluation set')
    seeds = int(table.loc[('similarity', 'mlp_large'), 'n_seeds'])
    pooled_gain = float(table.loc[('similarity', 'mlp_small'), 'rmse']
                        - table.loc[('similarity', 'mlp_large'), 'rmse'])
    wins = int((selected.rmse_gain > 0).sum())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': INK,
                         'axes.edgecolor': '#B7C2CB', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold',
                         'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(16, 8.7), facecolor='white')
    grid = fig.add_gridspec(1, 2, left=0.205, right=0.96, top=0.77, bottom=0.23,
                            width_ratios=[1.67, 1], wspace=0.35)
    comparison, fold = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    fig.text(0.055, 0.945, 'Solubility prediction under chemical separation',
             fontsize=23, weight='bold', ha='left')
    fig.text(0.055, 0.90, f'ESOL benchmark  |  {n:,} canonical molecules  |  Five held-out folds per design',
             fontsize=12, color=MUTED)
    comparison.set_title('A   Error across eight models', loc='left', fontsize=15, pad=58)
    ys = np.arange(len(MODELS))
    for position, (design, label, color, marker) in enumerate(DESIGNS):
        values = table.loc[design].loc[MODELS]
        offset = (position - 1) * 0.23
        comparison.errorbar(values.rmse, ys + offset, xerr=values.rmse_seed_sd,
                            fmt=marker, markersize=6.5, markeredgecolor='white',
                            markeredgewidth=0.75, color=color, ecolor=color,
                            elinewidth=1.4, capsize=2.5, label=label, zorder=3)
    comparison.set_yticks(ys, LABELS)
    comparison.invert_yaxis()
    comparison.set_ylim(len(MODELS) - 0.45, -0.65)
    comparison.set_xlim(0, 2.35)
    comparison.xaxis.set_major_locator(MultipleLocator(0.5))
    comparison.set_xlabel('RMSE (log₁₀ mol/L), lower is better', labelpad=12)
    comparison.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
    comparison.tick_params(axis='y', length=0, pad=12)
    comparison.spines['left'].set_visible(False)
    for row in range(len(MODELS) - 1):
        comparison.axhline(row + 0.5, color='#F0F3F5', lw=0.8, zorder=0)
    comparison.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.025),
                      frameon=False, ncol=3, handletextpad=0.4,
                      columnspacing=1.25, fontsize=10)

    fold.set_title(f'B   Larger MLP improves {wins} of 5 folds', loc='left', fontsize=15, pad=58)
    fold.text(0, 1.065, f'Similarity test, pooled gain {pooled_gain:+.3f} log units',
              transform=fold.transAxes, color=MUTED, fontsize=11)
    colors = ['#009E73' if value > 0 else '#D55E00' for value in selected.rmse_gain]
    fold.barh(np.arange(5), selected.rmse_gain, color=colors, height=0.48,
              edgecolor='white', linewidth=0.7, zorder=3)
    fold.axvline(0, color=INK, linewidth=1.1, zorder=2)
    fold.axvline(0.05, color='#87949D', linewidth=1.1, linestyle=(0, (3, 3)), zorder=2)
    for index, value in enumerate(selected.rmse_gain):
        fold.text(value + (0.003 if value >= 0 else -0.003), index,
                  f'{value:+.3f}', va='center', ha='left' if value >= 0 else 'right',
                  fontsize=11, weight='bold', color=INK)
    fold.set_yticks(np.arange(5), [f'Fold {i}' for i in selected.fold])
    fold.invert_yaxis()
    fold.set_ylim(4.7, -0.75)
    fold.set_xlim(-0.135, 0.075)
    fold.xaxis.set_major_locator(MultipleLocator(0.05))
    fold.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:+.2f}' if abs(x) > 1e-10 else '0'))
    fold.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
    fold.set_xlabel('Small-model RMSE − large-model RMSE', labelpad=12)
    fold.tick_params(axis='y', length=0, pad=10)
    fold.spines['left'].set_visible(False)
    fold.text(0.05, -0.69, 'Planned gain\n+0.05', color=MUTED, fontsize=9,
              ha='center', va='top', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2})
    fold.text(0.01, -0.18, 'Negative favors smaller', transform=fold.transAxes,
              fontsize=10, color='#A34500', ha='left')
    fold.text(0.99, -0.18, 'Positive favors larger', transform=fold.transAxes,
              fontsize=10, color='#007A5A', ha='right')

    fig.text(0.055, 0.105,
             f'A: Each point pools one held-out prediction per molecule, then averages RMSE over {seeds} initializations. '
             'Whiskers show ±1 initialization SD.',
             fontsize=10.5, color=MUTED)
    fig.text(0.055, 0.073,
             f'Mean and ridge are deterministic single fits per fold. B: Fold gains average matched initializations. '
             'The +0.05 line is the study’s planned useful-gain threshold.',
             fontsize=10.5, color=MUTED)
    fig.text(0.055, 0.041,
             'Sources: results/summary.csv and results/paired_fold_gains.csv. '
             'Initialization spread is not a confidence interval. Fold training sets overlap.',
             fontsize=9.5, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f'Saved {output} ({n} molecules; primary pooled gain {pooled_gain:+.6f}; larger MLP wins {wins}/5 folds)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/comparison.png')
    arguments = parser.parse_args()
    draw(arguments.results, arguments.output)
