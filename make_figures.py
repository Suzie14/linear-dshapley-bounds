"""Draw the French and English paper figures from the CSV files in results/.

For the bar chart of the bound widths, it also writes results/bound_widths_bootstrap.csv: the median
widths and their 95% seed-block bootstrap confidence intervals (see bootstrap_median_summary).
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from dshap.config import (BOUND_COLUMNS, CASES, CLASSIFICATION, COLORS, ENGLISH_CASES, FIGURES_DIR, LABELS,
                          M, METHODS, REGRESSION, RESULTS_DIR, SPECTRA)

WIDTH = 375 / 72.27  # LaTeX text width, inches
WIDTH_EN = 12.2 / 2.54  # LLNCS text width, inches
SCORES = ('reference', *BOUND_COLUMNS)
REFERENCES = {'fr': r'Référence $\phi^{\mathcal{D}}$', 'en': r'Reference $\phi^{\mathcal{D}}$'}
TITLES = {
    'fr': {'theoretical': r'Spectre théorique $\Lambda^{\pm}_{V}$', 'empirical': r'Spectre empirique $\Lambda^{\pm}_{E}$'},
    'en': {'theoretical': r'Theoretical spectrum $\Lambda^{\pm}_{V}$', 'empirical': r'Empirical spectrum $\Lambda^{\pm}_{E}$'},
}
LABELS_EN = dict(zip(ENGLISH_CASES, ('D1 Gaussian 30d', 'D2 Abalone', 'D3 Two moons',
                                   'D4 Skin/NonSkin', 'D5 CIFAR-10', 'D6 MNIST')))
LINTHRESH = 1e-4  # linear range of the symlog axes


def set_style(tick_size=7, legend_size=7.2):
    """Times fonts at the size of the LaTeX text, thin axes."""
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
        'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': tick_size, 'ytick.labelsize': tick_size, 'legend.fontsize': legend_size,
        'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'hatch.linewidth': .5,
        'pdf.fonttype': 42, 'savefig.facecolor': 'white'})


def label(score, per_size=False, lang='fr'):
    """Legend entry; per_size marks with a subscript j the terms of the coalitions of size j."""
    j = '_j' if per_size else ''
    if score == 'reference':
        return rf'$\phi^{{\mathcal{{D}}}}{j}$' if per_size else REFERENCES[lang]
    method, side = score.split('_')
    return f"{METHODS[method]}$^{'-' if side == 'lower' else '+'}{j}$"


def color(score):
    return COLORS[score.split('_')[0]]


def linestyle(score):
    return '--' if score.endswith('lower') else '-'


def linewidth(score):
    return 1.3 if score == 'reference' else .9


def plot_large_j(large_j, lang='fr'):
    """Spearman correlation of phi^D_j and the per-size bounds with e*^2 and ||x~*||^2, mean over seeds."""
    mean = large_j.groupby(['spectrum', 'target', 'score', 'j']).rho.mean()
    prefix = 'Corr.' if lang == 'en' else 'Corr. avec'
    rows = (('e2', rf'{prefix} $e^{{*2}}$', (-1.05, .1), (-1, -.5, 0)),
            ('r', rf'{prefix} $\|\tilde x^*\|^2$', (-.25, 1.05), (0, .5, 1)))

    set_style()
    english = lang == 'en'
    tick_padding = {'pad': 1.5} if english else {}
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_EN, 1.85) if english else (WIDTH, 2.75), sharex=True)
    for column, spectrum in enumerate(SPECTRA):
        axes[0, column].set_title(TITLES[lang][spectrum], pad=1 if english else 3)
        for row, (target, ylabel, limits, ticks) in enumerate(rows):
            ax = axes[row, column]
            for score in ('ckrz_lower', 'ckrz_upper', 'krz_lower', 'krz_upper', 'judo_lower', 'judo_upper',
                          'reference'):
                curve = mean[spectrum, target, score]
                ax.plot(curve.index, curve.to_numpy(), color=color(score), ls=linestyle(score),
                        lw=linewidth(score), zorder=3 if score == 'reference' else 2)
            ax.axhline(0, color='#9a9a9a', lw=.5, zorder=0)
            ax.set_ylim(*limits)
            ax.set_yticks(ticks)
            if column == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_yticklabels([])
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xlim(large_j.j.min(), large_j.j.max())
        ax.axvline(M - 1, color='#7f7f7f', lw=.6, ls=':', zorder=0)  # largest size of the valuation
        ax.tick_params(which='both', direction='in', top=True, right=True, **tick_padding)
    xlabel = 'Coalition size $j$ (log scale)' if english else 'Taille de coalition $j$ (échelle log)'
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, labelpad=0 if english else 1)
    handles = [Line2D([], [], color=color(s), ls=linestyle(s), lw=linewidth(s), label=label(s, per_size=True))
               for s in SCORES]
    if english:
        fig.legend(handles=handles, loc='upper center', ncol=7, frameon=False, bbox_to_anchor=(.5, .998),
                   handlelength=1.6, columnspacing=.7, handletextpad=.3, borderaxespad=0)
        fig.subplots_adjust(left=.1, right=.975, top=.81, bottom=.215, hspace=.22, wspace=.06)
    else:
        fig.legend(handles=handles, loc='upper center', ncol=7, frameon=False, bbox_to_anchor=(.5, 1.01),
                   handlelength=1.8, columnspacing=.8, handletextpad=.4)
        fig.subplots_adjust(left=.1, right=.985, top=.855, bottom=.135, hspace=.1, wspace=.06)
    return fig


def ranked_means(scores):
    """Scores of each seed sorted by decreasing nu, then averaged over seeds rank by rank."""
    curves = {spectrum: [] for spectrum in SPECTRA}
    for (spectrum, seed), part in scores.groupby(['spectrum', 'seed']):
        order = np.argsort(-part.reference.to_numpy(), kind='stable')
        curves[spectrum].append(part[list(SCORES)].to_numpy()[order])
    return {spectrum: dict(zip(SCORES, np.mean(c, axis=0).T)) for spectrum, c in curves.items()}


def symlog_ticks(ax, values, decades, margin):
    """Ticks at 0 and +-10^k, at most `decades` powers per sign, the lowest `margin` powers dropped."""
    low = int(np.log10(LINTHRESH))
    top = int(np.ceil(np.log10(np.max(np.abs(values)))))
    step = max(1, int(np.ceil((top - low) / (decades - 1))))
    powers = [k for k in range(top, low - 1, -step) if k >= low + margin][::-1]
    ticks = [-10.**k for k in powers[::-1]] + [0.] + [10.**k for k in powers]
    labels = [f'$-10^{{{k}}}$' for k in powers[::-1]] + ['0'] + [f'$10^{{{k}}}$' for k in powers]
    ax.set_yticks(ticks, labels)
    ax.yaxis.set_minor_locator(NullLocator())


def pad_ylim(ax, fraction):
    """Widen the y limits by `fraction` of their extent on the symlog scale."""
    scale = ax.yaxis.get_transform()
    low, high = scale.transform(ax.get_ylim())
    pad = fraction * (high - low)
    ax.set_ylim(scale.inverted().transform([low - pad, high + pad]))


def plot_bounds_by_rank(scores, lang='fr'):
    """Gaussian 30d: bounds and nu against the rank of nu."""
    means = ranked_means(scores[scores.case == 'gaussian30'])
    # C-KRZ+ and KRZ+ coincide: a thick C-KRZ+ line stays visible under KRZ+, which is drawn last.
    width = {score: linewidth(score) for score in SCORES} | {'ckrz_upper': 2.}

    set_style()
    english = lang == 'en'
    tick_padding = {'pad': 1.5} if english else {}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_EN, 1.138) if english else (WIDTH, 1.6),
                             layout=None if english else 'constrained')
    for ax, spectrum in zip(axes, SPECTRA):
        curves = means[spectrum]
        rank = np.arange(1, len(curves['reference']) + 1)
        for method in ('ckrz', 'judo', 'krz'):
            for score in (f'{method}_lower', f'{method}_upper'):
                ax.plot(rank, curves[score], color=color(score), ls=linestyle(score), lw=width[score])
        ax.plot(rank, curves['reference'], color='black', lw=1.3, zorder=3)
        ax.axhline(0, color='#9a9a9a', lw=.5, zorder=0)
        ax.set_yscale('symlog', linthresh=LINTHRESH, linscale=.5)
        symlog_ticks(ax, np.concatenate(list(curves.values())), decades=4, margin=2)
        ax.set_xlim(1, rank[-1])
        ax.tick_params(which='both', direction='in', top=True, right=True, **tick_padding)
        pad_ylim(ax, .06)
        ax.set_title(TITLES[lang][spectrum], pad=1 if english else 3)
    handles = [Line2D([], [], color=color(s), ls=linestyle(s), lw=width[s], label=label(s, lang=lang))
               for s in SCORES]
    if english:
        axes[0].set_ylabel('Value (symlog)')
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .998), ncol=7, frameon=False,
                   handlelength=1.5, columnspacing=.7, handletextpad=.3, borderaxespad=0)
        fig.subplots_adjust(left=.105, right=.97, top=1 - .338 / 1.138, bottom=.15 / 1.138, wspace=.26)
    else:
        axes[0].set_ylabel('Valeur (symlog)')
        fig.supxlabel(r'Rang selon $\phi^{\mathcal{D}}$ (décroissant)', fontsize=8)
        fig.legend(handles=handles, loc='outside upper center', ncol=7, frameon=False,
                   handlelength=1.9, columnspacing=1.0, handletextpad=.4, borderaxespad=0)
        fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.04)
    return fig


SERIES = tuple((method, spectrum) for method in METHODS for spectrum in SPECTRA)
N_RESAMPLES = 10_000    # bootstrap replicates of the median widths
CONFIDENCE_LEVEL = .95  # level of the confidence intervals of the median widths
BOOTSTRAP_SEED = 42


def case_widths(scores, case):
    """Aligned widths (seed, candidate, series); reject incomplete or unpaired data."""
    arrays = []
    seeds = candidates = None
    for method, spectrum in SERIES:
        part = scores[(scores.case == case) & (scores.spectrum == spectrum)]
        width = part[f'{method}_upper'] - part[f'{method}_lower']
        table = part.assign(width=width).pivot(index='seed', columns='candidate', values='width')
        table = table.sort_index().sort_index(axis=1)
        if seeds is None:
            seeds, candidates = table.index, table.columns
        elif not (table.index.equals(seeds) and table.columns.equals(candidates)):
            raise ValueError(f'{case}: methods and spectra must have matching seeds and candidates')
        values = table.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'{case}: missing or non-finite candidate widths')
        arrays.append(values)
    if len(seeds) < 2 or len(candidates) == 0:
        raise ValueError(f'{case}: need at least two seeds and one candidate per seed')
    return np.stack(arrays, axis=-1)


def cluster_median_distribution(widths, draws, batch_size=128):
    """Pooled medians for specified seed draws, keeping candidate blocks intact.

    widths has shape (n_seeds, n_candidates, n_series); draws has shape
    (n_resamples, n_seeds). Batch processing limits temporary memory use.
    """
    widths, draws = np.asarray(widths), np.asarray(draws)
    if (widths.ndim != 3 or 0 in widths.shape or not np.isfinite(widths).all()
            or draws.ndim != 2 or draws.shape[0] == 0 or draws.shape[1] != widths.shape[0]
            or not np.issubdtype(draws.dtype, np.integer)
            or np.any(draws < 0) or np.any(draws >= widths.shape[0]) or batch_size < 1):
        raise ValueError('Need finite seed/candidate/series data, valid seed draws and a positive batch size')
    distribution = np.empty((len(draws), widths.shape[-1]))
    for start in range(0, len(draws), batch_size):
        batch = draws[start:start + batch_size]
        samples = widths[batch].reshape(len(batch), -1, widths.shape[-1])
        distribution[start:start + len(batch)] = np.median(samples, axis=1)
    return distribution


def bootstrap_median_summary(scores, n_resamples=N_RESAMPLES, confidence_level=CONFIDENCE_LEVEL,
                             seed=BOOTSTRAP_SEED):
    """Observed pooled medians and percentile CIs, paired across methods/spectra.

    Percentile cluster bootstrap over seeds: each replicate draws as many seeds as there are, with
    replacement, keeps all the candidates of each drawn seed and takes the median pooled over them
    (not the median of the per-seed medians). All methods and spectra of a data set share the same
    seed draws. The endpoints are the (1 - level)/2 and (1 + level)/2 quantiles of the replicates.
    """
    if n_resamples < 2 or not 0 < confidence_level < 1 or seed < 0:
        raise ValueError('Need at least two resamples, confidence in (0, 1), and a nonnegative seed')
    rows = []
    tail = (1 - confidence_level) / 2
    for case in ENGLISH_CASES:
        if case not in scores.case.unique():
            continue
        widths = case_widths(scores, case)
        # A stable stream per case; row ordering and other cases do not affect its results.
        rng = np.random.default_rng(np.random.SeedSequence([seed, ENGLISH_CASES.index(case)]))
        draws = rng.integers(0, len(widths), size=(n_resamples, len(widths)))
        distribution = cluster_median_distribution(widths, draws)
        median = np.median(widths, axis=(0, 1))
        low, high = np.quantile(distribution, [tail, 1 - tail], axis=0)
        for i, (method, spectrum) in enumerate(SERIES):
            rows.append(dict(case=case, method=method, spectrum=spectrum, median=median[i],
                             ci_low=low[i], ci_high=high[i], n_seeds=widths.shape[0],
                             n_candidates_per_seed=widths.shape[1],
                             n_candidates=widths.shape[0] * widths.shape[1],
                             n_resamples=n_resamples, confidence_level=confidence_level,
                             bootstrap_seed=seed, bootstrap_method='cluster_percentile'))
    if not rows:
        raise ValueError('No configured data sets found in scores')
    return pd.DataFrame(rows)


def plot_bound_widths(summary, lang='fr'):
    """Median width of each bound (bars) with its 95% bootstrap confidence interval, for every data set.

    `summary` is the output of bootstrap_median_summary.
    """
    english = lang == 'en'
    cases = ENGLISH_CASES if english else CASES
    summary = summary[summary.case.isin(cases)]
    if summary.confidence_level.nunique() != 1:
        raise ValueError('Plot requires a single confidence level')
    if not np.isfinite(summary[['median', 'ci_low', 'ci_high']]).all().all():
        raise ValueError('Cannot plot non-finite medians or confidence limits')
    if (summary[['median', 'ci_low', 'ci_high']] <= 0).any().any():
        raise ValueError('Logarithmic bar charts require positive medians and confidence limits')
    table = summary.set_index(['case', 'method', 'spectrum'])
    bar, gap, centers = .13, .03, np.arange(len(cases))

    set_style()
    fig, ax = plt.subplots(figsize=(WIDTH_EN, 1.30) if english else (WIDTH, 1.7))
    for i, method in enumerate(METHODS):
        for side, spectrum in enumerate(SPECTRA):
            values = table.loc[[(case, method, spectrum) for case in cases]]
            median, low, high = (values[column].to_numpy() for column in ('median', 'ci_low', 'ci_high'))
            x = centers + (i - 1) * (2 * bar + gap) + (side - .5) * bar
            empirical = spectrum == 'empirical'
            ax.bar(x, median, width=bar, color='white' if empirical else COLORS[method],
                   edgecolor=COLORS[method], hatch='//////' if empirical else None, linewidth=.6, zorder=2)
            # Anchored at the lower endpoint: a percentile interval need not contain the median.
            ax.errorbar(x, low, yerr=[np.zeros_like(low), high - low], fmt='none', ecolor='black',
                        elinewidth=.6, capsize=1.5, capthick=.6, zorder=3)
    ax.set_yscale('log')
    lower = min(3e-3, summary.ci_low.min() / 1.4)
    upper = max(4e10, summary.ci_high.max() * 1.4)
    ax.set_ylim(lower, upper)
    first_tick = min(-2, int(np.ceil(np.log10(lower))))
    ax.set_yticks(10.**np.arange(first_tick, int(np.floor(np.log10(upper))) + 1, 3))
    ax.minorticks_off()
    ax.set_xlim(-.5, len(cases) - .5)
    ax.set_xticks(centers, [LABELS_EN[case].replace(' ', '\n', 1) if english else LABELS[case] for case in cases])
    ax.set_ylabel('Median bound width' if english else 'Largeur')
    ax.tick_params(axis='x', length=0)
    ax.tick_params(axis='y', which='both', direction='in', right=True)
    if english:
        ax.tick_params(axis='x', pad=2)
        ax.tick_params(axis='y', which='both', pad=1.5)
    ax.grid(axis='y', color='#e5e5e5', lw=.5, zorder=0)
    handles = [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], label=name) for m, name in METHODS.items()]
    theoretical, empirical = ('Theoretical spectrum', 'Empirical spectrum') if english else TITLES[lang].values()
    handles += [Patch(facecolor='#555555', edgecolor='#555555', label=theoretical),
                Patch(facecolor='white', edgecolor='#555555', hatch='//////', label=empirical)]
    if english:
        fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(.5, .998),
                   handlelength=1.25, handleheight=.9, columnspacing=.8, borderaxespad=0)
        fig.subplots_adjust(left=.105, right=.99, top=.86, bottom=.24)
    else:
        fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(.5, 1.0),
                   handlelength=1.4, handleheight=.9, columnspacing=1.5)
        fig.subplots_adjust(left=.085, right=.99, top=.85, bottom=.12)
    return fig


def addition_summary(curves):
    """Mean over repeats within each seed, then mean and standard error over seeds."""
    keys = ['case', 'ranking', 'direction', 'k']
    per_seed = curves.groupby(keys + ['seed']).test_score.mean().reset_index()
    return per_seed.groupby(keys).test_score.agg(['mean', 'sem'])


def band(ax, summary, case, ranking, direction):
    """Draw the +-1 standard error band of a curve and return the curve (k, mean)."""
    part = summary.loc[(case, ranking, direction)]
    k, mean, sem = part.index.to_numpy(), part['mean'].to_numpy(), part['sem'].to_numpy()
    ax.fill_between(k, mean - sem, mean + sem, color=color(ranking), alpha=.08, linewidth=0)
    return k, mean


def plot_point_addition(curves, lang='fr'):
    """Test score after adding the k best or worst candidates of each ranking to a base of 100 points."""
    summary = addition_summary(curves)
    rankings = ('reference', 'krz_lower', 'judo_lower')
    english = lang == 'en'
    if english:
        cases, labels = ENGLISH_CASES, LABELS_EN
        directions = {'best': 'Highest first', 'worst': 'Lowest first'}
        set_style(tick_size=7, legend_size=7)
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_EN, 1.83), sharex=True)
    else:
        cases, labels = CASES, LABELS
        directions = {'best': "Meilleurs d'abord", 'worst': "Pires d'abord"}
        set_style(tick_size=7.5, legend_size=7.5)
        fig, axes = plt.subplots(1, len(cases), figsize=(WIDTH, 1.6), sharex=True, layout='constrained')
        fig.get_layout_engine().set(w_pad=1/72, h_pad=1/72, wspace=0, hspace=0)
    ref_width, ref_size, ref_edge, size = (1.3, 2.3, .6, 1.8) if english else (1.5, 3.1, .7, 2.)
    for case, ax in zip(cases, axes.flat):
        ax.plot(*band(ax, summary, case, 'random', 'random'), color=color('random'), lw=.8, zorder=1)
        for ranking in rankings:
            big = ranking == 'reference'
            for direction in directions:
                # Filled markers for best first, open for worst first; none at k = 0 (common base).
                ax.plot(*band(ax, summary, case, ranking, direction), color=color(ranking),
                        lw=ref_width if big else .9, marker='o', ms=ref_size if big else size, mew=ref_edge if big else .5,
                        mfc=color(ranking) if direction == 'best' else 'white', markevery=slice(1, None),
                        zorder=2)
        ax.set_title(labels[case], pad=1 if english else 2)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 50))
        ax.set_xticks(range(0, 101, 10), minor=True)
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'.replace('-', '−')))
        ax.tick_params(which='both', direction='in', top=True, right=True, pad=1.5 if english else 2)
        ax.tick_params(which='minor', length=1.5)
        if english:
            ax.set_ylabel(r'$-$MSE' if case in REGRESSION else 'Accuracy', labelpad=1)
        elif case in (REGRESSION[0], CLASSIFICATION[0]):
            ax.set_ylabel(r'$-$MSE (test)' if case in REGRESSION else 'Accuracy (test)', labelpad=1)
    handles = [Line2D([], [], color=color(r), lw=1.5 if r == 'reference' else 1.1, label=label(r, lang=lang))
               for r in rankings]
    fill_handles = [Line2D([], [], color='#4d4d4d', ls='none', marker='o', ms=2.5 if english else 2.8, mew=.6,
                       mfc='#4d4d4d' if d == 'best' else 'white', label=text)
                for d, text in directions.items()]
    random_handle = Line2D([], [], color=color('random'), lw=1.1, label='Random' if english else 'Aléatoire')
    if english:
        fig.supxlabel('Number of added points', fontsize=8, y=.005)
        fig.legend(handles=[*handles, random_handle, *fill_handles], loc='upper center', bbox_to_anchor=(.5, .998),
                   ncol=6, frameon=False, handlelength=1.3, handletextpad=.3, columnspacing=.65, borderaxespad=0)
        fig.subplots_adjust(left=.085, right=.97, top=.84, bottom=.16, wspace=.48, hspace=.38)
    else:
        fig.supxlabel('Nombre de points ajoutés', fontsize=8)
        fig.legend(handles=[*handles, *fill_handles, random_handle], loc='outside upper center', ncol=6, frameon=False,
                   handlelength=1.6, handletextpad=.4, columnspacing=1.0)
    return fig


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={'CreationDate': None})
    plt.close(fig)
    print(f'{path} written')


def read(name):
    # round_trip parsing gives back the exact floats, hence the same ties and orderings.
    return pd.read_csv(RESULTS_DIR / f'{name}.csv', float_precision='round_trip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang', choices=('fr', 'en'), help='draw one edition (default: both)')
    args = parser.parse_args()
    scores, large_j, curves = (read(name) for name in ('scores', 'large_j', 'point_addition'))
    widths = bootstrap_median_summary(scores)
    widths.to_csv(RESULTS_DIR / 'bound_widths_bootstrap.csv', index=False)
    print(f"{RESULTS_DIR / 'bound_widths_bootstrap.csv'} written")
    for lang in (args.lang,) if args.lang else ('fr', 'en'):
        folder = FIGURES_DIR / lang
        save(plot_large_j(large_j, lang), folder / 'large_j_correlations.pdf')
        save(plot_bounds_by_rank(scores, lang), folder / 'bounds_by_rank.pdf')
        save(plot_bound_widths(widths, lang), folder / 'bound_widths.pdf')
        save(plot_point_addition(curves, lang), folder / 'point_addition.pdf')
        if lang == 'en':
            from ridge_figure import plot_ridge_panels

            set_style(tick_size=7, legend_size=7)
            for name, fig in plot_ridge_panels(read('ridge/remainder'), read('ridge/metrics'), read('ridge/test_mse')):
                save(fig, folder / 'ridge_panels_3' / f'{name}.pdf')


if __name__ == '__main__':
    main()
