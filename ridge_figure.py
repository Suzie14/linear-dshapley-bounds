"""The three panels and the shared legend of English Figure 5."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps, patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from dshap.config import COLORS, RIDGE_MAX_GAMMA, RIDGE_METRIC_QS

PANEL_WIDTH, PANEL_HEIGHT = 1.55, 1.0
LEFT, RIGHT, BOTTOM, TOP = .30, .10, .16, .06  # margins in inches
LINE_WIDTH = 347.12354 / 72.27  # LLNCS text width, inches
MARKED = (0., 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, .1, 1., 2.5, 5., 10.)
RED = '#c62828'
CMAP = LinearSegmentedColormap.from_list('q', colormaps['viridis'](np.linspace(0, .88, 256)))
Q_SMALL, Q_LARGE = RIDGE_METRIC_QS
METHODS = {'judo': 'JUDO', 'krz': 'KRZ'}


def panel(gamma_opt):
    fig = plt.figure(figsize=(PANEL_WIDTH, PANEL_HEIGHT))
    ax = fig.add_axes([LEFT / PANEL_WIDTH, BOTTOM / PANEL_HEIGHT,
                       1 - (LEFT + RIGHT) / PANEL_WIDTH, 1 - (BOTTOM + TOP) / PANEL_HEIGHT])
    ax.set_xscale('symlog', linthresh=1e-8, linscale=2.2)
    ax.set_xlim(-1e-9, RIDGE_MAX_GAMMA)
    ax.set_xticks([0., 1e-8, 1e-4, 1., 10.], ['0', r'$10^{-8}$', r'$10^{-4}$', '1', '10'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.get_xticklabels()[-2].set_horizontalalignment('right')
    ax.get_xticklabels()[-1].set_horizontalalignment('left')
    ax.tick_params(direction='in', top=True, right=True, length=2.5, pad=1.5)
    ax.grid(axis='y', color='#dddddd', linewidth=.6)
    ax.set_axisbelow(True)
    ax.axvline(gamma_opt, color=RED, lw=.6, ls=':', zorder=1.5)
    return fig, ax


def mark_indices(gammas):
    return [i for i, gamma in enumerate(gammas) if gamma in MARKED]


def plot_remainder(remainder, gamma_opt, norm):
    fig, ax = panel(gamma_opt)
    for q, part in remainder.groupby('q'):
        if q not in RIDGE_METRIC_QS:
            ax.plot(part.gamma, part.h_mean, color=CMAP(norm(q)), lw=.75, alpha=.9, zorder=2, clip_on=False)
    for q in RIDGE_METRIC_QS:
        part = remainder[remainder.q == q]
        ax.plot(part.gamma, part.h_mean, color=CMAP(norm(q)), lw=1.3, zorder=4, clip_on=False,
                path_effects=[patheffects.withStroke(linewidth=2.1, foreground='white')])
    for q, filled in ((Q_LARGE, False), (Q_SMALL, True)):
        part = remainder[remainder.q == q]
        color = CMAP(norm(q))
        ax.plot(part.gamma, part.h_mean, ls='none', marker='o', ms=2.6, mew=.6, mec=color,
                mfc=color if filled else 'white', markevery=mark_indices(part.gamma), zorder=5, clip_on=False)
    ax.set_yscale('symlog', linthresh=1e-4, linscale=1.)
    ax.set_ylim(-4e7, 1e-1)
    ax.set_yticks([-1e6, -1e2, -1e-2, 0], [r'$-10^{6}$', r'$-10^{2}$', r'$-10^{-2}$', '0'])
    ax.yaxis.set_minor_locator(NullLocator())
    return fig


def plot_metric(metrics, gamma_opt, field):
    fig, ax = panel(gamma_opt)
    for q, filled in ((Q_LARGE, False), (Q_SMALL, True)):
        for method in METHODS:
            part = metrics[(metrics.q == q) & (metrics.method == method)]
            color = COLORS[method]
            scale = 100 if field == 'coverage' else 1
            ax.plot(part.gamma, part[field] * scale, color=color, lw=.9, ls='-', marker='o', ms=2.6,
                    mfc=color if filled else 'white', mec=color, mew=.6, markevery=mark_indices(part.gamma),
                    zorder=3 if method == 'judo' else 2, clip_on=False)
    if field == 'coverage':
        ax.set_ylim(-2, 102)
        ax.set_yticks([0, 50, 100])
    else:
        ax.set_ylim(-.025, 1.025)
        ax.set_yticks([0, .5, 1])
    return fig


def plot_legend(norm):
    width, height = LINE_WIDTH, .24
    gap = (width - 3 * PANEL_WIDTH) / 2
    axes_width = PANEL_WIDTH - LEFT - RIGHT
    fig = plt.figure(figsize=(width, height))
    cax = fig.add_axes([(LEFT + .30 * axes_width) / width, .05 / height, .70 * axes_width / width, .045 / height])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation='horizontal')
    bar.set_ticks([2, 50, 100])
    bar.ax.tick_params(labelsize=6, length=1.5, pad=1)
    cax.xaxis.set_ticks_position('top')
    bar.outline.set_linewidth(.4)
    cax.text(-.04, .5, r'$q$', transform=cax.transAxes, ha='right', va='center', fontsize=7)
    handles = [Line2D([], [], color=COLORS[method], lw=1.2, label=label) for method, label in METHODS.items()]
    grey = '#4d4d4d'
    handles += [Line2D([], [], color=grey, ls='none', marker='o', ms=2.6, mew=.6,
                       mfc=grey if filled else 'white', label=rf'$q={q}$')
                for q, filled in ((Q_SMALL, True), (Q_LARGE, False))]
    handles.append(Line2D([], [], color=RED, lw=.9, ls=':', label=r'$\gamma_{\mathrm{opt}}$'))
    fig.legend(handles=handles, ncol=len(handles), frameon=False, loc='center',
               bbox_to_anchor=((PANEL_WIDTH + gap + width) / (2 * width), .45),
               fontsize=7, handlelength=2.0, handletextpad=.4, columnspacing=1.1, borderaxespad=0)
    return fig


def plot_ridge_panels(remainder, metrics, test_mse):
    """Draw the panels as separate PDF assets for inclusion in the paper."""
    gamma_opt = test_mse.loc[test_mse.test_mse_mean.idxmin(), 'gamma']
    remainder = remainder.sort_values('gamma')
    metrics = metrics.sort_values('gamma')
    norm = Normalize(vmin=remainder.q.min(), vmax=remainder.q.max())
    with plt.rc_context({'font.serif': ['STIXGeneral'],
                         'axes.linewidth': .75, 'xtick.major.width': .75, 'ytick.major.width': .75}):
        yield 'h', plot_remainder(remainder, gamma_opt, norm)
        yield 'spearman', plot_metric(metrics, gamma_opt, 'rho_lower')
        yield 'coverage', plot_metric(metrics, gamma_opt, 'coverage')
        yield 'legend', plot_legend(norm)
