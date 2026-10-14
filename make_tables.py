"""Write the two LaTeX tables of the paper from the CSV files in results/."""
import pandas as pd
from scipy.stats import spearmanr

from dshap.config import (BOUND_COLUMNS, CASES, CLASSIFICATION, DIMENSION, EXTREMA_DRAWS, LABELS, M, METHODS,
                          N_CANDIDATES, REFERENCE_DRAWS, REGRESSION, RESULTS_DIR, SEEDS, SPECTRA, TABLES_DIR)
from dshap.spectrum import smallest_q

TARGETS = ('reference', 'e2', 'r')
ROWS = 2 * len(METHODS) + 1  # rows per data set in the correlation table
CORRELATION_LABEL = 'tab:correlations'
TIMING_LABEL = 'tab:computation-times'


def thousands(x, decimals):
    """x with a thin space as thousands separator, e.g. 12\\,949."""
    return f'{x:,.{decimals}f}'.replace(',', r'\,')


def correlations(scores):
    """Spearman correlations of nu and each bound with nu, e2 and r: mean and standard error over seeds."""
    rows = []
    for (case, seed), part in scores[scores.spectrum == 'theoretical'].groupby(['case', 'seed'], sort=False):
        for score in ('reference', *BOUND_COLUMNS):
            rho = {t: spearmanr(part[score].to_numpy(), part[t].to_numpy()).statistic for t in TARGETS}
            rows.append(dict(case=case, seed=seed, score=score, **rho))
    rows = pd.DataFrame(rows)
    assert sorted(rows.seed.unique()) == list(SEEDS)
    return rows.groupby(['case', 'score'], sort=False)[list(TARGETS)].agg(['mean', 'sem'])


def milliseconds(mean, sem, decimals):
    return f'${thousands(1000 * mean, decimals)} \\pm {thousands(1000 * sem, decimals)}$'


def cell(mean, sem, mark=None):
    """mean +- sem in math mode, possibly in bold ('mathbf') or underlined ('underline')."""
    value = f'{mean:.3f} \\pm {sem:.3f}'
    if mark:
        value = rf'\{mark}{{{value}}}'
    return f'${value}$'


def correlation_block(stats, case, section):
    """Rows of one data set: two per method, then the reference."""
    # Bold: the bounds most correlated with nu on each side (signed, 3 decimals; ties are all bold).
    best = {side: max(round(stats.loc[(case, f'{m}_{side}'), ('reference', 'mean')], 3) for m in METHODS)
            for side in ('lower', 'upper')}
    lines = []
    for i, (method, name) in enumerate(METHODS.items()):
        for side in ('lower', 'upper'):
            row = stats.loc[(case, f'{method}_{side}')]
            nu = round(row['reference', 'mean'], 3)
            # Underline the stronger term when it beats the correlation with nu (3 decimals, absolute values).
            above = [t for t in ('e2', 'r') if abs(round(row[t, 'mean'], 3)) > abs(nu)]
            marked = max(above, key=lambda t: abs(row[t, 'mean']), default=None)
            values = ['$-$' if side == 'lower' else '$+$',
                      cell(*row['reference'], 'mathbf' if nu == best[side] else None)]
            values += [cell(*row[t], 'underline' if t == marked else None) for t in ('e2', 'r')]
            if side == 'upper':
                values = [rf'\raisebox{{1pt}}{{{v}}}' for v in values]
            first = i == 0 and side == 'lower'
            lines.append(' & '.join([section if first else '',
                                     rf'\multirow{{{ROWS}}}{{*}}{{{LABELS[case]}}}' if first else '',
                                     rf'\multirow{{2}}{{*}}{{{name}}}' if side == 'lower' else '']
                                    + values) + r' \\')
        lines.append(r'\cline{3-7}')
    reference = stats.loc[(case, 'reference')]
    lines += [r'\noalign{\vskip\arrayrulewidth}',
              r' & & \multicolumn{2}{l|}{Reference $\nu$} & \cellcolor{gray!20} & '
              + ' & '.join(cell(*reference[t]) for t in ('e2', 'r')) + r' \\']
    return lines


def correlation_table(scores):
    """Spearman correlations of the bounds with nu and with its two terms, theoretical spectrum."""
    stats = correlations(scores)
    column = r'>{\centering\arraybackslash}X'
    lines = [r'% Requires \usepackage{amsmath,amssymb,multirow,tabularx,graphicx} '
             r'and \usepackage[table]{xcolor}',
             r'\begin{table}[htbp]',
             r'\fontsize{8}{9}\selectfont',
             r'\centering',
             r'\setlength{\tabcolsep}{3pt}',
             r'\renewcommand{\arraystretch}{1.1}',
             r'\arrayrulecolor{black}',
             rf'\begin{{tabularx}}{{375pt}}{{|c|l|l|c|{column}||{column}|{column}|}}',
             r'\hline',
             r'\multicolumn{2}{|l|}{} & & & & \multicolumn{2}{c|}{Terms of $\nu$} \\',
             r'\cline{6-7}',
             r'\multicolumn{2}{|l|}{Data set} & Method & Bound & Reference $\nu$ & '
             r'\rule{0pt}{8.5pt}Residual $e^{*2}$ & Mahalanobis $\|\tilde x^*\|^2$ \\',
             r'\hline']
    for task, cases in (('Regression', REGRESSION), ('Classification', CLASSIFICATION)):
        section = rf'\multirow{{{ROWS * len(cases)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{task}}}}}'
        for case in cases:
            lines += correlation_block(stats, case, section if case == cases[0] else '')
            lines.append(r'\hline' if case == cases[-1] else r'\cline{2-7}')
    qs = ', '.join(f'{LABELS[case]} $q={smallest_q(DIMENSION[case], M)}$' for case in CASES)
    caption = (
        r'Spearman correlations of the bounds (theoretical spectrum) with the reference $\nu$ and with its '
        rf'two terms: mean $\pm$ standard error over {len(SEEDS)} seeds, {N_CANDIDATES} candidates per seed, '
        rf'$m={M}$. Sizes $j=q-1,\ldots,m-1$, each with weight $1/m$, where $q$ is the smallest integer '
        rf'such that $\delta_j<1$ for all of them: {qs}. '
        r'Reference: term of Proposition 1 of Kwon et al. with $\gamma=0$ (so $h(\gamma)=0$), averaged over '
        rf'{REFERENCE_DRAWS} random coalitions of each size; coalitions with '
        r'$\lambda_{\min}\leq10^{-12}\lambda_{\max}$ are redrawn. '
        r"Theoretical spectrum: Vershynin's bound with $C=c=1$. "
        r'For the classification data sets, the term is computed on the IRLS linearization of the logistic '
        r'model. Bold: for each data set, the lower and the upper bound most correlated with $\nu$. '
        r'Underlined: the larger of the correlations of a bound with $e^{*2}$ and $\|\tilde x^*\|^2$, when it '
        r'exceeds its correlation with $\nu$ in absolute value.')
    lines += [r'\end{tabularx}', rf'\caption{{{caption}}}', rf'\label{{{CORRELATION_LABEL}}}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def timing_table(timings):
    """Computation times of nu and the bounds, in milliseconds."""
    seconds = timings.pivot(index=['case', 'seed'], columns='step', values='seconds')
    assert sorted(timings.seed.unique()) == list(SEEDS)
    for spectrum in SPECTRA:  # the time of a bound includes the construction of its envelope
        for method in METHODS:
            seconds[f'{spectrum}_{method}'] += seconds[f'{spectrum}_envelope']
    stats = seconds.groupby(level='case').agg(['mean', 'sem'])

    names = ' & '.join(METHODS.values())
    lines = [r'% Requires \usepackage{multirow,tabularx}',
             r'\begin{table}[htbp]',
             r'\fontsize{8}{9}\selectfont',
             r'\centering',
             r'\setlength{\tabcolsep}{3pt}',
             r'\renewcommand{\arraystretch}{1.2}',
             r'\begin{tabularx}{375pt}{|>{\raggedright\arraybackslash}X|c|ccc|ccc|}',
             r'\hline',
             r'\multirow{3}{*}{Data set} & \multicolumn{7}{c|}{Computation time (ms)} \\',
             r'\cline{2-8}',
             r' & \multirow{2}{*}{Reference} & \multicolumn{3}{c|}{Theoretical spectrum} & '
             r'\multicolumn{3}{c|}{Empirical spectrum} \\',
             r'\cline{3-8}',
             rf' & & {names} & {names} \\',
             r'\hline']
    for case in CASES:
        row = stats.loc[case]
        cells = [LABELS[case], milliseconds(*row['reference'], 0)]
        cells += [milliseconds(*row[f'{spectrum}_{method}'], decimals)
                  for spectrum, decimals in zip(SPECTRA, (2, 0)) for method in METHODS]
        lines.append(' & '.join(cells) + r' \\')
    caption = (
        rf'Computation times: mean $\pm$ standard error over {len(SEEDS)} seeds, with {N_CANDIDATES} '
        rf'candidates, $m={M}$ and the values of $q$ of Table~\ref{{{CORRELATION_LABEL}}}. '
        rf'Reference: Proposition 1 of Kwon et al., {REFERENCE_DRAWS} coalitions per size. '
        r"Bounds: construction of the spectral envelope (theoretical: Vershynin's bound with $C=c=1$; "
        rf'empirical: extreme eigenvalues of {EXTREMA_DRAWS} coalitions per size), then of the two endpoints. '
        r'The empirical envelope takes almost all the time, so the three empirical columns nearly coincide. '
        r'One BLAS thread; data loading excluded.')
    lines += [r'\hline', r'\end{tabularx}', rf'\caption{{{caption}}}', rf'\label{{{TIMING_LABEL}}}',
              r'\end{table}']
    return '\n'.join(lines) + '\n'


def read(name):
    # round_trip parsing gives back the exact floats, hence the same rounding as the computation.
    return pd.read_csv(RESULTS_DIR / f'{name}.csv', float_precision='round_trip')


def main():
    TABLES_DIR.mkdir(exist_ok=True)
    for name, table in (('correlations', correlation_table(read('scores'))),
                        ('computation_times', timing_table(read('timings')))):
        path = TABLES_DIR / f'{name}.tex'
        path.write_text(table, encoding='utf-8')
        print(f'{path} written')


if __name__ == '__main__':
    main()
