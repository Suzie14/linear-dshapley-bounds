"""Write the two LaTeX tables of the paper from the CSV files in results/."""
import pandas as pd
from scipy.stats import spearmanr

from dshap.config import (BOUND_COLUMNS, CASES, CLASSIFICATION, LABELS, METHODS, REGRESSION, RESULTS_DIR, SEEDS,
                          SPECTRA, TABLES_DIR)

TARGETS = ('reference', 'e2', 'r')
ROWS = 2 * len(METHODS) + 1  # rows per data set in the correlation table
REFERENCE = r'Référence $\phi^{\mathcal D}$'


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
              rf' & & \multicolumn{{2}}{{l|}}{{{REFERENCE}}} & \cellcolor{{gray!20}} & '
              + ' & '.join(cell(*reference[t]) for t in ('e2', 'r')) + r' \\']
    return lines


def correlation_table(scores):
    """Spearman correlations of the bounds with phi^D and with its two terms, theoretical spectrum."""
    stats = correlations(scores)
    column = r'>{\centering\arraybackslash}X'
    lines = [r'% Requires \usepackage{amsmath,amssymb,multirow,tabularx,graphicx} '
             r'and \usepackage[table]{xcolor}',
             r'\fontsize{8}{9}\selectfont',
             r'\centering',
             r'\setlength{\tabcolsep}{3pt}',
             r'\renewcommand{\arraystretch}{1.1}',
             r'\arrayrulecolor{black}',
             rf'\begin{{tabularx}}{{375pt}}{{|c|l|l|c|{column}||{column}|{column}|}}',
             r'\hline',
             r'\multicolumn{2}{|l|}{} & & & & \multicolumn{2}{c|}{Caractéristiques de $(x^*,y^*)$} \\',
             r'\cline{6-7}',
             rf'\multicolumn{{2}}{{|c|}}{{Jeu de données}} & Méthode & Borne & {REFERENCE} & '
             r'\rule{0pt}{8.5pt}Résidu $e^{*2}$ & Mahalanobis $\|\tilde x^*\|^2$ \\',
             r'\hline']
    for task, cases in (('Régression', REGRESSION), ('Classification', CLASSIFICATION)):
        section = rf'\multirow{{{ROWS * len(cases)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{task}}}}}'
        for case in cases:
            lines += correlation_block(stats, case, section if case == cases[0] else '')
            lines.append(r'\hline' if case == cases[-1] else r'\cline{2-7}')
    lines.append(r'\end{tabularx}')
    return '\n'.join(lines) + '\n'


def timing_table(timings):
    """Computation times of phi^D and the bounds, in milliseconds."""
    seconds = timings.pivot(index=['case', 'seed'], columns='step', values='seconds')
    assert sorted(timings.seed.unique()) == list(SEEDS)
    for spectrum in SPECTRA:  # the time of a bound includes the construction of its envelope
        for method in METHODS:
            seconds[f'{spectrum}_{method}'] += seconds[f'{spectrum}_envelope']
    stats = seconds.groupby(level='case').agg(['mean', 'sem'])

    names = ' & '.join(METHODS.values())
    # Narrower column padding and thin spaces around \pm leave the longest name (about 77pt in Times 8pt)
    # on one line within 375pt: the first column gets about 83pt, against 61pt with 3pt and \medmuskip.
    lines = [r'% Requires \usepackage{multirow,tabularx}',
             r'\fontsize{8}{9}\selectfont',
             r'\centering',
             r'\setlength{\tabcolsep}{2pt}',
             r'\setlength{\medmuskip}{3mu}',
             r'\renewcommand{\arraystretch}{1.2}',
             r'\begin{tabularx}{375pt}{|>{\raggedright\arraybackslash}X|c|ccc|ccc|}',
             r'\hline',
             r'\multirow{3}{*}{Jeu de données} & \multicolumn{7}{c|}{Temps de calcul (ms)} \\',
             r'\cline{2-8}',
             rf' & \multirow{{2}}{{*}}{{{REFERENCE}}} & \multicolumn{{3}}{{c|}}{{Spectre théorique $\Lambda^\pm_V$}} & '
             r'\multicolumn{3}{c|}{Spectre empirique $\Lambda^\pm_E$} \\',
             r'\cline{3-8}',
             rf' & & {names} & {names} \\',
             r'\hline']
    for case in CASES:
        row = stats.loc[case]
        cells = [LABELS[case], milliseconds(*row['reference'], 0)]
        cells += [milliseconds(*row[f'{spectrum}_{method}'], decimals)
                  for spectrum, decimals in zip(SPECTRA, (2, 0)) for method in METHODS]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\hline', r'\end{tabularx}']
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
