# Bounds on distributional Shapley values

Code for the experiments of the paper "Distributional Shapley Values of Linear Prediction Models: Better Bounds for Efficient Attribution". Three bounds on the distributional Shapley value of a data point
are compared with a Monte Carlo reference $\phi^{\mathcal D}$, on two regression and two classification data sets
(D1 to D4, see [Setting](#setting)):

- KRZ, the bound published by Kwon, Rivas and Zou (2021). It is not valid in general: its lower end
  exceeds the value for some points with a large residual;
- C-KRZ, a corrected version of KRZ, which is valid;
- JUDO, which bounds the value over the joint range of the two quantities it depends on, and always lies
  inside C-KRZ.

For each coalition size $j$, a bound only needs an interval $[\Lambda^-(j),\Lambda^+(j)]$ containing the eigenvalues of
the inverse Gram matrix of a coalition. Every bound is computed with two such spectral envelopes:

- the theoretical spectrum, in closed form from Vershynin's concentration bound with $C = c = 1$, without
  drawing any coalition;
- the empirical spectrum, the extreme eigenvalues observed over 128 random coalitions of each size.

The repository produces four figures and two tables, labelled in French. The tables are `tabularx` bodies, to be
placed inside a `table` environment with their caption:

| output | content | data | code |
|---|---|---|---|
| `figures/large_j_correlations.pdf` | D1: correlation of the per-size bounds with $e^{*2}$ and $\Vert\tilde x^*\Vert^2$, up to coalitions of size 10000 | `results/large_j.csv` | `compute_large_j.py`, `make_figures.plot_large_j` |
| `figures/bounds_by_rank.pdf` | D1: bounds and reference, candidates sorted by the reference, both spectra | `results/scores.csv` | `compute_scores.py`, `make_figures.plot_bounds_by_rank` |
| `figures/bound_widths.pdf` | median width of the bounds, both spectra, with 95% bootstrap confidence intervals (see below); the medians and interval endpoints are written to `results/bound_widths_bootstrap.csv` | `results/scores.csv` | `compute_scores.py`, `make_figures.bootstrap_median_summary`, `make_figures.plot_bound_widths` |
| `figures/point_addition.pdf` | test score after adding to 100 training points the best or worst candidates, ranked by the reference or by the KRZ and JUDO lower bounds (empirical spectrum) | `results/point_addition.csv` | `compute_point_addition.py`, `make_figures.plot_point_addition` |
| `tables/correlations.tex` | Spearman correlations of the bounds (theoretical spectrum) with the reference and with its two terms | `results/scores.csv` | `compute_scores.py`, `make_tables.correlation_table` |
| `tables/computation_times.tex` | computation times of the reference and the bounds | `results/timings.csv` | `compute_scores.py`, `make_tables.timing_table` |

The error bars of `figures/bound_widths.pdf` are 95% percentile cluster-bootstrap confidence intervals
of the median width, with 10,000 replicates (seed 42). Each replicate draws the 10 seeds with
replacement, keeps all 200 candidates of each drawn seed, and recomputes the median pooled over those
candidate blocks (not the median of the per-seed medians). All methods and spectra of a data set share
the same seed draws. The endpoints are the 2.5th and 97.5th percentiles of the replicated medians; as a
percentile interval need not contain the observed median, the error bars are drawn from endpoint to
endpoint. With only ten seeds the intervals are approximate, and no model or spectral envelope is refitted.

## Setup

Python 3.11 or later, and git:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Redrawing the figures and tables

The results are included in `results/`, so nothing needs to be computed:

```bash
python make_figures.py
```

```bash
python make_tables.py
```

## Recomputing the results

Run the scripts from the root of the repository, in this order:

```bash
python compute_scores.py
```

```bash
python compute_large_j.py
```

```bash
python compute_point_addition.py
```


## Setting

For each data set and each of 10 seeds, 200 candidate points are valued for training sets of size
$m = 200$. A candidate enters through two quantities: $e^{\ast}$, its standardized residual under the
population model, and $\tilde x^{\ast}$, its features in whitened coordinates, so that $\Vert\tilde x^{\ast}\Vert^2$
is a squared Mahalanobis norm.

D1, Gaussian 30d: $y = x^\top\beta + \varepsilon$ with $x \sim N(0, I_{30})$, $\varepsilon \sim N(0, 1)$ and a
signal-to-noise ratio of 10. D2, Abalone: least squares on the seven measurements and two sex indicators, with
centered features and target. D3, two moons RBF 16d: logistic model on 16 random Fourier features of the two
moons, with their geometric labels, fitted to the 5000-point pool the coalitions are drawn from.
D4, Skin/NonSkin: logistic model on the B, G and R values.
For the two classification data sets the values are computed on the IRLS linearization of the logistic
model, centered with the IRLS weights $\pi(1-\pi)$, which removes its constant column.

Let $A$ be the inverse Gram matrix of a random coalition of size $j$, $u = \tilde x^{{\ast}\top} A \tilde x^{\ast}$ and
$v = \Vert A\tilde x^{\ast}\Vert^2$. The reference is

$$\phi^{\mathcal D} = \frac1m \sum_{j=q-1}^{m-1} \mathbb E\left[\frac{v \thinspace (2 + u - e^{\ast 2})}{(1+u)^2}\right],$$

the term of Proposition 1 of Kwon et al. (2021) with the sizes below $q-1$ left out (they count as 0).
Each expectation is estimated from 1024 coalitions drawn with replacement from the population. $q$ is the
smallest integer such that Vershynin's deviation
$\delta_j = (\sqrt{p} + \sqrt{\log(2/\varepsilon_j)})/\sqrt{j}$, with constants $C = c = 1$ and
$\varepsilon_j = 2/(j\sqrt{m})$, is below 1 for all these sizes: $q = 67$ (D1), 31 (D2), 44 (D3) and 18 (D4).


## Layout

```
dshap/
  config.py                constants shared by the scripts: data sets, seeds, m, number of draws
  data.py                  the four data sets
  spectrum.py              smallest q, theoretical and empirical spectral envelopes
  bounds.py                KRZ, C-KRZ and JUDO
  reference.py             Monte Carlo reference
  addition.py              point-addition experiment
compute_scores.py          reference and bounds of every candidate, both spectra, and their run times
compute_large_j.py         per-size correlations up to j = 10000, D1
compute_point_addition.py  test score after adding the best or worst candidates
make_figures.py            results/ -> figures/
make_tables.py             results/ -> tables/
results/                   CSV files written by the compute scripts
figures/, tables/          figures and LaTeX tables of the paper
data/                      Abalone and Skin/NonSkin from UCI, see data/README.md
tests/                     checks of smallest_q and of the C-KRZ and JUDO bounds
```

## Results files

- `scores.csv`: one row per data set (`case`), seed, spectrum and candidate, with $e^{*2}$ (`e2`),
  $\Vert\tilde x^*\Vert^2$ (`r`), the reference and its Monte Carlo standard error (the same in both
  spectrum rows), and the lower and upper bounds of each method.
- `large_j.csv`: D1, Spearman correlation over the 200 candidates between `e2` or `r` (`target`)
  and the per-size reference or bound (`score`), for 61 sizes `j` from 66 to 10000.
- `point_addition.csv`: test score (−MSE for regression, accuracy for classification) for each data set,
  seed, repeat, ranking, direction and number `k` of added points. The rankings are `reference`,
  `krz_lower` and `judo_lower` (empirical spectrum), each with direction `best` or `worst` first, and
  `random`.
- `timings.csv`: seconds per data set, seed and step: the reference, each envelope, and each bound for each
  spectrum. In the table, the time of a bound includes its envelope.

## References

Y. Kwon, M. A. Rivas and J. Zou. Efficient computation and analysis of distributional Shapley values.
AISTATS 2021. [arXiv:2007.01357](https://arxiv.org/abs/2007.01357)

R. Vershynin. Introduction to the non-asymptotic analysis of random matrices. In *Compressed Sensing:
Theory and Applications*, Cambridge University Press, 2012. [arXiv:1011.3027](https://arxiv.org/abs/1011.3027)
