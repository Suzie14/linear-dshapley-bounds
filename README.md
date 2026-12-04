# Bounds on distributional Shapley values

Code for the experiments of the French EGC article and its English version,
*Distributional Shapley Values for Linear Predictive Models: Tighter Bounds for Efficient Attribution*.
The French figures use D1–D4. The English figures also use D5 (CIFAR-10) and D6 (MNIST) and include
a ridge regularization study on D1. Three bounds on the distributional Shapley value of a data point
are compared with a Monte Carlo reference $\phi^{\mathcal D}$.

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

The figure files are under [`figures/fr/`](figures/fr/) and [`figures/en/`](figures/en/).
The French tables are `tabularx` bodies for a LaTeX `table` environment.

| figure / output | content | data | code |
|---|---|---|---|
| 1 · `large_j_correlations.pdf` | D1 correlations of the per-size bounds with $e^{*2}$ and $\Vert\tilde x^*\Vert^2$, up to coalitions of size 10000 | `results/large_j.csv` | `compute_large_j.py`, `make_figures.plot_large_j` |
| 2 · `point_addition.pdf` | test score after adding to 100 training points the best or worst candidates, ranked by the reference or by the KRZ and JUDO lower bounds (empirical spectrum) | `results/point_addition.csv` | `compute_point_addition.py`, `make_figures.plot_point_addition` |
| 3 · `bounds_by_rank.pdf` | D1 bounds and reference, candidates sorted by the reference, both spectra | `results/scores.csv` | `compute_scores.py`, `make_figures.plot_bounds_by_rank` |
| 4 · `bound_widths.pdf` | median width and 95% bootstrap confidence intervals for both spectra | `results/scores.csv` | `compute_scores.py`, `make_figures.plot_bound_widths` |
| 5 · `figures/en/ridge_panels_3/` | D1 ridge correction, Spearman correlation and coverage, with a shared legend | `results/ridge/` | `compute_ridge.py`, `ridge_figure.py` |
| `tables/correlations.tex` | Spearman correlations of the bounds (theoretical spectrum) with the reference and with its two terms | `results/scores.csv` | `compute_scores.py`, `make_tables.correlation_table` |
| `tables/computation_times.tex` | computation times of the reference and the bounds | `results/timings.csv` | `compute_scores.py`, `make_tables.timing_table` |

The error bars of Figure 4 are 95% percentile cluster-bootstrap confidence intervals
of the median width, with 10,000 replicates (seed 42). Each replicate draws the 10 seeds with
replacement, keeps all 200 candidates of each drawn seed, and recomputes the median pooled over those
candidate blocks (not the median of the per-seed medians). All methods and spectra of a data set share
the same seed draws. The endpoints are the 2.5th and 97.5th percentiles of the replicated medians; as a
percentile interval need not contain the observed median, the error bars are drawn from endpoint to
endpoint. With only ten seeds the intervals are approximate, and no model or spectral envelope is refitted.
The medians and endpoints are written to `results/bound_widths_bootstrap.csv`.

## Setup

Python 3.11 or later, and git:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Redrawing the figures and tables

Run from the repository root. The included CSV files in `results/` supply both editions.

```bash
python make_figures.py           # both editions
python make_figures.py --lang fr # French figures only
python make_figures.py --lang en # English figures only
```

For English Figure 5, use `legend.pdf` above `h.pdf`, `spearman.pdf` and `coverage.pdf` in that order.

```bash
python make_tables.py            # French tables
```

## Recomputing the results

Run the scripts from the root of the repository. The point-addition experiment uses the scores computed
in the first step.

```bash
python compute_scores.py
python compute_large_j.py
python compute_point_addition.py
python compute_ridge.py
python make_figures.py
```

The included ResNet18/PCA features let the six-dataset experiments run with the standard requirements.
To rebuild the features from the original images, install PyTorch and torchvision and run
`python extract_image_features.py`. See [the data notes](data/README.md) for provenance.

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
D5, CIFAR-10, and D6, MNIST: binary classification on the first 32 principal components of ImageNet
ResNet18 features. The official training split supplies the candidates and coalition pool. The official
test split scores the point-addition models.
For classification, the values come from the IRLS linearization of a logistic model, centered with
weights $\pi(1-\pi)$ to remove its constant column. The population fit used for the supplied results
sets scikit-learn's `C=2`. Point-addition refits use `C=inf`.

Let $A$ be the inverse Gram matrix of a random coalition of size $j$, $u = \tilde x^{{\ast}\top} A \tilde x^{\ast}$ and
$v = \Vert A\tilde x^{\ast}\Vert^2$. The reference is

$$\phi^{\mathcal D} = \frac1m \sum_{j=q-1}^{m-1} \mathbb E\left[\frac{v \thinspace (2 + u - e^{\ast 2})}{(1+u)^2}\right],$$

the term of Proposition 1 of Kwon et al. (2021) with the sizes below $q-1$ left out (they count as 0).
Each expectation is estimated from 1024 coalitions drawn with replacement from the population. $q$ is the
smallest integer such that Vershynin's deviation
$\delta_j = (\sqrt{p} + \sqrt{\log(2/\varepsilon_j)})/\sqrt{j}$, with constants $C = c = 1$ and
$\varepsilon_j = 2/(j\sqrt{m})$, is below 1 for all these sizes. This gives
$q = 67, 31, 44, 18, 70, 70$ for D1–D6.

For Figure 5, the ridge shift is $\gamma I$ in the Gaussian Gram matrix. The study uses the same
200 candidates per seed and draws 1,024 reference coalitions and 128 spectral coalitions per size.
The middle and right panels compare KRZ and JUDO with the full ridge reference at $q=10$ and $q=67$.
The vertical line marks the minimum mean test MSE on the dense grid, with ridge fitted on all
200 candidates of each seed and evaluated on 4,000 independent test points per seed.

## Layout

```
dshap/
  config.py                constants shared by the scripts: data sets, seeds, m, number of draws
  data.py                  all six data sets
  spectrum.py              smallest q, theoretical and empirical spectral envelopes
  bounds.py                KRZ, C-KRZ and JUDO
  reference.py             Monte Carlo reference
  addition.py              point-addition experiment
compute_scores.py          reference and bounds of every candidate, both spectra, and their run times
compute_large_j.py         per-size correlations up to j = 10000, D1
compute_point_addition.py  test score after adding the best or worst candidates
compute_ridge.py           Gaussian ridge experiment for English Figure 5
extract_image_features.py  optional regeneration of the D5/D6 features
make_figures.py            results/ -> figures/fr/ and figures/en/
ridge_figure.py            drawing code for the English ridge panels
make_tables.py             results/ -> tables/
results/                   CSV files written by the compute scripts
figures/fr/, figures/en/   PDF figures for each paper
tables/                    French LaTeX tables
data/                      UCI data and precomputed image features, see data/README.md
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
- `ridge/`: `remainder.csv` has the mean correction for each $q$ and $\gamma$ shown in the left panel.
  `metrics.csv` has Spearman correlations of the lower bounds and coverage of the full reference.
  `test_mse.csv` supplies the grid used to place the vertical line.

## References

Y. Kwon, M. A. Rivas and J. Zou. Efficient computation and analysis of distributional Shapley values.
AISTATS 2021. [arXiv:2007.01357](https://arxiv.org/abs/2007.01357)

R. Vershynin. Introduction to the non-asymptotic analysis of random matrices. In *Compressed Sensing:
Theory and Applications*, Cambridge University Press, 2012. [arXiv:1011.3027](https://arxiv.org/abs/1011.3027)
