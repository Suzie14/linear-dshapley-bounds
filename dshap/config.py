"""Settings shared by all experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
FIGURES_DIR = ROOT / 'figures'
TABLES_DIR = ROOT / 'tables'

CASES = ('gaussian30', 'abalone', 'moons_rbf16', 'skin')
IMAGE_CASES = ('cifar10', 'mnist')
ENGLISH_CASES = CASES + IMAGE_CASES
LABELS = {
    'gaussian30': 'D1 : gaussienne 30d',
    'abalone': 'D2 : abalone',
    'moons_rbf16': 'D3 : two moons rbf 16d',
    'skin': 'D4 : skin/nonskin',
}
REGRESSION = ('gaussian30', 'abalone')
CLASSIFICATION = ('moons_rbf16', 'skin')

# Dimension p of the whitened design, which has no constant column (see dshap/data.py).
DIMENSION = {'gaussian30': 30, 'abalone': 9, 'moons_rbf16': 16, 'skin': 3, 'cifar10': 32, 'mnist': 32}

SEEDS = range(10)
N_CANDIDATES = 200  # points valued per data set and seed
M = 200             # training set size m; coalitions have size j <= m - 1

METHODS = {'krz': 'KRZ', 'ckrz': 'C-KRZ', 'judo': 'JUDO'}
COLORS = {'reference': 'black', 'krz': '#c94e45', 'ckrz': '#4b9668', 'judo': '#2879b9', 'random': '#7f7f7f'}
BOUND_COLUMNS = tuple(f'{method}_{side}' for method in METHODS for side in ('lower', 'upper'))
SPECTRA = ('theoretical', 'empirical')

REFERENCE_DRAWS = 1024  # coalitions per size for the Monte Carlo reference
EXTREMA_DRAWS = 128     # coalitions per size for the empirical spectrum
BATCH_SIZE = 128        # coalitions drawn at once; it also fixes the order of the random draws

# Random streams of the experiments: for seed s, default_rng(offset + s). The data sets have their
# own streams, in dshap/data.py.
REFERENCE_SEED = 810_000
EXTREMA_SEED = 1_210_000
ADDITION_SEED = 40_000
LARGE_J_REFERENCE_SEED = 3_010_000
LARGE_J_EXTREMA_SEED = 3_110_000

RIDGE_REMAINDER_QS = (2, 10, 20, 30, 40, 50, 67, 100)
RIDGE_METRIC_QS = (10, 67)
RIDGE_MAX_GAMMA = 10.
