# Data

The two real data sets, as downloaded from the UCI Machine Learning Repository (unmodified zip files).
They are read directly from the zips by `dshap/data.py`. The two synthetic data sets (Gaussian 30d,
Two moons RBF 16d) are generated there and need no file.

| file | source | sha256 |
|---|---|---|
| `abalone.zip` | https://archive.ics.uci.edu/static/public/1/abalone.zip | `755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4` |
| `skin.zip` | https://archive.ics.uci.edu/static/public/229/skin%2Bsegmentation.zip | `8556117952ed3f23231e8bb10ef5dec037f30f632c71aaf0b5fa16e6493002e7` |

Both are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite:

- Nash, W., Sellers, T., Talbot, S., Cawthorn, A. and Ford, W. (1994). Abalone. UCI Machine Learning
  Repository. https://doi.org/10.24432/C55C7W
- Bhatt, R. and Dhall, A. (2009). Skin Segmentation. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5T30C

## How they are used

**Abalone** (`abalone.data`, 4177 rows, regression). Features: the seven physical measurements (length,
diameter, height, whole, shucked, viscera and shell weights) and two sex indicators, male and female
(infants are the baseline). Target: the number of rings. All nine features are standardized and the
target is centered, so the least-squares model has no constant.

**Skin/NonSkin** (`Skin_NonSkin.txt`, 245057 rows, classification). Features: the B, G and R values of a
pixel. Label: 1 = skin (50859 rows), 0 = non-skin (coded 2 in the file). The features are standardized and
a logistic regression with a constant column is fitted to all rows. The values are computed on its IRLS
linearization, centered with the IRLS weights, which has no constant column.

To check a download: `shasum -a 256 data/*.zip`.
