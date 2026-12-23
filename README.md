# Semi-Supervised Learning with Gaussian Mixture Models

> Expectation-Maximization for GMMs, derived from first principles and implemented from scratch in NumPy

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Table of Contents

- [Motivation](#motivation)
- [Method](#method)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Results](#results)
- [Testing](#testing)
- [License](#license)

## Motivation

In many real-world domains, particularly, healthcare, raw data is abundant but labels are really expensive to obtain. Training a purely supervised model on a handful of labeled examples is easi to become overfitted, while a purely unsupervised model ignores the valuable information those labels carry.

This project shows how semi-supervised bridges those gaps, including a Gaussian Mixture Model is fitted on all data, with a small labeled subset anchoring the mixture components. On the provided dataset (980 unlabeled + 20 labeled points), it converges faster, is insensitive to random initialization, and produces more meaningful clusters than its unsupervised counterpart.

## Method

Given $m$ unlabeled examples $\{x^{(i)}\}$ and $\tilde{m}$ labeled examples $\{(\tilde{x}^{(i)}, \tilde{z}^{(i)})\}$, we maximize the weighted objective

$$
\ell_{\text{semi-sup}}(\theta) = \underbrace{\sum_{i=1}^{m} \log \sum_{z^{(i)}} p(x^{(i)}, z^{(i)}; \theta)}_{\ell_{\text{unsup}}(\theta)} + \alpha \underbrace{\sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta)}_{\ell_{\text{sup}}(\theta)},
$$

where $\alpha > 0$ controls the weight of the labeled data.

In the Expectation-Maximization (EM) algorithm:

- **E-step:** compute the responsibilities $w_j^{(i)} = p(z^{(i)} = j \mid x^{(i)}; \theta)$ for the unlabeled examples.
- **M-step:** update $\phi$, $\mu$ and $\Sigma$ in closed form, treating each labeled example as a hard assignment with weight $\alpha$.

The full derivation, including the proof of monotonic convergence and the closed-form M-step updates, is available in the technical note [Semi-Supervised Expectation-Maximization for Gaussian Mixture Models](docs/semi-supervised-em-gmm.pdf) ([Markdown source](docs/semi-supervised-em-gmm.md)). To rebuild the PDF:

```bash
pandoc docs/semi-supervised-em-gmm.md -o docs/semi-supervised-em-gmm.pdf --pdf-engine=xelatex
```

> [!NOTE]
> The derivation assumes familiarity with Linear algebra, Multivariable calculus, and Probability & Statistics.

## Project structure

```text
GMM-Semi-Supervised-Learning/
├── data/                    # 2D datasets (label -1 = unlabeled)
│   ├── ds4_train.csv
│   ├── ds4_valid.csv
│   └── ds4_test.csv
├── docs/                    # Technical note: derivation & proofs (Markdown + PDF)
├── results/                 # Generated figures
├── src/
│   ├── gmm_ssl/             # Core library
│   │   ├── data.py          #   dataset loading & splitting
│   │   ├── em.py            #   unsupervised and semi-supervised EM
│   │   └── plotting.py      #   visualization
│   └── main.py              # Experiment entry point (CLI)
├── tests/                   # Unit tests (pytest)
└── pyproject.toml           # Package metadata & tool configuration
```

## Getting started

Clone the repository:

```bash
git clone https://github.com/LeatuyrBertyk/GMM-Semi-Supervised-Learning.git
cd GMM-Semi-Supervised-Learning
```

All packaging metadata and dependencies are managed solely in [`pyproject.toml`](pyproject.toml). Core modules require **Python 3.10+** (`numpy` and `matplotlib`).

Set up a local environment with **one** of the following:

<details open>
<summary><b>pip / venv (Recommended)</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[dev]"           # Use `pip install -e .` for runtime only
```

</details>

<details>
<summary><b>uv</b></summary>

```bash
uv venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

</details>

<details>
<summary><b>Conda</b></summary>

```bash
conda create -n gmm-semi-supervised-learning python=3.11 -y
conda activate gmm-semi-supervised-learning
pip install -e ".[dev]"
```

</details>

## Dataset details

Use the command below to check the number of labeled and unlabeled examples in the dataset:

```bash
python data/info.py
```

The output:

| **Type of examples** | **Quantity** |
|:---|:---:|
| **Total** | 1000 |
| **Labeled** | 20 |
| **Unlabeled** | 980 |

This result means that only 2% of the dataset (20 samples) is labeled, while the vast majority - 98% (980 samples) - remains unlabeled.

## Usage

Run the experiment with default settings:

```bash
python src/main.py
```

This runs both algorithms over several random initializations, prints a summary table, and saves the figures to `results/`. All options:

| Option         | Default                | Description                                    |
| -------------- | ---------------------- | ---------------------------------------------- |
| `--data`       | `data/ds4_train.csv`   | Training CSV file                              |
| `--output-dir` | `results/`             | Where figures are saved                        |
| `--trials`     | `3`                    | Number of random initializations               |
| `--seed`       | `36`                   | Random seed                                    |
| `--alpha`      | `20.0`                 | Weight of labeled examples                     |
| `--eps`        | `1e-3`                 | Convergence threshold on the objective         |
| `--max-iter`   | `1000`                 | Maximum number of EM iterations                |

The core library can also be used directly:

```python
import numpy as np
from gmm_ssl import init_params, run_semi_supervised_em

phi, mu, sigma = init_params(x_unlabeled, k=4, rng=np.random.default_rng(0))
result = run_semi_supervised_em(x_unlabeled, x_labeled, z_labeled, phi, mu, sigma, alpha=20.0)
print(result.labels, result.n_iter)
```

## Results

Output of `python src/main.py`:

| Method          | Trial | Iterations | Final objective |
| --------------- | :---: | :--------: | --------------: |
| Unsupervised    |   0   |    101     |        −1801.76 |
| Semi-supervised |   0   |     22     |        −2344.61 |
| Unsupervised    |   1   |    109     |        −1801.74 |
| Semi-supervised |   1   |     23     |        −2344.61 |
| Unsupervised    |   2   |     94     |        −1801.74 |
| Semi-supervised |   2   |     24     |        −2344.61 |

> The two objectives are not directly comparable: the semi-supervised one includes the extra term $\alpha\,\ell_{\text{sup}}$.

| Trial | Unsupervised EM | Semi-supervised EM |
| :---: | :---: | :---: |
| 0 | ![Unsupervised, trial 0](results/unsupervised_0.png) | ![Semi-supervised, trial 0](results/semi_supervised_0.png) |
| 1 | ![Unsupervised, trial 1](results/unsupervised_1.png) | ![Semi-supervised, trial 1](results/semi_supervised_1.png) |
| 2 | ![Unsupervised, trial 2](results/unsupervised_2.png) | ![Semi-supervised, trial 2](results/semi_supervised_2.png) |

### Key observations

1. **Faster convergence.** Semi-supervised EM converges in roughly 4-5 times fewer iterations (approximate 23 vs. approximate 100).
2. **Stability.** Unsupervised EM ends up with different cluster assignments depending on the random initialization. Semi-supervised EM reaches the same solution every time, because the labeled examples anchor each component.
3. **Better clusters.** Semi-supervised EM recovers the true structure of the data: three compact, low-variance Gaussians plus one broad, high-variance Gaussian. Unsupervised EM splits the data into four Gaussians of varying spread that do not match this structure.

## Testing

```bash
pip install -e ".[dev]"
pytest          # unit tests
ruff check .    # linting
```

The tests check the Gaussian log-density against its closed form, that the EM objective never decreases, and that semi-supervised EM recovers ground-truth labels on synthetic data. They run automatically on every push via [GitHub Actions](.github/workflows/ci.yml).

## License

This project is licensed under the [MIT License](LICENSE).
