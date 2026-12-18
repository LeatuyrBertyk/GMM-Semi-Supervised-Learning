# GMM-Semi-Supervised

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-visualization-11557C?logo=matplotlib&logoColor=white)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Mathematical foundations, Python code implementation of Expectation Maximization (EM) algorithm in Gaussian Mixture Models (GMM), and comparison with other approaches, includes supervised and unsupervised approach (consists of $k$-means and GMM).
 
---

## Real-world problem

In the real world, data is very rare and image labelling is a hard work, especially in health-care related fields. It turns out to semi-supervised learning definition. When we only have a small labelled dataset while almost examples are latent or hidden, will we design a model with purely supervised learning on a small labeled dataset or other naive unsupervised approach? The answer is no, and this project will demonstrate the strength of GMMs in semi-supervised learning, by using EM algorithm as the backbone. Then I will show the benchmarks for the explicit comparisons.

## Mathematical foundations of EM algorithm in GMM

See [docs/main.md](docs/main.md) for raw Markdown code and [docs/main.pdf](docs/main.pdf) for PDF preview.

> **Note:** to understand deeply about the mathematical concepts, you should prepare some fundamental knowledge about Linear algebra, Multi-variable calculus, Probability and Statistics.

## Explicit Python implementation

See [src/](src/) for details.

## Run

1. Create Conda environment and install required dependencies:
  
   ```bash
   conda env create -f environment.yml -n <your_env_name>
   ```

2. Activate environment:

   ```bash
   conda activate <your_env_name>
   ```

3. Run Python source code:

   ```bash
   python src/main.py
   ```

   The results will be shown directly on your terminal, and the generated images will be placed in `src/output/`.

4. De-activate environment:

   ```bash
   conda deactivate
   ```

> **Note:** Substitute `<your_env_name>` with the name you want, bur it should be meaning, i.e., `ml-env`.

## Results

![](src/output/p04_pred_0.png)

![](src/output/p04_pred_1.png)

![](src/output/p04_pred_2.png)

![](src/output/p04_pred_ss_0.png)

![](src/output/p04_pred_ss_1.png)

![](src/output/p04_pred_ss_2.png)

## Comments and Remarks

Semi-supervised EM takes much less iterations to converge than unsupervised EM. Nearly $50$ iterations for semi-supervised EM and more than $1000$ for unsupervised EM.

Semi-supervised EM are more stable than unsupervised EM. The assignments by unsupervised EM are random with different random initializations. But the assignments by semi-supervised EM are the same.

The overall quality of assignments by semi-supervised EM are higher than unsupervised EM. In the pictures of semi-supervised EM, there are three nearly the same low-variance Gaussian distributions, and a high-variance Gaussian distribution. Meanwhile, in the pictures o unsupervised Em, there are four Gaussian distributions which variances are different.

---

## License

This project is licensed under the [MIT License](LICENSE).
