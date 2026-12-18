# Semi-supervised EM

Expectation Maximization (EM) is a classical algorithm for unsupervised learning (i.e., learning with hidden or latent variables). In this problem we will explore one of the ways in which EM algorithm can be adapted to the semi-supervised setting, where we have some labelled examples along with unlabelled examples.

In the standard unsupervised setting, we have $m \in \mathbb{N}$ unlabelled examples $\{x^{(1)}, \dots, x^{(m)}\}$. We wish to learn the parameters of $p(x, z; \theta)$ from the data, but $z^{(i)}$'s are not observed. The classical EM algorithm is designed for this very purpose, where we maximize the intractable $p(x; \theta)$ indirectly by iteratively performing the E-step and M-step, each time maximizing a tractable lower bound of $p(x; \theta)$. Our objective can be concretely written as:

$$
\ell_{\text{unsup}}(\theta) = \sum_{i=1}^{m} \log p(x^{(i)}; \theta) = \sum_{i=1}^{m} \log \sum_{z^{(i)}} p(x^{(i)}, z^{(i)}; \theta).
$$

Now, we will attempt to construct an extension of EM to the semi-supervised setting. Let us suppose we have an additional $\tilde{m} \in \mathbb{N}$ labelled examples $\{(\tilde{x}^{(1)}, \tilde{z}^{(1)}), \dots, (\tilde{x}^{(\tilde{m})}, \tilde{z}^{(\tilde{m})})\}$ where both $x$ and $z$ are observed. We want to simultaneously maximize the marginal likelihood of the parameters using the unlabelled examples, and full likelihood of the parameters using the labelled examples, by optimizing their weighted sum (with some hyperparameter $\alpha > 0$). More concretely, our semi-supervised objective $l_{\text{semi-sup}}(\theta)$ can be written as:

$$
\ell_{\text{sup}}(\theta) = \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta),
$$

$$
\ell_{\text{semi-sup}}(\theta) = \ell_{\text{unsup}}(\theta) + \alpha\ell_{\text{sup}}(\theta).
$$

We can derive the EM steps for the semi-supervised setting using the same approach and steps as before. You are strongly encouraged to show to yourself (no need to include in the write-up) that we end up with:

**E-step (semi-supervised):** For each $i \in \{1, \dots, m\}$, set

$$
Q_i^{(t)}(z^{(i)}) := p(z^{(i)} \mid x^{(i)}; \theta^{(t)})
$$

**M-step (semi-supervised):**

$$
\theta^{(t+1)} := \arg\max_{\theta} \left[ \sum_{i=1}^{m} \left( \sum_{z^{(i)}} Q_i^{(t)}(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i^{(t)}(z^{(i)})} \right) + \alpha \left( \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta) \right) \right]
$$

#### (a) Convergence. 
First we will show that this algorithm eventually converges. In order to prove this, it is sufficient to show that our semi-supervised objective $\ell_{\text{semi-sup}}(\theta)$ monotonically increases with each iteration of E and M step. Specifically, let $\theta^{(t)}$ be the parameters obtained at the end of $t$ EM-steps. Show that $\ell_{\text{semi-sup}}(\theta^{(t+1)}) \geq \ell_{\text{semi-sup}}(\theta^{(t)})$.

_Solution._

To prove that the semi-supervised EM algorithm increases the objective $\ell_{\text{semi-sup}}(\theta)$ at each iteration, we construct a tractable lower bound for $\ell_{\text{semi-sup}}(\theta)$ using Jensen's inequality.

For any set of probability distributions $Q_i(z^{(i)})$ satisfying $\sum_{z^{(i)}} Q_i(z^{(i)}) = 1$ and $Q_i(z^{(i)}) > 0$, consider the unsupervised log-likelihood $\ell_{\text{unsup}}(\theta)$:

$$
\begin{aligned}
\ell_{\text{unsup}}(\theta) &= \sum_{i=1}^{m} \log \sum_{z^{(i)}} p(x^{(i)}, z^{(i)}; \theta) \\
&= \sum_{i=1}^{m} \log \sum_{z^{(i)}} Q_i(z^{(i)}) \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} \\
&= \sum_{i=1}^{m} \log \mathbb{E}_{z^{(i)} \sim Q_i} \left[ \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} \right].
\end{aligned}
$$

Since $f(u) = \log(u)$ is a concave function, applying the Jensen's inequality, where $\log \mathbb{E}[X] \geq \mathbb{E}[\log X]$, yields:

$$
\ell_{\text{unsup}}(\theta) \geq \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})}.
$$

Adding $\alpha\ell_{\text{sup}}(\theta)$ to both sides, note that $\alpha\ell_{\text{sup}}(\theta)$ does not depend on $Q_i$, we obtain a lower bound for the semi-supervised objective:

$$
\ell_{\text{semi-sup}}(\theta) \geq \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta).
$$

We compare $l_{\text{semi-sup}}(\theta^{(t+1)})$ and $l_{\text{semi-sup}}(\theta^{(t)})$:

$$
\begin{aligned}
\ell_{\text{semi-sup}}(\theta^{(t+1)}) &= \ell_{\text{unsup}}(\theta^{(t+1)}) + \alpha\ell_{\text{sup}}(\theta^{(t+1)}) \\
&\geq \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i^{(t)}(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta^{(t+1)})}{Q_i^{(t)}(z^{(i)})} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta^{(t+1)}) \\
&\ge \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i^{(t)}(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta^{(t)})}{Q_i^{(t)}(z^{(i)})} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta^{(t)}) \\
&= \ell_{\text{unsup}}(\theta^{(t)}) + \alpha \ell_{\text{sup}}(\theta^{(t)}) \\
&= \ell_{\text{semi-sup}}(\theta^{(t)}).
\end{aligned}
$$

Thus, $\ell_{\text{semi-sup}}(\theta^{(t+1)}) \geq \ell_{\text{semi-sup}}(\theta^{(t)})$, proving that the objective monotonically increases at every iteration.

## Semi-supervised GMM 

Now we will revisit the Gaussian Mixture Model (GMM), to apply our semi-supervised EM algorithm. Let us consider a scenario where data is generated from $k \in \mathbb{N}$ Gaussian distributions, with unknown means $\mu_j \in \mathbb{R}^d$ and covariances $\Sigma_j \in \mathbb{S}_{+}^d$ where $j \in \{1, \dots, k\}$. We have $m$ data points $x^{(i)} \in \mathbb{R}^d$, $i \in \{1, \dots, m\}$, and each data point has a corresponding latent (hidden/unknown) variable $z^{(i)} \in \{1, \dots, k\}$ indicating which distribution $x^{(i)}$ belongs to. Specifically, $z^{(i)} \sim \text{Multinomial}(\phi)$, such that $\sum_{j=1}^k \phi_j = 1$ and $\phi_j \ge 0$ for all $j$, and $x^{(i)} \mid z^{(i)} \sim \mathcal{N}(\mu_{z^{(i)}}, \Sigma_{z^{(i)}})$ i.i.d. So, $\mu, \Sigma$, and $\phi$ are the model parameters.

We also have an additional $\tilde{m}$ data points $\tilde{x}^{(i)} \in \mathbb{R}^d$, $i \in \{1, \dots, \tilde{m}\}$, and an associated observed variable $\tilde{z}^{(i)} \in \{1, \dots, k\}$ indicating the distribution $\tilde{x}^{(i)}$ belongs to. Note that $\tilde{z}^{(i)}$ are known constants (in contrast to $z^{(i)}$ which are unknown random variables). As before, we assume $\tilde{x}^{(i)} \mid \tilde{z}^{(i)} \sim \mathcal{N}(\mu_{\tilde{z}^{(i)}}, \Sigma_{\tilde{z}^{(i)}})$ i.i.d.

#### Semi-supervised E-Step. 
Clearly state which are all the latent variables that need to be re-estimated in the E-step. Derive the E-step to re-estimate all the stated latent variables. Your final E-step expression must only involve $x, z, \mu, \Sigma, \phi$ and universal constants.

_Solution._

Latent variables to be re-estimated: in the semi-supervised GMM setting, we have $m$ unlabelled examples $(x^{(i)}, z^{(i)})$ and $\tilde{m}$ labelled examples $(\tilde{x}^{(i)}, \tilde{z}^{(i)})$.

- The labels $\tilde{z}^{(i)}$ ($i = 1, \dots, \tilde{m}$) are observed (known constants), so they do not need to be re-estimated.
- The only latent variables that need to be re-estimated in the E-step are $z^{(i)}$ for $i \in \{1, \dots, m\}$ (corresponding to the unlabelled data points).

Derivation of the E-step: at iteration $t$ with current parameters $\theta^{(t)} = (\phi^{(t)}, \mu^{(t)}, \Sigma^{(t)})$, let $w_j^{(i)} = Q_i^{(t)}(z^{(i)} = j)$ denote the posterior probability that unlabelled point $x^{(i)}$ belongs to cluster $j \in \{1, \dots, k\}$.

Applying Bayes' theorem:

$$
\begin{aligned}
w_j^{(i)} &= Q_i^{(t)}(z^{(i)} = j) \\
&= p(z^{(i)} = j \mid x^{(i)}; \phi, \mu, \Sigma) \\
&= \frac{p(x^{(i)} \mid z^{(i)} = j; \mu, \Sigma) \, p(z^{(i)} = j; \phi)}{p(x^{(i)}; \phi, \mu, \Sigma)} \\
&= \frac{p(x^{(i)} \mid z^{(i)} = j; \mu, \Sigma) \, p(z^{(i)} = j; \phi)}{\sum_{l=1}^{k} p(x^{(i)} \mid z^{(i)} = l; \mu, \Sigma) \, p(z^{(i)} = l; \phi)},
\end{aligned}
$$

_where $\phi, \mu, \Sigma$ are evaluated at the current iteration $\phi^{(t)}, \mu^{(t)}, \Sigma^{(t)}$._

Under the GMM specification, the prior distribution $p(z^{(i)} = j; \phi) = \phi_j$ and

  $$
  p(x^{(i)} \mid z^{(i)} = j; \mu, \Sigma) = \frac{1}{(2\pi)^{d/2} \vert{}\Sigma_j\vert{}^{1/2}} \exp\left( -\frac{1}{2} (x^{(i)} - \mu_j)^T \Sigma_j^{-1} (x^{(i)} - \mu_j) \right).
  $$

Substituting these into Bayes' rule:

$$
w_j^{(i)} = \frac{\frac{1}{(2\pi)^{d/2}\vert{}\Sigma_j\vert{}^{1/2}} \exp\left( -\frac{1}{2} (x^{(i)} - \mu_j)^T \Sigma_j^{-1} (x^{(i)} - \mu_j) \right) \phi_j}{\sum_{l=1}^{k} \frac{1}{(2\pi)^{d/2}\vert{}\Sigma_l\vert{}^{1/2}} \exp\left( -\frac{1}{2} (x^{(i)} - \mu_l)^T \Sigma_l^{-1} (x^{(i)} - \mu_l) \right) \phi_l}.
$$


#### Semi-supervised M-Step. 
Clearly state which are all the parameters that need to be re-estimated in the M-step. Derive the M-step to re-estimate all the stated parameters. Specifically, derive closed form expressions for the parameter update rules for $\mu^{(t+1)}, \Sigma^{(t+1)}$ and $\phi^{(t+1)}$ based on the semi-supervised objective.

_Solution._

Parameters to be re-estimated: the GMM model parameters that need to be updated in the M-step are:

* Mixing coefficients: $\phi = (\phi_1, \dots, \phi_k)$ with $\phi_j \ge 0$ and $\sum_{j=1}^k \phi_j = 1$.
* Cluster means: $\mu_1, \dots, \mu_k \in \mathbb{R}^d$.
* Cluster covariance matrices: $\Sigma_1, \dots, \Sigma_k \in \mathbb{S}_{+}^d$.

Expanding the M-step objective: let $\mathcal{J}(\phi, \mu, \Sigma)$ be the objective to maximize in the M-step:

$$
\mathcal{J}(\phi, \mu, \Sigma) = \underbrace{\sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} \log \frac{p(x^{(i)}, z^{(i)} = j; \phi, \mu, \Sigma)}{w_j^{(i)}}}_{\mathcal{J}_{\text{unsup}}} + \alpha \underbrace{\sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \phi, \mu, \Sigma)}_{\mathcal{J}_{\text{sup}}}.
$$

Expanding the joint likelihood $p(x, z=j; \phi, \mu, \Sigma) = p(x \mid z=j; \mu, \Sigma) p(z=j; \phi)$ and dropping terms constant with respect to $\phi, \mu, \Sigma$:

$$
\begin{aligned}
\log p(x^{(i)}, z^{(i)}=j) &= \log \phi_j - \frac{1}{2} \log \vert{}\Sigma_j\vert{} - \frac{1}{2}(x^{(i)} - \mu_j)^T \Sigma_j^{-1}(x^{(i)} - \mu_j) + \text{const}, \\
\log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}) &= \sum_{j=1}^{k} \mathbf{1}\{\tilde{z}^{(i)} = j\} \left[ \log \phi_j - \frac{1}{2} \log \vert{}\Sigma_j\vert{} - \frac{1}{2}(\tilde{x}^{(i)} - \mu_j)^T \Sigma_j^{-1}(\tilde{x}^{(i)} - \mu_j) \right] + \text{const}.
\end{aligned}
$$

**Update for $\phi_j^{(t+1)}$:** keeping only the terms that depend on $\phi$, we maximize subject to the equality constraint $\sum_{l=1}^k \phi_l = 1$ using Lagrange multipliers. The Lagrangian is:

$$
\mathcal{L}(\phi, \beta) = \sum_{i=1}^{m} \sum_{l=1}^{k} w_l^{(i)} \log \phi_l + \alpha \sum_{i=1}^{\tilde{m}} \sum_{l=1}^{k} \mathbf{1}\{\tilde{z}^{(i)} = l\} \log \phi_l + \beta \left( \sum_{l=1}^{k} \phi_l - 1 \right).
$$

Taking the partial derivative with respect to $\phi_j$ and setting it to $0$:

$$
\frac{\partial \mathcal{L}}{\partial \phi_j} = \sum_{i=1}^{m} \frac{w_j^{(i)}}{\phi_j} + \alpha \sum_{i=1}^{\tilde{m}} \frac{\mathbf{1}\{\tilde{z}^{(i)} = j\}}{\phi_j} + \beta = 0.
$$

This implies that

$$
\phi_j = \frac{\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}}{-\beta}.
$$

To find $\beta$, sum over $j = 1, \dots, k$ and use $\sum_{j=1}^k \phi_j = 1$, $\sum_{j=1}^k w_j^{(i)} = 1$, and $\sum_{j=1}^k \mathbf{1}\{\tilde{z}^{(i)} = j\} = 1$:

$$
\sum_{j=1}^{k} \phi_j = \frac{\sum_{i=1}^{m} 1 + \alpha \sum_{i=1}^{\tilde{m}} 1}{-\beta} = \frac{m + \alpha \tilde{m}}{-\beta} = 1 \implies -\beta = m + \alpha \tilde{m}.
$$

Substituting $-\beta$ back gives the closed-form update:

$$
\phi_j^{(t+1)} = \frac{\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}}{m + \alpha \tilde{m}}.
$$

**Update for $\mu_j^{(t+1)}$:** taking the gradient of $\mathcal{J}$ with respect to $\mu_j$:

$$
\nabla_{\mu_j} \mathcal{J} = \sum_{i=1}^{m} w_j^{(i)} \Sigma_j^{-1} (x^{(i)} - \mu_j) + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} \Sigma_j^{-1} (\tilde{x}^{(i)} - \mu_j).
$$

Setting $\nabla_{\mu_j} \mathcal{J} = 0$ and left-multiplying by $\Sigma_j$ (since $\Sigma_j \in \mathbb{S}_{+}^d$ is invertible):

$$
\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j) + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} (\tilde{x}^{(i)} - \mu_j) = 0.
$$

Collecting terms involving $\mu_j$:

$$
\mu_j \left( \sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} \right) = \sum_{i=1}^{m} w_j^{(i)} x^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} \tilde{x}^{(i)}.
$$

Solving for $\mu_j$ gives the closed-form update:

$$
\mu_j^{(t+1)} = \frac{\sum_{i=1}^{m} w_j^{(i)} x^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} \tilde{x}^{(i)}}{\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}}.
$$

**Update for $\Sigma_j^{(t+1)}$:** to simplify the matrix calculus, let $S_j = \Sigma_j^{-1}$ be a symmetric positive definite matrix and use the standard matrix derivative identities:

- $\nabla_S \log |S| = S^{-1}$;
- $\nabla_S (v^T S v) = v v^T$, for any vector $v \in \mathbb{R}^d$ independent of $S$.

Rewriting the terms of $\mathcal{J}$ that depend on $\Sigma_j$ in terms of $S_j = \Sigma_j^{-1}$:

$$\mathcal{J}(S_j) = \frac{1}{2}\left(\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}\right)\log|S_j| - \frac{1}{2}\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j)^T S_j (x^{(i)} - \mu_j) - \frac{\alpha}{2}\sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} (\tilde{x}^{(i)} - \mu_j)^T S_j (\tilde{x}^{(i)} - \mu_j).$$

Taking the gradient with respect to $S_j$ and setting it to $0$:

$$\nabla_{S_j} \mathcal{J}(S_j) = \frac{1}{2}\left(\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}\right) S_j^{-1} - \frac{1}{2}\left(\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j)(x^{(i)} - \mu_j)^T + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} (\tilde{x}^{(i)} - \mu_j)(\tilde{x}^{(i)} - \mu_j)^T\right) = 0.$$

Substituting $S_j^{-1} = \Sigma_j$ and using $\mu_j = \mu_j^{(t+1)}$ derived above yields the closed-form update:

$$\Sigma_j^{(t+1)} = \frac{\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j^{(t+1)})(x^{(i)} - \mu_j^{(t+1)})^T + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\} (\tilde{x}^{(i)} - \mu_j^{(t+1)})(\tilde{x}^{(i)} - \mu_j^{(t+1)})^T}{\sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}\{\tilde{z}^{(i)} = j\}}.$$
