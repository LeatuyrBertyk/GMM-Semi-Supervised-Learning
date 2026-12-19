---
title: "Semi-Supervised Expectation-Maximization for Gaussian Mixture Models"
author: "Leatuyr Bertyk"
date: "December 2026"
abstract: |
  The Expectation-Maximization (EM) algorithm is the classical tool for maximum-likelihood estimation in models with latent variables. This note extends EM to the semi-supervised setting, in which a small set of labeled examples is available alongside a large set of unlabeled ones. We first prove that the resulting algorithm monotonically increases a weighted semi-supervised objective. We then specialize it to Gaussian Mixture Models and derive closed-form expressions for the E-step and for the M-step updates of the mixing coefficients, means, and covariances.
geometry: margin=2.5cm
fontsize: 11pt
numbersections: true
colorlinks: true
header-includes:
  - \usepackage{amsmath, amssymb}
---

# Problem setting {#sec-problem-setting}

## Unsupervised objective {#sec-unsupervised-objective}

In the standard unsupervised setting, we observe $m \in \mathbb{N}$ unlabeled examples $\{x^{(1)}, \dots, x^{(m)}\}$ and wish to learn the parameters $\theta$ of a joint model $p(x, z; \theta)$, where the latent variables $z^{(i)}$ are not observed. The objective is the marginal log-likelihood

$$
\ell_{\text{unsup}}(\theta) = \sum_{i=1}^{m} \log p(x^{(i)}; \theta) = \sum_{i=1}^{m} \log \sum_{z^{(i)}} p(x^{(i)}, z^{(i)}; \theta). \tag{1}
$$

Direct maximization of (1) is generally intractable. EM instead alternates between an E-step and an M-step, each of which maximizes a tractable lower bound of (1).

## Semi-supervised objective {#sec-semi-supervised-objective}

Suppose that, in addition, we observe $\tilde{m} \in \mathbb{N}$ labeled examples $\{(\tilde{x}^{(1)}, \tilde{z}^{(1)}), \dots, (\tilde{x}^{(\tilde{m})}, \tilde{z}^{(\tilde{m})})\}$, for which both $x$ and $z$ are known. The full log-likelihood of the labeled examples is

$$
\ell_{\text{sup}}(\theta) = \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta). \tag{2}
$$

**Definition 1** (Semi-supervised objective). For a hyperparameter $\alpha > 0$, the semi-supervised objective is the weighted sum

$$
\ell_{\text{semi-sup}}(\theta) = \ell_{\text{unsup}}(\theta) + \alpha\, \ell_{\text{sup}}(\theta). \tag{3}
$$

The hyperparameter $\alpha$ controls the relative weight of the labeled examples.

## Semi-supervised EM Algorithm {#sec-semi-supervised-em}

Starting from an initial estimate $\theta^{(0)}$, the algorithm repeats the following two steps for $t = 0, 1, 2, \dots$ until convergence.

**E-step.** For each $i \in \{1, \dots, m\}$, set

$$
Q_i^{(t)}(z^{(i)}) := p(z^{(i)} \mid x^{(i)}; \theta^{(t)}). \tag{4}
$$

**M-step.** Set

$$
\theta^{(t+1)} := \arg\max_{\theta} \left[ \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i^{(t)}(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i^{(t)}(z^{(i)})} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta) \right]. \tag{5}
$$

Only the unlabeled examples carry latent variables, so the E-step is unchanged from classical EM; the labeled examples enter only through the M-step.

# Convergence {#sec-convergence}

**Theorem 1** (Monotonicity). Let $\theta^{(t)}$ denote the parameters after $t$ iterations of the semi-supervised EM algorithm. Then

$$
\ell_{\text{semi-sup}}(\theta^{(t+1)}) \geq \ell_{\text{semi-sup}}(\theta^{(t)}) \quad \text{for all } t \geq 0.
$$

Consequently, according to the Weierstrass principle, whenever $\ell_{\text{semi-sup}}$ is bounded above, the sequence $\big(\ell_{\text{semi-sup}}(\theta^{(t)})\big)_{t \geq 0}$ converges.

**Proof.** The strategy is to construct a lower bound of $\ell_{\text{semi-sup}}$ via Jensen's inequality, show that the E-step makes this bound tight at $\theta^{(t)}$, and observe that the M-step maximizes it.

*Step 1: Lower bound.* Let $Q_i$ be any probability distribution over $z^{(i)}$ with $Q_i(z^{(i)}) > 0$ and $\sum_{z^{(i)}} Q_i(z^{(i)}) = 1$. Rewriting (1) as an expectation,

$$
\ell_{\text{unsup}}(\theta) = \sum_{i=1}^{m} \log \sum_{z^{(i)}} Q_i(z^{(i)}) \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} = \sum_{i=1}^{m} \log \mathbb{E}_{z^{(i)} \sim Q_i} \left[ \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} \right].
$$

Since $\log$ is concave, Jensen's inequality $\log \mathbb{E}[X] \geq \mathbb{E}[\log X]$ gives

$$
\ell_{\text{unsup}}(\theta) \geq \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})}.
$$

The term $\alpha\, \ell_{\text{sup}}(\theta)$ does not depend on $Q_i$. Adding it to both sides yields, for every choice of $Q = (Q_1, \dots, Q_m)$,

$$
\ell_{\text{semi-sup}}(\theta) \geq \mathcal{F}(Q, \theta) := \sum_{i=1}^{m} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta). \tag{6}
$$

*Step 2: Tightness after the E-step.* With the choice (4), the ratio inside the logarithm becomes

$$
\frac{p(x^{(i)}, z^{(i)}; \theta^{(t)})}{p(z^{(i)} \mid x^{(i)}; \theta^{(t)})} = p(x^{(i)}; \theta^{(t)}),
$$

which is constant in $z^{(i)}$. Jensen's inequality therefore holds with equality, so

$$
\mathcal{F}(Q^{(t)}, \theta^{(t)}) = \ell_{\text{semi-sup}}(\theta^{(t)}). \tag{7}
$$

*Step 3: Monotonicity.* By definition (5), $\theta^{(t+1)}$ maximizes $\mathcal{F}(Q^{(t)}, \cdot)$. Combining (6), (5), and (7),

$$
\begin{aligned}
\ell_{\text{semi-sup}}(\theta^{(t+1)})
&\geq \mathcal{F}(Q^{(t)}, \theta^{(t+1)}) && \text{by (6)} \\
&\geq \mathcal{F}(Q^{(t)}, \theta^{(t)}) && \text{by (5)} \\
&= \ell_{\text{semi-sup}}(\theta^{(t)}) && \text{by (7)}.
\end{aligned}
$$

A monotonically non-decreasing sequence that is bounded above converges, which establishes the final claim. $\blacksquare$

# Application to Gaussian Mixture Models {#sec-gmm}

## Model specification {#sec-gmm-model}

Assume the data are generated by $k \in \mathbb{N}$ Gaussian components with unknown means $\mu_j \in \mathbb{R}^d$ and covariances $\Sigma_j \in \mathbb{S}_{++}^d$, for $j \in \{1, \dots, k\}$. With unlabeled data, each of the $m$ points $x^{(i)} \in \mathbb{R}^d$ has a latent variable $z^{(i)} \in \{1, \dots, k\}$ indicating its component, with $z^{(i)} \sim \text{Multinomial}(\phi)$, where $\phi_j \geq 0$ and $\sum_{j=1}^{k} \phi_j = 1$, and $x^{(i)} \mid z^{(i)} \sim \mathcal{N}(\mu_{z^{(i)}}, \Sigma_{z^{(i)}})$, independently across $i$. Besides, with labeled data, each of the $\tilde{m}$ points $\tilde{x}^{(i)} \in \mathbb{R}^d$ comes with an observed label $\tilde{z}^{(i)} \in \{1, \dots, k\}$, which is a known constant, and $\tilde{x}^{(i)} \mid \tilde{z}^{(i)} \sim \mathcal{N}(\mu_{\tilde{z}^{(i)}}, \Sigma_{\tilde{z}^{(i)}})$, independently across $i$.

The model parameters are $\theta = (\phi, \mu, \Sigma)$. The density of component $j$ is

$$
\mathcal{N}(x; \mu_j, \Sigma_j) = \frac{1}{(2\pi)^{d/2} |\Sigma_j|^{1/2}} \exp\left( -\frac{1}{2} (x - \mu_j)^{\top} \Sigma_j^{-1} (x - \mu_j) \right). \tag{8}
$$

For brevity, we write $\mathbf{1}_j^{(i)} := \mathbf{1}\{\tilde{z}^{(i)} = j\}$ for the indicator that labeled example $i$ belongs to component $j$.

## E-Step {#sec-gmm-e-step}

The labels $\tilde{z}^{(i)}$ are observed and require no estimation. The only latent variables are $z^{(i)}$ for $i \in \{1, \dots, m\}$, attached to the unlabeled examples.

**Proposition 1** (E-step). Let $w_j^{(i)} := Q_i^{(t)}(z^{(i)} = j)$ denote the posterior probability, or responsibility, of component $j$ for the unlabeled point $x^{(i)}$. Then

$$
w_j^{(i)} = \frac{\phi_j\, \mathcal{N}(x^{(i)}; \mu_j, \Sigma_j)}{\sum_{l=1}^{k} \phi_l\, \mathcal{N}(x^{(i)}; \mu_l, \Sigma_l)}, \tag{9}
$$

where $\phi, \mu, \Sigma$ are evaluated at the current estimates $\phi^{(t)}, \mu^{(t)}, \Sigma^{(t)}$.

**Proof.** By (4) and Bayes' theorem,

$$
w_j^{(i)} = p(z^{(i)} = j \mid x^{(i)}; \theta)
= \frac{p(x^{(i)} \mid z^{(i)} = j; \mu, \Sigma)\, p(z^{(i)} = j; \phi)}{\sum_{l=1}^{k} p(x^{(i)} \mid z^{(i)} = l; \mu, \Sigma)\, p(z^{(i)} = l; \phi)}.
$$

Under the model of [Model specification](#sec-gmm-model), $p(z^{(i)} = j; \phi) = \phi_j$ and $p(x^{(i)} \mid z^{(i)} = j; \mu, \Sigma) = \mathcal{N}(x^{(i)}; \mu_j, \Sigma_j)$ as given in (8). Substitution yields (9).

## M-Step {#sec-gmm-m-step}

The M-step re-estimates all model parameters:

- the mixing coefficients $\phi = (\phi_1, \dots, \phi_k)$, subject to $\phi_j \geq 0$ and $\sum_{j=1}^{k} \phi_j = 1$;
- the means $\mu_1, \dots, \mu_k \in \mathbb{R}^d$;
- the covariances $\Sigma_1, \dots, \Sigma_k \in \mathbb{S}_{++}^d$.

Let $\mathcal{J}(\phi, \mu, \Sigma) := \mathcal{F}(Q^{(t)}, \theta)$ denote the M-step objective in (5):

$$
\mathcal{J}(\phi, \mu, \Sigma) = \sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} \log \frac{p(x^{(i)}, z^{(i)} = j; \phi, \mu, \Sigma)}{w_j^{(i)}} + \alpha \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \phi, \mu, \Sigma). \tag{10}
$$

Using $p(x, z = j) = \phi_j\, \mathcal{N}(x; \mu_j, \Sigma_j)$ and dropping terms that do not depend on $\theta$,

$$
\begin{aligned}
\log p(x^{(i)}, z^{(i)} = j) &= \log \phi_j - \tfrac{1}{2} \log |\Sigma_j| - \tfrac{1}{2} (x^{(i)} - \mu_j)^{\top} \Sigma_j^{-1} (x^{(i)} - \mu_j) + \text{const}, \\
\log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}) &= \sum_{j=1}^{k} \mathbf{1}_j^{(i)} \left[ \log \phi_j - \tfrac{1}{2} \log |\Sigma_j| - \tfrac{1}{2} (\tilde{x}^{(i)} - \mu_j)^{\top} \Sigma_j^{-1} (\tilde{x}^{(i)} - \mu_j) \right] + \text{const}.
\end{aligned}
$$

Every update below involves the effective number of points assigned to component $j$,

$$
N_j := \sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)}, \tag{11}
$$

in which each labeled example counts with weight $\alpha$ and each unlabeled example counts fractionally through its responsibility.

**Theorem 2** (M-step). The maximizer of (10) is given, for each $j \in \{1, \dots, k\}$, by

$$
\begin{aligned}
\phi_j^{(t+1)} &= \frac{N_j}{m + \alpha \tilde{m}}, \\
\mu_j^{(t+1)} &= \frac{1}{N_j} \left( \sum_{i=1}^{m} w_j^{(i)} x^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} \tilde{x}^{(i)} \right), \\
\Sigma_j^{(t+1)} &= \frac{1}{N_j} \Bigg( \sum_{i=1}^{m} w_j^{(i)} \big(x^{(i)} - \mu_j^{(t+1)}\big)\big(x^{(i)} - \mu_j^{(t+1)}\big)^{\top} \\
&\qquad\quad + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} \big(\tilde{x}^{(i)} - \mu_j^{(t+1)}\big)\big(\tilde{x}^{(i)} - \mu_j^{(t+1)}\big)^{\top} \Bigg).
\end{aligned} \tag{12}
$$

**Proof.** Each parameter appears in separate additive terms of (10), so the three updates are derived independently by first-order optimality conditions.

*Mixing coefficients.* Retaining the terms of (10) that depend on $\phi$ and enforcing $\sum_{l=1}^{k} \phi_l = 1$ with a Lagrange multiplier $\beta$ gives the Lagrangian

$$
\mathcal{L}(\phi, \beta) = \sum_{i=1}^{m} \sum_{l=1}^{k} w_l^{(i)} \log \phi_l + \alpha \sum_{i=1}^{\tilde{m}} \sum_{l=1}^{k} \mathbf{1}_l^{(i)} \log \phi_l + \beta \left( \sum_{l=1}^{k} \phi_l - 1 \right).
$$

Setting the partial derivative with respect to $\phi_j$ to zero,

$$
\frac{\partial \mathcal{L}}{\partial \phi_j} = \frac{1}{\phi_j} \left( \sum_{i=1}^{m} w_j^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} \right) + \beta = \frac{N_j}{\phi_j} + \beta = 0
\quad \Longrightarrow \quad
\phi_j = \frac{N_j}{-\beta}.
$$

Summing over $j$ and using $\sum_{j} \phi_j = 1$, $\sum_{j} w_j^{(i)} = 1$, and $\sum_{j} \mathbf{1}_j^{(i)} = 1$ gives $\sum_{j} N_j = m + \alpha \tilde{m}$, hence $-\beta = m + \alpha \tilde{m}$. This yields the first line of (12). The resulting $\phi_j$ is non-negative, so the inequality constraints are inactive.

*Means.* The gradient of (10) with respect to $\mu_j$ is

$$
\nabla_{\mu_j} \mathcal{J} = \sum_{i=1}^{m} w_j^{(i)} \Sigma_j^{-1} (x^{(i)} - \mu_j) + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} \Sigma_j^{-1} (\tilde{x}^{(i)} - \mu_j).
$$

Setting it to zero and left-multiplying by $\Sigma_j$, which is invertible because $\Sigma_j \in \mathbb{S}_{++}^d$, gives

$$
\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j) + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} (\tilde{x}^{(i)} - \mu_j) = 0
\quad \Longrightarrow \quad
N_j\, \mu_j = \sum_{i=1}^{m} w_j^{(i)} x^{(i)} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} \tilde{x}^{(i)},
$$

which is the second line of (12).

*Covariances.* Reparametrize by the precision matrix $S_j := \Sigma_j^{-1} \in \mathbb{S}_{++}^d$ and recall the matrix-calculus identities

$$
\nabla_{S} \log |S| = S^{-1}, \qquad \nabla_{S} \left( v^{\top} S v \right) = v v^{\top} \quad \text{for } v \in \mathbb{R}^d \text{ independent of } S.
$$

Since $\log |\Sigma_j| = -\log |S_j|$, the terms of (10) that depend on $S_j$ are

$$
\mathcal{J}(S_j) = \frac{N_j}{2} \log |S_j| - \frac{1}{2} \sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j)^{\top} S_j (x^{(i)} - \mu_j) - \frac{\alpha}{2} \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} (\tilde{x}^{(i)} - \mu_j)^{\top} S_j (\tilde{x}^{(i)} - \mu_j).
$$

Setting the gradient to zero,

$$
\nabla_{S_j} \mathcal{J} = \frac{N_j}{2} S_j^{-1} - \frac{1}{2} \left( \sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j)(x^{(i)} - \mu_j)^{\top} + \alpha \sum_{i=1}^{\tilde{m}} \mathbf{1}_j^{(i)} (\tilde{x}^{(i)} - \mu_j)(\tilde{x}^{(i)} - \mu_j)^{\top} \right) = 0.
$$

Substituting $S_j^{-1} = \Sigma_j$ and $\mu_j = \mu_j^{(t+1)}$ yields the third line of (12).

**Remark.** Setting $\alpha = 0$, or $\tilde{m} = 0$, recovers the classical unsupervised EM updates for Gaussian Mixture Models. Conversely, each labeled example acts as an unlabeled example with a hard, one-hot responsibility scaled by $\alpha$. The reference implementation in `src/gmm_ssl/em.py` uses exactly this observation to share code between the two variants.
