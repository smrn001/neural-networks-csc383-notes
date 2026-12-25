# Unit 3 — Model Building through Regression

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction | Q1 | Short Q1 |
| Linear Regression Model: Preliminary Considerations | Q1 | Short Q2 |
| Maximum A Posteriori Estimation of the Parameter Vector | Q2 | Short Q3, Short Q4, Short Q5 |
| Relationship Between Regularized Least-Squares Estimation and MAP Estimation | Q3 | Short Q6, Short Q7 |
| Computer Experiment: Pattern Classification | Q4 | Short Q8 |
| The Minimum-Description-Length Principle | Q5 | Short Q9 |
| Finite Sample-Size Considerations | Q6 | Short Q10 |
| The Instrumental-Variables Method | Q7 | Short Q11, Short Q12 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain the regression problem and the linear regression model. Define regressor, response, expectational error, parameter vector, and model order. Describe the parameter-estimation problem, the joint statistics involved, and the ensemble and time-averaged solutions. [10 marks]

**Answer.**

### 1. Model building and regression

The idea of **model building** appears in practically every discipline that deals with statistical data analysis. Suppose we are given a set of random variables and the task is to find the relationships that may exist between them, if any. In **regression**, which is a special form of function approximation, the scenario is usually the following:

- One of the random variables is of particular interest; it is called the **dependent variable**, or **response**.
- The remaining random variables are called **independent variables**, or **regressors**; their role is to explain or predict the statistical behavior of the response.
- The dependence of the response on the regressors includes an additive **error term**, to account for uncertainties in the way the dependence is formulated.

The error term is called the **expectational error**, or **explanatory error**; both terms are used interchangeably. A model of this kind is called a **regression model**.

There are two classes of regression models:

1. **Linear regression models** — the dependence of the response on the regressors is defined by a linear function, which makes their statistical analysis mathematically tractable.
2. **Nonlinear regression models** — the dependence is defined by a nonlinear function, which makes the analysis mathematically difficult.

This unit concentrates on linear regression models; nonlinear regression models are studied in later chapters.

### 2. The linear regression model

An **unknown stochastic environment** is probed by applying a set of inputs that constitute the **regressor**

$$\mathbf{x} = [x_1, x_2, \dots, x_M]^T \tag{2.1}$$

where the superscript $T$ denotes matrix **transposition**. The resulting output of the environment, denoted by $d$, is the corresponding **response**; it is assumed to be scalar for convenience of presentation. Ordinarily the functional dependence of $d$ on $\mathbf{x}$ is unknown, so a **linear regression model** is proposed, parameterized as

$$d = \sum_{j=1}^{M} w_j x_j + \varepsilon \tag{2.2}$$

where $w_1,w_2,\dots,w_M$ are a set of **fixed but unknown parameters**, meaning that the environment is **stationary**. The additive term $\varepsilon$, representing the expectational error of the model, accounts for our ignorance about the environment.

![Figure 2.1 — (a) Unknown stationary stochastic environment. (b) Linear regression model of the environment.](images/fig-2-1.png)

Using matrix notation, Eq. (2.2) is rewritten in the compact form

$$d = \mathbf{w}^T\mathbf{x} + \varepsilon \tag{2.3}$$

where the **parameter vector** is

$$\mathbf{w} = [w_1, w_2, \dots, w_M]^T \tag{2.4}$$

and the term $\mathbf{w}^T\mathbf{x}$ is the **inner product** of $\mathbf{w}$ and $\mathbf{x}$. The parameter vector has the same dimensionality as the regressor; the common dimension $M$ is called the **model order**.

Because the environment is stochastic, the regressor $\mathbf{x}$, the response $d$, and the expectational error $\varepsilon$ are **sample values** (single-shot realizations) of the random vector $\mathbf{X}$, the random variable $D$, and the random variable $E$, respectively.

### 3. The parameter-estimation problem

The problem of interest is the following:

> **Parameter-estimation problem.** Given the joint statistics of the regressor $\mathbf{X}$ and the corresponding response $D$, estimate the unknown parameter vector $\mathbf{w}$.

By **joint statistics** the book means the set of statistical parameters:

- the **correlation matrix** of the regressor $\mathbf{X}$;
- the **variance** of the desired response $D$;
- the **cross-correlation vector** of the regressor $\mathbf{X}$ and the desired response $D$.

It is assumed that the means of both $\mathbf{X}$ and $D$ are zero.

### 4. Ensemble form: expected risk and the Wiener solution

Let the statistical expectation over the whole ensemble be denoted by $\mathbb{E}$. With zero-mean variables, define the correlation matrix, the cross-correlation vector, and the response power:

$$\mathbf{R}_{xx} = \mathbb{E}[\mathbf{x}\mathbf{x}^T], \qquad \mathbf{r}_{dx} = \mathbb{E}[d\mathbf{x}], \qquad \sigma_d^2 = \mathbb{E}[d^2].$$

The mean-square error, or **expected risk**, associated with a parameter vector $\mathbf{w}$ is

$$\mathcal{E}(\mathbf{w}) = \mathbb{E}\left[(d - \mathbf{w}^T\mathbf{x})^2\right] = \sigma_d^2 - 2\mathbf{w}^T\mathbf{r}_{dx} + \mathbf{w}^T\mathbf{R}_{xx}\mathbf{w}.$$

Differentiating with respect to $\mathbf{w}$ and setting the gradient to zero gives the **normal equations** (Wiener–Hopf equations)

$$\mathbf{R}_{xx}\mathbf{w}_o = \mathbf{r}_{dx},$$

whose solution is the **Wiener solution**

$$\mathbf{w}_o = \mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}.$$

The corresponding minimum cost is

$$\mathcal{E}_{\min} = \sigma_d^2 - \mathbf{r}_{dx}^T\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}.$$

Thus, if the joint statistics of the environment were known exactly, the optimal parameter vector would be obtained by inverting the correlation matrix.

### 5. Time-averaged estimates from the training sample

In practice the joint statistics are unknown and must be replaced by **time-averaged** estimates computed from the training sample

$$\mathcal{T} = \{\mathbf{x}_i, d_i\}_{i=1}^{N}.$$

The time-averaged correlation matrix and cross-correlation vector are

$$\hat{\mathbf{R}}_{xx}(N) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i\mathbf{x}_i^T, \qquad \hat{\mathbf{r}}_{dx}(N) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i d_i.$$

Replacing the ensemble quantities by these estimates gives the **sample Wiener solution**

$$\hat{\mathbf{w}} = \hat{\mathbf{R}}_{xx}^{-1}(N)\,\hat{\mathbf{r}}_{dx}(N),$$

which is identical to the maximum-likelihood solution of Eq. (2.32) derived in Section 2.3. Both correlation quantities are averaged over all $N$ examples of $\mathcal{T}$, hence the term **time averaged**.

### 6. Two complementary viewpoints

The mathematical tractability of the linear regression model shows up in two ways:

1. **Bayesian theory** is used to derive the **maximum a posteriori (MAP)** estimate of the parameter vector, incorporating prior knowledge about $\mathbf{w}$.
2. The same parameter-estimation problem is viewed through the **method of least squares**, perhaps the oldest parameter-estimation procedure, first derived by Gauss in the early part of the 19th century.

The unit then demonstrates the **equivalence** of the two approaches for the special case of a Gaussian environment: regularized least squares with regularization parameter $\lambda$ is the MAP estimator for a Gaussian prior, and ordinary least squares is the maximum-likelihood estimator corresponding to a uniform (uninformative) prior.

**Conclusion.** Regression models the dependence of a scalar response $d$ on a regressor $\mathbf{x}$ through an unknown parameter vector $\mathbf{w}$ plus an expectational error $\varepsilon$, as in Eq. (2.3). The parameter-estimation problem uses the joint statistics of $\mathbf{X}$ and $D$; the ensemble normal equations give the Wiener solution, and their time-averaged sample counterparts give the least-squares solution. The linear model is tractable because the same estimator can be derived both probabilistically (MAP) and algebraically (regularized least squares).

---

### Q2. Derive the maximum a posteriori (MAP) estimator of the parameter vector in a Gaussian environment. State Bayes's theorem for parameter estimation, compare ML and MAP estimation, list the assumptions, derive the likelihood, prior, and posterior densities, and obtain the regularized normal equation. Discuss the ML special case and the stability-versus-bias tradeoff. [10 marks]

**Answer.**

### 1. Bayesian viewpoint

The Bayesian paradigm provides a powerful approach for addressing and quantifying the **uncertainty** that surrounds the choice of the parameter vector $\mathbf{w}$ in the linear regression model of Eq. (2.3). Two remarks are noteworthy:

1. The regressor $\mathbf{X}$ acts as the **excitation**, bearing no relation whatsoever to the parameter vector $\mathbf{w}$.
2. Information about the unknown parameter vector $\mathbf{W}$ is contained solely in the desired response $D$, which acts as the **observable** of the environment.

Accordingly, attention focuses on the joint probability density function of $\mathbf{W}$ and $D$, conditional on $\mathbf{X}$, denoted $p_{\mathbf{W},D\mid\mathbf{X}}(\mathbf{w},d\mid\mathbf{x})$. From probability theory it can be expressed as

$$p_{\mathbf{W},D\mid\mathbf{X}}(\mathbf{w},d\mid\mathbf{x}) = p_{\mathbf{W}\mid D,\mathbf{X}}(\mathbf{w}\mid d,\mathbf{x})\,p_D(d) \tag{2.5}$$

and, equivalently, as

$$p_{\mathbf{W},D\mid\mathbf{X}}(\mathbf{w},d\mid\mathbf{x}) = p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x})\,p_{\mathbf{W}}(\mathbf{w}) \tag{2.6}$$

In light of this pair of equations,

$$p_{\mathbf{W}\mid D,\mathbf{X}}(\mathbf{w}\mid d,\mathbf{x}) = \frac{p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x})\,p_{\mathbf{W}}(\mathbf{w})}{p_D(d)} \tag{2.7}$$

provided that $p_D(d)\neq 0$. Equation (2.7) is a special form of **Bayes's theorem**; it embodies four density functions:

| Density | Symbol | Meaning |
|---|---|---|
| **Observation density** | $p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x})$ | the conditional density of the "observation" $d$ due to the regressor $\mathbf{x}$, given the parameter vector $\mathbf{w}$ |
| **Prior** | $p_{\mathbf{W}}(\mathbf{w})$, denoted $\pi(\mathbf{w})$ | information about $\mathbf{w}$ *before* any observations are made |
| **Posterior** | $p_{\mathbf{W}\mid D,\mathbf{X}}(\mathbf{w}\mid d,\mathbf{x})$, denoted $\pi(\mathbf{w}\mid d,\mathbf{x})$ | the density of $\mathbf{w}$ *after* observation of the environment |
| **Evidence** | $p_D(d)$ | the "information" contained in the response $d$ for statistical analysis |

The conditioning response–regressor pair $(\mathbf{x},d)$ is the **observation model**, embodying the response $d$ of the environment due to the regressor $\mathbf{x}$. The observation density is commonly reformulated as the **likelihood function**

$$l(\mathbf{w}\mid d,\mathbf{x}) = p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x}) \tag{2.8}$$

Because the evidence $p_D(d)$ in the denominator of Eq. (2.7) plays the role of a **normalizing constant** as far as estimation of $\mathbf{w}$ is concerned, Bayes's theorem for parameter estimation states:

> **Bayes for parameter estimation.** The posterior density of the vector $\mathbf{w}$ parameterizing the regression model is proportional to the product of the likelihood function and the prior.

That is,

$$\pi(\mathbf{w}\mid d,\mathbf{x}) \propto l(\mathbf{w}\mid d,\mathbf{x})\,\pi(\mathbf{w}) \tag{2.9}$$

where $\propto$ signifies proportionality.

### 2. Maximum-likelihood and MAP estimates

The likelihood function $l(\mathbf{w}\mid d,\mathbf{x})$, considered on its own, provides the basis for the **maximum-likelihood (ML) estimate** of $\mathbf{w}$:

$$\mathbf{w}_{\mathrm{ML}} = \arg\max_{\mathbf{w}} l(\mathbf{w}\mid d,\mathbf{x}) \tag{2.10}$$

For a more profound estimate, however, we look to the posterior density $\pi(\mathbf{w}\mid d,\mathbf{x})$. The **maximum a posteriori (MAP) estimate** is defined by

$$\mathbf{w}_{\mathrm{MAP}} = \arg\max_{\mathbf{w}} \pi(\mathbf{w}\mid d,\mathbf{x}) \tag{2.11}$$

The MAP estimator is more profound than the ML estimator for two reasons:

1. The Bayesian paradigm for parameter estimation, rooted in Bayes's theorem as in Eq. (2.7) and exemplified by Eq. (2.11), **exploits all the conceivable information** about the parameter vector $\mathbf{w}$. In contrast, the ML estimator of Eq. (2.10) lies on the *fringe* of the Bayesian paradigm, ignoring the prior.
2. The ML estimator relies solely on the observation model $(d,\mathbf{x})$ and may therefore lead to a **nonunique solution**. To enforce uniqueness and stability, the prior $\pi(\mathbf{w})$ has to be incorporated into the estimator; this is precisely what the MAP estimator does.

The challenge in applying MAP estimation is how to come up with an appropriate prior, which makes MAP more computationally demanding than ML. From a computational perspective it is usually more convenient to work with the **logarithm** of the posterior density rather than the density itself, because the logarithm is a monotonically increasing function of its argument. Hence

$$\mathbf{w}_{\mathrm{MAP}} = \arg\max_{\mathbf{w}} \log\bigl(\pi(\mathbf{w}\mid d,\mathbf{x})\bigr) \tag{2.12}$$

where "log" denotes the natural logarithm. A similar statement applies to the ML estimator.

### 3. Assumptions in a Gaussian environment

Let $\mathbf{x}_i$ and $d_i$ denote the regressor applied to the environment and the resulting response on the $i$th trial of an experiment, and let the experiment be repeated a total of $N$ times. The training sample available for parameter estimation is

$$\mathcal{T} = \{\mathbf{x}_i, d_i\}_{i=1}^{N} \tag{2.13}$$

Three assumptions are made:

1. **Statistical independence and identical distribution (iid).** The $N$ examples constituting the training sample are statistically iid.
2. **Gaussianity.** The environment responsible for generating the training sample $\mathcal{T}$ is Gaussian distributed. More specifically, the expectational error in Eq. (2.3) is described by a Gaussian density of zero mean and common variance $\sigma^2$:

$$p_E(\varepsilon_i) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{\varepsilon_i^2}{2\sigma^2}\right), \qquad i=1,2,\dots,N \tag{2.14}$$

3. **Stationarity.** The environment is stationary: the parameter vector $\mathbf{w}$ is fixed but unknown throughout the $N$ trials. More specifically, the $M$ elements of $\mathbf{w}$ are themselves assumed iid, each governed by a Gaussian density of zero mean and common variance $\sigma_w^2$. The prior for the $k$th element is therefore

$$\pi(w_k) = \frac{1}{\sqrt{2\pi}\,\sigma_w}\exp\!\left(-\frac{w_k^2}{2\sigma_w^2}\right), \qquad k=1,2,\dots,M \tag{2.15}$$

Rewriting Eq. (2.3) for the $i$th trial,

$$d_i = \mathbf{w}^T\mathbf{x}_i + \varepsilon_i, \qquad i=1,2,\dots,N \tag{2.16}$$

where $d_i$, $\mathbf{x}_i$, and $\varepsilon_i$ are sample values of $D$, $\mathbf{X}$, and $E$. Under Assumption 2,

$$\mathbb{E}[E_i] = 0, \qquad \text{for all } i \tag{2.17}$$

and

$$\operatorname{var}[E_i] = \mathbb{E}[E_i^2] = \sigma^2, \qquad \text{for all } i \tag{2.18}$$

It follows from Eq. (2.16) that, for a given regressor $\mathbf{x}_i$,

$$\mathbb{E}[D_i] = \mathbf{w}^T\mathbf{x}_i, \qquad i=1,2,\dots,N \tag{2.19}$$

and

$$\begin{aligned}
\operatorname{var}[D_i] &= \mathbb{E}\bigl[(D_i - \mathbb{E}[D_i])^2\bigr] \\
&= \mathbb{E}[E_i^2] \\
&= \sigma^2
\end{aligned} \tag{2.20}$$

### 4. Likelihood, prior, and posterior densities

In light of Eq. (2.14), the likelihood function for the $i$th trial is

$$l(\mathbf{w}\mid d_i,\mathbf{x}_i) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{1}{2\sigma^2}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right), \quad i=1,2,\dots,N \tag{2.21}$$

Invoking the iid characterization of Assumption 1, the overall likelihood function for the experiment is

$$\begin{aligned}
l(\mathbf{w}\mid d,\mathbf{x}) &= \prod_{i=1}^{N} l(\mathbf{w}\mid d_i,\mathbf{x}_i) \\
&= \frac{1}{(\sqrt{2\pi}\sigma)^N}\prod_{i=1}^{N}\exp\!\left(-\frac{1}{2\sigma^2}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right) \\
&= \frac{1}{(\sqrt{2\pi}\sigma)^N}\exp\!\left(-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right)
\end{aligned} \tag{2.22}$$

which accounts for the total empirical knowledge about $\mathbf{w}$ contained in the training sample $\mathcal{T}$. The only other source of information is the prior $\pi(\mathbf{w})$. Invoking Eq. (2.15) and the iid characterization of the $M$ elements of $\mathbf{w}$ under Assumption 3,

$$\begin{aligned}
\pi(\mathbf{w}) &= \prod_{k=1}^{M}\pi(w_k) \\
&= \frac{1}{(\sqrt{2\pi}\sigma_w)^M}\prod_{k=1}^{M}\exp\!\left(-\frac{w_k^2}{2\sigma_w^2}\right) \\
&= \frac{1}{(\sqrt{2\pi}\sigma_w)^M}\exp\!\left(-\frac{1}{2\sigma_w^2}\sum_{k=1}^{M}w_k^2\right) \\
&= \frac{1}{(\sqrt{2\pi}\sigma_w)^M}\exp\!\left(-\frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2\right)
\end{aligned} \tag{2.23}$$

where $\|\mathbf{w}\|$ is the **Euclidean norm** of the unknown parameter vector:

$$\|\mathbf{w}\| = \left(\sum_{k=1}^{M}w_k^2\right)^{1/2} \tag{2.24}$$

Substituting Eqs. (2.22) and (2.23) into Eq. (2.9) and simplifying gives the posterior density

$$\pi(\mathbf{w}\mid d,\mathbf{x}) \propto \exp\!\left[-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 - \frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2\right] \tag{2.25}$$

### 5. The MAP estimate and the regularized normal equation

Applying the MAP formula of Eq. (2.12),

$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N) = \max_{\mathbf{w}}\left[-\frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 - \frac{\lambda}{2}\|\mathbf{w}\|^2\right] \tag{2.26}$$

where the new parameter is

$$\lambda = \frac{\sigma^2}{\sigma_w^2} \tag{2.27}$$

Now define the **quadratic function**

$$\mathcal{E}(\mathbf{w}) = \frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 + \frac{\lambda}{2}\|\mathbf{w}\|^2 \tag{2.28}$$

Maximization of the argument of Eq. (2.26) with respect to $\mathbf{w}$ is equivalent to **minimization of** $\mathcal{E}(\mathbf{w})$. Differentiating $\mathcal{E}(\mathbf{w})$ with respect to $\mathbf{w}$ and setting the result equal to zero gives the MAP estimate of the $M$-by-1 parameter vector:

$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N) = \left[\hat{\mathbf{R}}_{xx}(N) + \lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N) \tag{2.29}$$

The quantities in Eq. (2.29) are:

1. the **time-averaged $M$-by-$M$ correlation matrix** of the regressor $\mathbf{x}$,

$$\hat{\mathbf{R}}_{xx}(N) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i\mathbf{x}_i^T \tag{2.30}$$

where $\mathbf{x}_i\mathbf{x}_i^T$ is the outer product of the regressor with itself on the $i$th experimental trial;

2. the $M$-by-$M$ **identity matrix** $\mathbf{I}$, whose diagonal elements are unity and whose remaining elements are zero;

3. the **time-averaged $M$-by-1 cross-correlation vector** of the regressor and the desired response,

$$\hat{\mathbf{r}}_{dx}(N) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i d_i \tag{2.31}$$

Both $\hat{\mathbf{R}}_{xx}(N)$ and $\hat{\mathbf{r}}_{dx}(N)$ are averaged over all $N$ examples of the training sample $\mathcal{T}$ — hence the term **time averaged**. In Eq. (2.29), the term $\lambda\mathbf{I}$ is the regularization that comes from the Gaussian prior; it adds $\lambda$ to every diagonal entry of $\hat{\mathbf{R}}_{xx}(N)$ and therefore improves the conditioning of the matrix that has to be inverted.

### 6. ML special case and the normal equation

Suppose a large value is assigned to the variance $\sigma_w^2$, which implicitly says that the prior distribution of each element of $\mathbf{w}$ is essentially **uniform** over a wide range of possible values. Then the parameter $\lambda$ is essentially zero, and Eq. (2.29) reduces to the **ML estimate**

$$\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \hat{\mathbf{R}}_{xx}^{-1}(N)\,\hat{\mathbf{r}}_{dx}(N) \tag{2.32}$$

This supports the earlier point: the ML estimator relies solely on the observation model exemplified by the training sample $\mathcal{T}$. In the statistics literature on linear regression, the equation

$$\hat{\mathbf{R}}_{xx}(N)\,\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \hat{\mathbf{r}}_{dx}(N) \tag{2.33}$$

is commonly called the **normal equation**; the ML estimator is its solution.

The ML estimator is **unbiased** in the sense that, for an infinitely large training sample, it converges to the parameter vector $\mathbf{w}$ of the unknown stochastic environment, provided the regressor $\mathbf{x}(n)$ and the response $d(n)$ are drawn from **jointly ergodic processes**, in which time averages may be substituted for ensemble averages. Under this condition,

$$\lim_{N\to\infty}\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \mathbf{w}.$$

In contrast, the MAP estimator of Eq. (2.29) is a **biased** estimator.

### 7. Stability versus bias

> **Stability versus bias.** In improving the stability of the maximum-likelihood estimator through the use of regularization (i.e., the incorporation of prior knowledge), the resulting maximum a posteriori estimator becomes **biased**.

In short, there is a **tradeoff between stability and bias**. The MAP estimator uses two sources of information: the likelihood (the training sample) and the prior (the Gaussian distribution imposed on $\mathbf{w}$). The prior term $\lambda\|\mathbf{w}\|^2$ stabilizes the solution by penalizing large parameter values, but it also pulls the estimate away from the pure data-driven ML solution, introducing bias.

**Conclusion.** Starting from Bayes's theorem, the posterior is proportional to the likelihood times the prior, Eq. (2.9). Under the three Gaussian assumptions, the likelihood is Eq. (2.22) and the prior is Eq. (2.23), giving the posterior of Eq. (2.25). Maximizing the log posterior is equivalent to minimizing $\mathcal{E}(\mathbf{w})$ of Eq. (2.28), whose minimizer is the MAP estimator $\hat{\mathbf{w}}_{\mathrm{MAP}}(N)=[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}]^{-1}\hat{\mathbf{r}}_{dx}(N)$ with $\lambda=\sigma^2/\sigma_w^2$. Setting $\lambda=0$ (uniform prior) recovers the ML estimator and the normal equation; regularizing in this way trades a small bias for improved stability.

---

### Q3. Explain the relationship between regularized least-squares estimation and MAP estimation. Define the ordinary least-squares cost, introduce structural regularization, derive the equivalence, and compare the two viewpoints. [10 marks]

**Answer.**

### 1. Ordinary least squares

The parameter vector $\mathbf{w}$ can be approached in another way, by focusing on a **cost function** $\mathcal{E}_0(\mathbf{w})$ defined as the squared expectational errors summed over the $N$ experimental trials:

$$\mathcal{E}_0(\mathbf{w}) = \sum_{i=1}^{N}\varepsilon_i^2(\mathbf{w})$$

The argument $\mathbf{w}$ of $\varepsilon_i(\mathbf{w})$ stresses that the uncertainty in the regression model is due to $\mathbf{w}$. Rearranging Eq. (2.16),

$$\varepsilon_i(\mathbf{w}) = d_i - \mathbf{w}^T\mathbf{x}_i, \qquad i=1,2,\dots,N \tag{2.34}$$

Substituting into $\mathcal{E}_0(\mathbf{w})$ yields

$$\mathcal{E}_0(\mathbf{w}) = \frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 \tag{2.35}$$

which relies solely on the training sample $\mathcal{T}$. The factor $\frac{1}{2}$ is used for consistency with earlier notation. Minimizing this cost function with respect to $\mathbf{w}$ yields a formula for the **ordinary least-squares estimator** identical to the maximum-likelihood estimator of Eq. (2.32), and hence there is a distinct possibility of obtaining a solution that lacks **uniqueness and stability**.

### 2. Structural regularization

To overcome this problem, the customary practice is to expand the cost function of Eq. (2.35) by adding a new term:

$$\begin{aligned}
\mathcal{E}(\mathbf{w}) &= \mathcal{E}_0(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2 \\
&= \frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 + \frac{\lambda}{2}\|\mathbf{w}\|^2
\end{aligned} \tag{2.36}$$

This is identical to the function defined in Eq. (2.28). The inclusion of the squared Euclidean norm $\|\mathbf{w}\|^2$ is called **structural regularization**, and the scalar $\lambda$ is the **regularization parameter**.

The meaning of the two limiting values of $\lambda$ is:

- When $\lambda=0$, we have complete confidence in the observation model exemplified by $\mathcal{T}$; the regularization term disappears and the solution reduces to ordinary least squares / ML.
- When $\lambda=\infty$, we have no confidence in the observation model; the penalty on $\|\mathbf{w}\|^2$ dominates and forces $\mathbf{w}\to\mathbf{0}$.
- In practice, $\lambda$ is chosen somewhere between these two limiting cases. A large $\lambda$ shrinks the estimate toward zero and improves conditioning; the added term $\lambda\mathbf{I}$ shifts the diagonal of the correlation matrix.

The first term of Eq. (2.36) measures the fit to the training data, while the second term penalizes large parameter vectors and thus controls model complexity. The balance between the two terms is governed by $\lambda$.

### 3. Equivalence with MAP estimation

For a prescribed value of $\lambda$, the solution of the **regularized method of least squares**, obtained by minimizing Eq. (2.36) with respect to $\mathbf{w}$, is identical to the MAP estimate of Eq. (2.29). This particular solution is called the **regularized least-squares (RLS) solution**.

The equivalence can be seen directly. Differentiating Eq. (2.36) with respect to $\mathbf{w}$ and setting the gradient to zero gives

$$\left(\hat{\mathbf{R}}_{xx}(N) + \lambda\mathbf{I}\right)\mathbf{w} = \hat{\mathbf{r}}_{dx}(N),$$

which is solved by

$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N) = \left[\hat{\mathbf{R}}_{xx}(N) + \lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N).$$

Regularized least squares and MAP estimation are therefore two descriptions of the same estimator: one algebraic, one probabilistic. In the probabilistic description the regularizer arises from a zero-mean Gaussian prior on $\mathbf{w}$; in the algebraic description it is added deliberately to the least-squares cost.

### 4. Comparison of the two viewpoints

| Point of view | MAP estimation (Bayesian) | Regularized least squares |
|---|---|---|
| Starting point | Bayes's theorem: posterior $\propto$ likelihood $\times$ prior | Cost function $\mathcal{E}(\mathbf{w})$ to be minimized |
| Assumptions | Gaussian likelihood (error variance $\sigma^2$) and Gaussian iid prior (variance $\sigma_w^2$) | No probability model required; a penalty $\frac{\lambda}{2}\|\mathbf{w}\|^2$ is added |
| Objective | Maximize the log posterior, Eq. (2.12) | Minimize the regularized cost, Eq. (2.36) |
| Regularization term | Comes from the prior $\pi(\mathbf{w})$, Eq. (2.23) | Structural regularization $\frac{\lambda}{2}\|\mathbf{w}\|^2$, added by design |
| Parameter | $\lambda=\sigma^2/\sigma_w^2$, Eq. (2.27) | $\lambda$ chosen as the regularization parameter |
| Solution | $\hat{\mathbf{w}}_{\mathrm{MAP}}(N)=[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}]^{-1}\hat{\mathbf{r}}_{dx}(N)$ | The same normal equation and the same solution |
| Interpretation | Prior knowledge shrinks the estimate and introduces bias | Penalty shrinks the estimate and stabilizes the solution |

Thus, **ridge regression is MAP estimation with a zero-mean Gaussian prior** on the parameter vector: the Gaussian prior produces exactly the squared-norm penalty, and minimizing the penalty-augmented cost is equivalent to maximizing the posterior. Adding $\lambda\mathbf{I}$ to the correlation matrix shrinks its eigenvalues and improves its conditioning, which is the algebraic reason for the improved stability.

### 5. Stability versus bias

The equivalence also clarifies the cost of regularization. When $\lambda=0$, the RLS/ordinary least-squares solution coincides with the ML estimator, which is asymptotically unbiased but may be nonunique and unstable for a finite sample. When $\lambda>0$, the solution is pulled toward zero; it gains uniqueness and stability but becomes biased. This is the same **tradeoff between stability and bias** identified in Section 2.3.

**Conclusion.** Ordinary least squares uses only the data term $\mathcal{E}_0(\mathbf{w})$ and coincides with the ML estimator. Adding the structural regularization term $\frac{\lambda}{2}\|\mathbf{w}\|^2$ gives Eq. (2.36), whose minimizer is exactly the MAP estimator of Eq. (2.29) for a Gaussian prior with $\lambda=\sigma^2/\sigma_w^2$. MAP and RLS are therefore one estimator seen from two sides: Bayesian/probabilistic and algebraic/deterministic. Regularization stabilizes the solution at the expense of introducing bias.

---

### Q4. Describe the computer experiment on pattern classification using the method of least squares. Explain the double-moon setup, the results for separation distances $d=1$ and $d=-4$, and compare least-squares classification with the perceptron. [10 marks]

**Answer.**

### 1. Purpose of the experiment

The computer experiment of Section 2.5 repeats the pattern-classification experiment of Chapter 1, where the **perceptron algorithm** was used. The **double-moon structure** providing the training and test data is again that of Fig. 1.8. This time, however, the **method of least squares** performs the classification. The purpose is to compare two linear classification algorithms — the perceptron and least squares — on the same data and to see how they differ in the decision boundaries they construct.

The two moons are asymmetric: one region is symmetric about the $y$-axis and the other is displaced to the right and below the $x$-axis by the adjustable vertical separation distance $d$. Positive $d$ increases the separation between the moons; negative $d$ brings them closer together. For $d=1$ the moons are linearly separable; for $d=-4$ they overlap or approach too closely and are not linearly separable.

### 2. Case $d=1$: linearly separable moons

For separation distance $d=1$, the two moons are linearly separable. Figure 2.2 shows the result: the decision boundary constructed by least squares is **linear** but has a **positive slope**, because the method discovers the asymmetric positioning of the two moons.

![Figure 2.2 — Least Squares classification of the double-moon of Fig. 1.8 with distance $d=1$.](images/fig-2-2.png)

Three observations follow from comparing this figure with the perceptron result for the same setting (Fig. 1.9):

1. The decision boundaries constructed by the two algorithms are both **linear**, which is intuitively satisfying. The least-squares algorithm discovers the asymmetric manner in which the two moons are positioned relative to each other, as seen by the positive slope of the boundary in Fig. 2.2. The perceptron algorithm **completely ignores this asymmetry**, constructing a boundary parallel to the $x$-axis.
2. For $d=1$ the two moons are linearly separable. The perceptron responds perfectly; the method of least squares, in discovering the asymmetric feature, ends up misclassifying the test data and incurs a classification error of **0.8%**.
3. Unlike the perceptron algorithm, the method of least squares computes the decision boundary in **one shot**.

### 3. Case $d=-4$: nonlinearly separable moons

Figure 2.3 shows the results for separation distance $d=-4$. There is now a noticeable increase in the classification error, namely **9.5%**. Compared with the **9.3%** error of the perceptron for the same setting (Fig. 1.10), the least-squares performance has **degraded slightly**.

![Figure 2.3 — Least-squares classification of the double-moon of Fig. 1.8 with distance $d=-4$.](images/fig-2-3.png)

Even for this overlapping case, least squares still produces a linear boundary and a finite classification error. It does not fail to converge; it simply returns the best linear fit to the desired responses defined by the least-squares criterion, which does not necessarily minimize the number of misclassified patterns.

### 4. Least squares versus the perceptron

| Point | Perceptron | Least squares |
|---|---|---|
| Criterion | Error correction: update only on misclassified patterns | Minimize the sum of squared errors over all training patterns |
| Computation | Iterative; processes patterns one at a time | **One shot**: direct solution of the normal equations |
| Linear separability ($d=1$) | Finds a separating hyperplane; **0% error** | Linear boundary with positive slope; **0.8% error** on test data |
| Nonlinearly separable ($d=-4$) | Learning curve fluctuates; boundary intersects both moons; **9.3% error** | Still gives a linear boundary; **9.5% error** — slightly worse |
| Treatment of asymmetry | Boundary parallel to the $x$-axis; ignores the asymmetric placement | Boundary with positive slope; captures the asymmetric placement |
| Behaviour when no separating hyperplane exists | Cannot settle to a solution | Still produces a well-defined least-squares boundary |

Both algorithms are linear, but they **operate differently** in performing pattern classification. The perceptron searches for a separating hyperplane whenever one exists and achieves zero error on separable data; least squares fits a linear function to the target labels in one shot and may misclassify some points even when the data are separable, because its squared-error objective is not the same as the classification-error objective. On the other hand, least squares always returns a solution, even when the classes are not linearly separable, whereas the perceptron fails to converge in that case.

### 5. Conclusion from Sections 1.5 and 2.5

> **Conclusion from Sections 1.5 and 2.5.** Although the perceptron and the least-squares algorithms are both linear, they **operate differently** in performing the task of pattern classification.

**Conclusion.** In the double-moon experiment, the least-squares method produces linear decision boundaries in one shot. At $d=1$ it finds a positively sloped boundary that captures the asymmetry of the moons, with an error of 0.8%, while the perceptron is perfect. At $d=-4$ least squares has an error of 9.5%, slightly worse than the perceptron's 9.3%. The experiment shows that being linear does not make two classifiers equivalent: the perceptron is driven by misclassification errors, whereas least squares minimizes a squared-error cost over all patterns.

---

### Q5. Explain the minimum-description-length (MDL) principle. Discuss synthesis and analysis, model selection, Kolmogorov complexity, the two-part code form, the MDL criterion for model-order selection, and the attributes of MDL. [10 marks]

**Answer.**

### 1. Synthesis, analysis, and model selection

A stochastic process represented by a linear model may be used for **synthesis** or for **analysis**:

- In **synthesis**, a desired time series is generated by assigning values to the model parameters and feeding the model with **white noise** of zero mean and prescribed variance. The resulting model is a **generative model**.
- In **analysis**, the model parameters are **estimated** by processing a given time series of finite length, using the Bayesian approach or the regularized method of least squares.

Because estimation is statistical, an appropriate measure of the fit between model and observed data is needed. This second problem is **model selection**: for example, estimating the number of degrees of freedom (adjustable parameters) of the model, or its general structure.

Many model-selection methods exist, each with its own goal, and they can yield widely different results on the same data set (Grünwald, 2007). A well-proven method is the **minimum-description-length (MDL) principle**, pioneered by Rissanen (1978).

### 2. Kolmogorov complexity

The inspiration for MDL is traced to **Kolmogorov complexity theory**, in which complexity is defined as follows:

> **Algorithmic (descriptive) complexity.** The algorithmic complexity of a data sequence is the **length of the shortest binary computer program** that prints out the sequence and then halts.

What is remarkable about this definition is that it looks to the **computer**, the most general form of data compressor, rather than to a probability distribution, for its basis.

Using Kolmogorov complexity, one may develop a **theory of idealized inductive inference** whose goal is to find "regularity" in a data sequence. The idea of viewing learning as a search for regularity provided Rissanen's first insight. His second insight is that **regularity itself may be identified with the "ability to compress."**

The MDL principle combines these two insights to view **learning as data compression**, which teaches the following:

> **MDL principle.** Given a set of hypotheses $\mathcal{H}$, and a data sequence $d$, we should try to find the particular hypothesis — or some combination of hypotheses in $\mathcal{H}$ — that **compresses the data sequence $d$ the most**.

Here the symbol $d$ for a sequence should not be confused with the symbol $d$ used earlier for the desired response.

### 3. Two-part code MDL

Several versions of MDL exist. The book focuses on the oldest, simplest, and best-known version: the **simplistic two-part code MDL principle** for probabilistic modeling. "Simplistic" means the codewords under consideration are not determined in an optimal fashion. The terms "code" and "codewords" pertain to encoding the data sequence in the shortest, or **least redundant**, manner.

Suppose a candidate model or model class $\mathcal{M}$ is given. All elements of $\mathcal{M}$ are probabilistic sources, so a point hypothesis is denoted $p$ rather than $\mathcal{H}$. We look for the probability density function $p\in\mathcal{M}$ that best explains a given data sequence $d$. The two-part code MDL principle tells us to minimize the description length of $p$, denoted $L_1(p)$, plus the description length of $d$ when encoded with the help of $p$, denoted $L_2(d\mid p)$:

$$L_{12}(p,d) = L_1(p) + L_2(d\mid p)$$

and to pick the particular $p\in\mathcal{M}$ that minimizes $L_{12}(p,d)$.

It is crucial that $p$ itself be encoded as well. In finding the hypothesis that compresses $d$ the most, the data must be encoded so that a decoder can retrieve it **even without knowing the hypothesis in advance**. This can be done by explicitly encoding the hypothesis, as in the two-part code principle, or by other means such as averaging over hypotheses (Grünwald, 2007).

### 4. MDL criterion for model-order selection

Let $\mathcal{M}^{(1)},\mathcal{M}^{(2)},\dots,\mathcal{M}^{(k)},\dots$ denote a family of linear regression models associated with parameter vectors $\mathbf{w}^{(k)}\in\mathcal{W}^{k}$, where the model order is $k=1,2,\dots$; the weight spaces $\mathcal{W}^{(1)},\mathcal{W}^{(2)},\dots,\mathcal{W}^{(k)},\dots$ are of increasing dimensionality. The issue is to identify the model that best explains the unknown environment responsible for generating the training sample $\{\mathbf{x}_i,d_i\}_{i=1}^{N}$, where $\mathbf{x}_i$ is the stimulus and $d_i$ the corresponding response. This is the **model-order selection problem**.

Working through the statistical characterization of the composite length $L_{12}(p,d)$, the two-part code MDL principle says to pick the $k$th model that is the **minimizer**

$$\min_{k}\left\{-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\,\pi(\mathbf{w}^{(k)})\right) + \frac{k}{2}\log(N) + O(k)\right\}, \quad k=1,2,\dots;\ i=1,2,\dots,N \tag{2.37}$$

where $\pi(\mathbf{w}^{(k)})$ is the prior distribution of $\mathbf{w}^{(k)}$, and the last term is of order $k$ (Rissanen, 1989; Grünwald, 2007). For large $N$ this last term is overwhelmed by the second term $\frac{k}{2}\log(N)$. The expression is usually partitioned into two parts:

- the **error term**, $-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\,\pi(\mathbf{w}^{(k)})\right)$, which relates to the model **and** the data — it measures how well the model fits the data;
- the **hypothesis complexity term**, $\frac{k}{2}\log(N)+O(k)$, which relates to the model **alone** — it penalizes models of higher order.

In practice the $O(k)$ term is often ignored when applying Eq. (2.37), with mixed results; the reason is that the $O(k)$ term can be rather large. For **linear regression models**, however, it can be explicitly and efficiently computed, and the resulting procedures tend to work quite well.

The expression of Eq. (2.37) **without the prior distribution** $\pi(\mathbf{w}^{(k)})$ was first formulated by Rissanen (1978).

If Eq. (2.37) has more than one minimizer, pick the model with the **smallest hypothesis complexity term**. If that still leaves several candidates, there is no further choice but to work with one of them (Grünwald, 2007).

In simplified form, for a model with $W$ adjustable parameters and $N$ samples, the trade-off is often summarized as

$$\text{DL}(\mathbf{w}) = \underbrace{-\log p(\mathcal{D}\mid\mathbf{w})}_{\text{data fit}} + \underbrace{\frac{W}{2}\log N}_{\text{model complexity}},$$

and the model whose $W$ minimizes $\text{DL}$ is selected. This criterion is conceptually related to the **Bayesian information criterion (BIC)**, $N\log(\text{MSE})+W\log N$, and the **Akaike information criterion (AIC)**, $N\log(\text{MSE})+2W$: all combine a data-fit term with a complexity penalty, differing in the precise form of the penalty.

### 5. Attributes of the MDL principle

Two attributes stand out (Grünwald, 2007):

1. When two models fit the data equally well, MDL picks the **simplest** one, in the sense that it allows a shorter description of the data. MDL thus implements a precise form of **Occam's razor**:

> **Occam's razor.** Accept the simplest explanation that fits the data.

2. MDL is a **consistent** model-selection estimator: it converges to the true model order as the sample size increases.

Perhaps the most significant point is that, in nearly all applications of MDL, few if any anomalous results or models with undesirable properties have been reported.

**Conclusion.** MDL views learning as data compression. Its two-part code form minimizes the description length of the hypothesis plus the description length of the data given the hypothesis. Applied to linear regression models with increasing model order $k$, it yields the criterion of Eq. (2.37), which balances an **error term** (fit to the data) against a **hypothesis complexity term** $\frac{k}{2}\log N+O(k)$. It is principled, implements Occam's razor, and is consistent as the sample size grows.

---

### Q6. Discuss finite sample-size considerations in linear regression. Explain the mathematical and physical models, derive the decomposition of the natural prediction-error measure into bias and variance, state the bias–variance dilemma, and explain how it can be circumvented. [10 marks]

**Answer.**

### 1. The overfitting problem

A serious limitation of the maximum-likelihood or ordinary least-squares approach is the **nonuniqueness and instability** of the solution, attributed to complete reliance on the observation model (the training sample $\mathcal{T}$). These traits are also called an **overfitting** problem.

To probe this issue, consider the **generic regressive model**

$$d = f(\mathbf{x},\mathbf{w}) + \varepsilon \tag{2.38}$$

where $f(\mathbf{x},\mathbf{w})$ is a deterministic function of the regressor $\mathbf{x}$ for some $\mathbf{w}$ parameterizing the model, and $\varepsilon$ is the expectational error. This model, depicted in Fig. 2.4a, is a **mathematical description** of a stochastic environment; its purpose is to *explain* or *predict* the response $d$ produced by $\mathbf{x}$.

Figure 2.4b is the corresponding **physical model** of the environment, where $\hat{\mathbf{w}}$ denotes an **estimate** of the unknown parameter vector $\mathbf{w}$. The purpose of the second model is to **encode the empirical knowledge** represented by the training sample $\mathcal{T}$:

$$\mathcal{T} \;\rightarrow\; \hat{\mathbf{w}} \tag{2.39}$$

The physical model thus provides an **approximation** to the regression model of Fig. 2.4a. Let the actual response of the physical model to input $\mathbf{x}$ be

$$y = F(\mathbf{x},\hat{\mathbf{w}}) \tag{2.40}$$

where $F(\cdot,\hat{\mathbf{w}})$ is the input–output function realized by the physical model, and $y$ is a sample value of the random variable $Y$. Given the training sample $\mathcal{T}$, the estimator $\hat{\mathbf{w}}$ minimizes the cost function

$$\mathcal{E}(\hat{\mathbf{w}}) = \frac{1}{2}\sum_{i=1}^{N}\left(d_i - F(\mathbf{x}_i,\hat{\mathbf{w}})\right)^2 \tag{2.41}$$

The factor $\frac{1}{2}$ is used for consistency with earlier notation. Apart from this scaling, the cost is the squared difference between the environmental (desired) response $d$ and the actual response $y$ of the physical model, computed over the entire training sample $\mathcal{T}$.

![Figure 2.4 — (a) Mathematical model of a stochastic environment, parameterized by the vector $\mathbf{w}$. (b) Physical model of the environment, where $\hat{\mathbf{w}}$ is an estimate of the unknown parameter vector $\mathbf{w}$.](images/fig-2-4.png)

### 2. Two different expectations

Let $\mathbb{E}_{\mathcal{T}}$ denote the **average operator** taken over the entire training sample $\mathcal{T}$. The variables or functions that come under $\mathbb{E}_{\mathcal{T}}$ are denoted by $\mathbf{x}$ and $d$; the pair $(\mathbf{x},d)$ represents an example in $\mathcal{T}$. By contrast, the statistical expectation operator $\mathbb{E}$ acts on the **whole ensemble** of $\mathbf{x}$ and $d$, of which $\mathcal{T}$ is a subset. The difference between $\mathbb{E}$ and $\mathbb{E}_{\mathcal{T}}$ must be carefully noted.

Using the transformation of Eq. (2.39), $F(\mathbf{x},\hat{\mathbf{w}})$ and $F(\mathbf{x},\mathcal{T})$ may be used interchangeably, so Eq. (2.41) can be rewritten as

$$\mathcal{E}(\hat{\mathbf{w}}) = \frac{1}{2}\mathbb{E}_{\mathcal{T}}\left[\left(d - F(\mathbf{x},\mathcal{T})\right)^2\right] \tag{2.42}$$

Adding and then subtracting $f(\mathbf{x},\mathbf{w})$ inside the argument,

$$\begin{aligned}
d - F(\mathbf{x},\mathcal{T}) &= \left[d - f(\mathbf{x},\mathbf{w})\right] + \left[f(\mathbf{x},\mathbf{w}) - F(\mathbf{x},\mathcal{T})\right] \\
&= \varepsilon + \left[f(\mathbf{x},\mathbf{w}) - F(\mathbf{x},\mathcal{T})\right]
\end{aligned}$$

Substituting into Eq. (2.42) and expanding,

$$\begin{aligned}
\mathcal{E}(\hat{\mathbf{w}}) = {}& \frac{1}{2}\mathbb{E}_{\mathcal{T}}[\varepsilon^2]
+ \frac{1}{2}\mathbb{E}_{\mathcal{T}}\left[\left(f(\mathbf{x},\mathbf{w}) - F(\mathbf{x},\mathcal{T})\right)^2\right] \\
&+ \mathbb{E}_{\mathcal{T}}\left[\varepsilon f(\mathbf{x},\mathbf{w}) - \varepsilon F(\mathbf{x},\mathcal{T})\right]
\end{aligned} \tag{2.43}$$

The last expectation term is **zero** for two reasons:

- the expectational error $\varepsilon$ is uncorrelated with the regression function $f(\mathbf{x},\mathbf{w})$;
- $\varepsilon$ pertains to the regression model of Fig. 2.4a, whereas $F(\mathbf{x},\hat{\mathbf{w}})$ pertains to the physical model of Fig. 2.4b.

Hence Eq. (2.43) reduces to

$$\mathcal{E}(\hat{\mathbf{w}}) = \frac{1}{2}\mathbb{E}_{\mathcal{T}}[\varepsilon^2] + \frac{1}{2}\mathbb{E}_{\mathcal{T}}\left[\left(f(\mathbf{x},\mathbf{w}) - F(\mathbf{x},\mathcal{T})\right)^2\right] \tag{2.44}$$

The term $\mathbb{E}_{\mathcal{T}}[\varepsilon^2]$ is the **variance of the expectational error** $\varepsilon$ evaluated over $\mathcal{T}$; $\varepsilon$ is assumed to have zero mean. This variance represents the **intrinsic error**, because it is independent of the estimate $\hat{\mathbf{w}}$. Hence the estimator $\hat{\mathbf{w}}$ that minimizes $\mathcal{E}(\hat{\mathbf{w}})$ also minimizes the ensemble average of the squared distance between $f(\mathbf{x},\mathbf{w})$ and $F(\mathbf{x},\hat{\mathbf{w}})$. Ignoring the scaling factor $\frac{1}{2}$, the **natural measure** of the effectiveness of $F(\mathbf{x},\hat{\mathbf{w}})$ as a predictor of $d$ is

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}})\bigr) = \mathbb{E}_{\mathcal{T}}\left[\left(f(\mathbf{x},\mathbf{w}) - F(\mathbf{x},\mathcal{T})\right)^2\right] \tag{2.45}$$

This measure is fundamental because it supplies the mathematical basis for the **bias–variance tradeoff** that results from using $F(\mathbf{x},\hat{\mathbf{w}})$ as an approximation to $f(\mathbf{x},\mathbf{w})$.

### 3. Bias–variance decomposition

From Eq. (2.38), $f(\mathbf{x},\mathbf{w})$ equals the conditional expectation $\mathbb{E}[d\mid\mathbf{x}]$. The squared distance of Eq. (2.45) can therefore be redefined as

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}})\bigr) = \mathbb{E}_{\mathcal{T}}\left[\left(\mathbb{E}[d\mid\mathbf{x}] - F(\mathbf{x},\mathcal{T})\right)^2\right] \tag{2.46}$$

This is the average value of the estimation error between the regression function $f(\mathbf{x},\mathbf{w})=\mathbb{E}[d\mid\mathbf{x}]$ and the approximating function $F(\mathbf{x},\hat{\mathbf{w}})$, evaluated over the entire training sample $\mathcal{T}$. The conditional mean $\mathbb{E}[d\mid\mathbf{x}]$ has a **constant** expectation with respect to $\mathcal{T}$.

Write

$$\mathbb{E}[d\mid\mathbf{x}] - F(\mathbf{x},\mathcal{T}) = \left(\mathbb{E}[d\mid\mathbf{x}] - \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right]\right) + \left(\mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right] - F(\mathbf{x},\mathcal{T})\right)$$

where the average $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$ has been added and subtracted. Proceeding as in the derivation of Eq. (2.43) from Eq. (2.42), Eq. (2.46) becomes the sum of two terms:

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\mathcal{T})\bigr) = B^2(\hat{\mathbf{w}}) + V(\hat{\mathbf{w}}) \tag{2.47}$$

where the **bias** and **variance** are

$$B(\hat{\mathbf{w}}) = \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right] - \mathbb{E}[d\mid\mathbf{x}] \tag{2.48}$$

and

$$V(\hat{\mathbf{w}}) = \mathbb{E}_{\mathcal{T}}\left[\left(F(\mathbf{x},\mathcal{T}) - \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right]\right)^2\right] \tag{2.49}$$

Two observations follow:

1. The first term, $B(\hat{\mathbf{w}})$, is the **bias** of the average value of the approximating function $F(\mathbf{x},\mathcal{T})$ measured with respect to the regression function $f(\mathbf{x},\mathbf{w})=\mathbb{E}[d\mid\mathbf{x}]$. It represents the inability of the physical model defined by $F(\mathbf{x},\hat{\mathbf{w}})$ to accurately approximate the regression function; the bias is therefore an **approximation error**.
2. The second term, $V(\hat{\mathbf{w}})$, is the **variance** of $F(\mathbf{x},\mathcal{T})$ measured over the entire training sample $\mathcal{T}$. It represents the inadequacy of the empirical knowledge contained in $\mathcal{T}$ about $f(\mathbf{x},\mathbf{w})$; the variance is therefore a manifestation of **estimation error**.

Figure 2.5 illustrates the relations between the target (desired) and approximating functions and shows how the estimation errors — bias and variance — accumulate. To achieve good overall performance, both $B(\hat{\mathbf{w}})$ and $V(\hat{\mathbf{w}})$ would have to be small.

![Figure 2.5 — Decomposition of the natural measure $L_{\mathrm{av}}(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}}))$, defined in Eq. (2.46), into bias and variance terms for linear regression models.](images/fig-2-5.png)

In Figure 2.5:

1. The shaded inner space is a **subset** of the outer space. The outer space represents the ensemble of regression functions $f(\cdot,\mathbf{w})$; the inner space represents the ensemble of approximating functions $F(\cdot,\hat{\mathbf{w}})$.
2. The figure shows **three points**, two fixed and one random:
   - $\mathbb{E}[d\mid\mathbf{x}]$ — a fixed point, averaged over the outer space;
   - $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$ — a second fixed point, averaged over the inner space;
   - $F(\mathbf{x},\mathcal{T})$ — randomly distributed inside the inner space.
3. The statistical parameters embodied in the figure are:
   - $B(\mathbf{w})$ = bias, the distance between $\mathbb{E}[d\mid\mathbf{x}]$ and $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$;
   - $V(\mathbf{w})$ = variance, the squared distance between $F(\mathbf{x},\mathcal{T})$ and $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$, averaged over $\mathcal{T}$;
   - $B^2(\mathbf{w})+V(\mathbf{w})$ = squared distance between $F(\mathbf{x},\mathcal{T})$ and $\mathbb{E}[d\mid\mathbf{x}]$, averaged over $\mathcal{T}$.

In parallel, in parameter-estimation language, the mean-square error of a linear estimator decomposes as

$$\mathbb{E}\left[\|\hat{\mathbf{w}} - \mathbf{w}_o\|^2\right] = \underbrace{\|\mathbb{E}[\hat{\mathbf{w}}] - \mathbf{w}_o\|^2}_{\text{Bias}^2} + \underbrace{\operatorname{tr}\left(\operatorname{Cov}(\hat{\mathbf{w}})\right)}_{\text{Variance}},$$

which is the same tradeoff expressed in the parameter space: the bias is the difference between the expected estimate and the true optimal parameter, while the variance measures the volatility of the estimate around its expected value. Ridge regularization adds bias but reduces variance; with $W$ free parameters, a common rule of thumb (Widrow) is that about $N \approx 10W$ examples are needed for roughly $10\%$ test error.

### 4. The bias–variance dilemma

In a complex physical model that learns by example with a training sample of **limited size**, the price for achieving a **small bias** is a **large variance**. Only when the training sample becomes **infinitely large** can both bias and variance be eliminated at the same time. This is the **bias–variance dilemma**, whose consequence is prohibitively slow convergence (Geman et al., 1992).

The dilemma may be circumvented by **purposely introducing bias**, which can eliminate the variance or reduce it significantly. The bias built into the design of the physical model must be harmless. In pattern classification, for example, the bias is harmless in the sense that it contributes significantly to the mean-square error only if we try to infer regressions outside the anticipated class.

In general, the bias must be **designed** for each specific application, for example by using a **constrained** network architecture, which usually performs better than a general-purpose architecture. Regularization is another way of introducing such controlled bias: the prior term restricts the family of admissible functions, reducing variance at the cost of a small bias.

**Conclusion.** With a finite training sample, minimizing the empirical cost leaves an approximation error (bias) and an estimation error (variance). The natural measure decomposes as $L_{\mathrm{av}}=B^2(\hat{\mathbf{w}})+V(\hat{\mathbf{w}})$, where bias is the inability of the physical model to approximate the regression function and variance is the inadequacy of the finite-sample knowledge. Reducing one typically increases the other — the bias–variance dilemma — so good generalization requires a deliberate, application-specific balance, often achieved by intentionally introducing harmless bias through constrained architectures or regularization.

---

### Q7. Explain the instrumental-variables method. Derive the effect of additive noise in the regressor on the maximum-likelihood estimator, show that noise acts as a regularizer, state the properties of an instrumental vector, and derive the instrumental-variables estimator. [10 marks]

**Answer.**

### 1. Motivation: noisy regressor

In studying the linear regression model — first from Bayesian theory (Section 2.3), then from least squares (Section 2.4) — both approaches were seen to yield the same solution for $\mathbf{w}$: Eq. (2.29) for the regularized model and Eq. (2.32) for the unregularized version. Both formulas were derived for a **Gaussian environment**, on the premise that the regressor $\mathbf{x}$ and the desired response $d$ are both **noiseless**.

What if the regressor can be observed only in the presence of **additive noise**, as happens in practice? The **noisy regressor** is then

$$\mathbf{z}_i = \mathbf{x}_i + \mathbf{v}_i \tag{2.50}$$

where $\mathbf{v}_i$ is the measurement noise associated with the observation of $\mathbf{x}_i$ in the $i$th realization of $\mathcal{T}$.

### 2. Effect of regressor noise on the ML estimator

If the unregularized formula of Eq. (2.32) were applied, the modified solution would be

$$\hat{\mathbf{w}}_{\mathrm{ML}} = \hat{\mathbf{R}}_{zz}^{-1}\,\hat{\mathbf{r}}_{dz} \tag{2.51}$$

where $\hat{\mathbf{R}}_{zz}$ is the time-averaged correlation function of the noisy regressor $\mathbf{z}$, and $\hat{\mathbf{r}}_{dz}$ is the corresponding time-averaged cross-correlation function between $d$ and $\mathbf{z}$. For simplicity, the dependence of these correlation functions on the training-sample size is ignored. Assuming the measurement noise vector $\mathbf{v}$ is **white noise** with zero mean and correlation matrix $\sigma_v^2\mathbf{I}$,

$$\hat{\mathbf{R}}_{zz} = \hat{\mathbf{R}}_{xx} + \sigma_v^2\mathbf{I}$$

and

$$\hat{\mathbf{r}}_{dz} = \hat{\mathbf{r}}_{dx}.$$

Hence the maximum-likelihood estimator becomes

$$\hat{\mathbf{w}}_{\mathrm{ML}} = \left(\hat{\mathbf{R}}_{xx} + \sigma_v^2\mathbf{I}\right)^{-1}\hat{\mathbf{r}}_{dx} \tag{2.52}$$

In mathematical terms this is identical to the MAP formula of Eq. (2.29) with the regularization parameter $\lambda$ set equal to the noise variance $\sigma_v^2$. Hence:

> **Noise acts as a regularizer.** The presence of additive noise in the regressor $\mathbf{z}$ (with the right noise variance) has the **beneficial effect of stabilizing** the maximum-likelihood estimator, but at the expense of **introducing a bias** into the solution.

This is quite an ironic statement: the addition of noise acts as a **regularizer (stabilizer)**. The estimator of Eq. (2.52) is therefore biased but better conditioned than the noiseless estimator of Eq. (2.32).

### 3. The method of instrumental variables

Suppose the requirement is a solution for $\mathbf{w}$ that is desirably **asymptotically unbiased**. Then one may resort to the **method of instrumental variables** (Young, 1984). The method introduces a set of instrumental variables, denoted by the vector $\hat{\mathbf{x}}$, having the same dimensionality as the noisy regressor $\mathbf{z}$ and satisfying two properties.

**Property 1.** The instrumental vector $\hat{\mathbf{x}}$ is **highly correlated** with the noiseless regressor $\mathbf{x}$:

$$\mathbb{E}[x_j\hat{x}_k] \neq 0 \qquad \text{for all } j \text{ and } k \tag{2.53}$$

where $x_j$ is the $j$th element of $\mathbf{x}$ and $\hat{x}_k$ is the $k$th element of $\hat{\mathbf{x}}$. Equivalently, the cross-correlation matrix $\mathbb{E}[\hat{\mathbf{x}}\mathbf{x}^T]$ must be nonsingular.

**Property 2.** The instrumental vector $\hat{\mathbf{x}}$ and the measurement noise vector $\mathbf{v}$ are **statistically independent**:

$$\mathbb{E}[v_j\hat{x}_k] = 0 \qquad \text{for all } j \text{ and } k \tag{2.54}$$

Equivalently, $\mathbb{E}[\hat{\mathbf{x}}\mathbf{v}^T]=\mathbf{0}$.

Equipped with an instrumental vector satisfying these properties, compute two correlation functions:

1. the cross-correlation matrix between the noisy regressor $\mathbf{z}$ and the instrumental vector $\hat{\mathbf{x}}$,

$$\hat{\mathbf{R}}_{z\hat{x}} = \sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T \tag{2.55}$$

where $\mathbf{z}_i$ is the $i$th regressor of the noisy training sample $\{\mathbf{z}_i,d_i\}_{i=1}^{N}$ and $\hat{\mathbf{x}}_i$ is the corresponding instrumental vector;

2. the cross-correlation vector between the desired response $d$ and the instrumental vector,

$$\hat{\mathbf{r}}_{d\hat{x}} = \sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i \tag{2.56}$$

Given these two measurements, the modified formula is

$$\begin{aligned}
\hat{\mathbf{w}}(N) &= \hat{\mathbf{R}}_{z\hat{x}}^{-1}\,\hat{\mathbf{r}}_{d\hat{x}} \\
&= \left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T\right)^{-1}\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i\right)
\end{aligned} \tag{2.57}$$

for computing an estimate of $\mathbf{w}$ (Young, 1984). Unlike the ML solution of Eq. (2.51), the instrumental-variables formula of Eq. (2.57) provides an **asymptotically unbiased** estimate of $\mathbf{w}$.

### 4. Obtaining instrumental variables

The key issue in applying the method is **how to obtain or generate variables** satisfying Properties 1 and 2. In **time-series analysis**, the resolution of this issue is surprisingly straightforward (Young, 1984). A common choice is a delayed version of the noisy regressor, for example $\hat{\mathbf{x}}_i = \mathbf{z}_{i-1}$: a delayed sample is correlated with the underlying noiseless regressor but is uncorrelated with the current measurement noise.

### 5. Comparison of the estimators

| Estimator | Regressor used | Formula | Property |
|---|---|---|---|
| ML / ordinary least squares | Noiseless $\mathbf{x}$ | $\hat{\mathbf{w}}_{\mathrm{ML}}=\hat{\mathbf{R}}_{xx}^{-1}\hat{\mathbf{r}}_{dx}$ | Asymptotically unbiased; may be unstable |
| ML with noisy regressor | Noisy $\mathbf{z}=\mathbf{x}+\mathbf{v}$ | $\hat{\mathbf{w}}_{\mathrm{ML}}=(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I})^{-1}\hat{\mathbf{r}}_{dx}$ | Stabilized by noise, but biased; equivalent to MAP with $\lambda=\sigma_v^2$ |
| Instrumental variables | Noisy $\mathbf{z}$ plus instrument $\hat{\mathbf{x}}$ | $\hat{\mathbf{w}}(N)=\hat{\mathbf{R}}_{z\hat{x}}^{-1}\hat{\mathbf{r}}_{d\hat{x}}$ | Asymptotically unbiased; instrument must satisfy Eqs. (2.53) and (2.54) |

Noise in the regressor therefore plays a dual role: it acts like Tikhonov regularization and stabilizes the estimate, but it destroys asymptotic unbiasedness unless an instrumental variable is used. The IV method reintroduces unbiasedness by correlating the noisy regressor with an instrument that is clean of the measurement noise.

**Conclusion.** With $\mathbf{z}_i=\mathbf{x}_i+\mathbf{v}_i$ and white measurement noise, the ML estimator becomes $(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I})^{-1}\hat{\mathbf{r}}_{dx}$, exactly the MAP estimator with $\lambda=\sigma_v^2$; the noise stabilizes but biases. To regain asymptotic unbiasedness, the instrumental-variables method uses a vector $\hat{\mathbf{x}}$ correlated with the true regressor, Eq. (2.53), and independent of the noise, Eq. (2.54). The resulting estimator $\hat{\mathbf{w}}(N)=(\sum_i\hat{\mathbf{x}}_i\mathbf{z}_i^T)^{-1}(\sum_i\hat{\mathbf{x}}_i d_i)$ is asymptotically unbiased, and suitable instruments can often be obtained by delaying the noisy regressor in time-series applications.

---

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Explain the regression problem and why linear regression models are studied. What is model building? [5 marks]

**Answer.**

**Model building.** Model building is the statistical task of finding relationships among a set of random variables. In **regression**, a special form of function approximation, one variable is of particular interest and is called the **dependent variable** or **response** $d$. The remaining variables are the **independent variables** or **regressors** $\mathbf{x}$; they explain or predict the statistical behavior of the response.

The dependence of $d$ on $\mathbf{x}$ includes an additive **expectational error** (explanatory error) $\varepsilon$, which accounts for uncertainty in the formulation of the model. Such a model is a **regression model**.

**Two classes of regression model.**

- **Linear regression model:** the response depends linearly on the regressors. Its statistical analysis is mathematically tractable.
- **Nonlinear regression model:** the response depends nonlinearly on the regressors. Its analysis is mathematically difficult.

The linear model is studied first because its tractability allows two complementary derivations of the same parameter estimator:

1. a **Bayesian derivation** leading to the maximum a posteriori (MAP) estimate;
2. the **method of least squares**, an algebraic estimation procedure.

For the special case of a Gaussian environment, the two approaches give the same solution.

**Conclusion.** Regression seeks a relationship between a response and one or more regressors, with an additive error term. Linear regression is studied first because it permits exact statistical treatment and reveals the equivalence between Bayesian MAP estimation and regularized least squares.

---

### Short Q2. Define the linear regression model, its terms and joint statistics, and distinguish the ensemble solution from the time-averaged solution. [5 marks]

**Answer.**

**Linear regression model.** For a regressor $\mathbf{x}=[x_1,\dots,x_M]^T$, the response is modeled as

$$d=\sum_{j=1}^{M}w_jx_j+\varepsilon=\mathbf{w}^T\mathbf{x}+\varepsilon \tag{2.3}$$

where:

- $d$ is the scalar **response**;
- $\mathbf{x}$ is the $M\times1$ **regressor** vector;
- $\mathbf{w}=[w_1,\dots,w_M]^T$ is the **parameter vector**, fixed but unknown (stationary environment);
- $\varepsilon$ is the **expectational error**, with zero mean and variance $\sigma^2$;
- $M$, the dimension of $\mathbf{x}$ and $\mathbf{w}$, is the **model order**.

![Figure 2.1 — (a) Unknown stationary stochastic environment. (b) Linear regression model of the environment.](images/fig-2-1.png)

**Parameter-estimation problem.** Given the joint statistics of $\mathbf{X}$ and $D$, estimate $\mathbf{w}$. The joint statistics are:

1. the correlation matrix $\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}\mathbf{x}^T]$ of the regressor;
2. the variance $\sigma_d^2=\mathbb{E}[d^2]$ of the response;
3. the cross-correlation vector $\mathbf{r}_{dx}=\mathbb{E}[\mathbf{x}d]$.

The means of both $\mathbf{x}$ and $d$ are assumed zero.

**Ensemble solution.** Minimizing the mean-square error over the ensemble gives the normal equations

$$\mathbf{R}_{xx}\mathbf{w}_o=\mathbf{r}_{dx}
\quad\Rightarrow\quad
\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}.$$

**Time-averaged solution.** In practice the ensemble statistics are unknown. From a training sample $\{\mathbf{x}_i,d_i\}_{i=1}^{N}$ we form the estimates

$$\hat{\mathbf{R}}_{xx}(N)=\frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i\mathbf{x}_i^T,
\qquad
\hat{\mathbf{r}}_{dx}(N)=\frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i d_i.$$

Solving the sample normal equations gives the method-of-least-squares estimate

$$\hat{\mathbf{w}}(N)=\hat{\mathbf{R}}_{xx}^{-1}(N)\,\hat{\mathbf{r}}_{dx}(N).$$

**Conclusion.** The linear regression model is $d=\mathbf{w}^T\mathbf{x}+\varepsilon$ with zero-mean error and fixed unknown parameters. The ensemble solution uses $\mathbf{R}_{xx}$ and $\mathbf{r}_{dx}$, while its sample counterpart replaces them by time averages over the training data.

---

### Short Q3. State Bayes's theorem for parameter estimation and define the likelihood, prior, posterior, and evidence. Distinguish between ML and MAP estimation. [5 marks]

**Answer.**

**Bayes's theorem for parameter estimation.** The Bayesian approach treats the unknown parameter vector as a random vector and quantifies uncertainty about it through probability densities. Bayes's theorem states

$$\pi(\mathbf{w}\mid d,\mathbf{x})
=\frac{p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x})\,\pi(\mathbf{w})}{p_D(d)} \tag{2.7}$$

where the conditioning pair $(\mathbf{x},d)$ is the observation.

**The four densities.**

- **Observation density / likelihood:** $p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x})$, also written $l(\mathbf{w}\mid d,\mathbf{x})$. It measures how well candidate $\mathbf{w}$ explains the observed response $d$ for regressor $\mathbf{x}$.
- **Prior:** $\pi(\mathbf{w})$, the information about $\mathbf{w}$ before any observations.
- **Posterior:** $\pi(\mathbf{w}\mid d,\mathbf{x})$, the density of $\mathbf{w}$ after observing the response and regressor.
- **Evidence:** $p_D(d)$, the normalizing constant for estimation of $\mathbf{w}$.

Since the evidence does not depend on $\mathbf{w}$,

$$\pi(\mathbf{w}\mid d,\mathbf{x})\propto l(\mathbf{w}\mid d,\mathbf{x})\,\pi(\mathbf{w}), \tag{2.9}$$

that is, **posterior $\propto$ likelihood $\times$ prior**.

**ML versus MAP.**

- **Maximum-likelihood (ML) estimate:**
$$\mathbf{w}_{\mathrm{ML}}=\arg\max_{\mathbf{w}}l(\mathbf{w}\mid d,\mathbf{x}).$$
It uses only the observation model and ignores the prior. It may therefore be unstable or nonunique because it relies solely on the training data.

- **Maximum a posteriori (MAP) estimate:**
$$\mathbf{w}_{\mathrm{MAP}}=\arg\max_{\mathbf{w}}\pi(\mathbf{w}\mid d,\mathbf{x})
=\arg\max_{\mathbf{w}}\log\pi(\mathbf{w}\mid d,\mathbf{x}).$$
It incorporates both the likelihood and the prior, so it exploits more information and enforces uniqueness and stability when the prior is properly chosen. Its cost is that a suitable prior must be available or assumed.

**Conclusion.** Bayesian parameter estimation combines the likelihood with a prior to obtain the posterior. ML maximizes the likelihood alone; MAP maximizes the posterior and thus incorporates additional prior knowledge, at the cost of needing a prior.

---

### Short Q4. Derive the MAP estimator of the parameter vector for a Gaussian environment. State the assumptions and final equation. [5 marks]

**Answer.**

**Assumptions.**

1. The $N$ examples in $\mathcal{T}=\{\mathbf{x}_i,d_i\}_{i=1}^{N}$ are independent and identically distributed (iid).
2. The expectational error is Gaussian with zero mean and common variance $\sigma^2$:
   $$\varepsilon_i\sim\mathcal{N}(0,\sigma^2).$$
   Hence $d_i=\mathbf{w}^T\mathbf{x}_i+\varepsilon_i$ is Gaussian with mean $\mathbf{w}^T\mathbf{x}_i$ and variance $\sigma^2$.
3. The environment is stationary, and the prior on $\mathbf{w}$ is Gaussian: its elements are iid with zero mean and common variance $\sigma_w^2$:
   $$\pi(\mathbf{w})=\frac{1}{(\sqrt{2\pi}\sigma_w)^M}\exp\!\left(-\frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2\right).$$

**Likelihood.** Because the errors are iid Gaussian,

$$l(\mathbf{w}\mid d,\mathbf{x})
=\frac{1}{(\sqrt{2\pi}\sigma)^N}\exp\!\left(-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2\right).$$

**Posterior.** Multiplying by the prior gives

$$\pi(\mathbf{w}\mid d,\mathbf{x})\propto
\exp\!\left[-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2
-\frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2\right].$$

Maximizing the log posterior is equivalent to minimizing

$$\mathcal{E}(\mathbf{w})=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2
+\frac{\lambda}{2}\|\mathbf{w}\|^2,
\qquad \lambda=\frac{\sigma^2}{\sigma_w^2}. \tag{2.28}$$

Differentiating with respect to $\mathbf{w}$ and setting the gradient to zero yields the regularized normal equation, whose solution is

$$\boxed{\hat{\mathbf{w}}_{\mathrm{MAP}}(N)
=\left[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N)},
\qquad \lambda=\frac{\sigma^2}{\sigma_w^2} \tag{2.29}$$

where $\hat{\mathbf{R}}_{xx}(N)=\frac{1}{N}\sum_i\mathbf{x}_i\mathbf{x}_i^T$ and $\hat{\mathbf{r}}_{dx}(N)=\frac{1}{N}\sum_i\mathbf{x}_i d_i$.

**Conclusion.** Under Gaussian iid errors and a zero-mean Gaussian prior of variance $\sigma_w^2$, MAP estimation gives the regularized normal equation with $\lambda=\sigma^2/\sigma_w^2$. The prior adds $\lambda\mathbf{I}$ to the correlation matrix, stabilizing the inversion.

---

### Short Q5. Interpret the regularization parameter $\lambda$ in MAP estimation and explain the stability–bias tradeoff. [5 marks]

**Answer.**

In the Gaussian MAP solution,

$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N)
=\left[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N),
\qquad \lambda=\frac{\sigma^2}{\sigma_w^2},$$

the parameter $\lambda$ controls how strongly the prior penalizes large parameter values.

**Meaning of limits.**

- **$\lambda\to0$:** This occurs when $\sigma_w^2$ is very large, so the prior is nearly uniform over a wide range of $\mathbf{w}$. The prior contributes essentially no information, and the MAP estimator reduces to the **ML / ordinary least-squares estimator**
  $$\hat{\mathbf{w}}_{\mathrm{ML}}(N)=\hat{\mathbf{R}}_{xx}^{-1}(N)\hat{\mathbf{r}}_{dx}(N).$$
  It relies entirely on the training sample and is asymptotically unbiased, but may be unstable or nonunique when $\hat{\mathbf{R}}_{xx}$ is ill-conditioned or the sample is small.

- **$\lambda$ large (theoretical limit $\lambda\to\infty$):** No confidence is placed in the observation model; the penalty $\frac{\lambda}{2}\|\mathbf{w}\|^2$ dominates and forces $\mathbf{w}\to\mathbf{0}$. In practice, a large $\lambda$ shrinks the estimate toward zero.

- **Intermediate $\lambda$:** The added term $\lambda\mathbf{I}$ increases every diagonal element of $\hat{\mathbf{R}}_{xx}$, improving its conditioning and shrinking the solution. The estimate becomes unique and more stable against noise and finite-sample variation, but it is pulled away from the data-driven ML solution and is therefore **biased**.

**Conclusion.** $\lambda=\sigma^2/\sigma_w^2$ sets the balance between fidelity to the data and penalty on large weights. Regularization improves stability and conditioning at the cost of introducing bias: this is the **stability–bias tradeoff** of MAP estimation.

---

### Short Q6. Show the relationship between regularized least-squares estimation and MAP estimation. [5 marks]

**Answer.**

**Ordinary least squares.** The squared-error cost over the training sample is

$$\mathcal{E}_0(\mathbf{w})=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2. \tag{2.35}$$

Minimizing it gives the ordinary least-squares estimator, which is identical to the ML estimator for a Gaussian likelihood. It depends only on the training data and may lack uniqueness and stability.

**Structural regularization.** Add a penalty on the squared Euclidean norm of the parameter vector:

$$\begin{aligned}
\mathcal{E}(\mathbf{w})
&=\mathcal{E}_0(\mathbf{w})+\frac{\lambda}{2}\|\mathbf{w}\|^2 \\
&=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2
+\frac{\lambda}{2}\|\mathbf{w}\|^2.
\end{aligned} \tag{2.36}$$

The term $\frac{\lambda}{2}\|\mathbf{w}\|^2$ is **structural regularization**, and $\lambda$ is the regularization parameter. Differentiating and setting the gradient to zero gives

$$\left(\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right)\mathbf{w}=\hat{\mathbf{r}}_{dx}(N),$$

so the **regularized least-squares (RLS)** solution is

$$\hat{\mathbf{w}}_{\mathrm{RLS}}(N)=\left[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N).$$

**Equivalence to MAP.** For a Gaussian prior with zero mean and variance $\sigma_w^2$,

$$\lambda=\frac{\sigma^2}{\sigma_w^2},$$

and the MAP estimator has exactly the same formula. Thus:

- The MAP viewpoint is **probabilistic/Bayesian**: the penalty comes from a Gaussian prior multiplied by a Gaussian likelihood.
- The regularized least-squares viewpoint is **algebraic**: the penalty is added by design to control complexity and improve conditioning.
- Both minimize the same objective and yield the same estimator; when $\lambda=0$, both reduce to ordinary least squares / ML.

**Conclusion.** Regularized least squares and Gaussian MAP estimation are two equivalent descriptions of one estimator. The regularization term $\frac{\lambda}{2}\|\mathbf{w}\|^2$ is the algebraic counterpart of the negative log of a zero-mean Gaussian prior, and both solutions satisfy $[\hat{\mathbf{R}}_{xx}+\lambda\mathbf{I}]\mathbf{w}=\hat{\mathbf{r}}_{dx}$.

---

### Short Q7. Compare ordinary least squares, ridge/regularized least squares, and the MAP estimator. [5 marks]

**Answer.**

| Method | Objective minimized | Solution | Properties |
|---|---|---|---|
| **Ordinary least squares / ML** | $\mathcal{E}_0(\mathbf{w})=\frac12\sum_i(d_i-\mathbf{w}^T\mathbf{x}_i)^2$ | $\hat{\mathbf{w}}=\hat{\mathbf{R}}_{xx}^{-1}\hat{\mathbf{r}}_{dx}$ | Data-only; asymptotically unbiased; may be unstable or nonunique if $\hat{\mathbf{R}}_{xx}$ is ill-conditioned |
| **Regularized least squares / ridge** | $\mathcal{E}(\mathbf{w})=\mathcal{E}_0(\mathbf{w})+\frac{\lambda}{2}\|\mathbf{w}\|^2$ | $\hat{\mathbf{w}}=(\hat{\mathbf{R}}_{xx}+\lambda\mathbf{I})^{-1}\hat{\mathbf{r}}_{dx}$ | Adds $\lambda\mathbf{I}$; stabilizes and shrinks weights; introduces bias |
| **MAP (Gaussian prior)** | Maximize log posterior $\propto-\frac{1}{2\sigma^2}\sum_i e_i^2-\frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2$ | Same as RLS with $\lambda=\sigma^2/\sigma_w^2$ | Probabilistic justification for the ridge penalty; Gaussian error and Gaussian prior assumptions |

**Key relationships.**

- When $\lambda=0$ (uniform prior, $\sigma_w^2\to\infty$), ridge and MAP both reduce to ordinary least squares/ML.
- For a zero-mean Gaussian prior with variance $\sigma_w^2$ and Gaussian noise variance $\sigma^2$, MAP gives exactly the ridge solution with $\lambda=\sigma^2/\sigma_w^2$.
- Adding $\lambda\mathbf{I}$ shifts the eigenvalues of $\hat{\mathbf{R}}_{xx}$ upward, improving conditioning and reducing variance, but biases the estimate toward zero.

**Conclusion.** Ordinary least squares minimizes only the data-fitting term; regularized least squares adds a squared-norm penalty; and Gaussian MAP supplies the probabilistic derivation of that same penalty. They form a single family, with $\lambda$ controlling the move from data-only estimation to stronger prior influence.

---

### Short Q8. Describe the least-squares classification experiment on the double-moon problem and compare it with the perceptron. [5 marks]

**Answer.**

Haykin repeats the **double-moon** classification experiment, this time using the **method of least squares** rather than the perceptron. The training and test data are the same double-moon sets.

**Case $d=1$ (linearly separable).** The least-squares decision boundary is linear, but it has a **positive slope** because least squares discovers the asymmetric positioning of the two moons. The perceptron boundary for the same problem is parallel to the $x$-axis and ignores this asymmetry.

- The perceptron classifies all test points correctly (0% error).
- Least squares incurs **0.8% classification error**, despite the classes being linearly separable.

![Figure 2.2 — Least Squares classification of the double-moon of Fig. 1.8 with distance $d=1$.](images/fig-2-2.png)

**Case $d=-4$ (not linearly separable).** Both methods are linear classifiers and both make errors. Least squares gives **9.5% error**, slightly worse than the perceptron's **9.3%** for the same setting.

![Figure 2.3 — Least-squares classification of the double-moon of Fig. 1.8 with distance $d=-4$.](images/fig-2-3.png)

**Differences.**

- Least squares computes the decision boundary in **one shot**; the perceptron is iterative.
- The perceptron constructs any separating hyperplane when the data are separable, whereas least squares minimizes squared error, which need not maximize classification margin or achieve zero classification error.
- Both produce linear boundaries, but because their objectives differ they can yield different boundaries and different error rates.

**Conclusion.** Least squares and the perceptron are both linear classifiers that operate differently. For separable moons ($d=1$) least squares gave 0.8% error versus 0% for the perceptron; for $d=-4$ least squares gave 9.5% versus 9.3%. Least squares is noniterative but optimizes squared error rather than classification error directly.

---

### Short Q9. Explain the minimum-description-length (MDL) principle and how it is used for model-order selection. [5 marks]

**Answer.**

**Motivation.** A linear model can be used for **synthesis** (generating data from assigned parameters and white noise) or for **analysis** (estimating parameters from finite data). Model selection asks which model order best explains the data. The **minimum-description-length (MDL) principle**, pioneered by Rissanen, treats learning as **data compression**.

**Kolmogorov complexity.** The algorithmic complexity of a data sequence is the length of the shortest binary program that prints the sequence and halts. MDL draws on two insights:

1. learning is a search for regularity in data;
2. regularity can be identified with the ability to compress the data.

The MDL principle therefore chooses the hypothesis that compresses the data sequence the most, while also encoding the hypothesis itself so that a decoder can recover the data without knowing it in advance.

**Two-part code.** For a probabilistic model $p$ and data $d$, minimize the sum of the description length of the model $L_1(p)$ and the description length of the data given the model $L_2(d\mid p)$:

$$L_{12}(p,d)=L_1(p)+L_2(d\mid p).$$

**Model-order selection.** For linear regression models of increasing order $k$, the MDL criterion is to choose $k$ minimizing

$$\min_k\left\{
-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\pi(\mathbf{w}^{(k)})\right)
+\frac{k}{2}\log(N)+O(k)
\right\}. \tag{2.37}$$

This has two parts:

- an **error term** $-\log(p(d_i\mid\mathbf{w}^{(k)})\pi(\mathbf{w}^{(k)}))$, which measures fit of model and data;
- a **hypothesis complexity term** $\frac{k}{2}\log N+O(k)$, which penalizes model order.

**Attributes.** When two models fit equally well, MDL chooses the **simplest** one — a precise form of **Occam's razor**. MDL model selection is also **consistent**: as the sample size increases it converges to the true model order.

**Conclusion.** MDL views learning as finding the model that gives the shortest two-part description of the model plus the data. It selects model order by balancing fit (error term) against complexity ($\frac{k}{2}\log N$), implementing Occam's razor and yielding a consistent estimator.

---

### Short Q10. Explain the finite sample-size bias–variance dilemma in linear regression. [5 marks]

**Answer.**

**The problem.** Maximum-likelihood/ordinary least-squares estimation relies completely on the training sample $\mathcal{T}$. With a finite sample, the estimate may be unstable or nonunique — an **overfitting** problem.

Consider a physical model $F(\mathbf{x},\hat{\mathbf{w}})$ that approximates the true regression function $f(\mathbf{x},\mathbf{w})$. Its natural prediction-error measure, after removing the irreducible error variance, decomposes as

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}),F(\mathbf{x},\hat{\mathbf{w}})\bigr)
=B^2(\hat{\mathbf{w}})+V(\hat{\mathbf{w}}) \tag{2.47}$$

where

$$B(\hat{\mathbf{w}})=\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]-\mathbb{E}[d\mid\mathbf{x}] \tag{2.48}$$

is the **bias**, and

$$V(\hat{\mathbf{w}})=\mathbb{E}_{\mathcal{T}}\left[\left(F(\mathbf{x},\mathcal{T})-\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]\right)^2\right] \tag{2.49}$$

is the **variance**.

**Interpretation.**

- **Bias** is the **approximation error**: the inability of the model class to represent the true regression function.
- **Variance** is the **estimation error**: the sensitivity of the learned model to the particular training sample.

![Figure 2.4 — (a) Mathematical model of a stochastic environment, parameterized by the vector $\mathbf{w}$. (b) Physical model of the environment, where $\hat{\mathbf{w}}$ is an estimate of the unknown parameter vector $\mathbf{w}$.](images/fig-2-4.png)

![Figure 2.5 — Decomposition of the natural measure $L_{\mathrm{av}}(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}}))$ into bias and variance terms for linear regression models.](images/fig-2-5.png)

**Bias–variance dilemma.** For a finite training sample, achieving **small bias** generally requires a complex model, which has **large variance**; a simple model has **small variance** but **large bias**. Both bias and variance can be made small together only when the training sample becomes infinitely large. This is the **bias–variance dilemma** (Geman et al., 1992).

**Circumventing the dilemma.** One can **purposely introduce a harmless bias** through the design of the model (for example, a constrained architecture or regularization). This reduces variance and can lower overall prediction error. The introduced bias must not seriously degrade performance on the anticipated class of inputs.

**Conclusion.** With finite data, total prediction error is bias squared plus variance. Bias is approximation error and variance is estimation error; reducing one typically increases the other, so a well-designed model deliberately trades a little bias for a larger reduction in variance.

---

### Short Q11. What happens when the regressor is noisy? Show that noise acts as a regularizer. [5 marks]

**Answer.**

**Noisy regressor model.** Suppose the true regressor $\mathbf{x}_i$ cannot be observed directly; instead we observe

$$\mathbf{z}_i=\mathbf{x}_i+\mathbf{v}_i \tag{2.50}$$

where $\mathbf{v}_i$ is additive measurement noise. If ordinary least squares/ML is applied to the noisy regressor, it gives

$$\hat{\mathbf{w}}_{\mathrm{ML}}=\hat{\mathbf{R}}_{zz}^{-1}\hat{\mathbf{r}}_{dz}. \tag{2.51}$$

Assume $\mathbf{v}$ is zero-mean **white noise** with correlation matrix $\sigma_v^2\mathbf{I}$, independent of $\mathbf{x}$. Then

$$\hat{\mathbf{R}}_{zz}=\mathbb{E}[\mathbf{z}\mathbf{z}^T]
=\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I},
\qquad
\hat{\mathbf{r}}_{dz}=\hat{\mathbf{r}}_{dx}.$$

Therefore

$$\hat{\mathbf{w}}_{\mathrm{ML}}
=\left(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I}\right)^{-1}\hat{\mathbf{r}}_{dx}. \tag{2.52}$$

**Noise as a regularizer.** Compare this with the MAP/ridge estimator

$$\hat{\mathbf{w}}_{\mathrm{MAP}}
=\left(\hat{\mathbf{R}}_{xx}+\lambda\mathbf{I}\right)^{-1}\hat{\mathbf{r}}_{dx}.
$$

Equation (2.52) is identical to the MAP formula with regularization parameter

$$\lambda=\sigma_v^2.$$

Thus the presence of additive noise in the regressor **stabilizes** the estimator, because $\sigma_v^2\mathbf{I}$ improves the conditioning of the matrix being inverted. However, this stabilization comes at the expense of **introducing bias** into the estimate.

This is an ironic result: adding noise acts like a **regularizer**.

**Conclusion.** With a noisy regressor $\mathbf{z}=\mathbf{x}+\mathbf{v}$ and white measurement noise of variance $\sigma_v^2$, the ML/least-squares estimator becomes $(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I})^{-1}\hat{\mathbf{r}}_{dx}$, exactly the MAP estimator with $\lambda=\sigma_v^2$. Noise stabilizes the solution but biases it.

---

### Short Q12. Explain the method of instrumental variables and derive its estimator. [5 marks]

**Answer.**

**Purpose.** When the regressor is noisy ($\mathbf{z}_i=\mathbf{x}_i+\mathbf{v}_i$), ordinary least squares is stabilized by the noise but becomes biased. The **method of instrumental variables** (Young, 1984) seeks an **asymptotically unbiased** estimate using an auxiliary vector $\hat{\mathbf{x}}$ of the same dimension as $\mathbf{z}$.

**Conditions for a valid instrument.**

1. **Correlated with the true regressor:** $\hat{\mathbf{x}}$ must be highly correlated with $\mathbf{x}$:
   $$\mathbb{E}[x_j\hat{x}_k]\neq0 \quad\text{for all }j,k, \tag{2.53}$$
   equivalently, $\mathbb{E}[\hat{\mathbf{x}}\mathbf{x}^T]$ is nonsingular.

2. **Uncorrelated with the measurement noise:** $\hat{\mathbf{x}}$ and $\mathbf{v}$ must be statistically independent:
   $$\mathbb{E}[v_j\hat{x}_k]=0 \quad\text{for all }j,k. \tag{2.54}$$

**Estimator.** Compute two correlation quantities:

$$\hat{\mathbf{R}}_{z\hat{x}}=\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T, \tag{2.55}$$

the cross-correlation matrix between the noisy regressor and the instrument, and

$$\hat{\mathbf{r}}_{d\hat{x}}=\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i, \tag{2.56}$$

the cross-correlation vector between the response and the instrument. The instrumental-variables estimator is then

$$\boxed{
\hat{\mathbf{w}}(N)
=\hat{\mathbf{R}}_{z\hat{x}}^{-1}\hat{\mathbf{r}}_{d\hat{x}}
=\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T\right)^{-1}
\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i\right)} \tag{2.57}$$

Unlike the ordinary noisy-regressor ML estimator, this estimate is **asymptotically unbiased**.

**Obtaining instruments.** In time-series applications a common choice is a delayed version of the noisy regressor, for example $\hat{\mathbf{x}}_i=\mathbf{z}_{i-1}$. A delayed sample is correlated with the underlying noiseless regressor but uncorrelated with the current measurement noise.

**Conclusion.** Instrumental variables correct the bias caused by noise in the regressor. The instrument must correlate with the true regressor and be independent of the measurement noise; the resulting estimator $\hat{\mathbf{R}}_{z\hat{x}}^{-1}\hat{\mathbf{r}}_{d\hat{x}}$ is asymptotically unbiased, and delayed regressors are a practical source of instruments.

