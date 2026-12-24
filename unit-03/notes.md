# Unit 3 — Model Building through Regression

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 5
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 2, pp. 68–90
**Numbering:** section, equation, and figure numbers below are the book's own (Chapter 2).

> [!info] Syllabus topics for this unit
> Introduction · Linear Regression Model: Preliminary Considerations · Maximum A Posteriori Estimation of the Parameter Vector · Relationship Between Regularized Least-Squares Estimation and MAP Estimation · Computer Experiment: Pattern Classification · The Minimum-Description-Length Principle · Finite Sample-Size Considerations · The Instrumental-Variables Method.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $\mathbf{x}$ | regressor (input vector), $\mathbf{x}=[x_1,x_2,\dots,x_M]^T$ |
| $d$ | response (desired response), a scalar |
| $\mathbf{w}$ | parameter vector, $\mathbf{w}=[w_1,w_2,\dots,w_M]^T$ |
| $\varepsilon$ | expectational (explanatory) error |
| $M$ | model order — the common dimension of $\mathbf{x}$ and $\mathbf{w}$ |
| $N$ | number of examples in the training sample |
| $\mathcal{T}$ | training sample $\{\mathbf{x}_i,d_i\}_{i=1}^{N}$ |
| $\mathbf{X},D,E$ | random vector and random variables of the stochastic environment |
| $p_{\mathbf{W},D\mid\mathbf{X}}$ | joint probability density of $\mathbf{W}$ and $D$, given $\mathbf{X}$ |
| $\pi(\mathbf{w})$ | prior density of $\mathbf{w}$ |
| $\pi(\mathbf{w}\mid d,\mathbf{x})$ | posterior density of $\mathbf{w}$ |
| $l(\mathbf{w}\mid d,\mathbf{x})$ | likelihood function |
| $\lambda$ | regularization parameter |
| $\sigma^2$ | variance of the expectational error $\varepsilon$ |
| $\sigma_w^2$ | variance of each element of $\mathbf{w}$ under the prior |
| $\hat{\mathbf{R}}_{xx}(N)$ | time-averaged correlation matrix of the regressor |
| $\hat{\mathbf{r}}_{dx}(N)$ | time-averaged cross-correlation vector of regressor and response |
| $\mathbb{E}$ | statistical expectation over the whole ensemble |
| $\mathbb{E}_{\mathcal{T}}$ | average operator over the training sample $\mathcal{T}$ |
| $\mathcal{E}(\mathbf{w})$ | cost (energy) function |
| $B(\hat{\mathbf{w}}),V(\hat{\mathbf{w}})$ | bias and variance of the approximating function |
| $\mathbf{z}_i$ | noisy regressor |
| $\mathbf{v}_i$ | measurement noise |
| $\hat{\mathbf{x}}$ | instrumental vector |

---

## 2.1 Introduction

The idea of model building appears in practically every discipline that deals with **statistical data analysis**. Suppose we are given a set of random variables and the task is to find the relationships that may exist between them, if any. In **regression**, a special form of function approximation, the scenario is usually the following:

- One of the random variables is of particular interest; it is called the **dependent variable**, or **response**.
- The remaining random variables are called **independent variables**, or **regressors**; their role is to explain or predict the statistical behavior of the response.
- The dependence of the response on the regressors includes an additive **error term**, to account for uncertainties in the way the dependence is formulated.

The error term is called the **expectational error**, or **explanatory error**; both terms are used interchangeably. A model of this kind is called a **regression model**.

There are two classes of regression models:

- In **linear regression models**, the dependence of the response on the regressors is defined by a linear function, which makes their statistical analysis mathematically tractable.
- In **nonlinear regression models**, the dependence is defined by a nonlinear function, which makes the analysis mathematically difficult.

This chapter concentrates on linear regression models; nonlinear regression models are studied in later chapters.

The mathematical tractability of linear regression shows up in two ways. First, **Bayesian theory** is used to derive the **maximum a posteriori** estimate of the vector that parameterizes a linear regression model. Second, the same parameter-estimation problem is viewed through the **method of least squares**, perhaps the oldest parameter-estimation procedure, first derived by Gauss in the early part of the 19th century. The chapter then demonstrates the **equivalence** of the two approaches for the special case of a Gaussian environment.

*(Haykin, pp. 68–69)*

---

## 2.2 Linear Regression Model: Preliminary Considerations

Consider the situation depicted in Fig. 2.1a, where an **unknown stochastic environment** is the focus of attention. The environment is *probed* by applying a set of inputs that constitute the **regressor**

$$\mathbf{x} = [x_1, x_2, \dots, x_M]^T \tag{2.1}$$

where the superscript $T$ denotes matrix **transposition**. The resulting output of the environment, denoted by $d$, is the corresponding **response**; it is assumed to be scalar for convenience of presentation. Ordinarily the functional dependence of $d$ on $\mathbf{x}$ is unknown, so a **linear regression model** is proposed, parameterized as

$$d = \sum_{j=1}^{M} w_j x_j + \varepsilon \tag{2.2}$$

where $w_1,w_2,\dots,w_M$ are a set of **fixed but unknown parameters**, meaning the environment is **stationary**. The additive term $\varepsilon$, representing the expectational error of the model, accounts for our ignorance about the environment. Figure 2.1b gives the signal-flow graph of this input–output behavior.

Using matrix notation, Eq. (2.2) is rewritten in the compact form

$$d = \mathbf{w}^T\mathbf{x} + \varepsilon \tag{2.3}$$

where the regressor $\mathbf{x}$ is defined by Eq. (2.1) and the **parameter vector** $\mathbf{w}$ is

$$\mathbf{w} = [w_1, w_2, \dots, w_M]^T \tag{2.4}$$

Its dimensionality is the same as that of $\mathbf{x}$; the common dimension $M$ is called the **model order**. The term $\mathbf{w}^T\mathbf{x}$ is the **inner product** of $\mathbf{w}$ and $\mathbf{x}$.

![Figure 2.1 — (a) Unknown stationary stochastic environment. (b) Linear regression model of the environment.](images/fig-2-1.png)

Because the environment is stochastic, the regressor $\mathbf{x}$, the response $d$, and the expectational error $\varepsilon$ are **sample values** (single-shot realizations) of the random vector $\mathbf{X}$, the random variable $D$, and the random variable $E$, respectively. Against this background, the problem of interest is:

> [!important] Parameter-estimation problem
> Given the joint statistics of the regressor $\mathbf{X}$ and the corresponding response $D$, estimate the unknown parameter vector $\mathbf{w}$.

By **joint statistics** the book means the following set of statistical parameters:

- the **correlation matrix** of the regressor $\mathbf{X}$;
- the **variance** of the desired response $D$;
- the **cross-correlation vector** of the regressor $\mathbf{X}$ and the desired response $D$.

It is assumed that the means of both $\mathbf{X}$ and $D$ are zero.

Chapter 1 discussed one important facet of Bayesian inference in the context of pattern classification. This chapter studies another facet of Bayesian inference, one that addresses the **parameter-estimation** problem just stated.

*(Haykin, pp. 69–70)*

---

## 2.3 Maximum A Posteriori Estimation of the Parameter Vector

The Bayesian paradigm provides a powerful approach for addressing and quantifying the **uncertainty** that surrounds the choice of the parameter vector $\mathbf{w}$ in the linear regression model of Eq. (2.3). Two remarks are noteworthy:

1. The regressor $\mathbf{X}$ acts as the "excitation," bearing no relation whatsoever to the parameter vector $\mathbf{w}$.
2. Information about the unknown parameter vector $\mathbf{W}$ is contained solely in the desired response $D$, which acts as the "observable" of the environment.

Accordingly, attention focuses on the joint probability density function of $\mathbf{W}$ and $D$, conditional on $\mathbf{X}$. Let this density be denoted by $p_{\mathbf{W},D\mid\mathbf{X}}(\mathbf{w},d\mid\mathbf{x})$. From probability theory it can be expressed as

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

The conditioning response–regressor pair $(\mathbf{x},d)$ is the **observation model**, embodying the response $d$ of the environment due to the regressor $\mathbf{x}$.

The observation density is commonly reformulated as the **likelihood function**

$$l(\mathbf{w}\mid d,\mathbf{x}) = p_{D\mid\mathbf{W},\mathbf{X}}(d\mid\mathbf{w},\mathbf{x}) \tag{2.8}$$

Because the evidence $p_D(d)$ in the denominator of Eq. (2.7) plays the role of a **normalizing constant** as far as estimation of $\mathbf{w}$ is concerned, Eq. (2.7) can be stated in words:

> [!important] Bayes for parameter estimation
> The posterior density of the vector $\mathbf{w}$ parameterizing the regression model is **proportional to the product of the likelihood function and the prior**.

That is,

$$\pi(\mathbf{w}\mid d,\mathbf{x}) \propto l(\mathbf{w}\mid d,\mathbf{x})\,\pi(\mathbf{w}) \tag{2.9}$$

where $\propto$ signifies proportionality.

### Maximum-likelihood and MAP estimates

The likelihood function $l(\mathbf{w}\mid d,\mathbf{x})$, considered on its own, provides the basis for the **maximum-likelihood (ML) estimate** of $\mathbf{w}$:

$$\mathbf{w}_{\mathrm{ML}} = \arg\max_{\mathbf{w}} l(\mathbf{w}\mid d,\mathbf{x}) \tag{2.10}$$

For a more profound estimate, however, we look to the posterior density $\pi(\mathbf{w}\mid d,\mathbf{x})$. The **maximum a posteriori (MAP) estimate** is defined by

$$\mathbf{w}_{\mathrm{MAP}} = \arg\max_{\mathbf{w}} \pi(\mathbf{w}\mid d,\mathbf{x}) \tag{2.11}$$

The MAP estimator is more profound than the ML estimator for two reasons:

1. The Bayesian paradigm for parameter estimation, rooted in Bayes's theorem as in Eq. (2.7) and exemplified by Eq. (2.11), **exploits all the conceivable information** about the parameter vector $\mathbf{w}$. In contrast, the ML estimator of Eq. (2.10) lies on the *fringe* of the Bayesian paradigm, ignoring the prior.
2. The ML estimator relies solely on the observation model $(d,\mathbf{x})$ and may therefore lead to a **nonunique solution**. To enforce uniqueness and stability, the prior $\pi(\mathbf{w})$ has to be incorporated into the estimator; this is precisely what the MAP estimator does.

The challenge in applying MAP estimation is how to come up with an appropriate prior, which makes MAP more computationally demanding than ML.

From a computational perspective it is usually more convenient to work with the **logarithm** of the posterior density rather than the density itself. This is permitted because the logarithm is a monotonically increasing function of its argument. Hence the MAP estimator can be written as

$$\mathbf{w}_{\mathrm{MAP}} = \arg\max_{\mathbf{w}} \log\bigl(\pi(\mathbf{w}\mid d,\mathbf{x})\bigr) \tag{2.12}$$

where "log" denotes the natural logarithm. A similar statement applies to the ML estimator.

### Parameter estimation in a Gaussian environment

Let $\mathbf{x}_i$ and $d_i$ denote the regressor applied to the environment and the resulting response on the $i$th trial of an experiment. Let the experiment be repeated a total of $N$ times. The training sample available for parameter estimation is

$$\mathcal{T} = \{\mathbf{x}_i, d_i\}_{i=1}^{N} \tag{2.13}$$

Three assumptions are made.

> [!note] Assumption 1 — Statistical independence and identical distribution
> The $N$ examples constituting the training sample are statistically **independent and identically distributed (iid)**.

> [!note] Assumption 2 — Gaussianity
> The environment responsible for generating the training sample $\mathcal{T}$ is **Gaussian distributed**.

More specifically, the expectational error in the linear regression model of Eq. (2.3) is described by a Gaussian density of zero mean and common variance $\sigma^2$:

$$p_E(\varepsilon_i) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{\varepsilon_i^2}{2\sigma^2}\right), \qquad i=1,2,\dots,N \tag{2.14}$$

> [!note] Assumption 3 — Stationarity
> The environment is **stationary**: the parameter vector $\mathbf{w}$ is *fixed but unknown* throughout the $N$ trials.

More specifically, the $M$ elements of $\mathbf{w}$ are themselves assumed iid, each governed by a Gaussian density of zero mean and common variance $\sigma_w^2$. The prior for the $k$th element is therefore

$$\pi(w_k) = \frac{1}{\sqrt{2\pi}\,\sigma_w}\exp\!\left(-\frac{w_k^2}{2\sigma_w^2}\right), \qquad k=1,2,\dots,M \tag{2.15}$$

Rewriting Eq. (2.3) for the $i$th trial,

$$d_i = \mathbf{w}^T\mathbf{x}_i + \varepsilon_i, \qquad i=1,2,\dots,N \tag{2.16}$$

where $d_i$, $\mathbf{x}_i$, and $\varepsilon_i$ are sample values of $D$, $\mathbf{X}$, and $E$. Under Assumption 2,

$$\mathbb{E}[E_i] = 0, \qquad \text{for all } i \tag{2.17}$$

and

$$\operatorname{var}[E_i] = \mathbb{E}[E_i^2] = \sigma^2, \qquad \text{for all } i \tag{2.18}$$

It follows from Eq. (2.16) that, for a given regressor $\mathbf{x}_i$,

$$\mathbb{E}[D_i] = \mathbf{w}^T\mathbf{x}_i, \qquad i=1,2,\dots,N \tag{2.19}$$

$$\begin{aligned}
\operatorname{var}[D_i] &= \mathbb{E}\bigl[(D_i - \mathbb{E}[D_i])^2\bigr] \\
&= \mathbb{E}[E_i^2] \\
&= \sigma^2
\end{aligned} \tag{2.20}$$

In light of Eq. (2.14), the likelihood function for the $i$th trial is

$$l(\mathbf{w}\mid d_i,\mathbf{x}_i) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{1}{2\sigma^2}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right), \quad i=1,2,\dots,N \tag{2.21}$$

Invoking the iid characterization of Assumption 1, the overall likelihood function for the experiment is

$$\begin{aligned}
l(\mathbf{w}\mid d,\mathbf{x}) &= \prod_{i=1}^{N} l(\mathbf{w}\mid d_i,\mathbf{x}_i) \\
&= \frac{1}{(\sqrt{2\pi}\sigma)^N}\prod_{i=1}^{N}\exp\!\left(-\frac{1}{2\sigma^2}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right) \\
&= \frac{1}{(\sqrt{2\pi}\sigma)^N}\exp\!\left(-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2\right)
\end{aligned} \tag{2.22}$$

which accounts for the total empirical knowledge about $\mathbf{w}$ contained in the training sample $\mathcal{T}$ of Eq. (2.13).

The only other source of information is the prior $\pi(\mathbf{w})$. Invoking Eq. (2.15) and the iid characterization of the $M$ elements of $\mathbf{w}$ under Assumption 3,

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

2. the $M$-by-$M$ **identity matrix** $\mathbf{I}$, whose $M$ diagonal elements are unity and whose remaining elements are zero;

3. the **time-averaged $M$-by-1 cross-correlation vector** of the regressor and the desired response,

$$\hat{\mathbf{r}}_{dx}(N) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{x}_i d_i \tag{2.31}$$

> [!warning] Printing defect in this copy
> The PDF of the textbook garbles the factor $1/N$ in Eqs. (2.30) and (2.31) into a dash, and Eq. (2.30) additionally shows a spurious second summation. The time-averaged forms above are the ones required by the normal equation (2.33) and by the regularized solution (2.29).

Both $\hat{\mathbf{R}}_{xx}(N)$ and $\hat{\mathbf{r}}_{dx}(N)$ are averaged over all $N$ examples of the training sample $\mathcal{T}$ — hence the term **time averaged**.

Suppose a large value is assigned to the variance $\sigma_w^2$, which implicitly says that the prior distribution of each element of $\mathbf{w}$ is essentially **uniform** over a wide range of possible values. Then the parameter $\lambda$ is essentially zero, and Eq. (2.29) reduces to the **ML estimate**

$$\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \hat{\mathbf{R}}_{xx}^{-1}(N)\,\hat{\mathbf{r}}_{dx}(N) \tag{2.32}$$

This supports the earlier point: the ML estimator relies solely on the observation model exemplified by the training sample $\mathcal{T}$. In the statistics literature on linear regression, the equation

$$\hat{\mathbf{R}}_{xx}(N)\,\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \hat{\mathbf{r}}_{dx}(N) \tag{2.33}$$

is commonly called the **normal equation**; the ML estimator is its solution.

The ML estimator is **unbiased** in the sense that, for an infinitely large training sample, it converges to the parameter vector $\mathbf{w}$ of the unknown stochastic environment, provided the regressor $\mathbf{x}(n)$ and the response $d(n)$ are drawn from **jointly ergodic processes**, in which time averages may be substituted for ensemble averages. Under this condition (Problem 2.4),

$$\lim_{N\to\infty}\hat{\mathbf{w}}_{\mathrm{ML}}(N) = \mathbf{w}$$

In contrast, the MAP estimator of Eq. (2.29) is a **biased** estimator. Hence:

> [!important] Stability versus bias
> In improving the stability of the maximum-likelihood estimator through the use of regularization (i.e., the incorporation of prior knowledge), the resulting maximum a posteriori estimator becomes **biased**.

In short, there is a **tradeoff between stability and bias**.

*(Haykin, pp. 71–76)*

---

## 2.4 Relationship Between Regularized Least-Squares Estimation and MAP Estimation

The parameter vector $\mathbf{w}$ can be approached in another way, by focusing on a **cost function** $\mathcal{E}_0(\mathbf{w})$ defined as the squared expectational errors summed over the $N$ experimental trials:

$$\mathcal{E}_0(\mathbf{w}) = \sum_{i=1}^{N}\varepsilon_i^2(\mathbf{w})$$

The argument $\mathbf{w}$ of $\varepsilon_i(\mathbf{w})$ stresses that the uncertainty in the regression model is due to $\mathbf{w}$. Rearranging Eq. (2.16),

$$\varepsilon_i(\mathbf{w}) = d_i - \mathbf{w}^T\mathbf{x}_i, \qquad i=1,2,\dots,N \tag{2.34}$$

Substituting into $\mathcal{E}_0(\mathbf{w})$ yields

$$\mathcal{E}_0(\mathbf{w}) = \frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 \tag{2.35}$$

which relies solely on the training sample $\mathcal{T}$. Minimizing this cost function with respect to $\mathbf{w}$ yields a formula for the **ordinary least-squares estimator** identical to the maximum-likelihood estimator of Eq. (2.32), and hence there is a distinct possibility of obtaining a solution that lacks **uniqueness and stability**.

To overcome this problem, the customary practice is to expand the cost function of Eq. (2.35) by adding a new term:

$$\begin{aligned}
\mathcal{E}(\mathbf{w}) &= \mathcal{E}_0(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2 \\
&= \frac{1}{2}\sum_{i=1}^{N}\left(d_i - \mathbf{w}^T\mathbf{x}_i\right)^2 + \frac{\lambda}{2}\|\mathbf{w}\|^2
\end{aligned} \tag{2.36}$$

This is identical to the function defined in Eq. (2.28). The inclusion of the squared Euclidean norm $\|\mathbf{w}\|^2$ is called **structural regularization**, and the scalar $\lambda$ is the **regularization parameter**.

- When $\lambda=0$, we have complete confidence in the observation model exemplified by $\mathcal{T}$.
- When $\lambda=\infty$, we have no confidence in the observation model.
- In practice, $\lambda$ is chosen somewhere between these two limiting cases.

For a prescribed value of $\lambda$, the solution of the **regularized method of least squares**, obtained by minimizing Eq. (2.36) with respect to $\mathbf{w}$, is identical to the MAP estimate of Eq. (2.29). This particular solution is called the **regularized least-squares (RLS) solution**.

The equivalence can be seen directly: differentiating Eq. (2.36) and setting the gradient to zero gives

$$\left(\hat{\mathbf{R}}_{xx}(N) + \lambda\mathbf{I}\right)\mathbf{w} = \hat{\mathbf{r}}_{dx}(N),$$

which is solved by Eq. (2.29). Regularized least squares and MAP estimation are therefore two descriptions of the same estimator: one algebraic, one probabilistic.

*(Haykin, pp. 76–77)*

---

## 2.5 Computer Experiment: Pattern Classification

This section repeats the pattern-classification experiment of Chapter 1, where the perceptron algorithm was used. The double-moon structure providing the training and test data is again that of Fig. 1.8. This time, however, the **method of least squares** performs the classification.

Figure 2.2 shows the result for separation distance $d=1$. The decision boundary constructed by least squares is linear but has a **positive slope**, because the method discovers the asymmetric positioning of the two moons. The corresponding perceptron result for the same setting was Fig. 1.9.

![Figure 2.2 — Least Squares classification of the double-moon of Fig. 1.8 with distance $d=1$.](images/fig-2-2.png)

Three observations follow from comparing the two figures:

1. The decision boundaries constructed by the two algorithms are both **linear**, which is intuitively satisfying. The least-squares algorithm discovers the asymmetric manner in which the two moons are positioned relative to each other, as seen by the positive slope of the boundary in Fig. 2.2. The perceptron algorithm **completely ignores this asymmetry**, constructing a boundary parallel to the $x$-axis.
2. For $d=1$ the two moons are linearly separable. The perceptron responds perfectly; the method of least squares, in discovering the asymmetric feature, ends up misclassifying the test data and incurs a classification error of **0.8%**.
3. Unlike the perceptron algorithm, the method of least squares computes the decision boundary in **one shot**.

Figure 2.3 shows the results for separation distance $d=-4$. There is now a noticeable increase in classification error, namely **9.5%**. Compared with the **9.3%** error of the perceptron for the same setting (Fig. 1.10), the least-squares performance has **degraded slightly**.

![Figure 2.3 — Least-squares classification of the double-moon of Fig. 1.8 with distance $d=-4$.](images/fig-2-3.png)

> [!important] Conclusion from Sections 1.5 and 2.5
> Although the perceptron and the least-squares algorithms are both linear, they **operate differently** in performing the task of pattern classification.

*(Haykin, pp. 77–79)*

---

## 2.6 The Minimum-Description-Length Principle

A stochastic process represented by a linear model may be used for **synthesis** or for **analysis**:

- In **synthesis**, a desired time series is generated by assigning values to the model parameters and feeding the model with **white noise** of zero mean and prescribed variance. The resulting model is a **generative model**.
- In **analysis**, the model parameters are **estimated** by processing a given time series of finite length, using the Bayesian approach or the regularized method of least squares.

Because estimation is statistical, an appropriate measure of the fit between model and observed data is needed. This second problem is **model selection**: for example, estimating the number of degrees of freedom (adjustable parameters) of the model, or its general structure.

Many model-selection methods exist, each with its own goal, and they can yield widely different results on the same data set (Grünwald, 2007). This section describes a well-proven method, the **minimum-description-length (MDL) principle**, pioneered by Rissanen (1978).

### Kolmogorov complexity

The inspiration for MDL is traced to **Kolmogorov complexity theory**, in which complexity is defined as follows (Kolmogorov, 1965; Li and Vitányi, 1993; Cover and Thomas, 2006; Grünwald, 2007):

> [!important] Algorithmic (descriptive) complexity
> The algorithmic complexity of a data sequence is the **length of the shortest binary computer program** that prints out the sequence and then halts.

What is remarkable about this definition is that it looks to the computer, the most general form of data compressor, rather than to a probability distribution, for its basis.

Using Kolmogorov complexity, one may develop a **theory of idealized inductive inference** whose goal is to find "regularity" in a data sequence. The idea of viewing learning as a search for regularity provided Rissanen's first insight. His second insight is that **regularity itself may be identified with the "ability to compress."**

The MDL principle combines these two insights to view **learning as data compression**, which teaches the following:

> [!important] MDL principle
> Given a set of hypotheses $\mathcal{H}$, and a data sequence $d$, we should try to find the particular hypothesis — or some combination of hypotheses in $\mathcal{H}$ — that **compresses the data sequence $d$ the most**.

Here the symbol $d$ for a sequence should not be confused with the symbol $d$ used earlier for the desired response.

Several versions of MDL exist. The book focuses on the oldest, simplest, and best-known version: the **simplistic two-part code MDL principle** for probabilistic modeling. "Simplistic" means the codewords under consideration are not determined in an optimal fashion. The terms "code" and "codewords" pertain to encoding the data sequence in the shortest, or **least redundant**, manner.

Suppose a candidate model or model class $\mathcal{M}$ is given. All elements of $\mathcal{M}$ are probabilistic sources, so a point hypothesis is denoted $p$ rather than $\mathcal{H}$. We look for the probability density function $p\in\mathcal{M}$ that best explains a given data sequence $d$. The two-part code MDL principle tells us to minimize the description length of $p$, denoted $L_1(p)$, plus the description length of $d$ when encoded with the help of $p$, denoted $L_2(d\mid p)$:

$$L_{12}(p,d) = L_1(p) + L_2(d\mid p)$$

and to pick the particular $p\in\mathcal{M}$ that minimizes $L_{12}(p,d)$.

It is crucial that $p$ itself be encoded as well. In finding the hypothesis that compresses $d$ the most, the data must be encoded so that a decoder can retrieve it **even without knowing the hypothesis in advance**. This can be done by explicitly encoding the hypothesis, as in the two-part code principle, or by other means such as averaging over hypotheses (Grünwald, 2007).

### Model-order selection

Let $\mathcal{M}^{(1)},\mathcal{M}^{(2)},\dots,\mathcal{M}^{(k)},\dots$ denote a family of linear regression models associated with parameter vectors $\mathbf{w}^{(k)}\in\mathcal{W}^{k}$, where the model order $k=1,2,\dots$; the weight spaces $\mathcal{W}^{(1)},\mathcal{W}^{(2)},\dots,\mathcal{W}^{(k)},\dots$ are of increasing dimensionality. The issue is to identify the model that best explains the unknown environment responsible for generating the training sample $\{\mathbf{x}_i,d_i\}_{i=1}^{N}$, where $\mathbf{x}_i$ is the stimulus and $d_i$ the corresponding response. This is the **model-order selection problem**.

Working through the statistical characterization of the composite length $L_{12}(p,d)$, the two-part code MDL principle says to pick the $k$th model that is the **minimizer**

$$\min_{k}\left\{-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\,\pi(\mathbf{w}^{(k)})\right) + \frac{k}{2}\log(N) + O(k)\right\}, \quad k=1,2,\dots;\ i=1,2,\dots,N \tag{2.37}$$

where $\pi(\mathbf{w}^{(k)})$ is the prior distribution of $\mathbf{w}^{(k)}$, and the last term is of order $k$ (Rissanen, 1989; Grünwald, 2007). For large $N$ this last term is overwhelmed by the second term $\frac{k}{2}\log(N)$. The expression is usually partitioned into two parts:

- the **error term**, $-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\,\pi(\mathbf{w}^{(k)})\right)$, which relates to the model **and** the data;
- the **hypothesis complexity term**, $\frac{k}{2}\log(N)+O(k)$, which relates to the model **alone**.

In practice the $O(k)$ term is often ignored when applying Eq. (2.37), with mixed results; the reason is that the $O(k)$ term can be rather large. For **linear regression models**, however, it can be explicitly and efficiently computed, and the resulting procedures tend to work quite well.

The expression of Eq. (2.37) **without the prior distribution** $\pi(\mathbf{w}^{(k)})$ was first formulated by Rissanen (1978).

If Eq. (2.37) has more than one minimizer, pick the model with the **smallest hypothesis complexity term**. If that still leaves several candidates, there is no further choice but to work with one of them (Grünwald, 2007).

### Attributes of the MDL principle

Two attributes stand out (Grünwald, 2007):

1. When two models fit the data equally well, MDL picks the **simplest** one, in the sense that it allows a shorter description of the data. MDL thus implements a precise form of **Occam's razor**:

> [!note] Occam's razor
> Accept the simplest explanation that fits the data.

2. MDL is a **consistent** model-selection estimator: it converges to the true model order as the sample size increases.

Perhaps the most significant point is that, in nearly all applications of MDL, few if any anomalous results or models with undesirable properties have been reported.

*(Haykin, pp. 79–82)*

---

## 2.7 Finite Sample-Size Considerations

A serious limitation of the maximum-likelihood or ordinary least-squares approach is the **nonuniqueness and instability** of the solution, attributed to complete reliance on the observation model (the training sample $\mathcal{T}$). These traits are also called an **overfitting** problem. To probe this issue, consider the **generic regressive model**

$$d = f(\mathbf{x},\mathbf{w}) + \varepsilon \tag{2.38}$$

where $f(\mathbf{x},\mathbf{w})$ is a deterministic function of the regressor $\mathbf{x}$ for some $\mathbf{w}$ parameterizing the model, and $\varepsilon$ is the expectational error. This model, depicted in Fig. 2.4a, is a **mathematical description** of a stochastic environment; its purpose is to *explain* or *predict* the response $d$ produced by $\mathbf{x}$.

Figure 2.4b is the corresponding **physical model** of the environment, where $\hat{\mathbf{w}}$ denotes an **estimate** of the unknown parameter vector $\mathbf{w}$. The purpose of the second model is to **encode the empirical knowledge** represented by the training sample $\mathcal{T}$:

$$\mathcal{T} \;\rightarrow\; \hat{\mathbf{w}} \tag{2.39}$$

The physical model thus provides an **approximation** to the regression model of Fig. 2.4a. Let the actual response of the physical model to input $\mathbf{x}$ be

$$y = F(\mathbf{x},\hat{\mathbf{w}}) \tag{2.40}$$

where $F(\cdot,\hat{\mathbf{w}})$ is the input–output function realized by the physical model, and $y$ is a sample value of the random variable $Y$. Given the training sample $\mathcal{T}$ of Eq. (2.39), the estimator $\hat{\mathbf{w}}$ minimizes the cost function

$$\mathcal{E}(\hat{\mathbf{w}}) = \frac{1}{2}\sum_{i=1}^{N}\left(d_i - F(\mathbf{x}_i,\hat{\mathbf{w}})\right)^2 \tag{2.41}$$

The factor $\frac{1}{2}$ is used for consistency with earlier notation. Apart from this scaling, the cost is the squared difference between the environmental (desired) response $d$ and the actual response $y$ of the physical model, computed over the entire training sample $\mathcal{T}$.

![Figure 2.4 — (a) Mathematical model of a stochastic environment, parameterized by the vector $\mathbf{w}$. (b) Physical model of the environment, where $\hat{\mathbf{w}}$ is an estimate of the unknown parameter vector $\mathbf{w}$.](images/fig-2-4.png)

### Two different expectations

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

### Bias–variance dilemma

From Eq. (2.38), $f(\mathbf{x},\mathbf{w})$ equals the conditional expectation $\mathbb{E}[d\mid\mathbf{x}]$. The squared distance of Eq. (2.45) can therefore be redefined as

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}})\bigr) = \mathbb{E}_{\mathcal{T}}\left[\left(\mathbb{E}[d\mid\mathbf{x}] - F(\mathbf{x},\mathcal{T})\right)^2\right] \tag{2.46}$$

This is the average value of the estimation error between the regression function $f(\mathbf{x},\mathbf{w})=\mathbb{E}[d\mid\mathbf{x}]$ and the approximating function $F(\mathbf{x},\hat{\mathbf{w}})$, evaluated over the entire training sample $\mathcal{T}$. The conditional mean $\mathbb{E}[d\mid\mathbf{x}]$ has a **constant** expectation with respect to $\mathcal{T}$.

Write

$$\mathbb{E}[d\mid\mathbf{x}] - F(\mathbf{x},\mathcal{T}) = \left(\mathbb{E}[d\mid\mathbf{x}] - \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right]\right) + \left(\mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right] - F(\mathbf{x},\mathcal{T})\right)$$

where the average $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$ has been added and subtracted. Proceeding as in the derivation of Eq. (2.43) from Eq. (2.42), Eq. (2.46) becomes the sum of two terms (Problem 2.5):

$$L_{\mathrm{av}}\bigl(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\mathcal{T})\bigr) = B^2(\hat{\mathbf{w}}) + V(\hat{\mathbf{w}}) \tag{2.47}$$

where the **bias** and **variance** are

$$B(\hat{\mathbf{w}}) = \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right] - \mathbb{E}[d\mid\mathbf{x}] \tag{2.48}$$

and

$$V(\hat{\mathbf{w}}) = \mathbb{E}_{\mathcal{T}}\left[\left(F(\mathbf{x},\mathcal{T}) - \mathbb{E}_{\mathcal{T}}\left[F(\mathbf{x},\mathcal{T})\right]\right)^2\right] \tag{2.49}$$

> [!warning] Printing defect in this copy
> The textbook prints Eq. (2.49) twice, once for the bias and once for the variance, so that Eq. (2.48) is missing. The bias is Eq. (2.48) and the variance is Eq. (2.49) in the intended sequence.

Two observations follow:

1. The first term, $B(\hat{\mathbf{w}})$, is the **bias** of the average value of the approximating function $F(\mathbf{x},\mathcal{T})$ measured with respect to the regression function $f(\mathbf{x},\mathbf{w})=\mathbb{E}[d\mid\mathbf{x}]$. It represents the inability of the physical model defined by $F(\mathbf{x},\hat{\mathbf{w}})$ to accurately approximate the regression function; the bias is therefore an **approximation error**.
2. The second term, $V(\hat{\mathbf{w}})$, is the **variance** of $F(\mathbf{x},\mathcal{T})$ measured over the entire training sample $\mathcal{T}$. It represents the inadequacy of the empirical knowledge contained in $\mathcal{T}$ about $f(\mathbf{x},\mathbf{w})$; the variance is therefore a manifestation of **estimation error**.

Figure 2.5 illustrates the relations between the target (desired) and approximating functions and shows how the estimation errors — bias and variance — accumulate. To achieve good overall performance, both $B(\hat{\mathbf{w}})$ and $V(\hat{\mathbf{w}})$ would have to be small.

![Figure 2.5 — Decomposition of the natural measure $L_{\mathrm{av}}(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}}))$, defined in Eq. (2.46), into bias and variance terms for linear regression models.](images/fig-2-5.png)

In a complex physical model that learns by example with a training sample of **limited size**, the price for achieving a **small bias** is a **large variance**. Only when the training sample becomes **infinitely large** can both bias and variance be eliminated at the same time. This is the **bias–variance dilemma**, whose consequence is prohibitively slow convergence (Geman et al., 1992).

The dilemma may be circumvented by **purposely introducing bias**, which can eliminate the variance or reduce it significantly. The bias built into the design of the physical model must be harmless. In pattern classification, for example, the bias is harmless in the sense that it contributes significantly to the mean-square error only if we try to infer regressions outside the anticipated class.

Explanatory notes on Fig. 2.5:

1. The shaded inner space is a **subset** of the outer space. The outer space represents the ensemble of regression functions $f(\cdot,\mathbf{w})$; the inner space represents the ensemble of approximating functions $F(\cdot,\hat{\mathbf{w}})$.
2. The figure shows **three points**, two fixed and one random:
   - $\mathbb{E}[d\mid\mathbf{x}]$ — a fixed point, averaged over the outer space;
   - $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$ — a second fixed point, averaged over the inner space;
   - $F(\mathbf{x},\mathcal{T})$ — randomly distributed inside the inner space.
3. The statistical parameters embodied in the figure are:
   - $B(\mathbf{w})$ = bias, the distance between $\mathbb{E}[d\mid\mathbf{x}]$ and $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$;
   - $V(\mathbf{w})$ = variance, the squared distance between $F(\mathbf{x},\mathcal{T})$ and $\mathbb{E}_{\mathcal{T}}[F(\mathbf{x},\mathcal{T})]$, averaged over $\mathcal{T}$;
   - $B^2(\mathbf{w})+V(\mathbf{w})$ = squared distance between $F(\mathbf{x},\mathcal{T})$ and $\mathbb{E}[d\mid\mathbf{x}]$, averaged over $\mathcal{T}$.

In general, the bias must be **designed** for each specific application, for example by using a **constrained** network architecture, which usually performs better than a general-purpose architecture.

*(Haykin, pp. 82–86)*

---

## 2.8 The Instrumental-Variables Method

In studying the linear regression model — first from Bayesian theory (Section 2.3), then from least squares (Section 2.4) — both approaches were seen to yield the same solution for $\mathbf{w}$: Eq. (2.29) for the regularized model and Eq. (2.32) for the unregularized version. Both formulas were derived for a **Gaussian environment**, on the premise that the regressor $\mathbf{x}$ and the desired response $d$ are both **noiseless**.

What if the regressor can be observed only in the presence of **additive noise**, as happens in practice? The **noisy regressor** is then

$$\mathbf{z}_i = \mathbf{x}_i + \mathbf{v}_i \tag{2.50}$$

where $\mathbf{v}_i$ is the measurement noise associated with the observation of $\mathbf{x}_i$ in the $i$th realization of $\mathcal{T}$.

If the unregularized formula of Eq. (2.32) were applied, the modified solution would be

$$\hat{\mathbf{w}}_{\mathrm{ML}} = \hat{\mathbf{R}}_{zz}^{-1}\,\hat{\mathbf{r}}_{dz} \tag{2.51}$$

where $\hat{\mathbf{R}}_{zz}$ is the time-averaged correlation function of the noisy regressor $\mathbf{z}$, and $\hat{\mathbf{r}}_{dz}$ is the corresponding time-averaged cross-correlation function between $d$ and $\mathbf{z}$. For simplicity, the dependence of these correlation functions on the training-sample size is ignored. Assuming the measurement noise vector $\mathbf{v}$ is **white noise** with zero mean and correlation matrix $\sigma_v^2\mathbf{I}$,

$$\hat{\mathbf{R}}_{zz} = \hat{\mathbf{R}}_{xx} + \sigma_v^2\mathbf{I}$$

and

$$\hat{\mathbf{r}}_{dz} = \hat{\mathbf{r}}_{dx}$$

Hence the maximum-likelihood estimator becomes

$$\hat{\mathbf{w}}_{\mathrm{ML}} = \left(\hat{\mathbf{R}}_{xx} + \sigma_v^2\mathbf{I}\right)^{-1}\hat{\mathbf{r}}_{dx} \tag{2.52}$$

In mathematical terms this is identical to the MAP formula of Eq. (2.29) with the regularization parameter $\lambda$ set equal to the noise variance $\sigma_v^2$. Hence:

> [!important] Noise acts as a regularizer
> The presence of additive noise in the regressor $\mathbf{z}$ (with the right noise variance) has the **beneficial effect of stabilizing** the maximum-likelihood estimator, but at the expense of **introducing a bias** into the solution.

This is quite an ironic statement: the addition of noise acts as a **regularizer (stabilizer)**.

### Instrumental variables

Suppose the requirement is a solution for $\mathbf{w}$ that is desirably **asymptotically unbiased**. Then one may resort to the **method of instrumental variables** (Young, 1984). The method introduces a set of instrumental variables, denoted by the vector $\hat{\mathbf{x}}$, having the same dimensionality as the noisy regressor $\mathbf{z}$ and satisfying two properties.

> [!note] Property 1
> The instrumental vector $\hat{\mathbf{x}}$ is **highly correlated** with the noiseless regressor $\mathbf{x}$:
> $$\mathbb{E}[x_j\hat{x}_k] \neq 0 \qquad \text{for all } j \text{ and } k \tag{2.53}$$
> where $x_j$ is the $j$th element of $\mathbf{x}$ and $\hat{x}_k$ is the $k$th element of $\hat{\mathbf{x}}$.

> [!note] Property 2
> The instrumental vector $\hat{\mathbf{x}}$ and the measurement noise vector $\mathbf{v}$ are **statistically independent**:
> $$\mathbb{E}[v_j\hat{x}_k] = 0 \qquad \text{for all } j \text{ and } k \tag{2.54}$$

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

for computing an estimate of $\mathbf{w}$ (Young, 1984). Unlike the ML solution of Eq. (2.51), the instrumental-variables formula of Eq. (2.57) provides an **asymptotically unbiased** estimate of $\mathbf{w}$ (see Problem 2.7).

The key issue in applying the method is **how to obtain or generate variables** satisfying Properties 1 and 2. In **time-series analysis**, the resolution of this issue is surprisingly straightforward (Young, 1984).

*(Haykin, pp. 86–88)*

---

## 2.9 Summary and Discussion

This chapter studied the method of least squares for linear regression from two different yet complementary viewpoints:

- **Bayesian theory**, where the **maximum a posteriori estimate** of the unknown parameters is the objective. This approach requires knowledge of the prior distribution of the parameters; the presentation was demonstrated for a Gaussian environment.
- **Regularization theory**, where the cost function minimized with respect to the parameters has two components: the squared explanatory errors summed over the training data, and a regularizing term defined by the squared Euclidean norm of the parameter vector.

For the special case of a Gaussian prior with zero mean and variance $\sigma_w^2$, the regularization parameter $\lambda$ is **inversely proportional to** $\sigma_w^2$. Consequently, when $\sigma_w^2$ is very large — the unknown parameters are uniformly distributed over a wide range — the estimate is defined by the **normal equation**

$$\hat{\mathbf{w}} = \hat{\mathbf{R}}_{xx}^{-1}\hat{\mathbf{r}}_{dx}$$

where $\hat{\mathbf{R}}_{xx}$ is the time-averaged correlation matrix of $\mathbf{x}$ and $\hat{\mathbf{r}}_{dx}$ is the corresponding time-averaged cross-correlation vector between $\mathbf{x}$ and $d$. Both are computed from the training sample $\{\mathbf{x}_i,d_i\}_{i=1}^{N}$ and therefore depend on its size $N$. This formula is identical to the maximum-likelihood solution that assumes a **uniform** prior.

Three other important issues were discussed:

- the **minimum-description-length (MDL)** criterion for model-order selection — the size of the unknown parameter vector in a linear regression model;
- the **bias–variance dilemma**: with a finite sample, one must trade the variance of the estimate against its bias. The bias is the difference between the expected value of the parameter estimate and the true value; the variance measures the "volatility" of the estimate around its expected value;
- the **method of instrumental variables**, needed when the observables in the training sample are noisy — a situation that arises in practice.

*(Haykin, pp. 88–89)*

---

## Key takeaways

- A **linear regression model** relates a scalar response $d$ to a regressor $\mathbf{x}$ through $d=\mathbf{w}^T\mathbf{x}+\varepsilon$, with $\mathbf{w}$ fixed but unknown (stationary environment) and $\varepsilon$ the expectational error.
- Bayesian estimation starts from **Bayes's theorem**: the posterior is proportional to the likelihood times the prior, Eq. (2.9).
- The **ML estimate** maximizes the likelihood alone; the **MAP estimate** maximizes the posterior and therefore incorporates prior knowledge. MAP is more profound but requires a prior and is computationally more demanding.
- Under the Gaussian assumptions (iid samples, Gaussian error with variance $\sigma^2$, Gaussian iid parameters with variance $\sigma_w^2$), MAP yields
$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N)=\left[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right]^{-1}\hat{\mathbf{r}}_{dx}(N),\qquad \lambda=\frac{\sigma^2}{\sigma_w^2}.$$
- The **regularized least-squares** solution is exactly the MAP solution for a Gaussian prior: the penalty $\frac{\lambda}{2}\|\mathbf{w}\|^2$ is **structural regularization**. As $\lambda\to 0$ (uniform prior) the solution becomes the ML/ordinary least-squares estimate $\hat{\mathbf{R}}_{xx}^{-1}\hat{\mathbf{r}}_{dx}$.
- Regularization buys **stability at the cost of bias**. The ML estimator is asymptotically unbiased; the MAP estimator is biased.
- In the double-moon experiment, least squares and the perceptron are both linear but behave differently: at $d=1$, least squares has **0.8%** error (perceptron perfect); at $d=-4$, least squares has **9.5%** error versus the perceptron's **9.3%**.
- The **MDL principle** views learning as data compression. Its two-part code form minimizes
$$\min_k\left\{-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\pi(\mathbf{w}^{(k)})\right)+\frac{k}{2}\log(N)+O(k)\right\},$$
balancing an **error term** against a **hypothesis complexity term**. It implements Occam's razor and is a consistent model-order estimator.
- With a finite sample, the natural measure of prediction error decomposes as
$$L_{\mathrm{av}}=B^2(\hat{\mathbf{w}})+V(\hat{\mathbf{w}}),$$
where the **bias** is the approximation error and the **variance** is the estimation error. Reducing one typically increases the other — the **bias–variance dilemma**.
- A **noisy regressor** $\mathbf{z}_i=\mathbf{x}_i+\mathbf{v}_i$ turns the ML solution into $(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I})^{-1}\hat{\mathbf{r}}_{dx}$, identical to MAP with $\lambda=\sigma_v^2$: noise regularizes but biases.
- The **instrumental-variables** estimator
$$\hat{\mathbf{w}}(N)=\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T\right)^{-1}\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i\right)$$
uses a vector correlated with the true regressor but independent of the noise, and is asymptotically unbiased.

## Syllabus checklist

| Syllabus topic | Where covered |
|---|---|
| Introduction | 2.1 |
| Linear Regression Model: Preliminary Considerations | 2.2 |
| Maximum A Posteriori Estimation of the Parameter Vector | 2.3 |
| Relationship Between Regularized Least-Squares Estimation and MAP Estimation | 2.4 |
| Computer Experiment: Pattern Classification | 2.5 |
| The Minimum-Description-Length Principle | 2.6 |
| Finite Sample-Size Considerations | 2.7 |
| The Instrumental-Variables Method | 2.8 |
| *Supporting material:* summary and discussion | 2.9 |
