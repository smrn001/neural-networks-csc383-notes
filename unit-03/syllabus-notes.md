# Unit 3 — Model Building through Regression (Exam-Focused)

**Source:** Haykin, Ch. 2, pp. 68–90

---

## 1. Introduction

**Linear regression model:**
$$d = \mathbf{w}^T\mathbf{x} + \varepsilon, \quad \mathbb{E}[\varepsilon]=0, \; \mathbb{E}[\varepsilon^2]=\sigma^2$$
- $\mathbf{x}$ = regressor (input), $d$ = response (scalar)
- $\mathbf{w}$ = parameter vector (unknown, fixed)
- $\varepsilon$ = expectational error (model mismatch + noise)

**Cost function (expected risk):**
$$\mathcal{E}(\mathbf{w}) = \mathbb{E}[(d - \mathbf{w}^T\mathbf{x})^2] = \sigma_d^2 - 2\mathbf{w}^T\mathbf{r}_{dx} + \mathbf{w}^T\mathbf{R}_{xx}\mathbf{w}$$

---

## 2. Linear Regression: Preliminary Considerations

### Normal Equations (Wiener-Hopf)
$$\mathbf{R}_{xx}\mathbf{w}_o = \mathbf{r}_{dx}$$
$$\mathbf{R}_{xx} = \mathbb{E}[\mathbf{x}\mathbf{x}^T], \quad \mathbf{r}_{dx} = \mathbb{E}[d\mathbf{x}]$$

### Wiener Solution (Optimal MMSE)
$$\mathbf{w}_o = \mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$$
**Minimum cost:** $\mathcal{E}_{\min} = \sigma_d^2 - \mathbf{r}_{dx}^T\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$

### Time-Averaged Estimates (from $\mathcal{T}=\{\mathbf{x}_i,d_i\}_{i=1}^N$)
$$\hat{\mathbf{R}}_{xx} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i\mathbf{x}_i^T, \quad \hat{\mathbf{r}}_{dx} = \frac{1}{N}\sum_{i=1}^N d_i\mathbf{x}_i$$
**Sample Wiener:** $\hat{\mathbf{w}} = \hat{\mathbf{R}}_{xx}^{-1}\hat{\mathbf{r}}_{dx}$

---

## 3. Maximum A Posteriori (MAP) Estimation

### Bayesian Framework
- Prior: $\pi(\mathbf{w})$ (e.g., $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_w^2\mathbf{I})$)
- Likelihood: $p(\mathcal{D}|\mathbf{w}) = \prod \mathcal{N}(d_i | \mathbf{w}^T\mathbf{x}_i, \sigma^2)$
- **MAP:** $\mathbf{w}_{\text{MAP}} = \arg\max_{\mathbf{w}} \, p(\mathcal{D}|\mathbf{w})\pi(\mathbf{w})$

### Gaussian Case → Ridge Regression
Minimize:
$$J(\mathbf{w}) = \frac{1}{2\sigma^2}\sum (d_i - \mathbf{w}^T\mathbf{x}_i)^2 + \frac{1}{2\sigma_w^2}\|\mathbf{w}\|^2$$

**MAP Solution:**
$$\left(\hat{\mathbf{R}}_{xx} + \lambda\mathbf{I}\right)\mathbf{w} = \hat{\mathbf{r}}_{dx}, \quad \lambda = \frac{\sigma^2}{N\sigma_w^2}$$

**Interpretation:** $\lambda$ = noise variance / prior variance (scaled by $N$). Large $\lambda \to \mathbf{w}\to 0$.

---

## 4. Regularized LS ↔ MAP Equivalence

| Perspective | Cost | Solution |
|-------------|------|----------|
| **MAP (Bayesian)** | Prior $\mathcal{N}(0,\sigma_w^2\mathbf{I})$, Likelihood $\mathcal{N}(\mathbf{w}^T\mathbf{x},\sigma^2)$ | $(\hat{\mathbf{R}}_{xx} + \frac{\sigma^2}{N\sigma_w^2}\mathbf{I})\mathbf{w} = \hat{\mathbf{r}}_{dx}$ |
| **Regularized LS** | $\frac{1}{N}\sum(d_i-\mathbf{w}^T\mathbf{x}_i)^2 + \lambda\|\mathbf{w}\|^2$ | $(\hat{\mathbf{R}}_{xx} + \lambda\mathbf{I})\mathbf{w} = \hat{\mathbf{r}}_{dx}$ |

**Identical** with $\lambda = \frac{\sigma^2}{N\sigma_w^2}$.

**Exam:** Ridge regression = MAP with Gaussian prior. $\lambda$ shrinks eigenvalues, improves conditioning.

---

## 5. Computer Experiment: Pattern Classification

**Double-moon structure** (Fig. 1.8):
- Vertical separation $d$:
  - $d=1$: linearly separable
  - $d=-4$: nonlinearly separable

**Results:**
| $d$ | Perceptron | Least Squares |
|-----|------------|---------------|
| 1 | 0% error | 0% error |
| -4 | **Fails** (no convergence) | ~12% error |

**Key:** Perceptron only works for separable data; LS finds best linear fit.

---

## 6. Minimum Description Length (MDL) Principle

**Total Description Length:**
$$\text{DL}(\mathbf{w}) = \underbrace{-\log p(\mathcal{D}|\mathbf{w})}_{\text{Data fit}} + \underbrace{\frac{W}{2}\log N}_{\text{Model complexity}}$$
$W$ = number of parameters, $N$ = sample size.

**Model selection:** Choose $W$ minimizing DL.
- Related to BIC: $N\log(\text{MSE}) + W\log N$
- Related to AIC: $N\log(\text{MSE}) + 2W$

**Exam:** MDL = principled tradeoff between fit and complexity.

---

## 7. Finite Sample-Size Considerations

**Problem:** True statistics $\mathbf{R}_{xx}, \mathbf{r}_{dx}$ unknown → use estimates $\hat{\mathbf{R}}_{xx}, \hat{\mathbf{r}}_{dx}$.

**Bias-Variance Tradeoff:**
$$\mathbb{E}[\|\hat{\mathbf{w}} - \mathbf{w}_o\|^2] = \underbrace{\|\mathbb{E}[\hat{\mathbf{w}}] - \mathbf{w}_o\|^2}_{\text{Bias}^2} + \underbrace{\text{tr}(\text{Cov}(\hat{\mathbf{w}}))}_{\text{Variance}}$$

**Ridge helps:** Adds bias, reduces variance → lower MSE.

**Rule of thumb (Widrow):**
$$N \approx 10W \quad \text{(for $\sim$10\% test error)}$$

---

## 8. Bias-Variance Decomposition

**Expected Prediction Error:**
$$\mathbb{E}[(d - \hat{f}(\mathbf{x}))^2] = \underbrace{(\mathbb{E}[\hat{f}] - f)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}[(\hat{f} - \mathbb{E}[\hat{f}])^2]}_{\text{Variance}} + \sigma^2$$

**For linear model:**
- **Bias:** $(\mathbf{I} - \mathbf{R}_{xx}^{-1}\hat{\mathbf{R}}_{xx})\mathbf{w}_o$
- **Variance:** $\frac{\sigma^2}{N}\mathbf{R}_{xx}^{-1}$ (large $N$, Gaussian)

**Tradeoff:**
| Model | Bias | Variance |
|-------|------|----------|
| Too simple | High | Low |
| Too complex | Low | High |
| Optimal | Balanced | Balanced |

---

## 9. Instrumental Variables (IV) Method

**Problem:** Regressor $\mathbf{x}$ noisy/endogenous → LS biased.

**IV Estimator:**
$$\mathbf{w}_{\text{IV}} = \mathbf{R}_{\hat{x}z}^{-1}\mathbf{r}_{\hat{x}d}$$
where $\mathbf{z} = \mathbf{x} + \mathbf{v}$ (noisy regressor), $\hat{\mathbf{x}}$ = instrument.

**Conditions for valid instrument $\hat{\mathbf{x}}$:**
1. $\mathbb{E}[\hat{\mathbf{x}}\mathbf{v}^T] = \mathbf{0}$ (uncorrelated with noise)
2. $\mathbb{E}[\hat{\mathbf{x}}\mathbf{x}^T]$ nonsingular (correlated with true $\mathbf{x}$)

**Common choice:** $\hat{\mathbf{x}}_i = \mathbf{z}_{i-1}$ (delayed version).

**Properties:** Consistent but less efficient than LS when $\mathbf{x}$ noise-free.

---

## Exam Equations Summary

| Topic | Key Equation |
|-------|--------------|
| Linear model | $d = \mathbf{w}^T\mathbf{x} + \varepsilon$ |
| Normal equations | $\mathbf{R}_{xx}\mathbf{w}_o = \mathbf{r}_{dx}$ |
| Wiener solution | $\mathbf{w}_o = \mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$ |
| MAP / Ridge | $(\hat{\mathbf{R}}_{xx} + \lambda\mathbf{I})\mathbf{w} = \hat{\mathbf{r}}_{dx}$, $\lambda = \sigma^2/(N\sigma_w^2)$ |
| MDL | $\text{DL} = -\log p(\mathcal{D}|\mathbf{w}) + \frac{W}{2}\log N$ |
| Bias-Variance | $\mathbb{E}[(d-\hat{f})^2] = \text{Bias}^2 + \text{Variance} + \sigma^2$ |
| IV estimator | $\mathbf{w}_{\text{IV}} = \mathbf{R}_{\hat{x}z}^{-1}\mathbf{r}_{\hat{x}d}$ |

---

## Figures (Haykin Ch. 2)

| Fig | Content |
|-----|---------|
| 2.1 | Linear regression signal-flow graph |
| 2.4 | MAP vs least-squares (bias-variance) |
| 2.5 | Bias-variance tradeoff sketch |