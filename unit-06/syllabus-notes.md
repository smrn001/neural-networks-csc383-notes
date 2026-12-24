# Unit 6 — Kernel Methods and RBF Networks (Exam-Focused)

**Source:** Haykin, Ch. 5, pp. 230–267

---

## 1. Introduction

**Kernel methods** map input to high-dimensional feature space where patterns become linearly separable (Cover's theorem). **RBF networks** are a practical implementation using localized radial-basis functions.

---

## 2. Cover's Theorem on the Separability of Patterns

### Separability Types
- **Linear**: hyperplane
- **Spherical**: hypersphere
- **Quadric**: second-order surface
Linear $\Rightarrow$ Spherical $\Rightarrow$ Quadric (converse false)

### Cover's Theorem (Eq. 5.5)
For $N$ random patterns in $m_1$-dim hidden space, probability of linear separability:
$$P(N, m_1) = 2^{1-N} \sum_{k=0}^{m_1-1} \binom{N-1}{k}, \quad N > m_1-1$$
For $N \le m_1$, $P(N, m_1) = 1$.

**Expected max separable patterns:** $\mathbb{E}[N] = 2m_1$, median $= 2m_1$ (Eqs. 5.7, 5.8).

### XOR Example (Fig. 5.2, Table 5.1)
4 patterns map to hidden space via 2 Gaussian RBFs $\to$ linearly separable.

| Input | $\varphi_1$ | $\varphi_2$ |
|-------|-------------|-------------|
| (1,1) | 1 | 0.1353 |
| (0,1) | 0.3678 | 0.3678 |
| (0,0) | 0.1353 | 1 |
| (1,0) | 0.3678 | 0.3678 |

---

## 3. The Interpolation Problem

### Exact Fit RBF
Given $\{(\mathbf{x}_i, d_i)\}_{i=1}^N$, find $F(\mathbf{x}) = \sum_{i=1}^N w_i \varphi(\|\mathbf{x}-\mathbf{x}_i\|)$ such that $F(\mathbf{x}_i)=d_i$.

**Interpolation matrix:** $\Phi_{ij} = \varphi(\|\mathbf{x}_i-\mathbf{x}_j\|)$
**Solution:** $\mathbf{w} = \mathbf{\Phi}^{-1}\mathbf{d}$ (if $\mathbf{\Phi}$ nonsingular) \tag{5.16}

### RBF Types (Eqs. 5.17–5.19)
| Type | Formula | Property |
|------|---------|----------|
| Multiquadrics | $\sqrt{r^2+c^2}$ | Nonlocal |
| Inverse multiquadrics | $1/\sqrt{r^2+c^2}$ | Local |
| Gaussian | $\exp(-r^2/2\sigma^2)$ | Local |

---

## 4. Radial-Basis-Function Networks

### Interpolation-Based RBF (Fig. 5.3)
- $N$ hidden units (one per training sample)
- Centers = training points
- Output: $F(\mathbf{x}) = \sum_{j=1}^N w_j \varphi(\|\mathbf{x}-\mathbf{x}_j\|)$ \tag{5.21}

### Practical RBF (Fig. 5.4)
- $K \ll N$ hidden units
- Centers from **K-means clustering**
- Two-stage training: K-means $\to$ RLS

---

## 5. K-Means Clustering

**Objective:** Minimize $J(C) = \sum_{j=1}^K \sum_{i:C(i)=j} \|\mathbf{x}_i - \hat{\mathbf{x}}_j\|^2$ \tag{5.23}

**Lloyd's Algorithm:**
1. Assign: $C(i) = \arg\min_j \|\mathbf{x}_i - \hat{\mathbf{x}}_j\|^2$ \tag{5.29}
2. Update centers: $\hat{\mathbf{x}}_j = \frac{1}{N_j} \sum_{i:C(i)=j} \mathbf{x}_i$ \tag{5.28}
3. Repeat until convergence.

---

## 6. Recursive Least-Squares (RLS)

### Normal Equations
$$\mathbf{R}_N \mathbf{w} = \mathbf{r}_N, \quad \mathbf{R}_N = \sum \boldsymbol{\varphi}(\mathbf{x}_i)\boldsymbol{\varphi}^T(\mathbf{x}_i), \quad \mathbf{r}_N = \sum \boldsymbol{\varphi}(\mathbf{x}_i)d_i$$ \tag{5.30, 5.31, 5.34}

### Recursive Update (via Matrix Inversion Lemma)
**Gain:** $\mathbf{k}(n) = \frac{\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}{1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}$ \tag{5.43}
**Weight update:** $\hat{\mathbf{w}}(n) = \hat{\mathbf{w}}(n-1) + \mathbf{k}(n)[d(n) - \boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)]$ \tag{5.41}
**Inverse update:** $\mathbf{R}^{-1}(n) = \mathbf{R}^{-1}(n-1) - \mathbf{k}(n)\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)$ \tag{5.43}

**Init:** $\mathbf{R}^{-1}(0) = \delta^{-1}\mathbf{I}$, $\hat{\mathbf{w}}(0) = \mathbf{0}$

---

## 7. Hybrid Learning Procedure

| Stage | Method | Purpose |
|-------|--------|---------|
| 1 | K-means | Find centers $\{\hat{\mathbf{x}}_j\}$ (unsupervised) |
| 2 | RLS | Train output weights $\mathbf{w}$ (supervised) |

---

## 8. Computer Experiment (Figs. 5.5, 5.6)

**Double-moon data:** $d=-5$ (6/2000 errors), $d=-6$ (10/2000 errors).
RBF + K-means + RLS performs comparably to MLP but trains faster.

---

## 9. Gaussian Hidden Units (Fig. 5.7)

**Receptive field:** $\mathcal{R}_j = \{\mathbf{x} : \varphi(\mathbf{x},\hat{\mathbf{x}}_j) \ge \alpha\}$ \tag{5.50}
- 1D: interval $[x_j \pm \sqrt{2\sigma^2\ln(1/\alpha)}]$
- 2D: circle radius $\sqrt{2\sigma^2\ln(1/\alpha)}$

---

## 10. Kernel Regression $\leftrightarrow$ RBF Networks

### Nadaraya–Watson Estimator
$$\hat{f}(\mathbf{x}) = \frac{\sum y_i k((\mathbf{x}-\mathbf{x}_i)/h)}{\sum k((\mathbf{x}-\mathbf{x}_i)/h)} \tag{5.58}$$
With Gaussian $k$ and $w_i=y_i$, matches normalized RBF network \tag{5.65}.

### Kernel Ridge Regression
Regularized version: $\min \sum (y_i - \mathbf{w}^T\boldsymbol{\varphi})^2 + \lambda\|\mathbf{w}\|^2$

---

## Exam Equations Summary

| Topic | Equation |
|-------|----------|
| Cover's theorem | $P(N,m_1) = 2^{1-N}\sum_{k=0}^{m_1-1}\binom{N-1}{k}$ \tag{5.5} |
| Separable capacity | $\mathbb{E}[N] = 2m_1$ \tag{5.7, 5.8} |
| Interpolation | $\mathbf{\Phi}\mathbf{w}=\mathbf{d}$, $\mathbf{w}=\mathbf{\Phi}^{-1}\mathbf{d}$ \tag{5.12, 5.16} |
| RBF types | Gaussian: $\exp(-r^2/2\sigma^2)$ \tag{5.19} |
| K-means | $J(C)=\sum\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2$ \tag{5.23} |
| RLS gain | $\mathbf{k}(n) = \mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)/[1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)]$ \tag{5.43} |
| RLS update | $\hat{\mathbf{w}}(n) = \hat{\mathbf{w}}(n-1) + \mathbf{k}(n)[d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)]$ \tag{5.41} |
| Receptive field | $\mathcal{R}_j = \{\mathbf{x}:\varphi(\mathbf{x},\hat{\mathbf{x}}_j)\ge\alpha\}$ \tag{5.50} |
| Nadaraya-Watson | $\hat{f}(\mathbf{x}) = \sum y_i k((\mathbf{x}-\mathbf{x}_i)/h)/\sum k((\mathbf{x}-\mathbf{x}_i)/h)$ \tag{5.58} |

---

## Figures to Know

| Fig | Content |
|-----|---------|
| 5.1 | Linear / spherical / quadric separability |
| 5.2 | XOR: input (a) and hidden space (b) |
| 5.3 | Interpolation RBF structure |
| 5.4 | Practical RBF (K-means centers) |
| 5.5 | Experiment: $d=-5$ (learning curve + boundary) |
| 5.6 | Experiment: $d=-6$ |
| 5.7 | Receptive field: 1D interval, 2D circle |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 5.1 | XOR hidden function values |