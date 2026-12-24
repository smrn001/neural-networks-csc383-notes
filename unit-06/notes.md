# Unit 6 — Kernel Methods and Radial-Basis Function Networks

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 7
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 5, pp. 230–267
**Numbering:** section, equation, figure, and table numbers below are the book's own (Chapter 5).

> [!info] Syllabus topics for this unit
> Introduction · Cover's Theorem on the Separability of Patterns · The Interpolation Problem · Radial-Basis-Function Networks · K-Means Clustering · Recursive Least-Squares Estimation of the Weight Vector · Hybrid Learning Procedure for RBF Networks · Computer Experiment: Pattern Classification · Interpretations of the Gaussian Hidden Units · Kernel Regression and Its Relation to RBF Networks.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $\mathbf{x}$ | input vector (pattern), dimension $m_0$ |
| $d$ | desired response (scalar) |
| $\mathcal{T}$ | training sample $\{(\mathbf{x}_i, d_i)\}_{i=1}^N$ |
| $N$ | size of training sample |
| $m_1$ | number of hidden units (degrees of freedom) |
| $\boldsymbol{\varphi}(\mathbf{x})$ | vector of hidden-unit outputs, $[\varphi_1(\mathbf{x}), \dots, \varphi_{m_1}(\mathbf{x})]^T$ |
| $\mathbf{w}$ | output-layer weight vector |
| $\varphi(\mathbf{x}, \mathbf{x}_j)$ | radial-basis function centered at $\mathbf{x}_j$ |
| $\mathbf{\Phi}$ | $N \times N$ interpolation matrix, $\Phi_{ij} = \varphi(\mathbf{x}_i, \mathbf{x}_j)$ |
| $c$ | positive constant (multiquadrics, inverse multiquadrics) |
| $\sigma$ | spread parameter (Gaussian RBF) |
| $K$ | number of clusters (hidden units in practical RBF) |
| $\hat{\mathbf{x}}_j$ | center of $j$th RBF unit |
| $\mathbf{R}(n)$ | correlation matrix at time $n$ |
| $\mathbf{r}(n)$ | cross-correlation vector at time $n$ |
| $\eta(n)$ | learning-rate parameter (RLS uses matrix gain) |
| $h$ | bandwidth (kernel regression) |
| $k(\cdot)$ | kernel function |

---

## 5.1 Introduction

This chapter studies a **kernel method based on clustering** for machine learning. The approach is an alternative to the back-propagation-trained multilayer perceptron (Chapter 4). The central idea is to transform the input space into a higher-dimensional space where the patterns become linearly separable (Cover's theorem), then solve a linear problem in that space.

The chapter organization:
1. **Section 5.2:** Cover's theorem on separability of patterns — mathematical justification for the transformation.
2. **Section 5.3:** The interpolation problem — exact fit to training data using radial-basis functions.
3. **Section 5.4:** Radial-basis-function (RBF) networks — practical architectures.
4. **Section 5.5:** K-means clustering — unsupervised determination of RBF centers.
5. **Section 5.6:** Recursive least-squares (RLS) — efficient online training of output weights.
6. **Section 5.7:** Hybrid learning procedure — K-means + RLS.
7. **Section 5.8:** Computer experiment — pattern classification on double-moon data.
8. **Section 5.9:** Interpretations of Gaussian hidden units — receptive fields.
9. **Section 5.10:** Kernel regression and its relation to RBF networks.
10. **Section 5.11:** Summary and discussion.

*(Haykin, pp. 230–231)*

---

## 5.2 Cover's Theorem on the Separability of Patterns

### Separability Definitions

Consider $N$ patterns $\mathbf{x}_1, \dots, \mathbf{x}_N$ in an $m_0$-dimensional input space, each assigned to one of two classes. A **dichotomy** (binary partition) is **separable** with respect to a family of surfaces if a surface exists in that family separating the two classes.

Three families of increasing complexity:
- **Linear separability:** separating surface is a hyperplane $\mathbf{w}^T\mathbf{x} = 0$.
- **Spherical separability:** separating surface is a hypersphere.
- **Quadric separability:** separating surface is a quadric (second-order polynomial).

> Linear separability $\Rightarrow$ spherical separability $\Rightarrow$ quadric separability. Converse not necessarily true.

### Cover's Theorem (1965)

Let $\boldsymbol{\varphi}(\mathbf{x}) = [\varphi_1(\mathbf{x}), \dots, \varphi_{m_1}(\mathbf{x})]^T$ be a nonlinear transformation mapping the $m_0$-dimensional input space to an $m_1$-dimensional **hidden space**. The transformation consists of $m_1$ hidden units, each computing a function $\varphi_i(\mathbf{x})$.

In the hidden space, the patterns are represented by $\boldsymbol{\varphi}(\mathbf{x}_i)$. A dichotomy is **linearly separable** in the hidden space if $\exists \mathbf{w}$ such that:
$$
\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}) > 0 \text{ for } \mathbf{x} \in \mathcal{C}_1, \quad \mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}) < 0 \text{ for } \mathbf{x} \in \mathcal{C}_2 \tag{5.2}
$$

**Cover's Theorem:** *A complex pattern-classification problem, cast in a high-dimensional space nonlinearly, is more likely to be linearly separable than in a low-dimensional space, provided the space is not densely populated.*

### Probability of Linear Separability

For $N$ random patterns in general position in an $m_1$-dimensional space, the probability that a random dichotomy is linearly separable is:
$$
P(N, m_1) = 2^{1-N} \sum_{k=0}^{m_1-1} \binom{N-1}{k}, \quad \text{for } N > m_1-1 \tag{5.5}
$$
For $N \le m_1$, $P(N, m_1) = 1$.

![Figure 5.1 — Three examples of separable dichotomies of different sets of five points in two dimensions](images/fig-5-1.png)

*Figure 5.1 — Three examples of separable dichotomies of five points in two dimensions: (a) linearly separable, (b) spherically separable, (c) quadric separable.*

### XOR Problem Revisited

The XOR problem (four patterns at corners of unit square) is not linearly separable in input space. With two hidden units using Gaussian RBFs:
$$
\varphi_1(\mathbf{x}) = \exp\left(-\frac{\|\mathbf{x} - (0,0)\|^2}{2\sigma^2}\right), \quad
\varphi_2(\mathbf{x}) = \exp\left(-\frac{\|\mathbf{x} - (1,1)\|^2}{2\sigma^2}\right)
$$
the four patterns map to the $(\varphi_1, \varphi_2)$ plane as in Fig. 5.2b, becoming linearly separable.

![Figure 5.2 — (a) The four patterns of the XOR problem; (b) decision-making diagram](images/fig-5-2.png)

*Figure 5.2 — (a) The four patterns of the XOR problem. (b) Decision-making diagram in the hidden space $(\varphi_1, \varphi_2)$.*

**Table 5.1 — Specification of the Hidden Functions for the XOR Problem**

| Input Pattern $\mathbf{x}$ | First Hidden Function $\varphi_1(\mathbf{x})$ | Second Hidden Function $\varphi_2(\mathbf{x})$ |
|---|---|---|
| (1,1) | 1 | 0.1353 |
| (0,1) | 0.3678 | 0.3678 |
| (0,0) | 0.1353 | 1 |
| (1,0) | 0.3678 | 0.3678 |

### Separating Capacity

The expected maximum number of random patterns that are linearly separable:
$$
\mathbb{E}[N] = 2m_1 \tag{5.7}
$$
$$
\text{median}[N] = 2m_1 \tag{5.8}
$$
The hidden space dimensionality $m_1$ should be large enough to make $P(N, m_1) \approx 1$.

*(Haykin, pp. 231–236)*

---

## 5.3 The Interpolation Problem

### Problem Statement

Given training sample $\mathcal{T} = \{(\mathbf{x}_i, d_i)\}_{i=1}^N$, find a function $F: \mathbb{R}^{m_0} \to \mathbb{R}$ such that:
$$
F(\mathbf{x}_i) = d_i, \quad i = 1, \dots, N \tag{5.10}
$$

### Radial-Basis Function Solution

Use a linear combination of radial-basis functions centered at the training points:
$$
F(\mathbf{x}) = \sum_{i=1}^N w_i \varphi(\|\mathbf{x} - \mathbf{x}_i\|) \tag{5.11}
$$
where $\varphi(\cdot)$ is a radial-basis function (depends only on distance $r = \|\mathbf{x} - \mathbf{x}_i\|$).

Substituting Eq. (5.10) into (5.11) gives a linear system:
$$
\begin{bmatrix}
\varphi_{11} & \varphi_{12} & \cdots & \varphi_{1N} \\
\varphi_{21} & \varphi_{22} & \cdots & \varphi_{2N} \\
\vdots & \vdots & \ddots & \vdots \\
\varphi_{N1} & \varphi_{N2} & \cdots & \varphi_{NN}
\end{bmatrix}
\begin{bmatrix}
w_1 \\ w_2 \\ \vdots \\ w_N
\end{bmatrix}
=
\begin{bmatrix}
d_1 \\ d_2 \\ \vdots \\ d_N
\end{bmatrix} \tag{5.12}
$$
where $\varphi_{ij} = \varphi(\|\mathbf{x}_i - \mathbf{x}_j\|)$. The $N \times N$ matrix $\mathbf{\Phi} = \{\varphi_{ij}\}$ is the **interpolation matrix**.

If $\mathbf{\Phi}$ is nonsingular:
$$
\mathbf{w} = \mathbf{\Phi}^{-1}\mathbf{d} \tag{5.16}
$$

### Radial-Basis Functions

Three common choices (all yield nonsingular $\mathbf{\Phi}$ for distinct centers):

1. **Multiquadrics:**
   $$
   \varphi(r) = \sqrt{r^2 + c^2}, \quad c > 0 \tag{5.17}
   $$
2. **Inverse multiquadrics:**
   $$
   \varphi(r) = \frac{1}{\sqrt{r^2 + c^2}}, \quad c > 0 \tag{5.18}
   $$
3. **Gaussian:**
   $$
   \varphi(r) = \exp\left(-\frac{r^2}{2\sigma^2}\right), \quad \sigma > 0 \tag{5.19}
   $$

- Multiquadrics: nonlocal (unbounded as $r \to \infty$).
- Inverse multiquadrics and Gaussian: local (decay with distance).

*(Haykin, pp. 237–239)*

---

## 5.4 Radial-Basis-Function Networks

### RBF Network Based on Interpolation Theory (Fig. 5.3)

Structure:
1. **Input layer:** $m_0$ source nodes (distribute $\mathbf{x}$).
2. **Hidden layer:** $N$ units, each a radial-basis function centered at a training point $\mathbf{x}_j$:
   $$
   \varphi_j(\mathbf{x}) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}_j\|^2}{2\sigma^2}\right), \quad j = 1, \dots, N \tag{5.20}
   $$
3. **Output layer:** Single linear unit:
   $$
   F(\mathbf{x}) = \sum_{j=1}^N w_j \varphi_j(\mathbf{x}) \tag{5.21}
   $$

![Figure 5.3 — Structure of an RBF network, based on interpolation theory](images/fig-5-3.png)

*Figure 5.3 — Structure of an RBF network based on interpolation theory. Hidden layer has $N$ units (one per training sample).*

### Practical RBF Network (Fig. 5.4)

Two key differences from interpolation-based RBF:
1. Hidden layer size $K \ll N$ (computational efficiency).
2. Centers $\hat{\mathbf{x}}_j$ are not necessarily training points — determined by clustering (K-means).

![Figure 5.4 — Structure of a practical RBF network](images/fig-5-4.png)

*Figure 5.4 — Structure of a practical RBF network. Hidden layer size $K < N$; centers found by clustering.*

**Network output:**
$$
F(\mathbf{x}) = \sum_{j=1}^K w_j \varphi(\|\mathbf{x} - \hat{\mathbf{x}}_j\|) \tag{5.21 (revisited)}
$$

Training proceeds in two stages:
1. **Hidden layer:** Determine centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$ and spreads $\sigma_j$ (unsupervised, K-means).
2. **Output layer:** Determine weights $\{w_j\}_{j=1}^K$ (supervised, RLS or least squares).

*(Haykin, pp. 239–242)*

---

## 5.5 K-Means Clustering

### Objective

Partition $N$ observations $\{\mathbf{x}_i\}$ into $K$ clusters to minimize:
$$
J(C) = \sum_{j=1}^K \sum_{i: C(i)=j} \|\mathbf{x}_i - \hat{\mathbf{x}}_j\|^2 \tag{5.23}
$$
where $C(i)$ is the cluster assignment of $\mathbf{x}_i$, and $\hat{\mathbf{x}}_j$ is the center of cluster $j$.

Equivalently, using squared Euclidean distance:
$$
d(\mathbf{x}_i, \mathbf{x}_k) = \|\mathbf{x}_i - \mathbf{x}_k\|^2 \tag{5.24}
$$

The cost function simplifies to:
$$
J(C) = \sum_{j=1}^K \sum_{i: C(i)=j} \|\mathbf{x}_i - \hat{\mathbf{x}}_j\|^2 \tag{5.26}
$$

### Two-Step Iterative Procedure (Lloyd's Algorithm)

1. **Given centers $\{\hat{\mathbf{x}}_j\}$, assign each $\mathbf{x}_i$ to nearest center:**
   $$
   C(i) = \arg\min_{1 \le j \le K} \|\mathbf{x}_i - \hat{\mathbf{x}}_j\|^2 \tag{5.29}
   $$
2. **Given assignments $\{C(i)\}$, recompute centers as cluster means:**
   $$
   \hat{\mathbf{x}}_j = \frac{1}{N_j} \sum_{i: C(i)=j} \mathbf{x}_i \tag{5.28}
   $$
   where $N_j$ = number of patterns in cluster $j$.

3. Repeat until convergence.

### Properties
- Guaranteed to converge to a local minimum of $J(C)$.
- Sensitive to initialization (typically random or farthest-point initialization).
- Computationally efficient: $O(NKm_0)$ per iteration.

### Relation to Cover's Theorem

K-means finds cluster centers that transform nonlinearly separable patterns into separable ones in the hidden space, consistent with Cover's theorem.

*(Haykin, pp. 243–246)*

---

## 5.6 Recursive Least-Squares (RLS) Estimation

### Batch Least-Squares Problem

For RBF network with $K$ hidden units, the output weights $\mathbf{w}$ minimize:
$$
J(\mathbf{w}) = \frac{1}{2} \sum_{i=1}^N (d_i - \mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i))^2
$$
The normal equations:
$$
\mathbf{R}_N \mathbf{w} = \mathbf{r}_N \tag{5.30}
$$
where
$$
\mathbf{R}_N = \sum_{i=1}^N \boldsymbol{\varphi}(\mathbf{x}_i) \boldsymbol{\varphi}^T(\mathbf{x}_i), \quad
\mathbf{r}_N = \sum_{i=1}^N \boldsymbol{\varphi}(\mathbf{x}_i) d_i \tag{5.31, 5.34}
$$
and $\boldsymbol{\varphi}(\mathbf{x}_i) = [\varphi(\|\mathbf{x}_i - \hat{\mathbf{x}}_1\|), \dots, \varphi(\|\mathbf{x}_i - \hat{\mathbf{x}}_K\|)]^T$ (Eq. 5.32).

### RLS Algorithm (Recursive Update)

Instead of solving $\mathbf{R}_n^{-1}\mathbf{r}_n$ at each step, update recursively:

1. **Gain vector:**
   $$
   \mathbf{k}(n) = \frac{\mathbf{R}^{-1}(n-1) \boldsymbol{\varphi}(n)}{1 + \boldsymbol{\varphi}^T(n) \mathbf{R}^{-1}(n-1) \boldsymbol{\varphi}(n)} \tag{5.43 (via matrix inversion lemma)}
   $$
2. **Weight update:**
   $$
   \hat{\mathbf{w}}(n) = \hat{\mathbf{w}}(n-1) + \mathbf{k}(n) \left[ d(n) - \boldsymbol{\varphi}^T(n) \hat{\mathbf{w}}(n-1) \right] \tag{5.41}
   $$
3. **Inverse correlation update:**
   $$
   \mathbf{R}^{-1}(n) = \mathbf{R}^{-1}(n-1) - \mathbf{k}(n) \boldsymbol{\varphi}^T(n) \mathbf{R}^{-1}(n-1) \tag{5.43}
   $$

### Initialization
$$
\mathbf{R}^{-1}(0) = \delta^{-1} \mathbf{I}, \quad \hat{\mathbf{w}}(0) = \mathbf{0}
$$
with $\delta$ a small positive constant (e.g., $0.01$).

### Interpretation
RLS is a Kalman filter for the linear regression model $d(n) = \mathbf{w}^T \boldsymbol{\varphi}(n) + \varepsilon(n)$. The gain $\mathbf{k}(n)$ plays the role of Kalman gain.

*(Haykin, pp. 245–248)*

---

## 5.7 Hybrid Learning Procedure for RBF Networks

### Two-Stage Training

**Stage 1 (Unsupervised — Hidden Layer):**
- Apply K-means clustering to $\{\mathbf{x}_i\}_{i=1}^N$ to find $K$ centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$.
- Set spreads $\sigma_j$ (e.g., average distance to nearest neighbor, or fixed fraction of max distance).

**Stage 2 (Supervised — Output Layer):**
- With fixed centers and spreads, compute hidden-unit outputs $\boldsymbol{\varphi}(\mathbf{x}_i)$.
- Train output weights $\mathbf{w}$ using RLS (or batch least squares).

### Algorithm Summary

| Step | Action |
|------|--------|
| 1 | Initialize K-means: choose $K$ centers randomly from training data. |
| 2 | Run K-means to convergence → obtain $\{\hat{\mathbf{x}}_j\}$. |
| 3 | Compute spreads $\sigma_j$ (e.g., $\sigma_j = \frac{d_{\max}}{\sqrt{2K}}$). |
| 4 | Initialize RLS: $\mathbf{R}^{-1}(0) = \delta^{-1}\mathbf{I}$, $\hat{\mathbf{w}}(0) = \mathbf{0}$. |
| 5 | For $n = 1$ to $N$: present $(\mathbf{x}_n, d_n)$, update RLS. |
| 6 | (Optional) Retrain RLS for multiple epochs. |

### Advantages
- **Computationally efficient:** K-means $O(NKm_0)$, RLS $O(K^2)$ per pattern.
- **No back-propagation:** avoids local minima, slow convergence.
- **Modular:** hidden and output layers trained separately.

### Limitation
No overall optimality criterion combining both stages; centers may not be optimal for final classification.

*(Haykin, pp. 249–251)*

---

## 5.8 Computer Experiment: Pattern Classification

### Double-Moon Data (Fig. 1.8 revisited)

Same data as Unit 2/4 experiments. Two vertical separations:
- $d = -5$: moderately nonlinearly separable.
- $d = -6$: highly nonlinearly separable.

### RBF Network Specifications
| Parameter | Value |
|-----------|-------|
| Input dimension | $m_0 = 2$ |
| Hidden units | $K = 20$ |
| RBF type | Gaussian |
| Spread $\sigma$ | 0.5 (empirical formula) |
| Output layer | RLS training |

### Results

**Separation $d = -5$ (Fig. 5.5):**
- Learning curve: MSE converges in ~20 epochs.
- Decision boundary: smooth nonlinear curve separating moons.
- Test errors: 6 out of 2,000 (0.3%).

![Figure 5.5 — RBF network trained with K-means and RLS for distance d = -5](images/fig-5-5.png)

*Figure 5.5 — RBF network trained with K-means and RLS for distance $d = -5$. (a) Learning curve (MSE). (b) Decision boundary.*

**Separation $d = -6$ (Fig. 5.6):**
- Slower convergence, higher MSE.
- Test errors: 10 out of 2,000 (0.5%).

![Figure 5.6 — RBF network trained with K-means and RLS for distance d = -6](images/fig-5-6.png)

*Figure 5.6 — RBF network trained with K-means and RLS for distance $d = -6$. (a) Learning curve. (b) Decision boundary.*

**Comparison:** RBF network performs comparably to MLP (Unit 5) but trains faster (RLS vs back-prop).

*(Haykin, pp. 251–254)*

---

## 5.9 Interpretations of the Gaussian Hidden Units

### Receptive Field

For a Gaussian hidden unit centered at $\hat{\mathbf{x}}_j$:
$$
\varphi(\mathbf{x}, \hat{\mathbf{x}}_j) = \exp\left(-\frac{\|\mathbf{x} - \hat{\mathbf{x}}_j\|^2}{2\sigma^2}\right)
$$
The **receptive field** is the region where the unit responds significantly:
$$
\mathcal{R}_j = \{\mathbf{x} : \varphi(\mathbf{x}, \hat{\mathbf{x}}_j) \ge \alpha\} \tag{5.50}
$$
for some threshold $\alpha \in (0,1)$.

### 1D and 2D Illustrations

**1D:** Receptive field is interval $[x_j - \sqrt{2\sigma^2 \ln(1/\alpha)},\, x_j + \sqrt{2\sigma^2 \ln(1/\alpha)}]$.

**2D:** Receptive field is a circle centered at $\hat{\mathbf{x}}_j$ with radius $\sqrt{2\sigma^2 \ln(1/\alpha)}$.

![Figure 5.7 — Receptive field for (a) one-dimensional and (b) two-dimensional cases](images/fig-5-7.png)

*Figure 5.7 — Receptive field of a Gaussian hidden unit: (a) 1D interval, (b) 2D circle.*

### Approximation Properties

- Gaussian RBF networks are **universal approximators**.
- With enough hidden units, any continuous function can be approximated arbitrarily well.
- The spread $\sigma$ controls locality: small $\sigma$ = local approximation; large $\sigma$ = global smoothing.

*(Haykin, pp. 253–255)*

---

## 5.10 Kernel Regression and Its Relation to RBF Networks

### Gaussian Function as a Kernel

The Gaussian RBF can be viewed as a **kernel** $k(\mathbf{x}, \mathbf{x}') = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2 / 2h^2)$, where $h$ is the bandwidth (smoothing parameter).

### Parzen Window Density Estimation

Joint density estimate:
$$
\hat{p}_{\mathbf{X}, Y}(\mathbf{x}, y) = \frac{1}{N h^{m_0+1}} \sum_{i=1}^N k\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right) k\left(\frac{y - y_i}{h}\right) \tag{5.56}
$$
Marginal density:
$$
\hat{p}_{\mathbf{X}}(\mathbf{x}) = \frac{1}{N h^{m_0}} \sum_{i=1}^N k\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right) \tag{5.55}
$$

### Nadaraya–Watson Regression Estimator

Conditional mean estimator (kernel regression):
$$
\hat{f}(\mathbf{x}) = \frac{\sum_{i=1}^N y_i \, k\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right)}{\sum_{i=1}^N k\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right)} \tag{5.58}
$$
Define normalized weights:
$$
W_{N,i}(\mathbf{x}) = \frac{k\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right)}{\sum_{j=1}^N k\left(\frac{\mathbf{x} - \mathbf{x}_j}{h}\right)}, \quad \sum_{i=1}^N W_{N,i}(\mathbf{x}) = 1 \tag{5.59, 5.60}
$$
Then:
$$
\hat{f}(\mathbf{x}) = \sum_{i=1}^N W_{N,i}(\mathbf{x}) y_i \tag{5.61}
$$

### Connection to Normalized RBF Networks

The normalized RBF network output is:
$$
F(\mathbf{x}) = \sum_{i=1}^N w_i \frac{\varphi(\|\mathbf{x} - \mathbf{x}_i\|)}{\sum_{j=1}^N \varphi(\|\mathbf{x} - \mathbf{x}_j\|)} \tag{5.65}
$$
With Gaussian $\varphi$ and $\varphi_i(\mathbf{x}) = k((\mathbf{x} - \mathbf{x}_i)/h)$, this matches the Nadaraya–Watson estimator when $w_i = y_i$.

### Regularized Kernel Regression (Kernel Ridge Regression)

To avoid overfitting and handle noisy data, add regularization:
$$
\min_{\mathbf{w}} \sum_{i=1}^N (y_i - \mathbf{w}^T \boldsymbol{\varphi}(\mathbf{x}_i))^2 + \lambda \|\mathbf{w}\|^2
$$
Solution:
$$
\mathbf{w} = (\mathbf{\Phi}^T\mathbf{\Phi} + \lambda \mathbf{I})^{-1} \mathbf{\Phi}^T \mathbf{y}
$$
This is equivalent to **kernel ridge regression** using the kernel matrix $\mathbf{K}_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$.

### Summary of Kernel-RBF Relationship

| Perspective | Description |
|-------------|-------------|
| **RBF Network** | Hidden units = kernel functions centered at data points (or cluster centers) |
| **Kernel Regression** | Direct use of kernel matrix; no explicit hidden units |
| **Kernel Ridge Regression** | Regularized version; controls overfitting |
| **Support Vector Machines** | Sparse kernel expansion (only support vectors) |

*(Haykin, pp. 255–259)*

---

## 5.11 Summary and Discussion

### Key Points

1. **Cover's Theorem** justifies mapping to high-dimensional hidden space for linear separability.
2. **Interpolation theory** gives exact-fit RBF network with $N$ hidden units.
3. **Practical RBF networks** use $K \ll N$ centers found by **K-means clustering**.
4. **Hybrid learning:** K-means (unsupervised) for hidden layer + RLS (supervised) for output layer.
5. **RLS** provides fast, recursive least-squares training of output weights.
6. **Gaussian hidden units** have localized receptive fields; spread $\sigma$ controls locality.
7. **Kernel regression** (Nadaraya–Watson) = normalized RBF network with data-point centers.
8. **Kernel ridge regression** adds regularization for robustness.

### Design Guidelines

| Choice | Recommendation |
|--------|----------------|
| Number of centers $K$ | Start with $K \approx \sqrt{N}$; validate via cross-validation |
| Spread $\sigma$ | $\sigma \approx \frac{d_{\max}}{\sqrt{2K}}$ where $d_{\max}$ = max distance between centers |
| RBF type | Gaussian (local, universal approximator) |
| Output training | RLS for online; batch LS for offline |
| Regularization | Use kernel ridge regression if data noisy |

### RBF vs MLP

| Aspect | RBF Network | MLP (Back-Prop) |
|--------|-------------|-----------------|
| Training | Two-stage (fast) | Single-stage (slow) |
| Local minima | None in output layer | Many |
| Approximation | Local (Gaussian) | Global (sigmoid) |
| Interpretability | Centers = prototypes | Hidden units = features |
| Scaling | Better for small/medium | Better for large |

*(Haykin, pp. 259–261)*

---

## Key Takeaways

- **Cover's Theorem:** High-dimensional nonlinear mapping $\to$ linear separability with high probability. $P(N, m_1) \approx 1$ when $m_1 \ge N/2$.
- **RBF Network:** Three layers — input, hidden (radial-basis functions), output (linear).
- **Interpolation-based RBF:** $N$ centers = training points, exact fit, $\mathbf{w} = \mathbf{\Phi}^{-1}\mathbf{d}$.
- **Practical RBF:** $K \ll N$ centers from K-means, hybrid training (K-means + RLS).
- **K-means:** Minimizes within-cluster variance; Lloyd's two-step iteration.
- **RLS:** Recursive least-squares; $O(K^2)$ per pattern; matrix gain $\mathbf{k}(n)$.
- **Hybrid procedure:** Fast, no local minima, modular — but no joint optimality.
- **Gaussian RBF:** Universal approximator; receptive field radius $\propto \sigma$.
- **Kernel regression:** Nadaraya–Watson = normalized RBF with data-point centers.
- **Kernel ridge regression:** Regularized version; solves overfitting.
- **RBF vs MLP:** RBF faster, local, interpretable; MLP better for large-scale, global features.

---

## Syllabus Checklist

| Syllabus topic | Section | Key equations/figures |
|---|---|---|
| Introduction | 5.1 | — |
| Cover's Theorem | 5.2 | Eq. (5.5), Fig. 5.1, 5.2, Table 5.1 |
| Interpolation Problem | 5.3 | Eqs. (5.11)–(5.16), (5.17)–(5.19) |
| Radial-Basis-Function Networks | 5.4 | Eqs. (5.20)–(5.21), Fig. 5.3, 5.4 |
| K-Means Clustering | 5.5 | Eqs. (5.23)–(5.29), Fig. 5.4 |
| Recursive Least-Squares | 5.6 | Eqs. (5.30)–(5.43) |
| Hybrid Learning Procedure | 5.7 | Two-stage algorithm summary |
| Computer Experiment | 5.8 | Fig. 5.5, 5.6 |
| Gaussian Hidden Units | 5.9 | Eq. (5.50), Fig. 5.7 |
| Kernel Regression ↔ RBF | 5.10 | Eqs. (5.55)–(5.65), kernel ridge regression |

---

## Figures to Know

| Figure | Content |
|--------|---------|
| 5.1 | Linear / spherical / quadric separability examples |
| 5.2 | XOR: input patterns (a) and hidden-space mapping (b) |
| 5.3 | Interpolation-based RBF network structure |
| 5.4 | Practical RBF network (K-means centers) |
| 5.5 | Computer experiment: $d=-5$ (learning curve + decision boundary) |
| 5.6 | Computer experiment: $d=-6$ (learning curve + decision boundary) |
| 5.7 | Receptive field: 1D interval (a) and 2D circle (b) |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 5.1 | XOR hidden function values: $\varphi_1, \varphi_2$ for 4 patterns |