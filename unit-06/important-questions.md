# Unit 6 — Kernel Methods and Radial-Basis Function Networks

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction | Q1 | Short Q1 |
| Cover's Theorem on the Separability of Patterns | Q1 | Short Q2, Short Q3 |
| The Interpolation Problem | Q2 | Short Q4, Short Q5 |
| Radial-Basis-Function Networks | Q3 | Short Q6 |
| K-Means Clustering | Q4 | Short Q7 |
| Recursive Least-Squares Estimation of the Weight Vector | Q5 | Short Q8 |
| Hybrid Learning Procedure for RBF Networks | Q6 | Short Q9 |
| Computer Experiment: Pattern Classification | Q7 | Short Q10 |
| Interpretations of the Gaussian Hidden Units | Q8 | Short Q11 |
| Kernel Regression and Its Relation to RBF Networks | Q8 | Short Q12 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain the central idea of kernel methods and radial-basis-function networks. Define separability of a dichotomy, state Cover's theorem, derive its probability of linear separability, illustrate the XOR problem with Gaussian hidden functions, and explain separating capacity. [10 marks]

**Answer.**

### 1. Central idea of the unit

This chapter studies a **kernel method based on clustering** for machine learning, presented as an alternative to the back-propagation-trained multilayer perceptron. The central idea is to transform the input space into a **higher-dimensional space** in which the patterns become **linearly separable** — this is justified by **Cover's theorem** — and then solve a linear problem in that space.

The unit builds up the idea in stages:

1. **Cover's theorem** (Section 5.2) gives the mathematical justification for the transformation to a higher-dimensional hidden space.
2. **The interpolation problem** (Section 5.3) shows how radial-basis functions can fit training data exactly.
3. **Radial-basis-function (RBF) networks** (Section 5.4) turn the interpolation solution into practical architectures.
4. **K-means clustering** (Section 5.5) provides an unsupervised method for choosing RBF centers.
5. **Recursive least-squares (RLS) estimation** (Section 5.6) gives an efficient online method for training the output weights.
6. **The hybrid learning procedure** (Section 5.7) combines K-means clustering with RLS.
7. **The computer experiment** (Section 5.8) applies the hybrid RBF network to pattern classification.
8. **Interpretations of Gaussian hidden units** (Section 5.9) describe their receptive fields.
9. **Kernel regression** (Section 5.10) shows the relation between RBF networks and kernel regression.

### 2. Separability of a dichotomy

Consider $N$ patterns $\mathbf{x}_1,\dots,\mathbf{x}_N$ in an $m_0$-dimensional input space, each assigned to one of two classes. A **dichotomy** (a binary partition of the patterns) is **separable** with respect to a family of surfaces if a surface exists in that family that separates the two classes.

Three families of increasing complexity are distinguished:

- **Linear separability:** the separating surface is a hyperplane $\mathbf{w}^T\mathbf{x}=0$.
- **Spherical separability:** the separating surface is a hypersphere.
- **Quadric separability:** the separating surface is a quadric (a second-order polynomial surface).

Linear separability implies spherical separability, and spherical separability implies quadric separability:

$$\text{linear} \;\Rightarrow\; \text{spherical} \;\Rightarrow\; \text{quadric}.$$

The converse is **not necessarily true**. Figure 5.1 illustrates the three cases for five points in two dimensions.

![Figure 5.1 — Three examples of separable dichotomies of different sets of five points in two dimensions](images/fig-5-1.png)

*Figure 5.1 — Three examples of separable dichotomies of five points in two dimensions: (a) linearly separable, (b) spherically separable, (c) quadric separable.*

### 3. Cover's theorem

Let

$$\boldsymbol{\varphi}(\mathbf{x})=[\varphi_1(\mathbf{x}),\varphi_2(\mathbf{x}),\dots,\varphi_{m_1}(\mathbf{x})]^T$$

be a nonlinear transformation that maps the $m_0$-dimensional input space to an $m_1$-dimensional **hidden space**. The transformation consists of $m_1$ **hidden units**, each computing a function $\varphi_i(\mathbf{x})$. In the hidden space, the patterns are represented by $\boldsymbol{\varphi}(\mathbf{x}_i)$.

A dichotomy is **linearly separable** in the hidden space if there exists a weight vector $\mathbf{w}$ such that

$$
\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}) > 0 \text{ for } \mathbf{x}\in\mathcal{C}_1, \qquad
\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}) < 0 \text{ for } \mathbf{x}\in\mathcal{C}_2 \tag{5.2}
$$

**Cover's theorem (1965):** *A complex pattern-classification problem, cast in a high-dimensional space nonlinearly, is more likely to be linearly separable than in a low-dimensional space, provided the space is not densely populated.*

### 4. Probability of linear separability and separating capacity

For $N$ random patterns in general position in an $m_1$-dimensional space, the probability that a random dichotomy is linearly separable is

$$
P(N,m_1)=2^{1-N}\sum_{k=0}^{m_1-1}\binom{N-1}{k}, \qquad \text{for } N>m_1-1. \tag{5.5}
$$

For $N\le m_1$, every dichotomy is separable, so

$$P(N,m_1)=1.$$

The **separating capacity** is the expected maximum number of random patterns that can be linearly separated by the hidden space. It satisfies

$$\mathbb{E}[N]=2m_1 \tag{5.7}$$

and the median is also

$$\text{median}[N]=2m_1. \tag{5.8}$$

Therefore the hidden-space dimensionality $m_1$ should be made large enough that $P(N,m_1)\approx 1$.

### 5. The XOR problem revisited

The XOR problem has four patterns at the corners of the unit square. It is **not linearly separable in the input space**. Using two hidden units with Gaussian radial-basis functions centered at $(0,0)$ and $(1,1)$,

$$
\varphi_1(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-(0,0)\|^2}{2\sigma^2}\right), \qquad
\varphi_2(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-(1,1)\|^2}{2\sigma^2}\right),
$$

the four patterns map into the $(\varphi_1,\varphi_2)$ plane as shown in Fig. 5.2(b), where they become linearly separable. The hidden-function values are listed in Table 5.1.

| Input Pattern $\mathbf{x}$ | First Hidden Function $\varphi_1(\mathbf{x})$ | Second Hidden Function $\varphi_2(\mathbf{x})$ |
|---|---|---|
| $(1,1)$ | $1$ | $0.1353$ |
| $(0,1)$ | $0.3678$ | $0.3678$ |
| $(0,0)$ | $0.1353$ | $1$ |
| $(1,0)$ | $0.3678$ | $0.3678$ |

![Figure 5.2 — (a) The four patterns of the XOR problem; (b) decision-making diagram in the hidden space](images/fig-5-2.png)

*Figure 5.2 — (a) The four patterns of the XOR problem. (b) Decision-making diagram in the hidden space $(\varphi_1,\varphi_2)$.*

The patterns $(0,1)$ and $(1,0)$ map to the same point $(0.3678,0.3678)$, while $(1,1)$ and $(0,0)$ map to $(1,0.1353)$ and $(0.1353,1)$. A straight line in the $(\varphi_1,\varphi_2)$ plane can now separate the two classes, even though no straight line could do so in the original input space.

**Conclusion.** A nonlinear mapping to a higher-dimensional hidden space makes patterns more likely to be linearly separable. Cover's theorem quantifies this through $P(N,m_1)$ in Eq. (5.5), and Eqs. (5.7)–(5.8) show that the expected separating capacity grows with the hidden-space dimension $m_1$. The XOR example with two Gaussian hidden units demonstrates the transformation concretely.

---

### Q2. Explain the interpolation problem and derive the radial-basis-function solution. Define the interpolation matrix and state the condition for its solution. Discuss the three common radial-basis functions and their local or nonlocal character. [10 marks]

**Answer.**

### 1. Problem statement

Given a training sample

$$\mathcal{T}=\{(\mathbf{x}_i,d_i)\}_{i=1}^N,$$

the **interpolation problem** is to find a function $F:\mathbb{R}^{m_0}\to\mathbb{R}$ such that

$$F(\mathbf{x}_i)=d_i, \qquad i=1,\dots,N. \tag{5.10}$$

That is, the function must pass exactly through every desired input–output pair.

### 2. Radial-basis-function solution

Choose $F$ as a linear combination of **radial-basis functions** centered at the training points:

$$F(\mathbf{x})=\sum_{i=1}^N w_i\,\varphi(\|\mathbf{x}-\mathbf{x}_i\|) \tag{5.11}$$

where $\varphi(\cdot)$ is a radial-basis function: it depends only on the distance $r=\|\mathbf{x}-\mathbf{x}_i\|$ from the center $\mathbf{x}_i$. The coefficients $w_i$ are the weights to be determined.

### 3. The interpolation matrix and its solution

Substituting the interpolation conditions Eq. (5.10) into Eq. (5.11) gives the linear system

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

where $\varphi_{ij}=\varphi(\|\mathbf{x}_i-\mathbf{x}_j\|)$. The $N\times N$ matrix $\boldsymbol{\Phi}=\{\varphi_{ij}\}$ is the **interpolation matrix**.

If $\boldsymbol{\Phi}$ is **nonsingular**, the weight vector has the unique solution

$$\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}. \tag{5.16}$$

Thus, once the centers are the training points and the radial-basis function is chosen, the interpolation problem reduces to solving a linear system whose size equals the number of training patterns.

### 4. Common radial-basis functions

Three common choices of radial-basis function are:

1. **Multiquadrics:**
   $$\varphi(r)=\sqrt{r^2+c^2}, \qquad c>0. \tag{5.17}$$

2. **Inverse multiquadrics:**
   $$\varphi(r)=\frac{1}{\sqrt{r^2+c^2}}, \qquad c>0. \tag{5.18}$$

3. **Gaussian:**
   $$\varphi(r)=\exp\left(-\frac{r^2}{2\sigma^2}\right), \qquad \sigma>0. \tag{5.19}$$

All three yield a **nonsingular** interpolation matrix $\boldsymbol{\Phi}$ for distinct centers.

| Radial-basis function | Formula | Behaviour with distance | Character |
|---|---|---|---|
| Multiquadrics | $\varphi(r)=\sqrt{r^2+c^2}$ | Unbounded as $r\to\infty$ | **Nonlocal** |
| Inverse multiquadrics | $\varphi(r)=\dfrac{1}{\sqrt{r^2+c^2}}$ | Decays with distance | **Local** |
| Gaussian | $\varphi(r)=\exp\left(-\dfrac{r^2}{2\sigma^2}\right)$ | Decays with distance | **Local** |

The **multiquadric** is nonlocal because its value grows without bound as $r$ increases. The **inverse multiquadric** and the **Gaussian** are local because their responses decay as the distance from the center increases; the Gaussian's spread is controlled by $\sigma$, and the inverse multiquadric's scale is controlled by $c$.

**Conclusion.** The interpolation problem is solved by a linear combination of radial-basis functions centered at the training points. The resulting linear system is $\boldsymbol{\Phi}\mathbf{w}=\mathbf{d}$; when the interpolation matrix is nonsingular, $\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}$. Multiquadrics, inverse multiquadrics, and Gaussians all produce a nonsingular $\boldsymbol{\Phi}$ for distinct centers, with the multiquadric nonlocal and the other two local.

---

### Q3. Describe the structure of radial-basis-function networks. Explain the interpolation-based RBF network and the practical RBF network, with their equations and diagrams. Compare the two architectures and outline the two-stage training of the practical network. [10 marks]

**Answer.**

### 1. RBF network based on interpolation theory

The first RBF architecture follows directly from the interpolation solution of Eq. (5.11). It has three layers (Fig. 5.3):

1. **Input layer:** $m_0$ source nodes that distribute the input vector $\mathbf{x}$.
2. **Hidden layer:** $N$ units, one for each training point. Each unit is a radial-basis function centered at a training point $\mathbf{x}_j$:
   $$\varphi_j(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-\mathbf{x}_j\|^2}{2\sigma^2}\right), \qquad j=1,\dots,N. \tag{5.20}$$
3. **Output layer:** a single linear unit that forms the weighted sum
   $$F(\mathbf{x})=\sum_{j=1}^N w_j\,\varphi_j(\mathbf{x}). \tag{5.21}$$

![Figure 5.3 — Structure of an RBF network, based on interpolation theory](images/fig-5-3.png)

*Figure 5.3 — Structure of an RBF network based on interpolation theory. The hidden layer has $N$ units, one per training sample.*

Because there is one hidden unit per training pattern, this architecture realizes exactly the interpolation solution: with centers at the training points, the output weights are determined by Eq. (5.16). Its hidden layer can therefore be large when the training sample is large.

### 2. Practical RBF network

The practical RBF network removes the need for one hidden unit per training point. It differs from the interpolation-based RBF network in two key respects (Fig. 5.4):

1. **Hidden layer size $K\ll N$:** the number of hidden units is much smaller than the number of training patterns, for computational efficiency.
2. **Centers determined by clustering:** the centers $\hat{\mathbf{x}}_j$ are not necessarily training points; they are determined by a clustering procedure (K-means).

![Figure 5.4 — Structure of a practical RBF network](images/fig-5-4.png)

*Figure 5.4 — Structure of a practical RBF network. The hidden layer size is $K<N$; the centers are found by clustering.*

The network output is Eq. (5.21) revisited with $K$ hidden units:

$$
F(\mathbf{x})=\sum_{j=1}^K w_j\,\varphi(\|\mathbf{x}-\hat{\mathbf{x}}_j\|).
$$

### 3. Comparison of the two architectures

| Feature | Interpolation-based RBF (Fig. 5.3) | Practical RBF (Fig. 5.4) |
|---|---|---|
| Number of hidden units | $N$, one per training pattern | $K\ll N$ |
| Centers | Training points $\mathbf{x}_j$ | Clustering centers $\hat{\mathbf{x}}_j$ (K-means) |
| Hidden-unit function | Eq. (5.20), Gaussian centered at $\mathbf{x}_j$ | Radial-basis function centered at $\hat{\mathbf{x}}_j$ |
| Output | Eq. (5.21): $\sum_{j=1}^N w_j\varphi_j(\mathbf{x})$ | $\sum_{j=1}^K w_j\varphi(\|\mathbf{x}-\hat{\mathbf{x}}_j\|)$ |
| Output weights | $\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}$ | Trained by RLS or least squares |
| Cost / purpose | Exact interpolation; size grows with $N$ | Computational efficiency for large samples |

### 4. Two-stage training of the practical RBF network

Training the practical RBF network proceeds in two stages:

1. **Hidden layer (unsupervised):** determine the centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$ and spreads $\sigma_j$ by K-means clustering.
2. **Output layer (supervised):** with centers and spreads fixed, determine the output weights $\{w_j\}_{j=1}^K$ by RLS or least squares.

**Conclusion.** The interpolation-based RBF network uses $N$ Gaussian hidden units centered at the training points and realizes the exact interpolation solution of Eq. (5.21). The practical RBF network replaces these $N$ units by $K\ll N$ units centered at cluster centers found by K-means, and its output weights are trained separately in a supervised second stage using RLS or least squares. This makes the practical network far more suitable for large training samples.

---

### Q4. Explain K-means clustering as used to determine RBF centers. Define its objective function, derive the two-step Lloyd iteration, discuss its convergence and complexity, and relate it to Cover's theorem. [10 marks]

**Answer.**

### 1. Objective of K-means clustering

K-means clustering partitions $N$ observations $\{\mathbf{x}_i\}$ into $K$ clusters. Its objective is to minimize

$$J(C)=\sum_{j=1}^K\sum_{i:C(i)=j}\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2 \tag{5.23}$$

where $C(i)$ is the cluster assignment of pattern $\mathbf{x}_i$, and $\hat{\mathbf{x}}_j$ is the center of cluster $j$. The measure of distance used is the **squared Euclidean distance**:

$$d(\mathbf{x}_i,\mathbf{x}_k)=\|\mathbf{x}_i-\mathbf{x}_k\|^2. \tag{5.24}$$

The cost function can equivalently be written in the simplified form

$$J(C)=\sum_{j=1}^K\sum_{i:C(i)=j}\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2. \tag{5.26}$$

Thus $J(C)$ is the sum, over all patterns, of the squared distance from each pattern to the center of the cluster to which it is assigned.

### 2. Two-step iterative procedure (Lloyd's algorithm)

K-means alternates between two steps:

1. **Assignment step — given centers $\{\hat{\mathbf{x}}_j\}$, assign each $\mathbf{x}_i$ to the nearest center:**
   $$C(i)=\arg\min_{1\le j\le K}\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2. \tag{5.29}$$

2. **Update step — given assignments $\{C(i)\}$, recompute each center as the mean of its cluster:**
   $$\hat{\mathbf{x}}_j=\frac{1}{N_j}\sum_{i:C(i)=j}\mathbf{x}_i \tag{5.28}$$
   where $N_j$ is the number of patterns in cluster $j$.

3. **Repeat** the assignment and update steps until convergence.

Step 1 decreases $J(C)$ by assigning each pattern to its nearest center; step 2 decreases $J(C)$ by replacing each center by the mean of its assigned patterns, which is the value minimizing the sum of squared distances for that cluster. Therefore the cost cannot increase from one iteration to the next.

### 3. Properties

- The algorithm is guaranteed to converge to a **local minimum** of $J(C)$.
- It is **sensitive to initialization**; typical initializations are random selection or farthest-point initialization.
- It is computationally efficient: $O(NKm_0)$ per iteration, where $m_0$ is the input dimension.

### 4. Relation to Cover's theorem and RBF networks

The cluster centers found by K-means serve as the centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$ of the hidden units of the practical RBF network. K-means finds cluster centers that transform nonlinearly separable patterns into separable ones in the hidden space, which is consistent with Cover's theorem. In this role, K-means is the unsupervised first stage of the hybrid RBF learning procedure; it determines the hidden-layer centers before the output weights are trained by a supervised least-squares method.

**Conclusion.** K-means minimizes the within-cluster sum of squared distances $J(C)$ by alternating nearest-center assignment, Eq. (5.29), with cluster-mean recomputation, Eq. (5.28). It converges to a local minimum, is initialization-sensitive, and costs $O(NKm_0)$ per iteration. In the RBF network, its centers provide the hidden-unit locations predicted by Cover's theorem to make the transformed patterns more separable.

---

### Q5. Explain recursive least-squares (RLS) estimation of the output weights of an RBF network. Derive the batch normal equations, write the RLS recursion, specify its initialization, and interpret it as a Kalman filter. [10 marks]

**Answer.**

### 1. Batch least-squares problem

Consider an RBF network with $K$ hidden units and output weights $\mathbf{w}$. The output weights are chosen to minimize the least-squares cost

$$J(\mathbf{w})=\frac{1}{2}\sum_{i=1}^N\left(d_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2.$$

Setting the gradient with respect to $\mathbf{w}$ to zero gives the **normal equations**

$$\mathbf{R}_N\mathbf{w}=\mathbf{r}_N \tag{5.30}$$

where

$$\mathbf{R}_N=\sum_{i=1}^N\boldsymbol{\varphi}(\mathbf{x}_i)\boldsymbol{\varphi}^T(\mathbf{x}_i), \qquad
\mathbf{r}_N=\sum_{i=1}^N\boldsymbol{\varphi}(\mathbf{x}_i)d_i \tag{5.31, 5.34}$$

and the hidden-unit output vector at pattern $\mathbf{x}_i$ is

$$\boldsymbol{\varphi}(\mathbf{x}_i)=\left[\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_1\|),\dots,\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_K\|)\right]^T. \tag{5.32}$$

Here $\hat{\mathbf{x}}_1,\dots,\hat{\mathbf{x}}_K$ are the fixed RBF centers. The batch solution is $\mathbf{w}=\mathbf{R}_N^{-1}\mathbf{r}_N$.

### 2. Recursive update

Rather than solving $\mathbf{R}_n^{-1}\mathbf{r}_n$ from scratch at every step, RLS updates the solution recursively as each new pattern $(\mathbf{x}(n),d(n))$ arrives. The recursion consists of three steps:

1. **Compute the gain vector:**
   $$\mathbf{k}(n)=\frac{\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}{1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}. \tag{5.43}$$

2. **Update the weight vector:**
   $$\hat{\mathbf{w}}(n)=\hat{\mathbf{w}}(n-1)+\mathbf{k}(n)\left[d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)\right]. \tag{5.41}$$

3. **Update the inverse correlation matrix:**
   $$\mathbf{R}^{-1}(n)=\mathbf{R}^{-1}(n-1)-\mathbf{k}(n)\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1). \tag{5.43}$$

The gain formula and the inverse-matrix update are obtained via the **matrix inversion lemma**. The bracketed term in Eq. (5.41) is the prediction error $d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)$: the new weight vector moves from the previous estimate in the direction of the gain vector, scaled by the prediction error.

### 3. Initialization

The recursion starts from

$$\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I}, \qquad \hat{\mathbf{w}}(0)=\mathbf{0}$$

where $\delta$ is a small positive constant (for example, $0.01$).

### 4. Interpretation and cost

RLS can be interpreted as a **Kalman filter** for the linear regression model

$$d(n)=\mathbf{w}^T\boldsymbol{\varphi}(n)+\varepsilon(n),$$

and the gain $\mathbf{k}(n)$ plays the role of the **Kalman gain**. The recursive updates have cost $O(K^2)$ per pattern, where $K$ is the number of hidden units, and avoid the repeated solution of a linear system.

**Conclusion.** The batch least-squares output weights satisfy the normal equations $\mathbf{R}_N\mathbf{w}=\mathbf{r}_N$. RLS achieves the same least-squares solution recursively: it computes the gain $\mathbf{k}(n)$, corrects the weights by the prediction error in Eq. (5.41), and updates $\mathbf{R}^{-1}(n)$ in Eq. (5.43). It is a Kalman-filter-like linear recursive estimator, making online training of the RBF output layer efficient.

---

### Q6. Describe the hybrid learning procedure for RBF networks. Give the two stages and the complete algorithm, state the spread-selection formula, discuss the advantages and limitations, and compare practical RBF design choices with the MLP. [10 marks]

**Answer.**

### 1. Two-stage hybrid learning

The practical RBF network is trained by a **hybrid learning procedure** that separates the learning of the hidden layer from the learning of the output layer.

**Stage 1 (unsupervised — hidden layer):**

- Apply K-means clustering to $\{\mathbf{x}_i\}_{i=1}^N$ to find $K$ centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$.
- Set the spreads $\sigma_j$ for the radial-basis functions — for example, by the average distance to the nearest neighboring center, or a fixed fraction of the maximum distance.

**Stage 2 (supervised — output layer):**

- With centers and spreads fixed, compute the hidden-unit outputs $\boldsymbol{\varphi}(\mathbf{x}_i)$ for the training patterns.
- Train the output weights $\mathbf{w}$ using RLS (or batch least squares).

Thus the hidden layer learns **where** the basis functions are centered and **how wide** they are without using the desired responses, while the output layer learns the weights that combine them under supervision.

### 2. Algorithm summary

| Step | Action |
|---|---|
| 1 | Initialize K-means: choose $K$ centers randomly from the training data. |
| 2 | Run K-means to convergence to obtain $\{\hat{\mathbf{x}}_j\}$. |
| 3 | Compute spreads $\sigma_j$ (for example, $\sigma_j=\dfrac{d_{\max}}{\sqrt{2K}}$). |
| 4 | Initialize RLS: $\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I}$, $\hat{\mathbf{w}}(0)=\mathbf{0}$. |
| 5 | For $n=1$ to $N$: present $(\mathbf{x}_n,d_n)$ and update RLS. |
| 6 | (Optional) Retrain RLS for multiple epochs. |

### 3. Advantages

- **Computationally efficient:** K-means costs $O(NKm_0)$ and RLS costs $O(K^2)$ per pattern.
- **No back-propagation:** the procedure avoids the slow convergence and local-minimum problems of back-propagation training.
- **Modular:** the hidden layer and output layer are trained separately, each with its own method.

### 4. Limitation

There is **no overall optimality criterion** that combines both stages. The centers obtained by K-means are chosen to cluster the input data, but they may not be optimal for the final classification task; the output weights are fitted only after the centers are fixed.

### 5. Design guidelines

The unit gives the following practical recommendations:

| Choice | Recommendation |
|---|---|
| Number of centers $K$ | Start with $K\approx\sqrt{N}$; validate via cross-validation |
| Spread $\sigma$ | $\sigma\approx\dfrac{d_{\max}}{\sqrt{2K}}$, where $d_{\max}$ is the maximum distance between centers |
| RBF type | Gaussian (local, universal approximator) |
| Output training | RLS for online; batch least squares for offline |
| Regularization | Use kernel ridge regression if the data are noisy |

### 6. RBF network versus MLP

| Aspect | RBF network | MLP (back-propagation) |
|---|---|---|
| Training | Two-stage (fast) | Single-stage (slow) |
| Local minima | None in the output layer | Many |
| Approximation | Local (Gaussian) | Global (sigmoid) |
| Interpretability | Centers are prototypes | Hidden units are features |
| Scaling | Better for small/medium problems | Better for large problems |

**Conclusion.** The hybrid procedure trains the hidden layer unsupervised by K-means and the output layer supervised by RLS (or batch least squares). It is computationally efficient, avoids back-propagation and its local minima, and is modular, but it has no joint optimality criterion because the centers are chosen without reference to the final classification objective. With Gaussian units, $K\approx\sqrt{N}$, and spread $d_{\max}/\sqrt{2K}$, the practical RBF network trains faster than the MLP while performing comparably.

---

### Q7. Describe the computer experiment on pattern classification with a practical RBF network trained by K-means and RLS. Give the double-moon problem, network specifications, results for $d=-5$ and $d=-6$, and compare the RBF network with the MLP. [10 marks]

**Answer.**

### 1. The double-moon problem

The experiment uses the **double-moon** data already introduced in the earlier unit. The two moons face each other, and two vertical separations are considered:

- $d=-5$: the classes are **moderately nonlinearly separable**;
- $d=-6$: the classes are **highly nonlinearly separable**.

The problem is a test of nonlinear pattern classification: no single hyperplane can separate the two moon-shaped classes.

### 2. RBF network specifications

| Parameter | Value |
|---|---|
| Input dimension | $m_0=2$ |
| Hidden units | $K=20$ |
| RBF type | Gaussian |
| Spread $\sigma$ | $0.5$ (from the empirical formula) |
| Output layer training | RLS |

The network is trained by the hybrid procedure: K-means determines the $K=20$ Gaussian centers, and RLS trains the output weights.

### 3. Results for separation $d=-5$: moderately nonlinear

For $d=-5$ (Fig. 5.5):

- The **learning curve** shows that the MSE converges in about **20 epochs**.
- The **decision boundary** is a smooth nonlinear curve that separates the two moons.
- There are **6 test errors out of 2,000** pattern pairs, i.e. an error rate of $0.3\%$.

![Figure 5.5 — RBF network trained with K-means and RLS for distance d = -5](images/fig-5-5.png)

*Figure 5.5 — RBF network trained with K-means and RLS for distance $d=-5$. (a) Learning curve (MSE). (b) Decision boundary.*

### 4. Results for separation $d=-6$: highly nonlinear

For $d=-6$ (Fig. 5.6):

- Convergence is **slower** and the MSE is **higher** than for $d=-5$.
- The decision boundary is again nonlinear and separates the intertwined moons.
- There are **10 test errors out of 2,000** pattern pairs, i.e. an error rate of $0.5\%$.

![Figure 5.6 — RBF network trained with K-means and RLS for distance d = -6](images/fig-5-6.png)

*Figure 5.6 — RBF network trained with K-means and RLS for distance $d=-6$. (a) Learning curve. (b) Decision boundary.*

### 5. Comparison with the MLP

The RBF network performs **comparably to the MLP** on this classification problem, but it **trains faster** because the output weights are trained by RLS rather than by back-propagation. The harder, more highly nonlinear separation $d=-6$ requires more training time and produces slightly more test errors than $d=-5$, which is expected from the greater difficulty of the classification problem.

**Conclusion.** With $m_0=2$, $K=20$, Gaussian hidden units with spread $\sigma=0.5$, and RLS for the output layer, the hybrid RBF network achieves $6/2000=0.3\%$ test errors at $d=-5$ and $10/2000=0.5\%$ at $d=-6$. It matches the MLP's classification performance while training faster thanks to the RLS output layer.

---

### Q8. Interpret the Gaussian hidden units in terms of receptive fields. Derive the one- and two-dimensional receptive-field formulas, explain the approximation properties of Gaussian RBF networks, and describe kernel regression and its relation to normalized RBF networks, including kernel ridge regression. [10 marks]

**Answer.**

### 1. Gaussian hidden units and receptive fields

For a Gaussian hidden unit centered at $\hat{\mathbf{x}}_j$,

$$\varphi(\mathbf{x},\hat{\mathbf{x}}_j)=\exp\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma^2}\right).$$

The **receptive field** of the unit is the region of the input space in which the unit responds significantly:

$$\mathcal{R}_j=\{\mathbf{x}:\varphi(\mathbf{x},\hat{\mathbf{x}}_j)\ge\alpha\} \tag{5.50}$$

for some threshold $\alpha\in(0,1)$.

To find the boundary, set

$$\exp\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma^2}\right)=\alpha.$$

Taking logarithms gives

$$-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma^2}=\ln\alpha=-\ln\frac{1}{\alpha},$$

so

$$\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2=2\sigma^2\ln\frac{1}{\alpha}.$$

Hence the radius of the receptive field is

$$r=\sqrt{2\sigma^2\ln\frac{1}{\alpha}}.$$

- In **one dimension**, the receptive field is the interval
  $$\left[x_j-\sqrt{2\sigma^2\ln\frac{1}{\alpha}},\; x_j+\sqrt{2\sigma^2\ln\frac{1}{\alpha}}\right].$$
- In **two dimensions**, the receptive field is a circle centered at $\hat{\mathbf{x}}_j$ with radius
  $$\sqrt{2\sigma^2\ln\frac{1}{\alpha}}.$$

![Figure 5.7 — Receptive field for one-dimensional and two-dimensional cases](images/fig-5-7.png)

*Figure 5.7 — Receptive field of a Gaussian hidden unit: (a) 1D interval, (b) 2D circle.*

### 2. Approximation properties

- Gaussian RBF networks are **universal approximators**: with enough hidden units, any continuous function can be approximated arbitrarily well.
- The spread $\sigma$ controls the **locality** of approximation:
  - a **small** $\sigma$ gives **local** approximation — each unit responds only in a small neighbourhood;
  - a **large** $\sigma$ gives **global smoothing** — the unit's response extends broadly over the input space.

Thus $\sigma$ controls both the size of the receptive field and the smoothness/locality of the overall approximation.

### 3. Kernel regression and the Gaussian kernel

The Gaussian radial-basis function can be viewed as a **kernel**

$$k(\mathbf{x},\mathbf{x}')=\exp\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|^2}{2h^2}\right),$$

where $h$ is the **bandwidth** (smoothing parameter). Kernel regression estimates the regression function directly from the training data using such kernel functions.

### 4. Parzen window density estimation

The marginal density estimate is

$$\hat{p}_{\mathbf{X}}(\mathbf{x})=\frac{1}{Nh^{m_0}}\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right) \tag{5.55}$$

and the joint density estimate is

$$\hat{p}_{\mathbf{X},Y}(\mathbf{x},y)=\frac{1}{Nh^{m_0+1}}\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)k\left(\frac{y-y_i}{h}\right). \tag{5.56}$$

### 5. Nadaraya–Watson regression estimator

The conditional mean estimator, or **kernel regression** estimator, is

$$\hat{f}(\mathbf{x})=\frac{\sum_{i=1}^N y_i\,k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}{\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}. \tag{5.58}$$

Defining the normalized weights

$$W_{N,i}(\mathbf{x})=\frac{k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}{\sum_{j=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_j}{h}\right)}, \qquad \sum_{i=1}^N W_{N,i}(\mathbf{x})=1, \tag{5.59, 5.60}$$

the estimator becomes a weighted average of the training outputs:

$$\hat{f}(\mathbf{x})=\sum_{i=1}^N W_{N,i}(\mathbf{x})\,y_i. \tag{5.61}$$

### 6. Relation to normalized RBF networks

A **normalized RBF network** has output

$$F(\mathbf{x})=\sum_{i=1}^N w_i\,\frac{\varphi(\|\mathbf{x}-\mathbf{x}_i\|)}{\sum_{j=1}^N\varphi(\|\mathbf{x}-\mathbf{x}_j\|)}. \tag{5.65}$$

With a Gaussian $\varphi$ and $\varphi_i(\mathbf{x})=k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)$, this normalized RBF network matches the Nadaraya–Watson estimator of Eq. (5.58) when the output weights are set to the desired responses, $w_i=y_i$.

### 7. Regularized kernel regression (kernel ridge regression)

To avoid overfitting and to handle noisy data, a regularization term is added:

$$\min_{\mathbf{w}}\sum_{i=1}^N\left(y_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2+\lambda\|\mathbf{w}\|^2.$$

The solution is

$$\mathbf{w}=\left(\boldsymbol{\Phi}^T\boldsymbol{\Phi}+\lambda\mathbf{I}\right)^{-1}\boldsymbol{\Phi}^T\mathbf{y}.$$

This is equivalent to **kernel ridge regression** using the kernel matrix $K_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$.

| Perspective | Description |
|---|---|
| **RBF network** | Hidden units are kernel functions centered at data points (or cluster centers) |
| **Kernel regression** | Direct use of the kernel matrix; no explicit hidden units |
| **Kernel ridge regression** | Regularized version; controls overfitting |
| **Support vector machines** | Sparse kernel expansion (only support vectors) |

**Conclusion.** A Gaussian hidden unit responds significantly only inside a receptive field $\mathcal{R}_j$ defined by Eq. (5.50); in one dimension this is an interval and in two dimensions a circle of radius $\sqrt{2\sigma^2\ln(1/\alpha)}$. Gaussian RBF networks are universal approximators, with $\sigma$ controlling locality versus global smoothing. Kernel regression with the Gaussian kernel gives the Nadaraya–Watson estimator, which is a normalized RBF network with data-point centers and weights equal to the desired outputs; adding a regularization term gives kernel ridge regression.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Explain the central idea of kernel methods and radial-basis-function networks, and state the scope of the unit. [5 marks]

**Answer.**

The unit studies a **kernel method based on clustering** for machine learning, as an alternative to the back-propagation-trained multilayer perceptron. The central idea is to transform the input space nonlinearly into a **higher-dimensional hidden space** in which the patterns are more likely to be **linearly separable** (justified by Cover's theorem), and then solve a linear problem in that space.

The development proceeds from theory to practice:

1. **Cover's theorem** gives the mathematical justification for the nonlinear mapping.
2. **The interpolation problem** shows how radial-basis functions can fit all training points exactly.
3. **RBF networks** provide practical architectures with local hidden units.
4. **K-means clustering** determines hidden-unit centers without supervision.
5. **RLS estimation** trains output weights efficiently and recursively.
6. **The hybrid learning procedure** combines K-means and RLS.
7. **The computer experiment** applies the hybrid RBF network to pattern classification.
8. **Gaussian hidden units** are interpreted through their receptive fields.
9. **Kernel regression** links the Gaussian RBF to kernel regression and kernel ridge regression.

**Conclusion.** Kernel methods turn a nonlinear classification problem into a linear one in a higher-dimensional space; radial-basis-function networks implement this idea using localized basis functions whose centers and output weights are learned in two stages.

---

### Short Q2. Define linear, spherical, and quadric separability. State Cover's theorem, give the probability of linear separability in the hidden space, and explain separating capacity. [5 marks]

**Answer.**

A **dichotomy** is a binary partition of $N$ patterns into two classes. It is **separable** with respect to a family of surfaces if some surface in that family separates the two classes.

The three families are:

- **Linear separability:** the separating surface is a hyperplane $\mathbf{w}^T\mathbf{x}=0$.
- **Spherical separability:** the separating surface is a hypersphere.
- **Quadric separability:** the separating surface is a quadric (a second-order polynomial).

They are nested in the sense

$$\text{linear}\Rightarrow\text{spherical}\Rightarrow\text{quadric},$$

but the converses need not hold.

Now let $\boldsymbol{\varphi}(\mathbf{x})$ be a nonlinear mapping from the $m_0$-dimensional input space to an $m_1$-dimensional hidden space. A dichotomy is linearly separable in the hidden space if some $\mathbf{w}$ satisfies

$$\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x})>0\ \text{for }\mathbf{x}\in\mathcal{C}_1,\qquad
\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x})<0\ \text{for }\mathbf{x}\in\mathcal{C}_2.$$

**Cover's theorem:** a complex pattern-classification problem cast in a high-dimensional space nonlinearly is more likely to be linearly separable than in a low-dimensional space, provided the space is not densely populated.

For $N$ random patterns in general position in the $m_1$-dimensional hidden space,

$$P(N,m_1)=2^{1-N}\sum_{k=0}^{m_1-1}\binom{N-1}{k},\qquad N>m_1-1,$$

and $P(N,m_1)=1$ when $N\le m_1$. The expected and median maximum number of linearly separable random patterns (separating capacity) are

$$\mathbb{E}[N]=2m_1,\qquad \text{median}[N]=2m_1.$$

**Conclusion.** Linear, spherical, and quadric separability are increasingly general families of separating surfaces. Cover's theorem guarantees a high probability of linear separability in a sufficiently large hidden space, with separating capacity $2m_1$.

---

### Short Q3. Explain how two Gaussian hidden units make the XOR problem linearly separable. Give the hidden-function table and the decision diagram. [5 marks]

**Answer.**

The XOR problem has four patterns at the corners of the unit square: $(0,0)$, $(0,1)$, $(1,0)$, and $(1,1)$. These two classes are **not linearly separable** in the input space.

Introduce two hidden units with Gaussian radial-basis functions centered at $(0,0)$ and $(1,1)$:

$$
\varphi_1(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-(0,0)\|^2}{2\sigma^2}\right),\qquad
\varphi_2(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-(1,1)\|^2}{2\sigma^2}\right).
$$

The hidden-function values are:

| Input $\mathbf{x}$ | $\varphi_1(\mathbf{x})$ | $\varphi_2(\mathbf{x})$ |
|---|---|---|
| $(1,1)$ | $1$ | $0.1353$ |
| $(0,1)$ | $0.3678$ | $0.3678$ |
| $(0,0)$ | $0.1353$ | $1$ |
| $(1,0)$ | $0.3678$ | $0.3678$ |

![Figure 5.2 — (a) The four patterns of the XOR problem; (b) decision-making diagram in the hidden space](images/fig-5-2.png)

*Figure 5.2 — (a) The four patterns of the XOR problem. (b) Decision-making diagram in the hidden space $(\varphi_1,\varphi_2)$.*

In the $(\varphi_1,\varphi_2)$ plane, $(1,1)$ and $(0,0)$ lie near the two different axes, while $(0,1)$ and $(1,0)$ coincide at $(0.3678,0.3678)$. A straight line can separate the two classes in this hidden space.

**Conclusion.** The nonlinear mapping by two Gaussian hidden units transforms the nonlinearly separable XOR patterns into a linearly separable set in the two-dimensional hidden space, illustrating Cover's theorem.

---

### Short Q4. State the interpolation problem for radial-basis functions and derive the interpolation-matrix solution. [5 marks]

**Answer.**

Given a training sample $\mathcal{T}=\{(\mathbf{x}_i,d_i)\}_{i=1}^N$, the **interpolation problem** is to find a function $F:\mathbb{R}^{m_0}\to\mathbb{R}$ such that

$$F(\mathbf{x}_i)=d_i,\qquad i=1,\dots,N. \tag{5.10}$$

Choose $F$ as a linear combination of radial-basis functions centered at the training points:

$$F(\mathbf{x})=\sum_{i=1}^N w_i\,\varphi(\|\mathbf{x}-\mathbf{x}_i\|). \tag{5.11}$$

Imposing Eq. (5.10) on Eq. (5.11) gives the linear system

$$
\begin{bmatrix}
\varphi_{11} & \cdots & \varphi_{1N}\\
\vdots & \ddots & \vdots\\
\varphi_{N1} & \cdots & \varphi_{NN}
\end{bmatrix}
\begin{bmatrix}
w_1\\ \vdots\\ w_N
\end{bmatrix}
=
\begin{bmatrix}
d_1\\ \vdots\\ d_N
\end{bmatrix}, \tag{5.12}
$$

where $\varphi_{ij}=\varphi(\|\mathbf{x}_i-\mathbf{x}_j\|)$. The matrix $\boldsymbol{\Phi}=\{\varphi_{ij}\}$ is the **interpolation matrix**.

If $\boldsymbol{\Phi}$ is **nonsingular**, the weights are

$$\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}. \tag{5.16}$$

**Conclusion.** The interpolation problem reduces to solving the $N\times N$ linear system $\boldsymbol{\Phi}\mathbf{w}=\mathbf{d}$; for a nonsingular interpolation matrix the exact-fit weights are $\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}$.

---

### Short Q5. Describe the three common radial-basis functions and distinguish between local and nonlocal functions. [5 marks]

**Answer.**

With $r$ denoting the distance from a center, three common radial-basis functions are:

1. **Multiquadrics:**
   $$\varphi(r)=\sqrt{r^2+c^2},\qquad c>0. \tag{5.17}$$
2. **Inverse multiquadrics:**
   $$\varphi(r)=\frac{1}{\sqrt{r^2+c^2}},\qquad c>0. \tag{5.18}$$
3. **Gaussian:**
   $$\varphi(r)=\exp\left(-\frac{r^2}{2\sigma^2}\right),\qquad \sigma>0. \tag{5.19}$$

| Type | Behaviour | Local or nonlocal |
|---|---|---|
| Multiquadrics | Grows without bound as $r\to\infty$ | **Nonlocal** |
| Inverse multiquadrics | Decays with distance | **Local** |
| Gaussian | Decays with distance | **Local** |

All three choices yield a nonsingular interpolation matrix $\boldsymbol{\Phi}$ for distinct centers, so each can be used in the interpolation solution $\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}$.

A **local** radial-basis function responds mainly to inputs near its center and decays with distance; the Gaussian's spread is set by $\sigma$ and the inverse multiquadric's scale by $c$. A **nonlocal** function such as the multiquadric remains significant far from its center because it is unbounded as $r\to\infty$.

**Conclusion.** Multiquadrics are nonlocal, while inverse multiquadrics and Gaussians are local; all three give nonsingular interpolation matrices for distinct centers.

---

### Short Q6. Compare the interpolation-based RBF network and the practical RBF network, with their diagrams and equations. [5 marks]

**Answer.**

**Interpolation-based RBF network (Fig. 5.3).** The network has three layers:

1. an input layer of $m_0$ source nodes;
2. a hidden layer of $N$ Gaussian units, one per training point:
   $$\varphi_j(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-\mathbf{x}_j\|^2}{2\sigma^2}\right),\quad j=1,\dots,N; \tag{5.20}$$
3. an output linear unit:
   $$F(\mathbf{x})=\sum_{j=1}^N w_j\varphi_j(\mathbf{x}). \tag{5.21}$$

![Figure 5.3 — Structure of an RBF network, based on interpolation theory](images/fig-5-3.png)

*Figure 5.3 — Structure of an RBF network based on interpolation theory.*

**Practical RBF network (Fig. 5.4).** It differs in two ways: the hidden layer has $K\ll N$ units for computational efficiency, and the centers $\hat{\mathbf{x}}_j$ are not necessarily training points but are found by clustering (K-means). Its output is

$$F(\mathbf{x})=\sum_{j=1}^K w_j\varphi(\|\mathbf{x}-\hat{\mathbf{x}}_j\|).$$

![Figure 5.4 — Structure of a practical RBF network](images/fig-5-4.png)

*Figure 5.4 — Structure of a practical RBF network.*

| Point | Interpolation RBF | Practical RBF |
|---|---|---|
| Hidden units | $N$ | $K\ll N$ |
| Centers | Training points | K-means cluster centers |
| Output weights | $\mathbf{w}=\boldsymbol{\Phi}^{-1}\mathbf{d}$ | RLS or least squares |
| Training | Exact interpolation | Two-stage: K-means then RLS |

**Conclusion.** The interpolation-based network uses $N$ hidden units at the training points for exact interpolation; the practical network uses $K\ll N$ units at cluster centers and trains centers and output weights in separate stages.

---

### Short Q7. Define the K-means clustering objective for choosing RBF centers and write Lloyd's two-step algorithm. State its convergence, complexity, and relation to Cover's theorem. [5 marks]

**Answer.**

K-means partitions $N$ patterns into $K$ clusters by minimizing the within-cluster squared distance:

$$J(C)=\sum_{j=1}^K\sum_{i:C(i)=j}\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2 \tag{5.23}$$

with squared Euclidean distance $d(\mathbf{x}_i,\mathbf{x}_k)=\|\mathbf{x}_i-\mathbf{x}_k\|^2$ (Eq. 5.24). Equivalently, $J(C)$ has the simplified form of Eq. (5.26), summing each pattern's squared distance to its assigned center.

**Lloyd's algorithm:**

1. **Assignment:** for given centers, assign each pattern to its nearest center:
   $$C(i)=\arg\min_{1\le j\le K}\|\mathbf{x}_i-\hat{\mathbf{x}}_j\|^2. \tag{5.29}$$
2. **Center update:** for given assignments, recompute each center as the cluster mean:
   $$\hat{\mathbf{x}}_j=\frac{1}{N_j}\sum_{i:C(i)=j}\mathbf{x}_i, \tag{5.28}$$
   where $N_j$ is the number of patterns in cluster $j$.
3. Repeat until convergence.

**Properties.**

- Converges to a **local minimum** of $J(C)$.
- **Sensitive to initialization** (random or farthest-point initialization).
- Computational cost: $O(NKm_0)$ per iteration.

**Relation to Cover's theorem.** K-means finds cluster centers that serve as RBF centers; these transform nonlinearly separable patterns into separable ones in the hidden space, consistent with Cover's theorem.

**Conclusion.** K-means alternates nearest-center assignment and cluster-mean updates to minimize $J(C)$, converges to a local minimum in $O(NKm_0)$ per iteration, and supplies the hidden-unit centers of the practical RBF network.

---

### Short Q8. Write the batch least-squares normal equations and the RLS recursive update for the output weights of an RBF network, including initialization and interpretation. [5 marks]

**Answer.**

For an RBF network with $K$ hidden units, the output weights minimize

$$J(\mathbf{w})=\frac{1}{2}\sum_{i=1}^N\left(d_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2.$$

The normal equations are

$$\mathbf{R}_N\mathbf{w}=\mathbf{r}_N \tag{5.30}$$

with

$$\mathbf{R}_N=\sum_{i=1}^N\boldsymbol{\varphi}(\mathbf{x}_i)\boldsymbol{\varphi}^T(\mathbf{x}_i),\qquad
\mathbf{r}_N=\sum_{i=1}^N\boldsymbol{\varphi}(\mathbf{x}_i)d_i \tag{5.31, 5.34}$$

and

$$\boldsymbol{\varphi}(\mathbf{x}_i)=\left[\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_1\|),\dots,\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_K\|)\right]^T. \tag{5.32}$$

**RLS recursion (via the matrix inversion lemma):**

1. **Gain vector:**
   $$\mathbf{k}(n)=\frac{\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}{1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}. \tag{5.43}$$
2. **Weight update:**
   $$\hat{\mathbf{w}}(n)=\hat{\mathbf{w}}(n-1)+\mathbf{k}(n)\left[d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)\right]. \tag{5.41}$$
3. **Inverse update:**
   $$\mathbf{R}^{-1}(n)=\mathbf{R}^{-1}(n-1)-\mathbf{k}(n)\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1). \tag{5.43}$$

**Initialization:** $\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I}$ and $\hat{\mathbf{w}}(0)=\mathbf{0}$, with $\delta$ a small positive constant (e.g. $0.01$).

**Interpretation.** RLS is a Kalman filter for the linear regression model $d(n)=\mathbf{w}^T\boldsymbol{\varphi}(n)+\varepsilon(n)$, with $\mathbf{k}(n)$ playing the role of the Kalman gain.

**Conclusion.** RLS recursively solves the least-squares normal equations in $O(K^2)$ per pattern, updating the weights by the prediction error scaled by the gain vector and updating $\mathbf{R}^{-1}$ without repeated matrix inversion.

---

### Short Q9. Describe the hybrid learning procedure for practical RBF networks, with its two stages, algorithm steps, advantages, and limitation. [5 marks]

**Answer.**

The **hybrid learning procedure** trains the hidden and output layers of a practical RBF network separately.

**Stage 1 — unsupervised (hidden layer).** Apply K-means clustering to $\{\mathbf{x}_i\}_{i=1}^N$ to find $K$ centers $\{\hat{\mathbf{x}}_j\}_{j=1}^K$, and set the spreads $\sigma_j$ (for example, the average distance to the nearest neighbor, or a fixed fraction of the maximum distance).

**Stage 2 — supervised (output layer).** With centers and spreads fixed, compute the hidden-unit outputs $\boldsymbol{\varphi}(\mathbf{x}_i)$ and train the output weights $\mathbf{w}$ by RLS (or batch least squares).

**Algorithm summary:**

1. Initialize K-means by choosing $K$ centers randomly from the training data.
2. Run K-means to convergence to obtain $\{\hat{\mathbf{x}}_j\}$.
3. Compute spreads, for example $\sigma_j=\dfrac{d_{\max}}{\sqrt{2K}}$.
4. Initialize RLS: $\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I}$, $\hat{\mathbf{w}}(0)=\mathbf{0}$.
5. For $n=1,\dots,N$, present $(\mathbf{x}_n,d_n)$ and update RLS.
6. (Optional) Retrain RLS for multiple epochs.

**Advantages.**

- **Computationally efficient:** K-means costs $O(NKm_0)$; RLS costs $O(K^2)$ per pattern.
- **No back-propagation:** avoids the slow convergence and local-minimum problems of back-propagation.
- **Modular:** hidden and output layers are trained separately.

**Limitation.** There is **no overall optimality criterion** combining both stages; the centers found by K-means may not be optimal for the final classification.

**Conclusion.** The hybrid procedure first finds RBF centers unsupervised by K-means and then trains output weights supervised by RLS; it is fast, modular, and free of back-propagation, but its two stages are not jointly optimal.

---

### Short Q10. Describe the double-moon computer experiment with the hybrid RBF network. Give the specifications and results for $d=-5$ and $d=-6$, and compare with the MLP. [5 marks]

**Answer.**

The experiment applies the practical RBF network to the **double-moon** classification problem, using two vertical separations:

- $d=-5$: moderately nonlinearly separable;
- $d=-6$: highly nonlinearly separable.

**Network specifications:**

| Parameter | Value |
|---|---|
| Input dimension | $m_0=2$ |
| Hidden units | $K=20$ |
| RBF type | Gaussian |
| Spread $\sigma$ | $0.5$ (empirical formula) |
| Output training | RLS |

The $K=20$ centers are found by K-means and the output weights are trained by RLS.

**Results for $d=-5$ (Fig. 5.5):** the MSE learning curve converges in about **20 epochs**; the decision boundary is a smooth nonlinear curve separating the moons; there are **6 errors out of 2,000** test pairs ($0.3\%$).

**Results for $d=-6$ (Fig. 5.6):** convergence is slower with higher MSE; there are **10 errors out of 2,000** test pairs ($0.5\%$).

![Figure 5.5 — RBF network trained with K-means and RLS for distance d = -5](images/fig-5-5.png)

*Figure 5.5 — RBF network trained with K-means and RLS for distance $d=-5$. (a) Learning curve (MSE). (b) Decision boundary.*

![Figure 5.6 — RBF network trained with K-means and RLS for distance d = -6](images/fig-5-6.png)

*Figure 5.6 — RBF network trained with K-means and RLS for distance $d=-6$. (a) Learning curve. (b) Decision boundary.*

**Comparison with the MLP.** The RBF network performs comparably to the MLP but trains faster because RLS replaces back-propagation for the output layer.

**Conclusion.** The hybrid RBF network classifies the double-moon data with $0.3\%$ error for $d=-5$ and $0.5\%$ for $d=-6$, matching MLP performance with faster training.

---

### Short Q11. Explain the receptive field of a Gaussian hidden unit. Derive the one- and two-dimensional receptive fields and state the approximation properties. [5 marks]

**Answer.**

A Gaussian hidden unit centered at $\hat{\mathbf{x}}_j$ computes

$$\varphi(\mathbf{x},\hat{\mathbf{x}}_j)=\exp\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma^2}\right).$$

Its **receptive field** is the region in which the unit responds significantly:

$$\mathcal{R}_j=\{\mathbf{x}:\varphi(\mathbf{x},\hat{\mathbf{x}}_j)\ge\alpha\} \tag{5.50}$$

for a threshold $\alpha\in(0,1)$.

Setting the Gaussian equal to $\alpha$ and taking logarithms:

$$\exp\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma^2}\right)=\alpha
\;\Longrightarrow\;
\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2=2\sigma^2\ln\frac{1}{\alpha}.$$

Therefore:

- **1D:** the receptive field is the interval
  $$\left[x_j-\sqrt{2\sigma^2\ln\frac{1}{\alpha}},\;x_j+\sqrt{2\sigma^2\ln\frac{1}{\alpha}}\right].$$
- **2D:** the receptive field is a circle centered at $\hat{\mathbf{x}}_j$ of radius
  $$\sqrt{2\sigma^2\ln\frac{1}{\alpha}}.$$

![Figure 5.7 — Receptive field for one-dimensional and two-dimensional cases](images/fig-5-7.png)

*Figure 5.7 — Receptive field of a Gaussian hidden unit: (a) 1D interval, (b) 2D circle.*

**Approximation properties.**

- Gaussian RBF networks are **universal approximators**: with enough hidden units, any continuous function can be approximated arbitrarily well.
- The spread $\sigma$ controls locality: **small** $\sigma$ gives local approximation, while **large** $\sigma$ gives global smoothing.

**Conclusion.** The receptive field of a Gaussian hidden unit has radius $\sqrt{2\sigma^2\ln(1/\alpha)}$, giving an interval in 1D and a circle in 2D; Gaussian RBF networks are universal approximators whose locality is controlled by $\sigma$.

---

### Short Q12. Explain kernel regression with the Nadaraya–Watson estimator and its relation to normalized RBF networks. What is kernel ridge regression? [5 marks]

**Answer.**

The Gaussian radial-basis function can be treated as a **kernel**

$$k(\mathbf{x},\mathbf{x}')=\exp\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|^2}{2h^2}\right),$$

where $h$ is the bandwidth (smoothing parameter). In the Parzen window approach the marginal density estimate is Eq. (5.55) and the joint density estimate is Eq. (5.56):

$$\hat{p}_{\mathbf{X}}(\mathbf{x})=\frac{1}{Nh^{m_0}}\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right),$$

$$\hat{p}_{\mathbf{X},Y}(\mathbf{x},y)=\frac{1}{Nh^{m_0+1}}\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)k\left(\frac{y-y_i}{h}\right).$$

The **Nadaraya–Watson** kernel regression estimator of the conditional mean is

$$\hat{f}(\mathbf{x})=\frac{\sum_{i=1}^N y_i\,k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}{\sum_{i=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}. \tag{5.58}$$

Defining the normalized weights

$$W_{N,i}(\mathbf{x})=\frac{k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)}{\sum_{j=1}^N k\left(\frac{\mathbf{x}-\mathbf{x}_j}{h}\right)},\qquad \sum_{i=1}^N W_{N,i}(\mathbf{x})=1, \tag{5.59, 5.60}$$

gives

$$\hat{f}(\mathbf{x})=\sum_{i=1}^N W_{N,i}(\mathbf{x})\,y_i. \tag{5.61}$$

**Relation to normalized RBF networks.** The normalized RBF network has output

$$F(\mathbf{x})=\sum_{i=1}^N w_i\,\frac{\varphi(\|\mathbf{x}-\mathbf{x}_i\|)}{\sum_{j=1}^N\varphi(\|\mathbf{x}-\mathbf{x}_j\|)}. \tag{5.65}$$

With a Gaussian $\varphi$ and $\varphi_i(\mathbf{x})=k\left(\frac{\mathbf{x}-\mathbf{x}_i}{h}\right)$, this matches the Nadaraya–Watson estimator when $w_i=y_i$.

**Kernel ridge regression.** To avoid overfitting and handle noisy data, add a regularization term:

$$\min_{\mathbf{w}}\sum_{i=1}^N\left(y_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2+\lambda\|\mathbf{w}\|^2,$$

whose solution is

$$\mathbf{w}=\left(\boldsymbol{\Phi}^T\boldsymbol{\Phi}+\lambda\mathbf{I}\right)^{-1}\boldsymbol{\Phi}^T\mathbf{y}.$$

This is equivalent to **kernel ridge regression** using the kernel matrix $K_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$.

**Conclusion.** Nadaraya–Watson kernel regression is a normalized kernel-weighted average of the training outputs and coincides with a normalized Gaussian RBF network when the weights equal the desired outputs. Kernel ridge regression is the regularized version that controls overfitting.
