# CSC383 Neural Networks — Model Question: Worked Solutions

> **Question source:** [Model Question, CSC383 Neural Networks](https://notes.samirniroula.com.np/bsc-csit/semester-6/csc383-neural-networks/question-bank/bsc-csit-sem6-csc383-pastpaper-model-question) — question text only.  
> **Answer source:** This vault's Unit 1–8 notes and Haykin, *Neural Networks and Learning Machines*, 3rd ed. The answers below are not taken from any solution published on the website.

---

## Section A — Long-answer questions

### Q1. Differentiate between small-scale and large-scale learning problems. How can heuristics be implemented for making back-propagation algorithm perform better? [10 marks]

> Differentiate between small scale and large scale learning problems. How can heuristic be implemented for making back propagation algorithm perform better?

#### Part A — Small-scale versus large-scale learning problems

Haykin §4.19 frames supervised learning as a design problem with three variables:

- $N$: number of training examples;
- the size $K$ of the family $\mathcal{F}_K$ of approximating functions (for example, the number of hidden neurons and hence the network capacity);
- the computational error $\rho$, which measures how accurately the minimization of the empirical risk is carried out.

Two budgets limit the design: the maximum number of training examples available and the maximum computing time $T$ available. Which constraint is actually binding — the **active budget constraint** — distinguishes the two kinds of problem.

> **Definition I — Small-scale learning (Haykin, p. 213).** A supervised-learning problem is of a small-scale kind when the **size of the training sample** (the number of examples) is the active budget constraint.
>
> **Definition II — Large-scale learning (Haykin, p. 213).** A supervised-learning problem is of a large-scale kind when the **computing time** is the active budget constraint.

##### 1. Small-scale problems

For a small-scale problem, the designer controls:

- $N$, the number of training examples;
- $K$, the capacity of the approximating function family;
- $\rho$, the computational/optimization error.

Because the sample size is the limiting resource, the design options are:

1. **Make $N$ as large as the budget permits**, to reduce the estimation error.
2. **Make the optimization error small**, $\rho\to0$, i.e. compute the minimizer $\hat{\mathbf{w}}_N$ accurately, because computation is affordable relative to the small sample.
3. **Adjust the model size $K$** using **structural risk minimization (SRM)**.

In the SRM framework, the expected risk $J(\mathbf{w})$ is bounded through the empirical risk

$$\mathcal{E}_{\text{av}}(N;\mathbf{w})
=\frac{1}{2N}\sum_{n=1}^{N}\left(d(n)-F(\mathbf{x}(n);\mathbf{w})\right)^2. \tag{4.165}$$

The excess error of the trained model decomposes into

$$\underbrace{J(\hat{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})}_{\text{excess error}}
=\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^{*})}_{\text{estimation error}}
+\underbrace{J(\hat{\mathbf{w}}^{*})-J_{\text{actual}}(\hat{f}^{*})}_{\text{approximation error}}. \tag{4.168}$$

Increasing the hidden-layer size reduces the **approximation error** but increases the **estimation error** unless $N$ also increases. The optimum model size balances the two (Fig. 4.29). In VC terms, the capacity is measured by the VC dimension $h$, and for a single-hidden-layer MLP $h$ grows with the hidden-layer size. Thus small-scale problems are analysed statistically with SRM and the approximation–estimation trade-off. Since $N$ is modest, batch methods and even second-order methods are computationally affordable; for the same reason, early stopping and cross-validation are used to control overfitting.

##### 2. Large-scale problems

In a large-scale problem, **computing time $T$** is the active constraint. The excess error now has three terms:

$$\begin{aligned}
J(\tilde{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})
={}&\underbrace{J(\tilde{\mathbf{w}}_N)-J(\hat{\mathbf{w}}_N)}_{\text{optimization error}}
+\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^{*})}_{\text{estimation error}}\\
&+\underbrace{J(\hat{\mathbf{w}}^{*})-J_{\text{actual}}(\hat{f}^{*})}_{\text{approximation error}}.
\end{aligned} \tag{4.171}$$

The new first term is the **optimization error**, controlled by $\rho$. For large-scale problems the analysis is more naturally expressed in terms of **convergence rates** rather than VC bounds, because the constants in VC bounds are poor and the computing time couples $N$, $K$, and $\rho$. Reducing $\rho$ requires more iterations, more examples, or a larger network, each of which affects estimation and approximation error.

The trade-off among three classes of optimization algorithms is summarized in Table 4.4:

| Algorithm | Cost per iteration | Time to reach computational error $\rho$ |
|---|---|---|
| Stochastic gradient descent (on-line learning) | $O(m)$ | $O(1/\rho)$ |
| Gradient descent (batch learning) | $O(Nm)$ | $O(\log(1/\rho))$ |
| Second-order gradient descent (on-line learning) | $O(m(m+N))$ | $O(\log\log(1/\rho))$ |

Here $m$ is the input dimension and $N$ the number of training examples. Stochastic gradient descent is cheapest per iteration but needs $O(1/\rho)$ iterations to reach high accuracy. Batch gradient descent costs more per iteration but needs only $O(\log(1/\rho))$ iterations. Second-order on-line descent is the most expensive per iteration but converges superlinearly, needing only $O(\log\log(1/\rho))$ iterations when high accuracy is demanded. Therefore a large-scale problem generally uses **on-line or mini-batch stochastic gradient methods**, since the data cannot be held in memory and full gradients/second-order matrices are unaffordable; the choice of optimizer depends on the accuracy required and the computing-time budget.

##### 3. Comparison table

| Point | Small-scale problem | Large-scale problem |
|---|---|---|
| Active budget constraint | Number of training examples $N$ | Computing time $T$ |
| Objective | Reduce estimation error and choose capacity by SRM | Minimize sum of optimization, estimation and approximation errors |
| Excess-error decomposition | Estimation + approximation error (Eq. 4.168) | Optimization + estimation + approximation error (Eq. 4.171) |
| Role of computation | Computation is cheap; can set $\rho\to0$ and use batch/second-order methods | Computation is expensive; $\rho$ may remain nonzero and must be traded against accuracy |
| Typical algorithms | Batch gradient, conjugate gradient, Levenberg–Marquardt, quasi-Newton | On-line/minibatch stochastic gradient descent, momentum, adaptive rates; second-order methods only with approximation |
| Typical examples | Small adaptive equalizer, small control problem, bounded associative memory | Large image classification, large-vocabulary speech, language modelling, recommender systems |

#### Part B — Heuristics for making back-propagation perform better

Back-propagation is simple, but its convergence depends strongly on design choices. Haykin §4.6 gives eight practical heuristics.

1. **Stochastic versus batch update.**  
   Sequential (pattern-by-pattern) updating is computationally faster than batch mode, especially for a large, highly redundant training sample. Highly redundant data make estimation of the Jacobian for batch updates expensive. Use on-line mode when the sample is large and redundant.

2. **Maximize the information content of each example.**  
   Each training example should carry as much information as possible for the task. Two ways are to use the example producing the **largest training error**, or an example **radically different** from those used previously. Both search more of the weight space. In classification, **shuffle** the examples from epoch to epoch so that successive examples rarely belong to the same class.

3. **Use an odd-symmetric activation function.**  
   For fast learning, the sigmoid should satisfy $\varphi(-v)=-\varphi(v)$. The hyperbolic tangent
   $$\varphi(v)=a\tanh(bv)$$
   satisfies this; suitable values are $a=1.7159$ and $b=2/3$. Then $\varphi(1)=1$, $\varphi(-1)=-1$, the slope at the origin is $ab\approx1.1424$, and the second derivative is maximum at $v=1$. The logistic function is not odd-symmetric and can create a systematic bias in hidden layers.

4. **Set target values inside the sigmoid range.**  
   Desired responses should lie inside the range of the sigmoid, not at its limiting values. Otherwise back-propagation drives weights to infinity and saturates hidden neurons, slowing learning. For $\varphi(v)=a\tanh(bv)$, use targets $\pm(a-\varepsilon)$; with $a=1.7159$, taking $\varepsilon=0.7159$ gives convenient targets $\pm1$.

5. **Normalize the inputs.**  
   Each input variable should be preprocessed so that its mean over the training sample is close to zero (or small compared with its standard deviation), so inputs are uncorrelated, and so their covariances are approximately equal. Mean removal, decorrelation (e.g. by principal-components analysis), and covariance equalization make different weights learn at comparable speeds and avoid zigzagging on the error surface.

6. **Choose initial weights carefully.**  
   Large initial weights saturate neurons and make local gradients small; very small initial weights place the network on a flat region around the origin, which for sigmoids is a saddle point. For a hyperbolic-tangent MLP with zero-mean, unit-variance, uncorrelated inputs, the induced local field of a neuron with $m$ inputs has variance $m\sigma_w^2$. Setting the standard deviation of the induced field to $1$ gives
   $$\sigma_w=m^{-1/2}. \tag{4.48}$$
   Thus the initial weights should be drawn from a zero-mean uniform distribution with variance equal to the reciprocal of the number of synaptic connections.

7. **Learn from hints.**  
   Incorporate prior knowledge about the unknown mapping (invariances, symmetries, structural constraints) into the learning process. This is more informative than learning from examples alone and can accelerate the search and improve the final estimate. The initialization rule above is itself an example.

8. **Choose learning rates according to connectivity.**  
   All neurons should ideally learn at comparable rates. Because later layers usually have larger local gradients than earlier layers, the learning rate should be smaller in later layers than in earlier layers. Neurons with many inputs should have a smaller learning rate than neurons with few inputs. A practical rule (LeCun, 1993) is that the learning rate for a neuron should be inversely proportional to the square root of its number of synaptic connections.

In practice these heuristics are combined with **momentum** (to damp zigzagging and accelerate consistent descent) and **adaptive/annealed learning-rate schedules** (Section 4.10), yielding much faster and more reliable back-propagation training.

*Source: Unit 5 §4.6 and §4.19; Haykin pp. 144–150, 209–216, Eqs. (4.48), (4.165)–(4.171), Table 4.4, Figs. 4.10–4.11, 4.29–4.30.*

---

### Q2. State Cover's theorem on separability of problems. Explain hybrid learning technique for RBF network. [10 marks]

> State Cover's theorem on separability of problems. Explain hybrid learning technique for RBF network.

#### Part A — Cover's theorem on the separability of patterns

##### 1. Separability

Consider $N$ patterns $\mathbf{x}_1,\dots,\mathbf{x}_N$ in an $m_0$-dimensional input space, each assigned to one of two classes. A **dichotomy** (binary partition) is **separable** with respect to a family of surfaces if a surface from that family separates the two classes.

Three families of increasing complexity are:

- **Linear separability:** the separating surface is a hyperplane $\mathbf{w}^T\mathbf{x}=0$.
- **Spherical separability:** the separating surface is a hypersphere.
- **Quadric separability:** the separating surface is a quadric (second-order polynomial).

Linear separability implies spherical separability, and spherical separability implies quadric separability; the converses do not necessarily hold (Fig. 5.1).

##### 2. Nonlinear mapping to hidden space

Let

$$\boldsymbol{\varphi}(\mathbf{x})
=\left[\varphi_1(\mathbf{x}),\dots,\varphi_{m_1}(\mathbf{x})\right]^T$$

be a nonlinear transformation mapping the $m_0$-dimensional input space to an $m_1$-dimensional **hidden space**. The transformation is realized by $m_1$ hidden units, each computing a function $\varphi_i(\mathbf{x})$. In the hidden space the patterns are represented by $\boldsymbol{\varphi}(\mathbf{x}_i)$.

> **Cover's theorem (1965).** *A complex pattern-classification problem, cast in a high-dimensional space nonlinearly, is more likely to be linearly separable than in a low-dimensional space, provided the space is not densely populated.*

More formally, the transformed patterns are linearly separable if there exists a weight vector $\mathbf{w}$ such that

$$\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x})>0 \quad\text{for }\mathbf{x}\in\mathcal{C}_1,
\qquad
\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x})<0 \quad\text{for }\mathbf{x}\in\mathcal{C}_2. \tag{5.2}$$

##### 3. Probability of linear separability and separating capacity

For $N$ random patterns in general position in an $m_1$-dimensional space, the probability that a random dichotomy is linearly separable is

$$P(N,m_1)=2^{1-N}\sum_{k=0}^{m_1-1}\binom{N-1}{k},\qquad N>m_1-1. \tag{5.5}$$

For $N\le m_1$, $P(N,m_1)=1$. Thus $P(N,m_1)$ approaches unity when the hidden-space dimension $m_1$ is large enough relative to $N$.

The expected maximum number of random patterns that are linearly separable in an $m_1$-dimensional space is

$$\mathbb{E}[N]=2m_1, \tag{5.7}$$

and the median is also

$$\operatorname{median}[N]=2m_1. \tag{5.8}$$

Thus $2m_1$ is the **separating capacity** of a family of decision surfaces with $m_1$ degrees of freedom, loosely related to the VC dimension. To make $P(N,m_1)\approx1$, the hidden-space dimension $m_1$ should be large enough — roughly, $m_1$ at least of order $N/2$ for random patterns.

##### 4. Two ingredients and the XOR example

Cover's theorem has two basic ingredients:

1. a **nonlinear formulation** of the hidden functions $\varphi_i(\mathbf{x})$; and
2. **high dimensionality** of the hidden space relative to the input space (the number of hidden units $m_1$).

In some cases nonlinearity alone is enough, even without increasing dimensionality. For the XOR problem, two Gaussian hidden functions centered at $(1,1)$ and $(0,0)$ map the four input patterns into a two-dimensional hidden space in which the classes are linearly separable (Fig. 5.2 and Table 5.1; see also Board Q2). Cover's theorem therefore gives the theoretical justification for the hidden layer of an RBF network: map the input nonlinearly into a hidden space where a linear output layer can separate the classes. It is a statement about **separability capacity**, not a guarantee that a particular learning algorithm will find the separating surface from a finite sample; the hidden mapping must be chosen appropriately, and the number of hidden units must be balanced against generalization.

![Figure 5.1 — Three examples of separable dichotomies of five points in two dimensions.](../unit-06/images/fig-5-1.png)

*Figure 5.1 — (a) Linearly separable, (b) spherically separable, (c) quadric separable dichotomies of five points in two dimensions.*

#### Part B — Hybrid learning for RBF networks

##### 1. Structure of the RBF network

A practical RBF network has three layers (Fig. 5.4):

- **Input layer:** $m_0$ source nodes carrying $\mathbf{x}$.
- **Hidden layer:** $K$ radial-basis units, each with a center $\hat{\mathbf{x}}_j$ and spread $\sigma_j$:
  $$\varphi_j(\mathbf{x})
  =\exp\!\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma_j^2}\right),
  \qquad j=1,\dots,K. \tag{5.20}$$
  In a practical network $K\ll N$, and the centers are not necessarily training points.
- **Output layer:** a linear combiner:
  $$F(\mathbf{x})=\sum_{j=1}^{K}w_j\,\varphi_j(\mathbf{x}). \tag{5.21}$$

The parameters split into two groups with different mathematical character:

- **Nonlinear parameters:** centers $\hat{\mathbf{x}}_j$ and spreads $\sigma_j$. They enter the hidden layer nonlinearly and are not trained by the output-layer least-squares problem.
- **Linear parameters:** output weights $w_j$. For fixed centers and spreads, the output is linear in $w_j$, so the output weights can be found by linear least squares or recursive least squares (RLS).

This split is what makes the learning **hybrid**: a different learning rule is used for each stage.

##### 2. Stage 1 — Unsupervised learning of the hidden layer (K-means clustering)

The centers are chosen by **K-means clustering** of the input data $\{\mathbf{x}_i\}_{i=1}^{N}$. The clustering cost is

$$J(C)=\sum_{j=1}^{K}\sum_{i:C(i)=j}\left\|\mathbf{x}_i-\hat{\mathbf{x}}_j\right\|^2, \tag{5.23}$$

where $C(i)$ is the cluster assigned to pattern $\mathbf{x}_i$ and $\hat{\mathbf{x}}_j$ is the center of cluster $j$. The two-step Lloyd procedure is:

1. **Assign each pattern to the nearest center:**
   $$C(i)=\arg\min_{1\le j\le K}\left\|\mathbf{x}_i-\hat{\mathbf{x}}_j\right\|^2; \tag{5.29}$$
2. **Recompute each center as the mean of its cluster:**
   $$\hat{\mathbf{x}}_j=\frac{1}{N_j}\sum_{i:C(i)=j}\mathbf{x}_i, \tag{5.28}$$
   where $N_j$ is the number of patterns in cluster $j$.

Repeat until the assignments/centers stop changing. K-means minimizes $J(C)$ to a local minimum; it is sensitive to initialization and cost $O(NKm_0)$ per iteration. Once the centers are found, the spreads $\sigma_j$ are set; a common practical choice is

$$\sigma_j=\frac{d_{\max}}{\sqrt{2K}},$$

where $d_{\max}$ is the maximum distance between the selected centers (or a multiple of the average nearest-neighbor distance). The hidden layer has now been fixed **without using the class labels $d_i$**.

##### 3. Stage 2 — Supervised learning of the output layer (RLS)

With the centers and spreads fixed, each input pattern is transformed into the hidden-output vector

$$\boldsymbol{\varphi}(\mathbf{x}_i)
=\left[\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_1\|),
\dots,\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_K\|)\right]^T.$$

The output weights $\mathbf{w}=[w_1,\dots,w_K]^T$ minimize the least-squares cost

$$J(\mathbf{w})
=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2. \tag{5.30}$$

The normal equations are

$$\mathbf{R}_N\mathbf{w}=\mathbf{r}_N, \tag{5.30}$$

with

$$\mathbf{R}_N=\sum_{i=1}^{N}\boldsymbol{\varphi}(\mathbf{x}_i)\boldsymbol{\varphi}^T(\mathbf{x}_i),
\qquad
\mathbf{r}_N=\sum_{i=1}^{N}\boldsymbol{\varphi}(\mathbf{x}_i)d_i. \tag{5.31, 5.34}$$

Instead of recomputing $\mathbf{R}_N^{-1}\mathbf{r}_N$ from scratch, the **recursive least-squares (RLS)** algorithm updates the solution pattern by pattern:

$$\mathbf{k}(n)=\frac{\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}
{1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)},$$

$$\hat{\mathbf{w}}(n)=\hat{\mathbf{w}}(n-1)
+\mathbf{k}(n)\left[d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)\right], \tag{5.41}$$

$$\mathbf{R}^{-1}(n)=\mathbf{R}^{-1}(n-1)
-\mathbf{k}(n)\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1). \tag{5.43}$$

Initialization is

$$\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I},\qquad \hat{\mathbf{w}}(0)=\mathbf{0},$$

where $\delta$ is a small positive constant (e.g. $0.01$). RLS is equivalent to a Kalman filter for the linear regression $d(n)=\mathbf{w}^T\boldsymbol{\varphi}(n)+\varepsilon(n)$; its gain $\mathbf{k}(n)$ plays the role of the Kalman gain. Its cost per pattern is $O(K^2)$.

##### 4. Summary of the hybrid algorithm

| Step | Action |
|---|---|
| 1 | Choose $K$ and initialize K-means centers (e.g. randomly from the training data). |
| 2 | Run K-means: assign each pattern to nearest center; recompute means; repeat to convergence. Fix centers $\hat{\mathbf{x}}_j$. |
| 3 | Set spreads $\sigma_j$ (e.g. $\sigma_j=d_{\max}/\sqrt{2K}$). |
| 4 | Compute hidden responses $\boldsymbol{\varphi}(\mathbf{x}_i)$ for all patterns. |
| 5 | Initialize RLS: $\mathbf{R}^{-1}(0)=\delta^{-1}\mathbf{I}$, $\hat{\mathbf{w}}(0)=\mathbf{0}$. |
| 6 | For $n=1,\dots,N$, update $\mathbf{k}(n)$, $\hat{\mathbf{w}}(n)$, $\mathbf{R}^{-1}(n)$ using RLS. |
| 7 | Optionally present the data for more epochs or use batch least squares to finish. |

##### 5. Advantages and limitations

**Advantages:**

- **Computationally efficient:** K-means costs $O(NKm_0)$ per iteration and RLS $O(K^2)$ per pattern; there is no back-propagation through a nonlinear hidden layer.
- **No hidden-layer local minima:** the output weights are found by a convex least-squares problem; K-means has its own local minima but they are cheap to handle by restarts.
- **Modular and interpretable:** hidden centers behave as prototypes; the two stages are logically separate.
- **Fast training:** especially for small/medium problems and when new output weights must be updated quickly.

**Limitation:** The two stages are optimized separately. K-means minimizes an unsupervised clustering criterion and ignores the labels $d_i$; the centers may therefore not be the best centers for classification. There is no overall optimality criterion combining hidden and output layers, and performance depends on $K$, initialization, and the choice of spreads.

*Source: Unit 6 §5.2, §5.4–§5.7; Haykin pp. 231–251, Eqs. (5.2), (5.5), (5.7)–(5.8), (5.20)–(5.23), (5.28)–(5.43), Figs. 5.1–5.4.*

![Figure 5.4 — Structure of a practical RBF network.](../unit-06/images/fig-5-4.png)

*Figure 5.4 — Practical RBF network: $K<N$ hidden units whose centers are determined by K-means; output weights are linear and trained by RLS/least squares.*

---

### Q3. What is vanishing gradient problem in recurrent networks? How can it be solved? Explain with necessary equations. [10 marks]

> What is vanishing gradient problem in recurrent networks? How can it be solved? Explain with necessary equations.

#### 1. What the vanishing-gradient problem is

A recurrent network must learn that an output at the current time depends on inputs from the **distant past**. Because the same weights are applied repeatedly through time, the gradient of the error with respect to a weight involves a product of many Jacobians, one for each time step between the past input and the present output. If those Jacobians have norms or spectral radii less than one, the product decays exponentially with temporal distance. The contribution of distant inputs to the gradient then becomes negligibly small — the gradient **vanishes** — so gradient-based learning cannot discover long-term dependencies. If the product grows exponentially instead, the gradient **explodes**, causing instability.

![Figure 15.12 — Illustration of the vanishing-gradient problem.](../unit-08/images/fig-15-12.png)

*Figure 15.12 — (a) State lies in the basin of attraction but outside the reduced attracting set; (b) gradient flow in the recurrent network.*

#### 2. Equations of the vanishing gradient

Consider the nonlinear state-space recurrent network

$$\mathbf{x}(n+1)=\boldsymbol{\varphi}\!\left(\mathbf{W}_a\mathbf{x}(n)+\mathbf{W}_b\mathbf{u}(n)\right), \tag{15.10}$$

$$\mathbf{y}(n)=\mathbf{W}_c\mathbf{x}(n). \tag{15.11}$$

For simplicity assume a common activation function $\varphi(\cdot)$ applied componentwise. Let

$$\mathbf{D}_n=\operatorname{diag}\!\left(
\varphi'(v_{1,n}),\dots,\varphi'(v_{q,n})
\right),\qquad v_{j,n}=\left(\mathbf{W}_a\mathbf{x}(n)+\mathbf{W}_b\mathbf{u}(n)\right)_j.$$

Differentiating the state equation with respect to the previous state gives the one-step Jacobian

$$\frac{\partial\mathbf{x}(n+1)}{\partial\mathbf{x}(n)}
=\mathbf{D}_n\mathbf{W}_a.$$

Applying the chain rule repeatedly gives the $k$-step state Jacobian

$$\frac{\partial\mathbf{x}(n)}{\partial\mathbf{x}(n-k)}
=\prod_{i=1}^{k}\mathbf{D}_{n-i}\mathbf{W}_a
=\mathbf{D}_{n-1}\mathbf{W}_a\,\mathbf{D}_{n-2}\mathbf{W}_a\cdots
\mathbf{D}_{n-k}\mathbf{W}_a.$$

For the $i$th pattern, Haykin defines this as the Jacobian of the nonlinear function expanded over $n-k$ time steps, Eq. (15.57):

$$\frac{\partial\mathbf{x}_{i,n}}{\partial\mathbf{x}_{i,k}}
=\frac{\partial\boldsymbol{\varphi}(\mathbf{x}_{i,k},\mathbf{u}_n)}{\partial\mathbf{x}_{i,k}}
=\mathbf{J}_{x,n,k}. \tag{15.57}$$

The total error is

$$\mathcal{E}_{\text{total}}
=\frac{1}{2}\sum_{i}\left\|\mathbf{d}_{i,n}-\mathbf{y}_{i,n}\right\|^2.$$

The weight update is obtained by differentiating this error with respect to $\mathbf{w}$. Haykin's Eq. (15.55) writes the gradient first through the output Jacobian and then through the state Jacobian:

$$\begin{aligned}
\Delta\mathbf{w}_n
&=\eta\sum_i\left(\frac{\partial\mathbf{y}_{i,n}}{\partial\mathbf{w}}\right)(\mathbf{d}_{i,n}-\mathbf{y}_{i,n})\\
&=\eta\sum_i\left(\frac{\partial\mathbf{y}_{i,n}}{\partial\mathbf{x}_{i,n}}\frac{\partial\mathbf{x}_{i,n}}{\partial\mathbf{w}}\right)(\mathbf{d}_{i,n}-\mathbf{y}_{i,n}).
\end{aligned} \tag{15.55}$$

Applying the chain rule a second time expands the state derivative into contributions from every earlier time step, giving Eq. (15.56):

$$\Delta\mathbf{w}_n
=\eta\sum_i\left(\frac{\partial\mathbf{y}_{i,n}}{\partial\mathbf{x}_{i,n}}
\sum_{k=1}^{n}\left(\frac{\partial\mathbf{x}_{i,n}}{\partial\mathbf{x}_{i,k}}
\times\frac{\partial\mathbf{x}_{i,k}}{\partial\mathbf{w}_k}\right)\right)
(\mathbf{d}_{i,n}-\mathbf{y}_{i,n}). \tag{15.56}$$

Thus the contribution of a weight change at time $n-k$ to the output error at time $n$ is multiplied by the $k$-step Jacobian $\mathbf{J}_{x,n,k}=\partial\mathbf{x}_{i,n}/\partial\mathbf{x}_{i,k}$, which is the product of $k$ one-step Jacobians $\mathbf{D}_{n-i}\mathbf{W}_a$.

**Why the product decays.** For the logistic sigmoid,

$$\varphi'(v)=\varphi(v)\left(1-\varphi(v)\right)\le\frac{1}{4},$$

and for the hyperbolic tangent,

$$\varphi'(v)=1-\tanh^2(v)\le 1.$$

Thus every factor $\mathbf{D}$ has entries at most $1$ (and often $\le1/4$). If the spectral radius of $\mathbf{W}_a$ or the norm of $\mathbf{D}_n\mathbf{W}_a$ is less than one, then

$$\left\|\frac{\partial\mathbf{x}(n)}{\partial\mathbf{x}(n-k)}\right\|
\le \left(\rho(\mathbf{W}_a)\right)^k\longrightarrow 0
\qquad\text{as }k\to\infty,$$

so distant contributions vanish exponentially. If the spectral radius is greater than one, the product can grow exponentially, giving exploding gradients.

**Information-latching view.** Bengio et al. (1994) describe robust storage of state information as **information latching**. If the network is robustly latched to a hyperbolic attractor, the Jacobian $\mathbf{J}_{x,n,k}$ is an exponentially decreasing function of $k$:

$$\det\left(\mathbf{J}_{x,n,k}\right)\to 0
\qquad\text{as }k\to\infty\quad\text{for all }n, \tag{15.58}$$

which is the same exponential decay. The dilemma is:

- if the state is not robustly latched, noise can push the trajectory into another basin of attraction; or
- if it is robustly latched, the gradient carries almost no information about distant past, so long-term dependencies cannot be learned.

#### 3. How it can be solved

There is no single complete cure; practical solutions combine better optimization with architectural changes.

**(a) Second-order optimization and nonlinear state estimation (Haykin's main remedy).**  
Gradient methods use only first-order Jacobian information. Second-order methods use curvature and can make better use of the information in the training data.

- Standard second-order batch methods: quasi-Newton, Levenberg–Marquardt, and conjugate-gradient algorithms. They improve optimization near minima but can still converge to poor local minima.
- Nonlinear sequential state-estimation methods, especially the **extended Kalman filter (EKF)** applied to RNN training. The weights are treated as a state vector following the random-walk **system model**, Eq. (15.59),
  $$\mathbf{w}_{n+1}=\mathbf{w}_n+\boldsymbol{\omega}_n, \tag{15.59}$$
  where $\boldsymbol{\omega}_n$ is zero-mean white Gaussian **dynamic noise** with covariance $\mathbf{Q}_\omega$, purposely included to anneal training (large early, reduced later). The network output is described by the nonlinear **measurement model**, Eq. (15.60),
  $$\mathbf{d}_n=\mathbf{b}(\mathbf{w}_n,\mathbf{v}_n,\mathbf{u}_n)+\boldsymbol{\nu}_n, \tag{15.60}$$
  where $\mathbf{v}_n$ is the vector of recurrent node activities (internal state), $\mathbf{u}_n$ is the input, and $\boldsymbol{\nu}_n$ is zero-mean measurement noise with covariance $\mathbf{Q}_v$ (Table 15.2).

  The **innovation** is Eq. (15.61),
  $$\boldsymbol{\alpha}_n=\mathbf{d}_n-\mathbf{b}(\hat{\mathbf{w}}_{n|n-1},\mathbf{v}_n,\mathbf{u}_n), \tag{15.61}$$
  and the weight update is Eq. (15.62),
  $$\hat{\mathbf{w}}_{n|n}=\hat{\mathbf{w}}_{n|n-1}+\mathbf{G}_n\boldsymbol{\alpha}_n. \tag{15.62}$$
  Since $\mathbf{b}(\hat{\mathbf{w}}_{n|n-1},\mathbf{v}_n,\mathbf{u}_n)$ is the actual network output $\mathbf{y}_n$, the two combine into Eq. (15.63):
  $$\hat{\mathbf{w}}_{n|n}=\hat{\mathbf{w}}_{n|n-1}+\mathbf{G}_n(\mathbf{d}_n-\mathbf{y}_n). \tag{15.63}$$

  To obtain the gain, linearize the measurement about $\hat{\mathbf{w}}_{n|n-1}$. Eq. (15.64) approximates the measurement by
  $$\mathbf{d}_n\simeq\mathbf{B}_n\mathbf{w}_n+\boldsymbol{\nu}_n, \tag{15.64}$$
  where the $p\times s$ measurement matrix is Eq. (15.65):
  $$\mathbf{B}_n=\left.\frac{\partial\mathbf{b}(\mathbf{w},\mathbf{v}_n,\mathbf{u}_n)}{\partial\mathbf{w}}\right|_{\mathbf{w}=\hat{\mathbf{w}}_{n|n-1}}, \tag{15.65}$$
  that is, the partial derivatives of the $p$ outputs with respect to the $s$ weights; in practice it is computed by BPTT or RTRL. The EKF recursion (Table 15.2) is

  $$\mathbf{G}_n=\mathbf{P}_{n|n-1}\mathbf{B}_n^T
  \left(\mathbf{B}_n\mathbf{P}_{n|n-1}\mathbf{B}_n^T+\mathbf{Q}_{v,n}\right)^{-1},$$

  $$\hat{\mathbf{w}}_{n|n}=\hat{\mathbf{w}}_{n|n-1}+\mathbf{G}_n\boldsymbol{\alpha}_n
  \quad\text{[Eq. (15.62)]},$$

  $$\hat{\mathbf{w}}_{n+1|n}=\hat{\mathbf{w}}_{n|n},$$

  $$\mathbf{P}_{n|n}=\mathbf{P}_{n|n-1}-\mathbf{G}_n\mathbf{B}_n\mathbf{P}_{n|n-1},$$

  $$\mathbf{P}_{n+1|n}=\mathbf{P}_{n|n}+\mathbf{Q}_{\omega,n}.$$

  The **decoupled EKF (DEKF)** ignores interactions between designated weight groups, making the filtering-error covariance block diagonal across $g$ groups (Fig. 15.15):
  $$\mathbf{P}_{n|n}\approx\operatorname{blockdiag}\left(\mathbf{P}_{n|n}^{(1)},\dots,\mathbf{P}_{n|n}^{(g)}\right),$$
  which reduces the computational and storage requirements; the price is some loss of state-estimation accuracy. DEKF has been shown to converge in far fewer epochs than BPTT or RTRL and is the practical second-order method emphasized in Haykin §15.9–§15.10.

**(b) Gradient clipping.**  
Limit the norm of the gradient before applying the update:

$$\mathbf{g}\leftarrow
\begin{cases}
\mathbf{g}, & \|\mathbf{g}\|\le c,\\[2pt]
c\,\dfrac{\mathbf{g}}{\|\mathbf{g}\|}, & \|\mathbf{g}\|>c.
\end{cases}$$

This prevents exploding gradients from destabilizing training, though it does not by itself restore vanished gradients.

**(c) Proper initialization.**  
Initialize recurrent weights so that the spectral radius of $\mathbf{W}_a$ is close to $1$ (and/or use orthogonal initialization). This keeps the Jacobian product from decaying or growing exponentially at the start of training and preserves gradient flow over longer horizons.

**(d) Gated architectures.**  
Use gates that control information flow — long short-term memory (LSTM) and gated recurrent units (GRU). Their additive cell-state paths allow gradients to propagate over many steps without repeated multiplication by the same small derivative. (These architectures are not derived in Haykin Ch. 15, but they are the standard practical solution.)

**(e) Echo-state networks.**  
Fix the recurrent weights (with suitable spectral radius) and train only the linear output weights. Because the recurrent weights are not trained by back-propagation, the vanishing-gradient problem in the recurrent layer is avoided; the reservoir must satisfy the echo-state/fading-memory property.

**(f) Truncated BPTT.**  
Limit back-propagation to a fixed number of time steps $h$. This reduces the length over which products of Jacobians are computed and saves memory, but it also discards genuine long-term dependencies beyond $h$; it is a computational approximation, not a full solution.

*Source: Unit 8 §15.9–§15.10; Haykin pp. 819–827, Eqs. (15.55)–(15.65), Table 15.2, Figs. 15.12–15.15; Unit 8 §15.8 for sensitivity equations.*

---

## Section B — Short-answer questions

### Q4. Define neural network. Briefly explain the working mechanism of biological neural network with its related functional units. [5 marks]

> Define neural network. Briefly explain the working mechanism of biological neural with its related functional units.

#### 1. Definition of a neural network

Haykin defines an artificial neural network as:

> A neural network is a **massively parallel distributed processor** made up of simple processing units that has a natural propensity for **storing experiential knowledge** and making it available for use.

It resembles the brain in two respects:

1. Knowledge is acquired from the environment through a **learning process**.
2. Interneuron connection strengths — the **synaptic weights** — are used to store the acquired knowledge.

The procedure that modifies the weights is the **learning algorithm**. The network derives its computing power from its massively parallel distributed structure and its ability to **generalize** — produce reasonable outputs for inputs not encountered during training. In practical use, complex problems are decomposed into simpler tasks and neural networks handle the subtasks suited to their capabilities.

![Figure 1 — Block diagram of the nervous system.](../unit-01/images/fig-1.png)

*Figure 1 — The nervous system as a three-stage system: receptors, neural network (brain), and effectors, with feedback.*

#### 2. Biological nervous system: three functional stages

The human nervous system can be viewed as a three-stage system:

1. **Receptors** convert stimuli from the body or the external environment into electrical impulses.
2. The **neural network** (the brain) receives the information, perceives it, and makes decisions.
3. **Effectors** convert the electrical impulses generated by the neural network into discernible responses (e.g. muscle movement, gland secretion).

Arrows from left to right show forward transmission of information-bearing signals; arrows from right to left represent **feedback**.

#### 3. Biological neuron and its functional units

The neuron is the structural and functional unit of the brain. The human cortex contains about $10^{10}$ neurons and about $6\times10^{13}$ synapses. A typical neuron has four functional parts:

1. **Dendrites — receptive zone.**  
   Dendrites are branching extensions that receive signals from other neurons through synapses. A pyramidal cell can receive 10,000 or more synaptic contacts through dendritic spines.

2. **Cell body (soma) — integration zone.**  
   The cell body contains the nucleus and metabolic machinery. It integrates the incoming postsynaptic potentials (spatial and temporal summation). If the integrated excitation reaches a threshold, an action potential is generated at or near the cell body.

3. **Axon — transmission line.**  
   The axon is a long, thin nerve fibre that conducts the action potential away from the cell body to target cells. Because a long thin axon has high electrical resistance and large capacitance, it behaves like an RC transmission line; the neuron therefore uses brief, all-or-none voltage pulses — **action potentials** or **spikes** — that propagate at constant velocity and amplitude. The axon branches to form synapses with many target neurons.

4. **Synapse — communication junction.**  
   A synapse is the elementary structural and functional unit that mediates interaction between neurons. In a chemical synapse:
   - the presynaptic terminal releases a chemical **neurotransmitter**;
   - the transmitter diffuses across the synaptic cleft;
   - it acts on the postsynaptic membrane, producing an excitatory or inhibitory postsynaptic potential.

   Thus a synapse converts a presynaptic electrical signal into a chemical signal and back into a postsynaptic electrical signal; electrically it is a **nonreciprocal two-port device**. A synapse can produce either excitation or inhibition, not both, on the receptive neuron.

**Plasticity.** The adult brain retains **plasticity** through two mechanisms: creation of new synaptic connections and modification of existing synapses. This plasticity is the biological basis of learning and memory. Synaptic strengths are adjusted by experience; the artificial network models them as weights $w_{kj}$.

#### 4. From the biological neuron to the artificial neuron model

The artificial neuron of Fig. 5 abstracts these functions into three elements:

1. **Synaptic links** with weights $w_{kj}$ multiply each input $x_j$;
2. an **adder** sums the weighted inputs, forming the linear combiner output $u_k$;
3. an **activation function** $\varphi(\cdot)$ limits/squashes the output to produce $y_k$.

A bias $b_k$ shifts the operating point. The mathematical model is

$$u_k=\sum_{j=1}^{m}w_{kj}x_j,$$

$$v_k=u_k+b_k,$$

$$y_k=\varphi(v_k),$$

where $v_k$ is the **induced local field** or activation potential. The activation may be a threshold (McCulloch–Pitts) function, a logistic sigmoid, or a hyperbolic tangent. The bias can be absorbed as an extra input $x_0=+1$ with weight $w_{k0}=b_k$, giving $v_k=\sum_{j=0}^{m}w_{kj}x_j$ and $y_k=\varphi(v_k)$.

Thus the biological functional chain — **dendrite reception → soma integration → axon transmission → synaptic transmission to the next neuron** — maps directly onto **weighted input → linear combiner → activation → output**.

![Figure 2 — The pyramidal cell.](../unit-01/images/fig-2.png)

*Figure 2 — A pyramidal cell, one of the most common cortical neurons: dendrites receive inputs, cell body integrates, and axon transmits action potentials.*

![Figure 5 — Nonlinear model of a neuron.](../unit-01/images/fig-5.png)

*Figure 5 — Nonlinear model of neuron $k$: synaptic weights, adder, bias, and activation function.*

*Source: Unit 1 §1.1–§1.3; Haykin pp. 1–15, Figs. 1, 2, 5, Eqs. (1)–(2).*

---

### Q5. What is a perceptron? Explain batch perceptron algorithm. [5 marks]

> What is a perceptron? Explain batch perceptron algorithm.

#### 1. What is a perceptron?

Rosenblatt's **perceptron** is a single-layer neural network built around the **McCulloch–Pitts neuron** (Fig. 1.1). It consists of a linear combiner followed by a hard limiter that computes the signum function. With inputs $x_1,\dots,x_m$, weights $w_1,\dots,w_m$, and bias $b$, the induced local field is

$$v=\sum_{i=1}^{m}w_i x_i+b. \tag{1.1}$$

The hard limiter produces

$$y=\begin{cases}
+1,&v\ge0,\\
-1,&v<0.
\end{cases}$$

The perceptron is a binary pattern classifier: it assigns input $\mathbf{x}$ to class $\mathcal{C}_1$ if $y=+1$ and to class $\mathcal{C}_2$ if $y=-1$. In the $m$-dimensional signal space, the decision boundary is the **hyperplane**

$$\sum_{i=1}^{m}w_i x_i+b=0. \tag{1.2}$$

The bias $b$ shifts the hyperplane away from the origin. The weights are adapted by an **error-correction rule** known as the perceptron convergence algorithm. The **perceptron convergence theorem** states that if the training patterns come from two linearly separable classes, the algorithm converges in a finite number of iterations and places the hyperplane so as to separate the classes. If the classes are not linearly separable (e.g. XOR), the perceptron cannot solve the problem.

#### 2. Batch perceptron algorithm

The simple perceptron update corrects the weights for **one misclassified pattern at a time**. The batch perceptron uses all currently misclassified patterns together.

Define the **perceptron cost function**

$$J(\mathbf{w})
=\sum_{\mathbf{x}(n)\in\mathcal{X}}
\left(-\mathbf{w}^T\mathbf{x}(n)d(n)\right), \tag{1.39}$$

where $\mathcal{X}$ is the set of training samples $\mathbf{x}(n)$ that are **misclassified** by the perceptron using weight vector $\mathbf{w}$, and $d(n)\in\{+1,-1\}$ is the desired class label. If all samples are correctly classified, $\mathcal{X}$ is empty and $J(\mathbf{w})=0$. For a misclassified sample, $\mathbf{w}^T\mathbf{x}(n)d(n)<0$, so each term is nonnegative and the cost measures the total misclassification margin.

The cost is differentiable with respect to $\mathbf{w}$:

$$\nabla J(\mathbf{w})
=\sum_{\mathbf{x}(n)\in\mathcal{X}}
\left(-\mathbf{x}(n)d(n)\right). \tag{1.40}$$

where

$$\nabla=\left[\frac{\partial}{\partial w_1},\dots,\frac{\partial}{\partial w_m}\right]^T. \tag{1.41}$$

The method of steepest descent updates the weights in the direction opposite to the gradient:

$$\begin{aligned}
\mathbf{w}(n+1)
&=\mathbf{w}(n)-\eta(n)\nabla J(\mathbf{w})\\
&=\mathbf{w}(n)+\eta(n)\sum_{\mathbf{x}(n)\in\mathcal{X}}\mathbf{x}(n)d(n).
\end{aligned} \tag{1.42}$$

The adjustment at time-step $n+1$ is therefore the sum of all misclassified samples, each multiplied by its desired label, scaled by the learning-rate parameter $\eta(n)$. The algorithm is of the **batch** kind because a whole batch of misclassified samples is used to compute one weight adjustment.

**Algorithm.**

1. Initialize $\mathbf{w}(0)$ (e.g. small random values or zeros) and choose $\eta(n)>0$.
2. Present all training patterns and classify each using $\operatorname{sgn}(\mathbf{w}^T\mathbf{x}(n))$.
3. Form the set $\mathcal{X}$ of misclassified patterns.
4. If $\mathcal{X}$ is empty, stop: all patterns are correctly classified.
5. Otherwise update
   $$\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\sum_{\mathbf{x}(n)\in\mathcal{X}}\mathbf{x}(n)d(n),$$
   and repeat from step 2.

The single-sample perceptron correction of Table 1.1 is the special case in which only one misclassified pattern is used per update. If the classes are linearly separable, the batch perceptron converges to a separating hyperplane; the learning rate may be constant or scheduled, and convergence is guaranteed in a finite number of steps under the perceptron convergence theorem.

*Source: Unit 2 §1.2, §1.3, §1.6; Haykin pp. 47–67, Eqs. (1.1)–(1.2), (1.39)–(1.42).*

---

### Q6. Highlight on minimum-description-length principle. Explain instrumental-variables method. [5 marks]

> Highlight on minimum-description length principle. Explain instrumental-variables method.

#### (a) Minimum-description-length (MDL) principle

MDL, pioneered by Rissanen (1978), is a principled approach to **model selection**: choosing the model order or structure that best explains a finite training sample without overfitting.

##### 1. Kolmogorov complexity and learning as compression

The inspiration is Kolmogorov complexity: the algorithmic (descriptive) complexity of a data sequence is the length of the shortest binary computer program that prints the sequence and halts. Rissanen's insight is that **regularity in data can be identified with the ability to compress it**. Hence MDL views learning as **data compression**:

> Given a set of hypotheses $\mathcal{H}$ and a data sequence $d$, choose the hypothesis (or combination of hypotheses) that compresses $d$ the most.

##### 2. Two-part code MDL

For a probabilistic model $p\in\mathcal{M}$ describing data $d$, the **simplistic two-part code** MDL principle minimizes the sum of:

- $L_1(p)$: the description length of the hypothesis/model $p$ itself;
- $L_2(d\mid p)$: the description length of the data $d$ when encoded using $p$.

Thus

$$L_{12}(p,d)=L_1(p)+L_2(d\mid p),$$

and the selected model minimizes $L_{12}(p,d)$. Encoding the hypothesis is essential: the data must be decodable even without knowing the hypothesis in advance.

##### 3. MDL for model-order selection

Let $\mathcal{M}^{(1)},\mathcal{M}^{(2)},\dots$ be regression models of increasing order $k$, with parameter vectors $\mathbf{w}^{(k)}\in\mathcal{W}^{k}$ and prior $\pi(\mathbf{w}^{(k)})$. The two-part MDL criterion selects the order $k$ minimizing

$$\min_{k}\left\{
-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\,\pi(\mathbf{w}^{(k)})\right)
+\frac{k}{2}\log(N)+O(k)
\right\},\qquad k=1,2,\dots, \tag{2.37}$$

where $N$ is the number of samples. The expression has two parts:

- **error term:** $-\log\!\left(p(d_i\mid\mathbf{w}^{(k)})\pi(\mathbf{w}^{(k)})\right)$, which depends on both the model and the data and measures how well the model codes the data;
- **hypothesis complexity term:** $\frac{k}{2}\log(N)+O(k)$, which depends only on the model and penalizes higher order.

For large $N$ the $O(k)$ term is dominated by $\frac{k}{2}\log(N)$. For linear regression models the $O(k)$ term can be computed efficiently and is often omitted in practice. If multiple models tie, choose the one with the smallest hypothesis complexity.

##### 4. Properties

1. **Occam's razor:** when two models fit the data equally well, MDL chooses the simpler one — the model that allows a shorter description. Thus MDL is a precise instantiation of "accept the simplest explanation that fits the data."
2. **Consistency:** MDL is a consistent model-selection estimator; it converges to the true model order as the sample size increases.
3. **Connection to regularization/pruning:** MDL justifies complexity penalties such as weight decay and network pruning: both the training error and the description cost of the weights/model must be balanced. It provides a statistical rationale for the bias–variance and approximation–estimation trade-offs.

#### (b) Instrumental-variables method

##### 1. Problem of a noisy regressor

The Gaussian/least-squares analysis of Chapter 2 assumed that the regressor $\mathbf{x}$ is observed without noise. In practice the regressor may be observed only with additive noise:

$$\mathbf{z}_i=\mathbf{x}_i+\mathbf{v}_i, \tag{2.50}$$

where $\mathbf{v}_i$ is measurement noise. If ordinary least squares / maximum likelihood is applied using the noisy regressor $\mathbf{z}$, the estimate uses

$$\hat{\mathbf{R}}_{zz}=\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I},
\qquad
\hat{\mathbf{r}}_{dz}=\hat{\mathbf{r}}_{dx},$$

when $\mathbf{v}$ is white with zero mean and covariance $\sigma_v^2\mathbf{I}$. Hence

$$\hat{\mathbf{w}}_{\mathrm{ML}}
=\left(\hat{\mathbf{R}}_{xx}+\sigma_v^2\mathbf{I}\right)^{-1}\hat{\mathbf{r}}_{dx}. \tag{2.52}$$

This looks like the MAP regularized solution with $\lambda=\sigma_v^2$: noise stabilizes the estimator but introduces **bias**. The ML estimate is no longer asymptotically unbiased for the true $\mathbf{w}$.

##### 2. Instrumental variables

The **instrumental-variables method** (Young, 1984) obtains an asymptotically unbiased estimate by introducing an instrumental vector $\hat{\mathbf{x}}$ having the same dimensionality as the noisy regressor $\mathbf{z}$ and satisfying two properties:

1. **Relevance:** the instrument is highly correlated with the true noiseless regressor $\mathbf{x}$:
   $$\mathbb{E}\left[x_j\hat{x}_k\right]\ne 0
   \qquad\text{for all }j,k. \tag{2.53}$$
2. **Exogeneity:** the instrument is statistically independent of the measurement noise $\mathbf{v}$:
   $$\mathbb{E}\left[v_j\hat{x}_k\right]=0
   \qquad\text{for all }j,k. \tag{2.54}$$

Using the instrumental vector, compute two correlation matrices/vectors over the training sample $\{\mathbf{z}_i,d_i\}_{i=1}^{N}$:

$$\hat{\mathbf{R}}_{z\hat{x}}
=\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T, \tag{2.55}$$

$$\hat{\mathbf{r}}_{d\hat{x}}
=\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i. \tag{2.56}$$

The instrumental-variables estimator is

$$\begin{aligned}
\hat{\mathbf{w}}(N)
&=\hat{\mathbf{R}}_{z\hat{x}}^{-1}\hat{\mathbf{r}}_{d\hat{x}}\\
&=\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i\mathbf{z}_i^T\right)^{-1}
\left(\sum_{i=1}^{N}\hat{\mathbf{x}}_i d_i\right).
\end{aligned} \tag{2.57}$$

Because the instrument is correlated with $\mathbf{x}$ but uncorrelated with $\mathbf{v}$, the noise contribution vanishes in the large-sample limit, and the IV estimator is **asymptotically unbiased**, unlike the naïve ML estimator of Eq. (2.52).

##### 3. Practical issue

The key difficulty is **obtaining valid instruments** satisfying both properties. In **time-series analysis**, delayed values of the input or other variables are often used as instruments: they are correlated with the current noiseless regressor but independent of the current measurement noise. The method is widely used in time-series analysis and econometrics to handle errors-in-variables and simultaneous-equation bias.

*Source: Unit 3 §2.6 and §2.8; Haykin pp. 79–82, 86–88, Eqs. (2.37), (2.50)–(2.57).*

---

### Q7. Explain LMS algorithm. How does it differ from Wiener filter? [5 marks]

> Explain LMS algorithm. How does it differ from wiener filter.

#### 1. The LMS algorithm

The **least-mean-square (LMS) algorithm** is a linear adaptive-filtering algorithm derived from the method of steepest descent. A single linear neuron produces

$$y(n)=\mathbf{x}^T(n)\hat{\mathbf{w}}(n), \tag{3.4}$$

where $\mathbf{x}(n)$ is the input vector and $\hat{\mathbf{w}}(n)$ the instantaneous weight estimate. The error is

$$e(n)=d(n)-y(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n). \tag{3.35}$$

Instead of minimizing the ensemble mean-square error, LMS minimizes the **instantaneous** cost

$$\mathcal{E}(\hat{\mathbf{w}})=\frac{1}{2}e^2(n). \tag{3.33}$$

Differentiating with respect to $\hat{\mathbf{w}}$ gives the instantaneous gradient estimate

$$\hat{\mathbf{g}}(n)
=\frac{\partial\mathcal{E}}{\partial\hat{\mathbf{w}}}
=-\mathbf{x}(n)e(n). \tag{3.36}$$

Using this in the steepest-descent update gives the LMS algorithm:

$$\boxed{\;\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\,\mathbf{x}(n)e(n)\;} \tag{3.37}$$

with initialization $\hat{\mathbf{w}}(0)=\mathbf{0}$ and a user-selected learning-rate parameter $\eta>0$. Equivalently, the weight evolution is

$$\hat{\mathbf{w}}(n+1)
=\left[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\right]\hat{\mathbf{w}}(n)
+\eta\mathbf{x}(n)d(n). \tag{3.38}$$

The algorithm consists of just a few operations per sample, and its computational complexity is **linear** in the number of weights. It requires no prior knowledge of the input correlation matrix or the input–desired cross-correlation vector. However, because $\hat{\mathbf{g}}(n)$ is an instantaneous noisy estimate, $\hat{\mathbf{w}}(n)$ follows a **random trajectory** (random walk) around the optimum, not a deterministic descent path.

**Properties and limitations.**

- **Simple and efficient:** $O(M)$ per iteration for $M$ weights.
- **Model independent and robust:** it is $H^\infty$-optimal (minimax) and works in stationary and nonstationary environments; it can track slow changes in the optimum.
- **Memory vs speed:** $1/\eta$ acts as a memory time constant. Small $\eta$ gives accurate but slow adaptation; large $\eta$ gives fast but noisy adaptation.
- **Limitations:** slow convergence when the eigenvalue spread (condition number) of the input correlation matrix is large; sensitivity to the learning rate. Annealing schedules (e.g. search-then-converge, $\eta(n)=\eta_0/(1+n/\tau)$) and adaptive control of $\eta$ can improve performance.

#### 2. Difference between LMS and the Wiener filter

The Wiener filter is the **optimum fixed linear filter** for a stationary, ergodic environment. It minimizes the mean-square error

$$J(\mathbf{w})=\mathbb{E}\left[e^2(n)\right]
=\mathbb{E}\left[\left(d(n)-\mathbf{x}^T(n)\mathbf{w}\right)^2\right].$$

Setting the gradient to zero gives the **Wiener–Hopf normal equation**

$$\mathbf{R}_{xx}\mathbf{w}_o=\mathbf{r}_{dx},
\qquad
\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}\mathbf{x}^T],\quad
\mathbf{r}_{dx}=\mathbb{E}[\mathbf{x}d],$$

with solution

$$\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}. \tag{3.32}$$

| Point | Wiener filter | LMS algorithm |
|---|---|---|
| Nature | Fixed optimum linear filter | Adaptive linear-filtering algorithm |
| Criterion | Ensemble mean-square error $J(\mathbf{w})=\mathbb{E}[e^2]$ | Instantaneous error energy $\mathcal{E}(n)=\frac12e^2(n)$ |
| Required knowledge | Second-order statistics $\mathbf{R}_{xx}$ and $\mathbf{r}_{dx}$ must be known/estimated | Only current $\mathbf{x}(n)$ and $e(n)$; no statistics needed |
| Computation | Matrix inversion $\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$ (offline) | Recursive update $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$ |
| Adaptation | None; optimum is fixed | Adapts online; can track nonstationary statistics |
| Weight trajectory | Deterministic optimum $\mathbf{w}_o$ | Random trajectory around $\mathbf{w}_o$ |
| Environment | Stationary ergodic environment | Stationary or nonstationary; unknown environment |
| Convergence | Exact optimum once statistics known | Converges in mean/square under suitable small $\eta$/annealing; slow for ill-conditioned $\mathbf{R}_{xx}$ |

In summary, the Wiener filter is the **target** optimum for a stationary environment; LMS is a **stochastic, recursive approximation** to that optimum that avoids the need for the correlation statistics, at the cost of a noisy weight trajectory and slower, condition-number-dependent convergence. As the number of observations grows in an ergodic environment, the least-squares/Wiener solution is the fixed point about which LMS fluctuates.

*Source: Unit 4 §3.4, §3.5, §3.12; Haykin pp. 100–104, 113–115, Eqs. (3.32)–(3.38).*

---

### Q8. What are the properties of feature map? Explain Kernel Self-Organizing map. [10 marks]

> What are the properties of feature map? Explain Kernel Self-Organizing map.

#### Part A — Properties of the self-organizing feature map

A self-organizing map (SOM) consists of a lattice $\mathcal{L}$ of neurons with weight vectors $\mathbf{w}_i$ having the same dimension as the input $\mathbf{x}$. For each input, the winning neuron is

$$i(\mathbf{x})=\arg\min_{i\in\mathcal{L}}\left\|\mathbf{x}-\mathbf{w}_i\right\|. \tag{9.3}$$

The map thus has an **encoder** $\mathbf{x}\mapsto i(\mathbf{x})$ and a **decoder** $i\mapsto\mathbf{w}_i$. The SOM is derived from a noisy encoder–decoder model (Fig. 9.6) and has four fundamental properties (Kohonen, 1982; Ritter and Schulten, 1986):

##### 1. Approximation of the input space (density matching)

The feature map approximates the input probability density $p_{\mathbf{X}}(\mathbf{x})$. Neurons distribute themselves so that regions of high input density receive more neurons, while regions of low density receive fewer. In this sense the SOM is a **density-matching** map.

In the noisy encoder–decoder model, additive noise $\boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I})$ is added to the input, giving $\mathbf{y}=\mathbf{x}+\boldsymbol{\varepsilon}$. The encoder maps $\mathbf{x}$ to the winning index $i(\mathbf{x})$ and the decoder reconstructs it as $\mathbf{w}_i$. Minimizing the average distortion

$$\mathcal{D}_1=\mathbb{E}\left[\left\|\mathbf{x}-\mathbf{c}\left(i(\mathbf{x}+\boldsymbol{\varepsilon})\right)\right\|^2\right] \tag{9.19}$$

by stochastic gradient descent yields the SOM update

$$\mathbf{w}_j(n+1)=\mathbf{w}_j(n)+\eta(n)h_{j,i}(n)\left(\mathbf{x}(n)-\mathbf{w}_j(n)\right). \tag{9.13}$$

The neighborhood function $h_{j,i}$ arises from the noise-induced cooperation among neurons. The density matching is quantified by the magnification factor: for a one-dimensional lattice and scalar input,

$$m(x)\propto p_X(x)^{1/3}, \tag{9.27}$$

and in higher dimensions $m(\mathbf{x})\propto p_X(\mathbf{x})^{1/(d+2)}$ for a $d$-dimensional lattice.

##### 2. Topology preservation (topological ordering)

The mapping $\mathbf{x}\mapsto i(\mathbf{x})$ is **continuous** and preserves the topological order of the input space: similar inputs activate nearby neurons on the lattice, and neighboring neurons in the lattice have similar weight vectors. This property is enforced by the neighborhood function $h_{j,i}$, which makes the winner and its lattice neighbors move together toward the input. A **topological defect** occurs when the mapping folds, so that the topological order is violated.

##### 3. Feature selection

The SOM selects the most significant features of the input distribution for the mapping. It is sensitive to directions of high variance in the input space and performs a nonlinear analogue of principal-components analysis: it discovers salient features and represents them topologically, while suppressing less informative directions.

##### 4. Distortion minimization (vector quantization)

The SOM minimizes the average **quantization error** (distortion):

$$\mathcal{D}=\int p_{\mathbf{X}}(\mathbf{x})\min_{j}\left\|\mathbf{x}-\mathbf{w}_j\right\|^2 d\mathbf{x}. \tag{9.16}$$

For a discrete lattice this is **vector quantization**: the weight vectors act as codebook vectors, and the map partitions the input space into Voronoi cells. The batch SOM update

$$\mathbf{w}_j^{\text{new}}
=\frac{\sum_{n=1}^{N}h_{j,i(\mathbf{x}(n))}\mathbf{x}(n)}
{\sum_{n=1}^{N}h_{j,i(\mathbf{x}(n))}} \tag{9.23}$$

is equivalent to Lloyd's algorithm for vector quantization with neighborhood smoothing: each weighted cluster mean is recomputed, and the neighborhood smooths the codebook.

![Figure 9.6 — Noisy encoder–decoder model.](../unit-07/images/fig-9-6.png)

*Figure 9.6 — Noisy encoder–decoder model used to derive the density-matching property of the SOM.*

#### Part B — Kernel self-organizing map

##### 1. Motivation

The standard SOM uses the Euclidean distance $\|\mathbf{x}-\mathbf{w}_j\|$ in the input space. If the data are nonlinearly structured, Euclidean distance in the original space may not reflect the intrinsic similarity. The **kernel SOM** (Kernel SOM) maps the input into a high-dimensional feature space $\mathcal{F}$ through a nonlinear map $\boldsymbol{\varphi}(\cdot)$ and performs the SOM there, using only kernel evaluations.

The kernel-induced squared distance between $\mathbf{x}$ and a weight vector $\mathbf{w}_j$ is

$$\begin{aligned}
d^2(\mathbf{x},\mathbf{w}_j)
&=\left\|\boldsymbol{\varphi}(\mathbf{x})-\boldsymbol{\varphi}(\mathbf{w}_j)\right\|^2\\
&=k(\mathbf{x},\mathbf{x})+k(\mathbf{w}_j,\mathbf{w}_j)-2k(\mathbf{x},\mathbf{w}_j),
\end{aligned}$$

where $k(\cdot,\cdot)$ is a positive-definite kernel. A common choice is the Gaussian kernel

$$k(\mathbf{x},\mathbf{w}_i;\sigma_i)
=\exp\!\left(-\frac{\left\|\mathbf{x}-\mathbf{w}_i\right\|^2}{2\sigma_i^2}\right). \tag{9.44}$$

In the kernel SOM, the kernel output $y_j(\mathbf{x})$ of neuron $j$ plays the role of the discriminant function.

##### 2. Kernel SOM algorithm

For each input $\mathbf{x}$:

1. **Competition:** compute the kernel output of every neuron,
   $$y_j(\mathbf{x})=k(\mathbf{x},\mathbf{w}_j;\sigma_j),$$
   and declare the winner to be the neuron with the **largest** kernel output:
   $$i(\mathbf{x})=\arg\max_j y_j(\mathbf{x}). \tag{9.61}$$

2. **Weight adaptation:** update the weights of the winning neuron and its neighbors in the direction of the gradient of the winning output:
   $$\Delta\mathbf{w}_j
   =\eta\,h_{j,i}\,\frac{\partial y_i}{\partial\mathbf{w}_i}. \tag{9.55, 9.56}$$
   For the Gaussian kernel,
   $$\frac{\partial y_i}{\partial\mathbf{w}_i}
   =\frac{y_i}{\sigma_i^2}\left(\mathbf{x}-\mathbf{w}_i\right),$$
   so
   $$\Delta\mathbf{w}_j
   =\eta\,h_{j,i}\,\frac{y_i}{\sigma_i^2}
   \left(\mathbf{x}-\mathbf{w}_i\right).$$
   Thus neurons in the winner's neighborhood move toward the input, with step proportional to the kernel similarity and inversely proportional to $\sigma_i^2$.

3. **Kernel-width adaptation:** the width $\sigma_i$ of each kernel is also learned, so that the kernel outputs are neither too concentrated nor too spread out. The update is derived by maximizing the output entropy $H(Y_i)$:
   $$\Delta\sigma_i
   =\eta\,\frac{\partial H(Y_i)}{\partial\sigma_i}. \tag{9.58, 9.59}$$
   An approximate explicit form is
   $$\Delta\sigma_i
   \approx \eta\,\frac{1}{\sigma_i}
   \left[\frac{\mathbb{E}\left[\left\|\mathbf{x}-\mathbf{w}_i\right\|^2\right]}
   {m\sigma_i^2}-1\right], \tag{9.57}$$
   where $m$ is the input dimension. If the average squared distance of inputs from the center exceeds $m\sigma_i^2$, the bracket is positive and $\sigma_i$ increases (the kernel is too narrow); if the average distance is smaller, $\sigma_i$ decreases.

##### 3. Objective: mutual information and KL divergence

The kernel SOM has an information-theoretic interpretation. The output entropy is the differential entropy of the kernel output distribution:

$$H(Y_i)=-\int p_{Y_i}(y)\log p_{Y_i}(y)\,dy, \tag{9.34}$$

with the density estimated by a kernel (Parzen) estimator:

$$p_{Y_i}(y)=\frac{1}{N}\sum_{j=1}^{N} k(y,y_j). \tag{9.46}$$

Maximizing the mutual information $I(\mathbf{X};Y_i)=H(Y_i)-H(Y_i\mid\mathbf{X})$ between the input and the output is equivalent (for fixed input) to maximizing the output entropy $H(Y_i)$ (plus a constant). The entropy is maximized when the outputs are **uniformly distributed**, so the width adaptation tries to make the kernel outputs cover their range uniformly.

Equivalently, the kernel SOM can be derived by minimizing the **Kullback–Leibler divergence**

$$D_{KL}(p_X\|\hat{p}_X)
=\int p_X(\mathbf{x})\log\frac{p_X(\mathbf{x})}{\hat{p}_X(\mathbf{x})}\,d\mathbf{x}, \tag{9.65}$$

where $\hat{p}_X$ is the Parzen-window estimate

$$\hat{p}_X(\mathbf{x};\mathbf{w}_i,\sigma_i)
=\frac{1}{l}\sum_{i=1}^{l}
\exp\!\left(-\frac{\|\mathbf{x}-\mathbf{w}_i\|^2}{2\sigma_i^2}\right). \tag{9.66}$$

Gradient descent on $D_{KL}$ gives the updates

$$\Delta\mathbf{w}_i
=\eta\int p_X(\mathbf{x})
\frac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i,\sigma_i)}{\hat{p}_X(\mathbf{x})}
\frac{\mathbf{x}-\mathbf{w}_i}{\sigma_i^2}\,d\mathbf{x}, \tag{9.69}$$

$$\Delta\sigma_i
=\eta\frac{1}{\sigma_i^3}\int p_X(\mathbf{x})
\frac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i,\sigma_i)}{\hat{p}_X(\mathbf{x})}
\left(\|\mathbf{x}-\mathbf{w}_i\|^2-m\sigma_i^2\right)d\mathbf{x}. \tag{9.70}$$

The kernel SOM updates approximate these KL-divergence gradients when the neighborhood $h_{j,i}$ is broad and the kernel outputs approximate posterior responsibilities. Thus:

| Kernel SOM | KL-divergence minimization |
|---|---|
| Winner-take-all competition | Responsibility $\dfrac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i,\sigma_i)}{\hat{p}_X(\mathbf{x})}$ |
| Weight update | Gradient with respect to $\mathbf{w}_i$ |
| Width update | Gradient with respect to $\sigma_i$ |

**Summary.** The kernel SOM retains the topographic organization of the standard SOM (competition, cooperation, adaptation) but replaces the Euclidean metric with a kernel-induced metric and trains both weights and kernel widths. Its objective can be interpreted as maximizing mutual information or minimizing the KL divergence between the true input density and a Parzen-window density estimate. It is useful for clustering and visualizing nonlinearly structured data, at the cost of extra kernel-width parameters and greater computation.

*Source: Unit 7 §9.4, §9.8, §9.9; Haykin pp. 437–467, Eqs. (9.13), (9.16), (9.19), (9.23), (9.27), (9.34), (9.44), (9.46), (9.55)–(9.61), (9.65)–(9.70), Figs. 9.6, 9.14–9.15.*

---

### Q9. What is universal approximation theorem? How can real-time recurrent learning be achieved? [5 marks]

> What is universal approximation theorem? How can real-time recurrent learning be achieved.

#### Part A — Universal approximation theorem

##### 1. Feedforward MLP version

Let $\varphi(\cdot)$ be a nonconstant, bounded, monotone-increasing continuous function (e.g. a sigmoid or hyperbolic tangent). Let $I_{m_0}=[0,1]^{m_0}$ be the $m_0$-dimensional unit hypercube, and let $C(I_{m_0})$ be the space of continuous functions on it. Then, given any $f\in C(I_{m_0})$ and any $\varepsilon>0$, there exist an integer $m_1$ and real constants $\alpha_i$, $b_i$, and $w_{ij}$ ($i=1,\dots,m_1$, $j=1,\dots,m_0$) such that

$$F(x_1,\dots,x_{m_0})
=\sum_{i=1}^{m_1}\alpha_i\,
\varphi\!\left(\sum_{j=1}^{m_0}w_{ij}x_j+b_i\right) \tag{4.88}$$

satisfies

$$\left|F(x_1,\dots,x_{m_0})-f(x_1,\dots,x_{m_0})\right|<\varepsilon$$

for all $x_1,\dots,x_{m_0}$ in the input space.

In words: **a single-hidden-layer feedforward network with sufficiently many hidden neurons can approximate any continuous function on a compact set to any desired accuracy.** The theorem is an **existence theorem**; it does not guarantee that back-propagation will find the weights, nor that one hidden layer is optimal in learning time or generalization. Barron's bounds show a tradeoff: increasing $m_1$ reduces approximation error but increases estimation error unless the sample size $N$ grows accordingly (Eq. 4.92).

##### 2. Recurrent-network version

For recurrent networks, the analogous result is that a recurrent network with sigmoid activation functions can approximate **any nonlinear dynamical system** / any fading-memory filter to arbitrary accuracy, provided:

1. it has a sufficient number of hidden neurons;
2. it is allowed sufficient time steps (unfolding in time); and
3. the dynamical system has the **fading-memory property** (the effect of past inputs decays over time).

This is the universal approximation theorem for recurrent networks (Funahashi and Nakamura, 1993; Schäfer and Zimmermann, 2006; see Unit 8 §15.3). In the state-space/NARX form, Lo (1993) states that any nonlinear dynamic system may be approximated to any desired degree of accuracy by a recurrent neural network with adequate hidden neurons. This theorem is the dynamical counterpart of the static MLP theorem: the recurrent network's state provides memory, so it can approximate mappings whose output depends on input history.

#### Part B — How real-time recurrent learning is achieved

**Real-time recurrent learning (RTRL)** achieves on-line training of a recurrent network by propagating **sensitivities forward in time** instead of back-propagating through time. It is derived in Unit 8 §15.8.

##### 1. Network and sensitivity definition

Consider the fully connected recurrent network

$$\mathbf{x}(n+1)=\boldsymbol{\varphi}\!\left(\mathbf{W}_a\mathbf{x}(n)+\mathbf{W}_b\mathbf{u}(n)\right),$$

$$\mathbf{y}(n)=\mathbf{W}_c\mathbf{x}(n),\qquad
\mathbf{e}(n)=\mathbf{d}(n)-\mathbf{y}(n).$$

Collect each neuron's weights into $\mathbf{w}_j$ and define the augmented input–state vector $\boldsymbol{\xi}_n=[\mathbf{x}_n^T,1,\mathbf{u}_n^T]^T$. Define the sensitivity matrix

$$\boldsymbol{\Lambda}_{j,n}=\frac{\partial\mathbf{x}_n}{\partial\mathbf{w}_j}.$$

It is initialized as $\boldsymbol{\Lambda}_{j,0}=\mathbf{0}$ (the network starts from a constant state).

##### 2. Forward sensitivity recursion

Differentiating the state equation with respect to $\mathbf{w}_j$ gives

$$\boldsymbol{\Lambda}_{j,n+1}
=\mathbf{D}_n\left(\mathbf{W}_a\boldsymbol{\Lambda}_{j,n}+\mathbf{U}_{j,n}\right),
\qquad j=1,\dots,q, \tag{15.48}$$

where $\mathbf{D}_n=\operatorname{diag}(\varphi'(v_{1,n}),\dots,\varphi'(v_{q,n}))$ and $\mathbf{U}_{j,n}$ is the input-forcing matrix (row $j$ equal to $\boldsymbol{\xi}_n^T$, other rows zero). The term $\mathbf{U}_{j,n}$ accounts for the direct dependence of neuron $j$'s state on its own weights.

##### 3. Error gradient and weight update

The output error is $\mathbf{e}_n=\mathbf{d}_n-\mathbf{W}_c\mathbf{x}_n$, with cost $\mathcal{E}_n=\frac12\mathbf{e}_n^T\mathbf{e}_n$. Differentiating and using the sensitivity gives the instantaneous gradient and the RTRL update

$$\Delta\mathbf{w}_{j,n}
=\eta\,\boldsymbol{\Lambda}_{j,n}^T\mathbf{W}_c^T\mathbf{e}_n. \tag{15.51, 15.52}$$

##### 4. Algorithm (Table 15.1)

1. Initialize weights to small random values, $\mathbf{x}(0)=\mathbf{0}$, and $\boldsymbol{\Lambda}_{j,0}=\mathbf{0}$ for all $j$.
2. For $n=0,1,2,\dots$:
   - form $\boldsymbol{\xi}_n$;
   - compute $\mathbf{y}_n=\mathbf{W}_c\mathbf{x}_n$ and $\mathbf{e}_n=\mathbf{d}_n-\mathbf{y}_n$;
   - compute $\Delta\mathbf{w}_{j,n}=\eta\boldsymbol{\Lambda}_{j,n}^T\mathbf{W}_c^T\mathbf{e}_n$;
   - update weights $\mathbf{w}_j\leftarrow\mathbf{w}_j+\Delta\mathbf{w}_{j,n}$;
   - propagate state $\mathbf{x}_{n+1}=\boldsymbol{\varphi}(\mathbf{W}_a\mathbf{x}_n+\mathbf{W}_b\mathbf{u}_n)$;
   - propagate sensitivities using Eq. (15.48).

Thus RTRL is **real-time** because the sensitivity is updated with each new input, without waiting for the end of a sequence; it is **on-line and causal**. Its cost is $O(q^2W)$ per step and memory $O(qW)$; this is expensive for large networks, but it avoids the storage of the full history required by BPTT. Since it uses an instantaneous gradient, the learning rate $\eta$ should be small enough that weight changes are slow compared with the network dynamics.

*Source: Unit 5 §4.12; Unit 8 §15.3, §15.8; Haykin pp. 166–169, 798–800, 812–817, Eq. (4.88), Eqs. (15.48)–(15.53), Table 15.1.*

---

### Q10. Explain hybrid learning concept in RBF networks. [5 marks]

> Explain hybrid learning concept in RBF networks.

The **hybrid learning concept** in a radial-basis-function (RBF) network is to split training into two stages that use different learning paradigms, exploiting the different mathematical roles of the hidden-layer and output-layer parameters.

#### 1. Network structure and parameter split

A practical RBF network computes

$$F(\mathbf{x})=\sum_{j=1}^{K}w_j\,\varphi_j(\mathbf{x}),\qquad
\varphi_j(\mathbf{x})
=\exp\!\left(-\frac{\|\mathbf{x}-\hat{\mathbf{x}}_j\|^2}{2\sigma_j^2}\right), \tag{5.20, 5.21}$$

where $\hat{\mathbf{x}}_j$ and $\sigma_j$ are the center and spread of hidden unit $j$, and $w_j$ are the output weights.

- The **hidden-layer parameters** $\{\hat{\mathbf{x}}_j,\sigma_j\}$ enter the output nonlinearly and have no known desired values.
- The **output weights** $\{w_j\}$ enter linearly: for fixed hidden parameters, $F$ is a linear function of $\mathbf{w}=(w_1,\dots,w_K)^T$.

This structural separation is the basis of hybrid learning.

#### 2. Stage 1 — Unsupervised hidden-layer learning by K-means

The hidden layer learns the **density/geometry of the input data** without using the target labels. K-means partitions the training patterns $\{\mathbf{x}_i\}_{i=1}^{N}$ into $K$ clusters by minimizing

$$J(C)=\sum_{j=1}^{K}\sum_{i:C(i)=j}\left\|\mathbf{x}_i-\hat{\mathbf{x}}_j\right\|^2.$$

The Lloyd iteration alternates:

1. **Assignment:** each pattern goes to the nearest center,
   $$C(i)=\arg\min_{j}\left\|\mathbf{x}_i-\hat{\mathbf{x}}_j\right\|^2;$$
2. **Update:** each center becomes the mean of its cluster,
   $$\hat{\mathbf{x}}_j=\frac{1}{N_j}\sum_{i:C(i)=j}\mathbf{x}_i.$$

After convergence the centers $\hat{\mathbf{x}}_j$ are fixed, and spreads $\sigma_j$ are chosen (for example, $\sigma_j=d_{\max}/\sqrt{2K}$, where $d_{\max}$ is the maximum distance between centers). This stage is **unsupervised** (no teacher), **nonlinear**, and based on clustering; it requires no back-propagation.

#### 3. Stage 2 — Supervised output-layer learning

With the hidden layer fixed, each input is transformed to the hidden-output vector

$$\boldsymbol{\varphi}(\mathbf{x}_i)
=\left[\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_1\|),
\dots,\varphi(\|\mathbf{x}_i-\hat{\mathbf{x}}_K\|)\right]^T.$$

The output weights now minimize the supervised least-squares cost

$$J(\mathbf{w})
=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\boldsymbol{\varphi}(\mathbf{x}_i)\right)^2,$$

whose normal equations are

$$\mathbf{R}\mathbf{w}=\mathbf{r},\qquad
\mathbf{R}=\sum_{i=1}^{N}\boldsymbol{\varphi}(\mathbf{x}_i)\boldsymbol{\varphi}^T(\mathbf{x}_i),\quad
\mathbf{r}=\sum_{i=1}^{N}\boldsymbol{\varphi}(\mathbf{x}_i)d_i.$$

The solution can be found in batch by $\mathbf{w}=\mathbf{R}^{-1}\mathbf{r}$, or recursively by **recursive least squares (RLS)** (which uses the matrix inversion lemma):

$$\mathbf{k}(n)=\frac{\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)}
{1+\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1)\boldsymbol{\varphi}(n)},$$

$$\hat{\mathbf{w}}(n)=\hat{\mathbf{w}}(n-1)
+\mathbf{k}(n)\left[d(n)-\boldsymbol{\varphi}^T(n)\hat{\mathbf{w}}(n-1)\right],$$

$$\mathbf{R}^{-1}(n)=\mathbf{R}^{-1}(n-1)
-\mathbf{k}(n)\boldsymbol{\varphi}^T(n)\mathbf{R}^{-1}(n-1).$$

The output layer is therefore trained **supervised**, **linearly**, and exactly (up to numerical precision) for the fixed hidden layer.

#### 4. Why it is called hybrid

| Stage | Layer trained | Learning type | Criterion | Parameters |
|---|---|---|---|---|
| 1 | Hidden layer | Unsupervised clustering | K-means distortion $J(C)$ | Centers $\hat{\mathbf{x}}_j$, spreads $\sigma_j$ |
| 2 | Output layer | Supervised least squares/RLS | Output mean-square error | Weights $w_j$ |

The two stages use different learning paradigms — unsupervised competitive/clustering learning for the hidden layer and supervised error-correction/least-squares learning for the output layer — hence **hybrid learning**.

**Advantages.** No back-propagation through a nonlinear hidden layer; output-layer solution is convex and fast; centers are interpretable as input prototypes; RLS allows on-line updates of output weights; computationally efficient ($O(NKm_0)$ for K-means, $O(K^2)$ per pattern for RLS).

**Limitation.** The stages are optimized independently: K-means ignores the desired outputs $d_i$, so the centers need not be optimal for classification. Performance depends on the choice of $K$, clustering initialization, and spreads. There is no single global objective combining both stages.

*Source: Unit 6 §5.4–§5.7; Haykin pp. 239–251, Eqs. (5.20)–(5.43), Fig. 5.4.*

---

### Q11. Differentiate between batch learning and on-line learning. How is learning rate controlled by using optimal annealing? Explain the concept of network pruning. [10 marks]

> Differentiate between batch learning and on-line learning. How is learning rate controlled by using optimal annealing? Explain the concept of network pruning.

#### Part A — Batch learning versus on-line learning

For a training sample $\mathcal{T}=\{(\mathbf{x}(n),\mathbf{d}(n))\}_{n=1}^{N}$, let $\mathcal{E}(n)$ be the instantaneous error energy of the network for example $n$, and let $\mathcal{E}_{\text{av}}(N)=\frac{1}{N}\sum_{n=1}^{N}\mathcal{E}(n)$ be the average error energy over one epoch.

| Point | Batch learning | On-line learning |
|---|---|---|
| Update timing | Weights adjusted only after **all $N$ examples** of one epoch have been presented | Weights adjusted **example by example** |
| Cost minimized | Average error energy $\mathcal{E}_{\text{av}}(N)$ | Instantaneous error energy $\mathcal{E}(n)$ |
| Gradient | Accurate estimate of the gradient of $\mathcal{E}_{\text{av}}$ | Noisy instantaneous gradient estimate |
| Storage | Must store the whole training sample or its gradient sums; high memory | Only current example needed; low memory |
| Parallelization | Can be parallelized across examples | Sequential; difficult to parallelize |
| Convergence | Guaranteed convergence to a local minimum under simple conditions | Stochastic search; can escape shallow local minima; converges under suitable learning-rate conditions |
| Nonstationary environments | Poor tracking; optimizes for fixed sample | Can track slow changes in the environment |
| Redundant/large data | Expensive per epoch; redundant data do not help much | Exploits redundant data and large samples efficiently |
| Typical use | Small/medium problems, statistical inference, nonlinear regression, small-scale learning | Large-scale pattern classification, large data streams, online adaptive filtering |

Batch learning is statistically appealing because it uses the exact gradient, but its storage requirement and per-epoch cost are its practical drawbacks. On-line learning is simple and memory-efficient, uses stochasticity to avoid local minima, and can track nonstationarity; its challenge is that the learning rate must be chosen and scheduled carefully.

#### Part B — Control of the learning rate by optimal annealing

In on-line learning the learning rate $\eta(n)$ plays a more critical role than in batch learning because every example is used only once. To converge to the optimal parameter vector $\mathbf{w}^*$, the sequence $\eta(n)$ must satisfy the stochastic-approximation conditions

$$\sum_{t=0}^{\infty}\eta(t)\to\infty,
\qquad
\sum_{t=0}^{\infty}\eta^2(t)<\infty
\quad\text{as }t\to\infty. \tag{4.75}$$

The first condition allows the algorithm to move an arbitrarily long distance; the second damps the stochastic fluctuations so that the iterates converge. A fixed learning rate violates the second condition (it never decays), and a pure $1/n$ rule may have poor initial behaviour or parameter blow-up if the constant is large. **Optimal annealing** uses a schedule that behaves like a constant rate early and like $c/n$ later.

Haykin's optimal annealing follows Darken and Moody's search-then-converge idea, with the schedule

$$\eta(t)=\frac{\tau}{t+\tau}\eta_0, \tag{4.71}$$

or, in the discrete-time form using the switching time $n_{\text{switch}}$,

$$\eta(n)=\frac{n_{\text{switch}}}{n+n_{\text{switch}}}\,\eta_0,
\qquad
\eta_0=\frac{\alpha}{\lambda_{\min}}. \tag{4.76}$$

**Derivation sketch.** Near $\mathbf{w}^*$, let $J(\mathbf{w})=\mathbb{E}[\mathcal{E}(\mathbf{x},\mathbf{d};\mathbf{w})]$ and let $\mathbf{K}^*$ be the ensemble-averaged Hessian. The average gradient satisfies

$$\mathbb{E}[\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}})]
\approx-\mathbf{K}^*\left(\mathbf{w}^*-\hat{\mathbf{w}}\right).$$

Taking an eigenvector $\mathbf{q}$ of $\mathbf{K}^*$ with eigenvalue $\lambda$ and defining the projection

$$\xi(t)=\mathbb{E}\left[\mathbf{q}^T\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}}(t))\right],$$

one obtains

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t)
\quad\Longrightarrow\quad
\xi(t)=c\exp\!\left(-\lambda\int\eta(t)\,dt\right). \tag{4.69, 4.70}$$

Substituting $\eta(t)=\frac{\tau}{t+\tau}\eta_0$ gives

$$\xi(t)=c\,(t+\tau)^{-\lambda\tau\eta_0}. \tag{4.72}$$

For $\xi(t)\to0$ as $t\to\infty$, the exponent must be large compared with unity; choosing $\eta_0=\alpha/\lambda$ with $\alpha$ a positive constant achieves this. Since convergence is dominated by the smallest eigenvalue $\lambda_{\min}$ of the Hessian, choose $\mathbf{q}$ along the slowest mode and set $\eta_0=\alpha/\lambda_{\min}$. Thus the optimal annealing schedule is

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)
+\eta(n)\left(\mathbf{d}(n+1)-\mathbf{F}(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))\right)
\mathbf{F}'(\mathbf{x}(n+1);\hat{\mathbf{w}}(n)),$$

$$\eta(n)=\frac{n_{\text{switch}}}{n+n_{\text{switch}}}\,\eta_0,
\qquad
\eta_0=\frac{\alpha}{\lambda_{\min}}. \tag{4.76}$$

**Interpretation.**

- The time constant $n_{\text{switch}}$ marks the transition from an initially fixed (or slowly changing) learning rate $\eta_0$ to the annealing regime $\eta(n)\approx c/n$ for $n\gg n_{\text{switch}}$.
- For a fixed $\eta_0$, stability of stochastic gradient descent requires $\eta_0<1/\lambda_{\max}$; with optimal annealing the choice is governed by $\lambda_{\min}$, which allows a larger initial rate and accelerates convergence along the slow direction.
- The schedule satisfies the Robbins–Monro conditions: early on $\eta(n)\approx\eta_0$ so the sum diverges; later $\eta(n)\sim c/n$ so $\sum\eta^2(n)<\infty$.
- The optimal $1/n$ tail is optimal for any estimator converging to $\mathbf{w}^*$, and optimally annealed on-line learning can asymptotically match batch learning in speed.

In a nonstationary environment, a prescribed $n_{\text{switch}}$ may be unrealistic; Murata's adaptive-control algorithm instead adjusts $\eta(n)$ using a running average of the flow, $\mathbf{r}(n+1)=\mathbf{r}(n)+\delta\mathbf{f}(\cdots)$ and $\eta(n+1)=\eta(n)+\alpha\eta(n)(\beta\|\mathbf{r}(n+1)\|-\eta(n))$, giving up exact optimal annealing in exchange for tracking ability.

#### Part C — Concept of network pruning

**Network pruning** is the process of removing unnecessary synaptic weights (and sometimes entire neurons) from a trained network in order to reduce complexity, improve generalization, and obtain a smaller, more interpretable model.

##### 1. Complexity regularization viewpoint

Network design faces a bias–variance (approximation–estimation) tradeoff. In regularization, training minimizes the **total risk**

$$R(\mathbf{w})=\mathcal{E}_{\text{av}}(\mathbf{w})
+\lambda\,\mathcal{E}_c(\mathbf{w}), \tag{4.95}$$

where $\mathcal{E}_{\text{av}}$ is the training performance and $\mathcal{E}_c$ is a **complexity penalty** depending on the weights. For example, **weight decay** uses

$$\mathcal{E}_c(\mathbf{w})=\|\mathbf{w}\|^2
=\sum_{i\in\mathcal{C}_{\text{total}}}w_i^2, \tag{4.96}$$

which drives excess (unimportant) weights toward zero but rarely exactly to zero. Pruning goes further by explicitly deleting weights whose removal causes little increase in error.

##### 2. Optimal brain surgeon (OBS)

OBS uses a second-order (Hessian) analysis of the error surface. At a local minimum, expand $\mathcal{E}_{\text{av}}$ about the trained weight vector:

$$\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w})
\approx\mathcal{E}_{\text{av}}(\mathbf{w})
+\mathbf{g}^T\Delta\mathbf{w}
+\frac{1}{2}\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}.$$

Because training has converged, $\mathbf{g}\approx\mathbf{0}$, so the change in error is

$$\Delta\mathcal{E}_{\text{av}}
\approx\frac{1}{2}\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}. \tag{4.98}$$

To delete weight $w_i$, impose the constraint

$$\mathbf{1}_i^T\Delta\mathbf{w}+w_i=0, \tag{4.99}$$

where $\mathbf{1}_i$ is the unit vector with $1$ in position $i$. Minimizing $\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}$ subject to this constraint (using a Lagrange multiplier) gives the optimal weight change

$$\Delta\mathbf{w}
=-\frac{w_i}{\left[\mathbf{H}^{-1}\right]_{i,i}}\,
\mathbf{H}^{-1}\mathbf{1}_i, \tag{4.101}$$

and the corresponding minimum increase in error — the **saliency** of weight $i$ — is

$$S_i=\frac{w_i^2}{2\left[\mathbf{H}^{-1}\right]_{i,i}}. \tag{4.102}$$

OBS deletes the weight with the **smallest saliency** $S_i$, updates all remaining weights by Eq. (4.101) to compensate, and repeats. The inverse Hessian can be computed recursively without inverting a large matrix:

$$\mathbf{H}^{-1}(n)=\mathbf{H}^{-1}(n-1)
-\frac{\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)}
{1+\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)}, \tag{4.108}$$

where $\boldsymbol{\xi}(n)=\frac{1}{\sqrt{N}}\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}$, starting from $\mathbf{H}^{-1}(0)=\delta^{-1}\mathbf{I}$ to keep it positive definite. The **optimal brain damage (OBD)** algorithm is the special case in which $\mathbf{H}$ is approximated by its diagonal.

**Effects of pruning.** Pruning removes excess weights that contribute little to performance but add variance to the model. A smaller network has fewer free parameters, so it is less likely to overfit and usually generalizes better; it also reduces memory and computation. OBS has been shown to produce much smaller networks than weight decay alone while preserving accuracy (e.g. NETtalk reduced from over 18,000 weights to about 1,560 weights in Haykin's discussion). Pruning is conceptually connected to MDL: deleting a weight reduces the model-description length while allowing only a small increase in data error.

*Source: Unit 5 §4.3, §4.10, §4.14; Haykin pp. 126–129, 157–164, 175–181, Eqs. (4.71)–(4.76), (4.95)–(4.108).*

---

### Q12. Write short notes on: (a) Convolutional networks (b) Cross-validation. [5 marks]

> Write short notes on: a. Convolutional networks b. cross validation

#### (a) Convolutional networks

A **convolutional network** is a special class of multilayer perceptron designed to recognize two-dimensional shapes — such as handwritten characters or images — with a high degree of **invariance to translation, scaling, skewing, and other distortions**. Its motivation is neurobiological: Hubel and Wiesel (1962, 1977) found locally sensitive and orientation-selective neurons in the visual cortex of a cat.

The network imposes three structural constraints (LeCun and Bengio, 2003):

1. **Feature extraction by local receptive fields.** Each neuron takes its synaptic inputs from a local receptive field in the previous layer. This forces the neuron to extract local features (edges, strokes, corners). Once a local feature is extracted, its exact location becomes less important, provided its position relative to other features is approximately preserved.

2. **Feature mapping by weight sharing.** Each computational layer consists of multiple **feature maps**, each a plane in which all neurons share the same set of synaptic weights. This has two benefits:
   - **shift invariance** is built into the feature map through convolution with a small kernel followed by a sigmoid nonlinearity;
   - the number of free parameters is greatly reduced, because the same kernel is applied at every location of the feature map.

3. **Subsampling by local averaging.** Each convolutional layer is followed by a subsampling layer that performs local averaging and reduces the spatial resolution of the feature map. This reduces sensitivity to shifts and distortions and increases the receptive-field size for later layers.

A classic implementation is the handwritten-character network of Fig. 4.23:

| Layer | Type | Size / detail |
|---|---|---|
| Input | Sensory input | $28\times28$ normalized character image |
| 1st hidden | Convolution | 4 feature maps, each $24\times24$ neurons, each with a $5\times5$ receptive field |
| 2nd hidden | Subsampling | 4 feature maps, each $12\times12$ neurons; each neuron has a $2\times2$ receptive field, trainable coefficient, trainable bias, sigmoid |
| 3rd hidden | Convolution | 12 feature maps, each $8\times8$ neurons; neurons connect to several previous feature maps |
| 4th hidden | Subsampling | 12 feature maps, each $4\times4$ neurons |
| Output | Final convolution | 26 neurons, one per character, each with a $4\times4$ receptive field |

The alternation of convolution and subsampling produces a **bipyramidal effect**: as layers progress, the number of feature maps increases while the spatial resolution decreases. The network has roughly 100,000 synaptic connections but only about 2,600 free parameters because of weight sharing. Reducing the number of free parameters reduces the capacity of the learning machine and improves generalization; weight sharing also makes the network suitable for parallel implementation. All weights are learned by the stochastic mode of back-propagation.

![Figure 4.23 — Convolutional network for image processing.](../unit-05/images/fig-4-23.png)

*Figure 4.23 — Convolutional network for image processing such as handwriting recognition; convolution and subsampling alternate across layers.*

#### (b) Cross-validation

**Cross-validation** is the standard statistical tool for model selection and for estimating generalization performance (Stone, 1974, 1978). Learning a multilayer perceptron involves choosing the best network parameterization — architecture, number of hidden units, learning parameters, stopping point — among candidate models.

##### 1. Data splitting

The available data are randomly partitioned into:

- a **training sample** and a **test set**;
- the training sample is further split into two disjoint subsets:
  - an **estimation subset**, used to train/estimate the model parameters;
  - a **validation subset**, used to test or validate the model and select among candidates.

The motivation is to validate the model on data **different** from those used to estimate its parameters. There is still a danger that the model selected overfits the validation subset; therefore the final generalization error of the selected model is measured on the **test set**, which is different from the validation subset.

##### 2. Model selection

Consider a nested family of function classes

$$\mathcal{F}_1\subset\mathcal{F}_2\subset\cdots\subset\mathcal{F}_n,
\qquad
\mathcal{F}_k=\{F(\mathbf{x},\mathbf{w});\ \mathbf{w}\in\mathcal{W}_k\}, \tag{4.93}$$

where class $\mathcal{F}_k$ corresponds to networks of increasing size (number of free parameters $W$). Let $r\in(0,1)$ be the fraction of training data assigned to validation. Of the $N$ examples, $(1-r)N$ form the estimation subset $\mathcal{T}'$ and $rN$ form the validation subset $\mathcal{T}''$. The generalization error is the probability

$$\varepsilon_g(F)=P\left(F(\mathbf{x})\ne d\right).$$

Cross-validation selects the model minimizing the validation error:

$$\mathcal{F}_{cv}
=\min_{k=1,\dots,v}\left\{
e_{\mathcal{T}''}(\mathcal{F}_k)
\right\}, \tag{4.94}$$

where $e_{\mathcal{T}''}(\mathcal{F}_k)$ is the classification error of hypothesis $\mathcal{F}_k$ on the validation subset $\mathcal{T}''$. A common fixed split is $r=0.2$: 80% of the training sample for estimation and 20% for validation. The choice of $r$ matters more when the target function is complex relative to $N$, but a fixed $r=0.2$ often works near-optimally over a wide range of complexities.

##### 3. Early stopping via cross-validation

Back-propagation learning proceeds in stages: the error falls rapidly at first, then slowly; if training continues too long, the network starts to fit noise and **overfits**. In the **early-stopping method**:

1. Train on the estimation subset.
2. Periodically (e.g. every few epochs) run the network in forward mode on the validation subset and measure the validation error.
3. Resume training until the next check.
4. Stop at the point where the validation error reaches its **minimum** and begins to rise (Fig. 4.17). The estimation error continues to decrease, but the validation error increases beyond this point because the network is learning noise.

The validation error is a noisy curve and may have several local minima, so the stopping criterion must be chosen systematically; a slightly "slower" stopping criterion (stopping later) can give a small generalization improvement at the cost of additional training time.

![Figure 4.17 — Early-stopping rule based on cross-validation.](../unit-05/images/fig-4-17.png)

*Figure 4.17 — Early stopping based on the validation curve: estimation error decreases monotonically, while validation error reaches a minimum and then increases.*

##### 4. Variants

- **Holdout method:** one fixed split into estimation, validation, and test sets, as above.
- **Multifold cross-validation ($K$-fold):** divide the data into $K$ subsets; for each trial, train on $K-1$ subsets and validate on the held-out subset; repeat $K$ times, each subset serving once as validation; average the validation errors. The model must be trained $K$ times, which increases computation.
- **Leave-one-out method:** the extreme case $K=N$: train on $N-1$ examples, validate on the single left-out example, repeat for all $N$ examples, and average the validation error. This is used when the sample size $N$ is very limited.

Cross-validation is used to choose the number of hidden units, weight decay/regularization parameters, learning-rate schedule, and stopping time, and to obtain an honest estimate of generalization error without touching the final test set until the model is fixed.

*Source: Unit 5 §4.13 and §4.17; Haykin pp. 171–175, 202–203, Eqs. (4.93)–(4.94), Figs. 4.17, 4.23.*
