# Unit 2 — Rosenblatt's Perceptron

> [!info] Syllabus topics for this unit
> Introduction · Perceptron · The Perceptron Convergence Theorem · Relation between the Perceptron and Bayes Classifier for a Gaussian Environment · The Batch Perceptron Algorithm.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $x_i$ | input signal $i$ |
| $w_i$ | synaptic weight of input $i$ (single neuron, so only the input index is needed) |
| $b$ | bias |
| $v$ | induced local field (hard-limiter input) |
| $y$ | output of the perceptron |
| $\eta$ | learning-rate parameter |
| $\mathbf{x}(n)$ | augmented input vector $[+1, x_1(n),\dots,x_m(n)]^T$ |
| $\mathbf{w}(n)$ | augmented weight vector $[b, w_1(n),\dots,w_m(n)]^T$ |
| $\mathcal{C}_1,\mathcal{C}_2$ | the two classes |
| $\mathcal{H}_1,\mathcal{H}_2$ | subspaces of training vectors belonging to $\mathcal{C}_1,\mathcal{C}_2$ |
| $\mathbf{w}_o$ | a solution weight vector |
| $\alpha,\beta$ | positive constants in the convergence proof |
| $d(n)$ | desired (quantized) response |
| $\Lambda(\mathbf{x})$ | likelihood ratio |
| $\xi$ | threshold of the likelihood-ratio test |
| $p_i$ | prior probability of class $\mathcal{C}_i$ |
| $c_{ij}$ | cost of deciding class $\mathcal{C}_i$ when class $\mathcal{C}_j$ is true |
| $\mathbf{C}$ | covariance matrix (common to both classes) |
| $\boldsymbol{\mu}_i$ | mean vector of class $\mathcal{C}_i$ |
| $J(\mathbf{w})$ | perceptron cost function |

---

## 1.1 Introduction

The perceptron occupies a special place in the history of neural networks: it was the **first algorithmically described neural network**. Its invention by Rosenblatt, a psychologist, inspired engineers, physicists, and mathematicians to work on neural networks through the 1960s and 1970s. In its basic form the perceptron is as valid today as it was in 1958, when Rosenblatt's paper was published.

### Formative years (1943–1958)

Three contributions stand out:

- **McCulloch and Pitts (1943)** — introduced the idea of neural networks as computing machines.
- **Hebb (1949)** — postulated the first rule for **self-organized learning**.
- **Rosenblatt (1958)** — proposed the perceptron as the first model for **learning with a teacher**, that is, supervised learning.

The perceptron is the simplest form of a neural network used for the classification of patterns said to be **linearly separable** — patterns that lie on opposite sides of a hyperplane. It consists of a single neuron with adjustable synaptic weights and bias. The algorithm for adjusting its free parameters first appeared in a learning procedure developed by Rosenblatt (1958, 1962) for his perceptron brain model.

Rosenblatt proved that if the patterns used to train the perceptron are drawn from two linearly separable classes, then the perceptron algorithm **converges** and positions the decision surface in the form of a hyperplane between the two classes. This result is the **perceptron convergence theorem**.

### Two classes, then many

A perceptron built around a single neuron is limited to pattern classification with only two classes (hypotheses). Expanding the output (computation) layer to include more than one neuron allows classification with more than two classes. The classes must still be linearly separable for the perceptron to work properly. For the basic theory of the perceptron as a pattern classifier, only the single-neuron case need be considered; the extension to more neurons is trivial.

> [!note] Historical detail
> Rosenblatt's original perceptron had three types of units: **sensory units**, **association units**, and **response units**. The connections from sensory to association units had fixed weights, and only the connections from association to response units had variable weights. The association units acted as preprocessors that extracted a pattern from the environmental input. As far as the variable weights are concerned, the original perceptron is essentially equivalent to a single response unit, that is, a single neuron.

*(Haykin, pp. 47–48)*

---

## 1.2 Perceptron

Rosenblatt's perceptron is built around a nonlinear neuron: the **McCulloch–Pitts model**. It consists of a linear combiner followed by a **hard limiter** that performs the signum function (Fig. 1.1). The summing node computes a linear combination of the inputs applied to the synapses and incorporates an externally applied bias. The resulting sum, the induced local field, is applied to the hard limiter. The neuron produces an output equal to $+1$ if the hard-limiter input is positive and $-1$ if it is negative.

![Figure 1.1 — Signal-flow graph of the perceptron.](images/fig-1-1.png)

The synaptic weights are $w_1,w_2,\dots,w_m$, the inputs are $x_1,x_2,\dots,x_m$, and the bias is $b$. The induced local field is

$$v = \sum_{i=1}^{m} w_i x_i + b \tag{1.1}$$

The goal is to classify the stimuli $x_1,\dots,x_m$ into one of two classes, $\mathcal{C}_1$ or $\mathcal{C}_2$. The decision rule assigns the point represented by the inputs to class $\mathcal{C}_1$ if the perceptron output is $y=+1$, and to class $\mathcal{C}_2$ if $y=-1$.

To visualize the behavior of a pattern classifier, plot a map of the **decision regions** in the $m$-dimensional signal space spanned by $x_1,\dots,x_m$. In the simplest perceptron there are two decision regions separated by a **hyperplane**, defined by

$$\sum_{i=1}^{m} w_i x_i + b = 0 \tag{1.2}$$

Figure 1.2 shows the case of two inputs $x_1$ and $x_2$, for which the decision boundary is a straight line. A point $(x_1,x_2)$ above the line is assigned to class $\mathcal{C}_1$; a point below it is assigned to class $\mathcal{C}_2$. The bias $b$ merely **shifts the decision boundary away from the origin**.

![Figure 1.2 — Illustration of the hyperplane (in this example, a straight line) as decision boundary for a two-dimensional, two-class pattern-classification problem.](images/fig-1-2.png)

The weights $w_1,\dots,w_m$ can be adapted on an iteration-by-iteration basis using an error-correction rule known as the **perceptron convergence algorithm**.

*(Haykin, pp. 48–49)*

---

## 1.3 The Perceptron Convergence Theorem

### Augmented vectors

To derive the error-correction learning algorithm, it is more convenient to use the modified signal-flow graph of Fig. 1.3. This model is equivalent to Fig. 1.1, but the bias $b(n)$ is treated as a synaptic weight driven by a fixed input equal to $+1$. Define the $(m+1)$-by-1 input vector and the $(m+1)$-by-1 weight vector:

$$\mathbf{x}(n) = [+1, x_1(n), x_2(n), \dots, x_m(n)]^T$$

$$\mathbf{w}(n) = [b, w_1(n), w_2(n), \dots, w_m(n)]^T$$

where $n$ denotes the time-step. The linear combiner output is then

$$\begin{aligned}
v(n) &= \sum_{i=0}^{m} w_i(n)x_i(n) \\
&= \mathbf{w}^T(n)\mathbf{x}(n)
\end{aligned} \tag{1.3}$$

In the first line, $w_0(n)$ for $i=0$ represents the bias $b$. For fixed $n$, the equation $\mathbf{w}^T\mathbf{x}=0$ defines a hyperplane in the $m$-dimensional space with coordinates $x_1,\dots,x_m$; this hyperplane is the decision surface between the two classes.

![Figure 1.3 — Equivalent signal-flow graph of the perceptron; dependence on time has been omitted for clarity.](images/fig-1-3.png)

### Linear separability

For the perceptron to function properly, the two classes $\mathcal{C}_1$ and $\mathcal{C}_2$ must be **linearly separable**. This means the patterns must be sufficiently separated that the decision surface can be a hyperplane.

Figure 1.4a shows two classes separated enough to draw a straight-line decision boundary. In Fig. 1.4b the classes are too close together and become **nonlinearly separable** — a situation beyond the computing capability of the perceptron.

![Figure 1.4 — (a) A pair of linearly separable patterns. (b) A pair of non-linearly separable patterns.](images/fig-1-4.png)

Let $\mathcal{H}_1$ be the subspace of training vectors $\mathbf{x}_1(1),\mathbf{x}_1(2),\dots$ belonging to class $\mathcal{C}_1$, and $\mathcal{H}_2$ the subspace of training vectors $\mathbf{x}_2(1),\mathbf{x}_2(2),\dots$ belonging to class $\mathcal{C}_2$. The union of $\mathcal{H}_1$ and $\mathcal{H}_2$ is the complete space $\mathcal{H}$.

If the classes are linearly separable, there exists a weight vector $\mathbf{w}$ such that

$$\begin{aligned}
\mathbf{w}^T\mathbf{x} &> 0 && \text{for every input vector } \mathbf{x} \text{ belonging to class } \mathcal{C}_1, \\
\mathbf{w}^T\mathbf{x} &\le 0 && \text{for every input vector } \mathbf{x} \text{ belonging to class } \mathcal{C}_2.
\end{aligned} \tag{1.4}$$

The second line arbitrarily assigns the input to class $\mathcal{C}_2$ when $\mathbf{w}^T\mathbf{x}=0$. Given $\mathcal{H}_1$ and $\mathcal{H}_2$, the training problem is to find a weight vector $\mathbf{w}$ satisfying both inequalities.

### The adaptation rule

The algorithm for adapting the weight vector of the elementary perceptron is:

**1. Correctly classified.** If the $n$th member $\mathbf{x}(n)$ is correctly classified by $\mathbf{w}(n)$, no correction is made:

$$\begin{aligned}
\mathbf{w}(n+1) &= \mathbf{w}(n) && \text{if } \mathbf{w}^T(n)\mathbf{x}(n) > 0 \text{ and } \mathbf{x}(n) \in \mathcal{C}_1, \\
\mathbf{w}(n+1) &= \mathbf{w}(n) && \text{if } \mathbf{w}^T(n)\mathbf{x}(n) \le 0 \text{ and } \mathbf{x}(n) \in \mathcal{C}_2.
\end{aligned} \tag{1.5}$$

**2. Misclassified.** Otherwise, the weight vector is updated:

$$\begin{aligned}
\mathbf{w}(n+1) &= \mathbf{w}(n) - \eta(n)\mathbf{x}(n) && \text{if } \mathbf{w}^T(n)\mathbf{x}(n) > 0 \text{ and } \mathbf{x}(n) \in \mathcal{C}_2, \\
\mathbf{w}(n+1) &= \mathbf{w}(n) + \eta(n)\mathbf{x}(n) && \text{if } \mathbf{w}^T(n)\mathbf{x}(n) \le 0 \text{ and } \mathbf{x}(n) \in \mathcal{C}_1.
\end{aligned} \tag{1.6}$$

The **learning-rate parameter** $\eta(n)$ controls the adjustment applied at iteration $n$. If $\eta(n)=\eta>0$, where $\eta$ is a constant independent of $n$, we have a **fixed-increment adaptation rule**.

The proof below is for the fixed-increment rule with $\eta=1$. The value of $\eta$ is unimportant as long as it is positive: a value $\eta \ne 1$ merely scales the pattern vectors without affecting their separability.

### Proof of convergence

The proof is presented for the initial condition $\mathbf{w}(0)=\mathbf{0}$. Suppose that $\mathbf{w}^T(n)\mathbf{x}(n)<0$ for $n=1,2,\dots$ and that $\mathbf{x}(n)$ belongs to $\mathcal{H}_1$. That is, the perceptron incorrectly classifies $\mathbf{x}(1),\mathbf{x}(2),\dots$, since the first condition of Eq. (1.4) is violated. With $\eta(n)=1$, the second line of Eq. (1.6) gives

$$\mathbf{w}(n+1) = \mathbf{w}(n) + \mathbf{x}(n) \qquad \text{for } \mathbf{x}(n) \text{ belonging to class } \mathcal{C}_1. \tag{1.7}$$

Starting from $\mathbf{w}(0)=\mathbf{0}$ and solving iteratively,

$$\mathbf{w}(n+1) = \mathbf{x}(1) + \mathbf{x}(2) + \cdots + \mathbf{x}(n). \tag{1.8}$$

**Step 1 — a lower bound that grows linearly.** Since the classes are linearly separable, there exists a solution $\mathbf{w}_o$ for which $\mathbf{w}_o^T\mathbf{x}(n)>0$ for the vectors $\mathbf{x}(1),\dots,\mathbf{x}(n)$ belonging to $\mathcal{H}_1$. For a fixed $\mathbf{w}_o$, define the positive number

$$\alpha = \min_{\mathbf{x}(n)\in\mathcal{H}_1} \mathbf{w}_o^T\mathbf{x}(n). \tag{1.9}$$

Multiplying both sides of Eq. (1.8) by the row vector $\mathbf{w}_o^T$:

$$\mathbf{w}_o^T\mathbf{w}(n+1) = \mathbf{w}_o^T\mathbf{x}(1) + \mathbf{w}_o^T\mathbf{x}(2) + \cdots + \mathbf{w}_o^T\mathbf{x}(n).$$

In light of Eq. (1.9),

$$\mathbf{w}_o^T\mathbf{w}(n+1) \ge n\alpha. \tag{1.10}$$

Next use the **Cauchy–Schwarz inequality**. For two vectors $\mathbf{w}_o$ and $\mathbf{w}(n+1)$,

$$\|\mathbf{w}_o\|^2\|\mathbf{w}(n+1)\|^2 \ge [\mathbf{w}_o^T\mathbf{w}(n+1)]^2 \tag{1.11}$$

where $\|\cdot\|$ denotes the Euclidean norm and the inner product $\mathbf{w}_o^T\mathbf{w}(n+1)$ is a scalar. From Eq. (1.10), $[\mathbf{w}_o^T\mathbf{w}(n+1)]^2 \ge n^2\alpha^2$. From Eq. (1.11), $\|\mathbf{w}_o\|^2\|\mathbf{w}(n+1)\|^2 \ge [\mathbf{w}_o^T\mathbf{w}(n+1)]^2$. Therefore

$$\|\mathbf{w}_o\|^2\|\mathbf{w}(n+1)\|^2 \ge n^2\alpha^2,$$

or equivalently,

$$\|\mathbf{w}(n+1)\|^2 \ge \frac{n^2\alpha^2}{\|\mathbf{w}_o\|^2}. \tag{1.12}$$

**Step 2 — an upper bound that grows linearly.** Rewrite Eq. (1.7) as

$$\mathbf{w}(k+1) = \mathbf{w}(k) + \mathbf{x}(k) \qquad \text{for } k=1,\dots,n \text{ and } \mathbf{x}(k)\in\mathcal{H}_1. \tag{1.13}$$

Taking the squared Euclidean norm of both sides,

$$\|\mathbf{w}(k+1)\|^2 = \|\mathbf{w}(k)\|^2 + \|\mathbf{x}(k)\|^2 + 2\mathbf{w}^T(k)\mathbf{x}(k). \tag{1.14}$$

But $\mathbf{w}^T(k)\mathbf{x}(k)\le 0$ for a misclassified vector, so Eq. (1.14) gives

$$\|\mathbf{w}(k+1)\|^2 \le \|\mathbf{w}(k)\|^2 + \|\mathbf{x}(k)\|^2,$$

or equivalently,

$$\|\mathbf{w}(k+1)\|^2 - \|\mathbf{w}(k)\|^2 \le \|\mathbf{x}(k)\|^2, \qquad k=1,\dots,n. \tag{1.15}$$

Adding these inequalities for $k=1,\dots,n$ and using $\mathbf{w}(0)=\mathbf{0}$,

$$\begin{aligned}
\|\mathbf{w}(n+1)\|^2 &\le \sum_{k=1}^{n}\|\mathbf{x}(k)\|^2 \\
&\le n\beta
\end{aligned} \tag{1.16}$$

where $\beta$ is the positive number

$$\beta = \max_{\mathbf{x}(k)\in\mathcal{H}_1}\|\mathbf{x}(k)\|^2. \tag{1.17}$$

Equation (1.16) states that the squared Euclidean norm of $\mathbf{w}(n+1)$ grows **at most linearly** with the number of iterations $n$.

**Step 3 — the two bounds conflict.** For sufficiently large $n$, the lower bound (1.12) and the upper bound (1.16) cannot both hold. The largest possible $n$ is the value $n_{\max}$ at which both hold with equality:

$$\frac{n_{\max}^2\alpha^2}{\|\mathbf{w}_o\|^2} = n_{\max}\beta.$$

Solving for $n_{\max}$ given a solution vector $\mathbf{w}_o$,

$$n_{\max} = \frac{\beta\|\mathbf{w}_o\|^2}{\alpha^2}. \tag{1.18}$$

Thus, for $\eta(n)=1$ for all $n$, $\mathbf{w}(0)=\mathbf{0}$, and a solution vector $\mathbf{w}_o$ that exists, the adaptation rule must **terminate after at most $n_{\max}$ iterations**. The statement proved for hypothesis $\mathcal{H}_1$ also holds for hypothesis $\mathcal{H}_2$.

> [!important] Fixed-increment convergence theorem (Rosenblatt, 1962)
> Let the subsets of training vectors $\mathcal{H}_1$ and $\mathcal{H}_2$ be linearly separable. Let the inputs presented to the perceptron originate from these two subsets. The perceptron converges after some $n_o$ iterations, in the sense that
> $$\mathbf{w}(n_o) = \mathbf{w}(n_o+1) = \mathbf{w}(n_o+2) = \cdots$$
> is a solution vector for $n_o \le n_{\max}$.

### Absolute error-correction procedure

For a variable learning rate, let $\eta(n)$ be the **smallest integer** for which

$$\eta(n)\mathbf{x}^T(n)\mathbf{x}(n) > |\mathbf{w}^T(n)\mathbf{x}(n)|.$$

With this procedure, if the inner product $\mathbf{w}^T(n)\mathbf{x}(n)$ has an incorrect sign at iteration $n$, then $\mathbf{w}^T(n+1)\mathbf{x}(n)$ at iteration $n+1$ has the correct sign. This suggests setting $\mathbf{x}(n+1)=\mathbf{x}(n)$ whenever the sign is wrong: **each pattern is presented repeatedly until it is classified correctly**.

An initial value $\mathbf{w}(0)$ different from the null vector merely decreases or increases the number of iterations required to converge, depending on how $\mathbf{w}(0)$ relates to $\mathbf{w}_o$. Regardless of $\mathbf{w}(0)$, the perceptron is assured of convergence.

*(Haykin, pp. 50–54)*

### Summary of the algorithm

Table 1.1 collects the perceptron convergence algorithm (Lippmann, 1987). The symbol $\operatorname{sgn}(\cdot)$ in step 3 is the **signum function**:

$$\operatorname{sgn}(v) = \begin{cases} +1 & \text{if } v>0 \\ -1 & \text{if } v<0 \end{cases} \tag{1.19}$$

The quantized response of the perceptron is therefore

$$y(n) = \operatorname{sgn}[\mathbf{w}^T(n)\mathbf{x}(n)]. \tag{1.20}$$

The input vector $\mathbf{x}(n)$ is $(m+1)$-by-1 with its first element fixed at $+1$; the weight vector $\mathbf{w}(n)$ is $(m+1)$-by-1 with its first element equal to the bias $b$.

> [!note] Table 1.1 — Summary of the perceptron convergence algorithm
> **Variables and parameters:** $\mathbf{x}(n)=[+1,x_1(n),\dots,x_m(n)]^T$; $\mathbf{w}(n)=[b,w_1(n),\dots,w_m(n)]^T$; $b$ = bias; $y(n)$ = actual response (quantized); $d(n)$ = desired response; $\eta$ = learning-rate parameter, a positive constant less than unity.
>
> **1. Initialization.** Set $\mathbf{w}(0)=\mathbf{0}$. Then perform the following computations for time-step $n=1,2,\dots$
>
> **2. Activation.** At time-step $n$, activate the perceptron by applying continuous-valued input vector $\mathbf{x}(n)$ and desired response $d(n)$.
>
> **3. Computation of actual response.**
> $$y(n)=\operatorname{sgn}[\mathbf{w}^T(n)\mathbf{x}(n)]$$
>
> **4. Adaptation of weight vector.**
> $$\mathbf{w}(n+1)=\mathbf{w}(n)+\eta[d(n)-y(n)]\mathbf{x}(n)$$
> where
> $$d(n)=\begin{cases}+1 & \text{if } \mathbf{x}(n) \text{ belongs to class } \mathcal{C}_1\\ -1 & \text{if } \mathbf{x}(n) \text{ belongs to class } \mathcal{C}_2\end{cases}$$
>
> **5. Continuation.** Increment time step $n$ by one and go back to step 2.

The book introduces the **quantized desired response**

$$d(n) = \begin{cases} +1 & \text{if } \mathbf{x}(n) \text{ belongs to class } \mathcal{C}_1 \\ -1 & \text{if } \mathbf{x}(n) \text{ belongs to class } \mathcal{C}_2 \end{cases} \tag{1.21}$$

so the adaptation of $\mathbf{w}(n)$ is summed up by the **error-correction learning rule**

$$\mathbf{w}(n+1) = \mathbf{w}(n) + \eta[d(n)-y(n)]\mathbf{x}(n) \tag{1.22}$$

where $\eta$ is the learning-rate parameter and $d(n)-y(n)$ is the error signal. The learning rate is a positive constant limited to

$$0 < \eta \le 1.$$

Two conflicting requirements govern its choice:

- **Averaging of past inputs** to provide stable weight estimates requires a **small** $\eta$.
- **Fast adaptation** to real changes in the distributions that generate $\mathbf{x}$ requires a **large** $\eta$.

*(Haykin, pp. 54–55)*

---

## 1.4 Relation Between the Perceptron and Bayes Classifier for a Gaussian Environment

The perceptron is related to a classical pattern classifier, the **Bayes classifier**. When the environment is Gaussian, the Bayes classifier reduces to a **linear classifier**, the same form taken by the perceptron. The linear nature of the perceptron, however, is *not* contingent on Gaussianity. This section develops the relationship.

### The Bayes classifier and average risk

In the Bayes classifier, or Bayes hypothesis testing procedure, we minimize the **average risk** $\mathcal{R}$. For a two-class problem with classes $\mathcal{C}_1$ and $\mathcal{C}_2$, Van Trees (1968) defines

$$\begin{aligned}
\mathcal{R} = {}& c_{11}p_1\int_{\mathcal{H}_1} p_X(\mathbf{x}|\mathcal{C}_1)\,d\mathbf{x} + c_{22}p_2\int_{\mathcal{H}_2} p_X(\mathbf{x}|\mathcal{C}_2)\,d\mathbf{x} \\
&+ c_{21}p_1\int_{\mathcal{H}_2} p_X(\mathbf{x}|\mathcal{C}_1)\,d\mathbf{x} + c_{12}p_2\int_{\mathcal{H}_1} p_X(\mathbf{x}|\mathcal{C}_2)\,d\mathbf{x}
\end{aligned} \tag{1.23}$$

where:

- $p_i$ is the **prior probability** that the observation vector $\mathbf{x}$ corresponds to an object in class $\mathcal{C}_i$, with $i=1,2$ and $p_1+p_2=1$;
- $c_{ij}$ is the **cost** of deciding in favor of class $\mathcal{C}_i$ (subspace $\mathcal{H}_i$) when class $\mathcal{C}_j$ is true, with $i,j=1,2$;
- $p_X(\mathbf{x}|\mathcal{C}_i)$ is the **conditional probability density function** of the random vector $\mathbf{X}$, given that $\mathbf{x}$ corresponds to an object in class $\mathcal{C}_i$.

The first two terms of Eq. (1.23) represent **correct decisions**; the last two represent **misclassifications**. Each decision is weighted by the product of the cost of the decision and the relative frequency (prior probability) with which it occurs.

Because a decision must be made, every observation vector $\mathbf{x}$ is assigned to either $\mathcal{X}_1$ or $\mathcal{X}_2$:

$$\mathcal{X} = \mathcal{X}_1 + \mathcal{X}_2. \tag{1.24}$$

Equation (1.23) can therefore be rewritten as

$$\begin{aligned}
\mathcal{R} = {}& c_{11}p_1\int_{\mathcal{X}_1} p_X(\mathbf{x}|\mathcal{C}_1)\,d\mathbf{x} + c_{22}p_2\int_{\mathcal{X}-\mathcal{X}_1} p_X(\mathbf{x}|\mathcal{C}_2)\,d\mathbf{x} \\
&+ c_{21}p_1\int_{\mathcal{X}-\mathcal{X}_1} p_X(\mathbf{x}|\mathcal{C}_1)\,d\mathbf{x} + c_{12}p_2\int_{\mathcal{X}_1} p_X(\mathbf{x}|\mathcal{C}_2)\,d\mathbf{x}
\end{aligned} \tag{1.25}$$

where $c_{11}<c_{21}$ and $c_{22}<c_{12}$. Since

$$\int_{\mathcal{X}} p_X(\mathbf{x}|\mathcal{C}_1)\,d\mathbf{x} = \int_{\mathcal{X}} p_X(\mathbf{x}|\mathcal{C}_2)\,d\mathbf{x} = 1, \tag{1.26}$$

Eq. (1.25) reduces to

$$\mathcal{R} = c_{21}p_1 + c_{22}p_2 + \int_{\mathcal{X}_1}\left[p_2(c_{12}-c_{22})p_X(\mathbf{x}|\mathcal{C}_2) - p_1(c_{21}-c_{11})p_X(\mathbf{x}|\mathcal{C}_1)\right]d\mathbf{x}. \tag{1.27}$$

The first two terms are a **fixed cost**. To minimize $\mathcal{R}$:

1. Values of $\mathbf{x}$ for which the integrand is **negative** should be assigned to $\mathcal{X}_1$ (class $\mathcal{C}_1$), because the integral then makes a negative contribution to $\mathcal{R}$.
2. Values for which the integrand is **positive** should be excluded from $\mathcal{X}_1$ (assigned to class $\mathcal{C}_2$), because the integral then makes a positive contribution.
3. Values for which the integrand is **zero** have no effect and may be assigned arbitrarily; the book assigns them to $\mathcal{X}_2$ (class $\mathcal{C}_2$).

The Bayes classifier is therefore: if

$$p_1(c_{21}-c_{11})p_X(\mathbf{x}|\mathcal{C}_1) > p_2(c_{12}-c_{22})p_X(\mathbf{x}|\mathcal{C}_2)$$

holds, assign $\mathbf{x}$ to class $\mathcal{C}_1$; otherwise assign it to class $\mathcal{C}_2$.

### Likelihood ratio test

Define the **likelihood ratio**

$$\Lambda(\mathbf{x}) = \frac{p_X(\mathbf{x}|\mathcal{C}_1)}{p_X(\mathbf{x}|\mathcal{C}_2)} \tag{1.28}$$

and the **threshold**

$$\xi = \frac{p_2(c_{12}-c_{22})}{p_1(c_{21}-c_{11})}. \tag{1.29}$$

Both $\Lambda(\mathbf{x})$ and $\xi$ are always positive. The Bayes classifier becomes: if $\Lambda(\mathbf{x})>\xi$, assign $\mathbf{x}$ to class $\mathcal{C}_1$; otherwise assign it to class $\mathcal{C}_2$.

Figure 1.5a shows the block diagram. Two points matter:

1. The data processing is confined entirely to computing the likelihood ratio $\Lambda(\mathbf{x})$.
2. That computation is **invariant** to the prior probabilities and costs; those quantities affect only the threshold $\xi$.

![Figure 1.5 — Two equivalent implementations of the Bayes classifier: (a) Likelihood ratio test, (b) Log-likelihood ratio test.](images/fig-1-5.png)

It is computationally more convenient to use the logarithm of the likelihood ratio. This is permitted because the logarithm is monotonic and because $\Lambda(\mathbf{x})$ and $\xi$ are both positive. The **log-likelihood ratio test** of Fig. 1.5b is therefore equivalent.

### Bayes classifier for a Gaussian distribution

Consider the special case in which the underlying distribution is Gaussian. The random vector $\mathbf{X}$ has a mean that depends on the class, but the **covariance matrix is the same** for both classes:

$$\begin{aligned}
\text{Class } \mathcal{C}_1: \quad & \mathbb{E}[\mathbf{X}] = \boldsymbol{\mu}_1, && \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu}_1)(\mathbf{X}-\boldsymbol{\mu}_1)^T] = \mathbf{C}, \\
\text{Class } \mathcal{C}_2: \quad & \mathbb{E}[\mathbf{X}] = \boldsymbol{\mu}_2, && \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu}_2)(\mathbf{X}-\boldsymbol{\mu}_2)^T] = \mathbf{C}.
\end{aligned}$$

The covariance matrix $\mathbf{C}$ is **nondiagonal**, so samples drawn from the two classes are correlated. It is assumed nonsingular, so $\mathbf{C}^{-1}$ exists. The conditional density is the multivariate Gaussian

$$p_X(\mathbf{x}|\mathcal{C}_i) = \frac{1}{(2\pi)^{m/2}(\det(\mathbf{C}))^{1/2}}\exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_i)^T\mathbf{C}^{-1}(\mathbf{x}-\boldsymbol{\mu}_i)\right), \quad i=1,2 \tag{1.30}$$

where $m$ is the dimensionality of $\mathbf{x}$. Assume further:

1. The two classes are **equiprobable**:
$$p_1 = p_2 = \frac{1}{2}. \tag{1.31}$$

2. Misclassifications carry the **same cost**, and correct classifications cost nothing:
$$c_{21} = c_{12} \quad \text{and} \quad c_{11} = c_{22} = 0. \tag{1.32}$$

Substituting Eq. (1.30) into Eq. (1.28) and taking the natural logarithm gives, after simplification,

$$\begin{aligned}
\log\Lambda(\mathbf{x}) &= -\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_1)^T\mathbf{C}^{-1}(\mathbf{x}-\boldsymbol{\mu}_1) + \frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_2)^T\mathbf{C}^{-1}(\mathbf{x}-\boldsymbol{\mu}_2) \\
&= (\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)^T\mathbf{C}^{-1}\mathbf{x} + \frac{1}{2}\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right)
\end{aligned} \tag{1.33}$$

Substituting Eqs. (1.31) and (1.32) into Eq. (1.29) and taking the natural logarithm,

$$\log\xi = 0. \tag{1.34}$$

Equations (1.33) and (1.34) state that the Bayes classifier is a **linear classifier**:

$$y = \mathbf{w}^T\mathbf{x} + b \tag{1.35}$$

where

$$y = \log\Lambda(\mathbf{x}) \tag{1.36}$$

$$\mathbf{w} = \mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2) \tag{1.37}$$

$$b = \frac{1}{2}\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right). \tag{1.38}$$

The classifier is a linear combiner with weight vector $\mathbf{w}$ and bias $b$, as shown in Fig. 1.6. The log-likelihood ratio test becomes: if the output $y$ of the linear combiner (including the bias) is positive, assign $\mathbf{x}$ to class $\mathcal{C}_1$; otherwise assign it to class $\mathcal{C}_2$.

![Figure 1.6 — Signal-flow graph of Gaussian classifier.](images/fig-1-6.png)

### Perceptron versus Bayes classifier

The Gaussian Bayes classifier and the perceptron are both linear classifiers; compare Eqs. (1.1) and (1.35). They differ in important ways (Lippmann, 1987):

- **Separability.** The perceptron assumes the patterns are linearly separable. The Gaussian distributions used to derive the Bayes classifier **overlap** and are therefore not separable. The overlap is determined by the mean vectors $\boldsymbol{\mu}_1,\boldsymbol{\mu}_2$ and the covariance matrix $\mathbf{C}$ (Fig. 1.7). With overlapping, nonseparable inputs, the perceptron convergence algorithm may oscillate continuously.
- **Error minimization.** The Bayes classifier **minimizes the probability of classification error**, independently of the overlap. In the scalar case of Fig. 1.7 it places the decision boundary where the two Gaussian densities cross.
- **Parametric versus nonparametric.** The perceptron algorithm is **nonparametric**: it makes no assumption about the form of the underlying distributions and concentrates on errors where the distributions overlap. It may therefore work well when the inputs come from nonlinear physical mechanisms and the distributions are heavily skewed and non-Gaussian. The Bayes classifier is **parametric**; its derivation assumes Gaussian distributions, which can limit its application.
- **Adaptivity and storage.** The perceptron algorithm is adaptive and simple to implement; its storage is confined to the synaptic weights and bias. The Bayes classifier has a fixed design. It can be made adaptive, but at the cost of increased storage and more complex computation.

![Figure 1.7 — Two overlapping, one-dimensional Gaussian distributions.](images/fig-1-7.png)

*(Haykin, pp. 55–60)*

---

## 1.5 Computer Experiment: Pattern Classification

The experiment has two objectives: (i) specify a **double-moon** classification problem that serves as a prototype for later pattern-classification experiments, and (ii) demonstrate that Rosenblatt's perceptron correctly classifies linearly separable patterns and breaks down when linear separability is violated.

### Specifications

Figure 1.8 shows two "moons" facing each other asymmetrically. **Region A** is symmetric about the $y$-axis. **Region B** is displaced to the right of the $y$-axis by the radius $r$ and below the $x$-axis by the distance $d$. Both moons have identical parameters:

- width of each moon, $w=6$;
- radius of each moon, $r=10$.

The vertical distance $d$ is adjustable and measured with respect to the $x$-axis. Increasingly positive $d$ increases the separation between the moons; increasingly negative $d$ brings them closer. The training sample consists of **1,000 pairs** of data points, each pair containing one point from Region A and one from Region B, chosen randomly. The test sample has **2,000 pairs**.

![Figure 1.8 — The double-moon classification problem.](images/fig-1-8.png)

### Parameters and results

The perceptron parameters were: input layer size $=2$; $\beta=50$ (see Eq. 1.17); learning rate $\eta$ varied linearly from $10^{-1}$ down to $10^{-5}$; all weights initially zero.

**Case $d=1$ (linearly separable).** Figure 1.9a is the **learning curve**, plotting mean-square error (MSE) against the number of epochs; the algorithm converges in **three iterations**. Figure 1.9b shows the decision boundary obtained by training, which separates all 2,000 test points perfectly.

![Figure 1.9 — Perceptron with the double-moon set at distance $d=1$.](images/fig-1-9.png)

**Case $d=-4$ (not linearly separable).** Figure 1.10a shows the learning curve **fluctuating continuously**, indicating breakdown of the algorithm. Figure 1.10b confirms this: the decision boundary intersects both moons, giving a classification error rate of

$$\frac{186}{2000}\times 100\% = 9.3\%.$$

![Figure 1.10 — Perceptron with the double-moon set at distance $d=-4$.](images/fig-1-10.png)

*(Haykin, pp. 60–62)*

---

## 1.6 The Batch Perceptron Algorithm

The derivation of the perceptron convergence algorithm in Table 1.1 was made without reference to a cost function and focused on a **single-sample** correction. This section (i) introduces the generalized perceptron cost function and (ii) uses it to formulate a **batch** version of the algorithm.

The cost function must permit a gradient search. Define the **perceptron cost function**

$$J(\mathbf{w}) = \sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{w}^T\mathbf{x}(n)d(n)\right) \tag{1.39}$$

where $\mathcal{X}$ is the set of samples $\mathbf{x}$ **misclassified** by a perceptron using $\mathbf{w}$ as its weight vector (Duda et al., 2001). If all samples are classified correctly, $\mathcal{X}$ is empty and $J(\mathbf{w})=0$.

The useful property of $J(\mathbf{w})$ is that it is **differentiable** with respect to $\mathbf{w}$. Differentiating gives the **gradient vector**

$$\nabla J(\mathbf{w}) = \sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{x}(n)d(n)\right) \tag{1.40}$$

where the **gradient operator** is

$$\nabla = \left[\frac{\partial}{\partial w_1}, \frac{\partial}{\partial w_2}, \cdots, \frac{\partial}{\partial w_m}\right]^T. \tag{1.41}$$

In the **method of steepest descent**, the adjustment at each time-step is applied in a direction **opposite** to the gradient vector $\nabla J(\mathbf{w})$. The algorithm is therefore

$$\begin{aligned}
\mathbf{w}(n+1) &= \mathbf{w}(n) - \eta(n)\nabla J(\mathbf{w}) \\
&= \mathbf{w}(n) + \eta(n)\sum_{\mathbf{x}(n)\in\mathcal{X}}\mathbf{x}(n)d(n)
\end{aligned} \tag{1.42}$$

which includes the single-sample correction version of the perceptron convergence algorithm as a special case.

Equation (1.42) is the **batch perceptron algorithm**. The adjustment applied at time-step $n+1$ is the sum of all samples misclassified by $\mathbf{w}(n)$, scaled by the learning-rate parameter $\eta(n)$. The algorithm is of the "batch" kind because at each time-step a **batch of misclassified samples** is used to compute the adjustment.

*(Haykin, pp. 62–65)*

---

## 1.7 Summary and Discussion

The perceptron is a **single-layer** neural network whose operation is based on error-correction learning. "Single layer" signifies that the computation layer consists of a single neuron in the binary-classification case. Learning occupies a **finite number of iterations** and then stops. Successful classification requires the patterns to be **linearly separable**.

The perceptron uses the McCulloch–Pitts neuron. A natural question is whether a **sigmoidal** nonlinearity would perform better than the hard limiter. The steady-state decision-making characteristics are basically the same for hard limiting and soft limiting (Shynk, 1990; Shynk and Bershad, 1991). Formally: for a neuron consisting of a linear combiner followed by a nonlinear element, **regardless of the form of the nonlinearity**, a single-layer perceptron can classify only linearly separable patterns.

### Historical critique

The first real critique came from Minsky and Selfridge (1961), who pointed out that Rosenblatt's perceptron could not generalize toward the notion of binary parity, let alone make general abstractions. The computational limitations were put on a firm mathematical foundation in *Perceptrons* by Minsky and Papert (1969, 1988). They proved that the perceptron is inherently incapable of making some **global generalizations** on the basis of locally learned examples. In the last chapter they conjectured that the limitations would also hold for multilayer networks.

This conclusion cast serious doubt on the computational capabilities of the perceptron and of neural networks in general until the mid-1980s. History has shown the conjecture to be largely unjustified: multilayer perceptrons trained with back-propagation (Chapter 4), radial basis-function networks (Chapter 5), and support vector machines (Chapter 6) overcome the limitations of the single-layer perceptron in different ways.

The perceptron remains an elegant network for the classification of linearly separable patterns, important both historically and practically.

*(Haykin, pp. 65–66)*

---

## Key takeaways

- The perceptron is the **first algorithmically described neural network**: a single McCulloch–Pitts neuron (linear combiner + hard limiter) with adjustable weights and bias.
- Its decision surface is the **hyperplane** $\mathbf{w}^T\mathbf{x}=0$; the bias shifts the hyperplane away from the origin.
- The **perceptron convergence theorem** states that if the two classes are linearly separable, the fixed-increment algorithm converges after a finite number $n_o \le n_{\max}$ of iterations and then stops changing the weights.
- The proof combines a **lower bound** $\|\mathbf{w}(n+1)\|^2 \ge n^2\alpha^2/\|\mathbf{w}_o\|^2$ from Cauchy–Schwarz with an **upper bound** $\|\mathbf{w}(n+1)\|^2 \le n\beta$ from the update rule; the two bounds meet at $n_{\max}=\beta\|\mathbf{w}_o\|^2/\alpha^2$.
- The practical algorithm is the error-correction rule $\mathbf{w}(n+1)=\mathbf{w}(n)+\eta[d(n)-y(n)]\mathbf{x}(n)$ with $0<\eta\le1$; small $\eta$ gives stable averaging, large $\eta$ gives fast adaptation.
- For a **Gaussian environment**, the Bayes classifier is linear, with $\mathbf{w}=\mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$ and $b=\frac{1}{2}(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2-\boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1)$.
- Perceptron and Gaussian Bayes classifier are both linear, but the perceptron is **nonparametric and adaptive** while the Bayes classifier is **parametric** and minimizes error under a Gaussian assumption.
- The **batch perceptron algorithm** follows from the cost function $J(\mathbf{w})=\sum(-\mathbf{w}^T\mathbf{x}(n)d(n))$ over misclassified samples: $\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\sum\mathbf{x}(n)d(n)$.
- A single-layer perceptron — with any nonlinearity — can classify **only linearly separable** patterns. This limitation motivated multilayer networks.

---

## Syllabus checklist

| Syllabus topic | Where covered |
|---|---|
| Introduction | 1.1 |
| Perceptron | 1.2 |
| The Perceptron Convergence Theorem | 1.3 |
| Relation between the Perceptron and Bayes Classifier for a Gaussian Environment | 1.4 |
| The Batch Perceptron Algorithm | 1.6 |
| *Supporting material:* computer experiment | 1.5 |
| *Supporting material:* summary and discussion | 1.7 |
