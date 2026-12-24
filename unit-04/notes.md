# Unit 4 — The Least-Mean-Square Algorithm

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 5
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 3, pp. 91–121
**Numbering:** section, equation, and figure numbers below are the book's own (Chapter 3).

> [!info] Syllabus topics for this unit
> Introduction · Filtering Structure of the LMS Algorithm · Unconstrained Optimization: A Review · The Wiener Filter · The Least-Mean-Square Algorithm · Markov Model Portraying the Deviation of the LMS Algorithm from the Wiener Filter · The Langevin Equation: Characterization of Brownian Motion · Kushner's Direct-Averaging Method · Statistical LMS Learning Theory for Small Learning-Rate Parameter · Virtues and Limitations of the LMS Algorithm · Learning-Rate Annealing Schedules.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $i,n$ | discrete-time indices |
| $M$ | dimensionality of the input space (number of synaptic weights) |
| $\mathbf{x}(i)$ | input (stimulus) vector, $\mathbf{x}(i)=[x_1(i),x_2(i),\dots,x_M(i)]^T$ |
| $d(i)$ | desired response (target signal) produced by the unknown system |
| $y(i)$ | output of the linear neuron |
| $v(i)$ | induced local field; $y(i)=v(i)$ for a linear neuron |
| $\mathbf{w}(i)$ | synaptic-weight vector of the neuron |
| $\hat{\mathbf{w}}(n)$ | instantaneous estimate of the weight vector produced by the LMS algorithm |
| $e(i)$ | error signal, $e(i)=d(i)-y(i)$ |
| $\mathcal{E}(\mathbf{w})$ | cost (energy) function to be minimized |
| $\mathbf{g}(n)$ | gradient vector $\nabla\mathcal{E}(\mathbf{w})$ evaluated at $\mathbf{w}(n)$ |
| $\mathbf{H}(n)$ | Hessian matrix of $\mathcal{E}(\mathbf{w})$ |
| $\mathbf{J}(n)$ | Jacobian matrix of the error vector $\mathbf{e}(n)$ |
| $\eta$ | learning-rate parameter (positive constant) |
| $\mathbf{R}_{xx}$ | ensemble-averaged correlation matrix of the input vector |
| $\mathbf{r}_{dx}$ | ensemble-averaged cross-correlation vector between input and desired response |
| $\mathbf{w}_o$ | Wiener solution (optimum weight vector) |
| $\boldsymbol{\varepsilon}(n)$ | weight-error vector, $\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n)$ |
| $\mathbf{A}(n)$ | transition matrix of the Markov model |
| $\mathbf{f}(n)$ | additive noise (driving force) of the Markov model |
| $e_o(n)$ | estimation error produced by the Wiener filter |
| $\gamma,\Gamma(t)$ | damping coefficient and Langevin force per unit mass |
| $k_B,T$ | Boltzmann's constant and absolute temperature |
| $\lambda_k$ | $k$th eigenvalue of $\mathbf{R}_{xx}$ |
| $\mathbf{Q},\boldsymbol{\Lambda}$ | orthogonal eigenvector matrix and diagonal eigenvalue matrix |
| $J(n)$ | mean-square error; $J_{\min}$ is its minimum (Wiener) value |
| $\chi(\mathbf{R})$ | condition number (eigenvalue spread) of $\mathbf{R}_{xx}$ |
| $\tau$ | search-time constant of the search-then-converge schedule |

---

## 3.1 Introduction

Rosenblatt's perceptron, discussed in Chapter 1, was the first learning algorithm for solving a **linearly separable pattern-classification** problem. The **least-mean-square (LMS) algorithm**, developed by Widrow and Hoff (1960), was the first **linear adaptive-filtering** algorithm for solving problems such as prediction and communication-channel equalization. Development of the LMS algorithm was indeed inspired by the perceptron. Though different in applications, these two algorithms share a common feature: they both involve the use of a **linear combiner**, hence the designation "linear."

The amazing thing about the LMS algorithm is that it has established itself not only as the workhorse for adaptive-filtering applications, but also as the **benchmark** against which other adaptive-filtering algorithms are evaluated. The reasons behind this amazing track record are multifold:

- In terms of computational complexity, the LMS algorithm's complexity is **linear** with respect to adjustable parameters, which makes the algorithm **computationally efficient**, yet the algorithm is effective in performance.
- The algorithm is **simple** to code and therefore easy to build.
- Above all, the algorithm is **robust** with respect to external disturbances.

From an engineering perspective, these qualities are all highly desirable. It is therefore not surprising to see that the LMS algorithm has withstood the test of time.

In this chapter, we derive the LMS algorithm in its most basic form and discuss its virtues and limitations. Most importantly, the material presented herein sets the stage for the **back-propagation algorithm** to be discussed in the next chapter.

*(Haykin, pp. 91–92)*

---

## 3.2 Filtering Structure of the LMS Algorithm

Figure 3.1 shows the block diagram of an **unknown dynamic system** that is stimulated by an input vector consisting of the elements $x_1(i),x_2(i),\dots,x_M(i)$, where $i$ denotes the instant of time at which the stimulus (excitation) is applied to the system. The time index runs over $i=1,2,\dots,n$. In response to this stimulus, the system produces an output denoted by $y(i)$. Thus, the external behavior of the system is described by the data set

$$\mathcal{T}:\{\mathbf{x}(i),d(i);\ i=1,2,\dots,n,\dots\} \tag{3.1}$$

where

$$\mathbf{x}(i)=[x_1(i),x_2(i),\dots,x_M(i)]^T \tag{3.2}$$

The sample pairs composing $\mathcal{T}$ are **identically distributed** according to an unknown probability law. The dimension $M$ pertaining to the input vector $\mathbf{x}(i)$ is referred to as the **dimensionality of the input space**, or simply as the **input dimensionality**.

The stimulus vector $\mathbf{x}(i)$ can arise in one of two fundamentally different ways, one spatial and the other temporal:

- The $M$ elements of $\mathbf{x}(i)$ originate at different points in space; in this case, we speak of $\mathbf{x}(i)$ as a **snapshot** of data.
- The $M$ elements of $\mathbf{x}(i)$ represent the set of present and $(M-1)$ past values of some excitation that are **uniformly spaced in time**.

The problem we address is how to design a **multiple-input–single-output model** of the unknown dynamic system by building it around a **single linear neuron**. The neural model operates under the influence of an algorithm that **controls** necessary adjustments to the synaptic weights of the neuron, with the following points in mind:

- The algorithm starts from an **arbitrary setting** of the neuron's synaptic weights.
- Adjustments to the synaptic weights in response to statistical variations in the system's behavior are made on a **continuous basis** (i.e., time is incorporated into the constitution of the algorithm).
- Computations of adjustments to the synaptic weights are completed inside an interval that is one **sampling period** long.

The neural model just described is referred to as an **adaptive filter**. Although the description is presented in the context of a task clearly recognized as one of **system identification**, the characterization of the adaptive filter is general enough to have wide application.

Figure 3.1b shows a signal-flow graph of the adaptive filter. Its operation consists of two continuous processes:

1. **Filtering process**, which involves the computation of two signals:
   - an output, denoted by $y(i)$, that is produced in response to the $M$ elements of the stimulus vector $\mathbf{x}(i)$, namely $x_1(i),x_2(i),\dots,x_M(i)$;
   - an error signal, denoted by $e(i)$, that is obtained by comparing the output $y(i)$ with the corresponding output $d(i)$ produced by the unknown system. In effect, $d(i)$ acts as a **desired response**, or **target signal**.
2. **Adaptive process**, which involves the automatic adjustment of the synaptic weights of the neuron in accordance with the error signal $e(i)$.

![Figure 3.1 — (a) Unknown dynamic system. (b) Signal-flow graph of adaptive model for the system; the graph embodies a feedback loop set in color.](images/fig-3-1.png)

Thus, the combination of these two processes working together constitutes a **feedback loop** acting around the neuron, as shown in Fig. 3.1b.

Since the neuron is linear, the output $y(i)$ is exactly the same as the induced local field $v(i)$; that is,

$$y(i)=v(i)=\sum_{k=1}^{M}w_k(i)x_k(i) \tag{3.3}$$

where $w_1(i),w_2(i),\dots,w_M(i)$ are the $M$ synaptic weights of the neuron, measured at time $i$. In matrix form, we may express $y(i)$ as an **inner product** of the vectors $\mathbf{x}(i)$ and $\mathbf{w}(i)$ as

$$y(i)=\mathbf{x}^T(i)\mathbf{w}(i) \tag{3.4}$$

where

$$\mathbf{w}(i)=[w_1(i),w_2(i),\dots,w_M(i)]^T$$

Note that the notation for a synaptic weight has been simplified here by **not** including an additional subscript to identify the neuron, since we have only a single neuron to deal with. This practice is followed throughout the book, whenever a single neuron is involved. The neuron's output $y(i)$ is compared with the corresponding output $d(i)$ received from the unknown system at time $i$. Typically, $y(i)$ is different from $d(i)$; hence, their comparison results in the error signal

$$e(i)=d(i)-y(i) \tag{3.5}$$

The manner in which the error signal $e(i)$ is used to control the adjustments to the neuron's synaptic weights is determined by the **cost function** used to derive the adaptive-filtering algorithm of interest. This issue is closely related to that of **optimization**. It is therefore appropriate to present a review of unconstrained-optimization methods. The material is applicable not only to linear adaptive filters, but also to neural networks in general.

*(Haykin, pp. 92–94)*

---

## 3.3 Unconstrained Optimization: A Review

Consider a cost function $\mathcal{E}(\mathbf{w})$ that is a **continuously differentiable** function of some unknown weight (parameter) vector $\mathbf{w}$. The function $\mathcal{E}(\mathbf{w})$ maps the elements of $\mathbf{w}$ into real numbers. It is a measure of how to choose the weight (parameter) vector $\mathbf{w}$ of an adaptive-filtering algorithm so that it behaves in an optimum manner. We want to find an **optimal solution** $\mathbf{w}^*$ that satisfies the condition

$$\mathcal{E}(\mathbf{w}^*)\le\mathcal{E}(\mathbf{w}) \tag{3.6}$$

That is, we need to solve an **unconstrained-optimization problem**, stated as follows:

> [!important] Unconstrained-optimization problem
> **Minimize the cost function $\mathcal{E}(\mathbf{w})$ with respect to the weight vector $\mathbf{w}$.**

The necessary condition for optimality is

$$\nabla\mathcal{E}(\mathbf{w}^*)=\mathbf{0} \tag{3.7}$$

where $\nabla$ is the **gradient operator**,

$$\nabla=\left[\frac{\partial}{\partial w_1},\frac{\partial}{\partial w_2},\dots,\frac{\partial}{\partial w_M}\right]^T \tag{3.8}$$

and $\nabla\mathcal{E}(\mathbf{w})$ is the **gradient vector** of the cost function,

$$\nabla\mathcal{E}(\mathbf{w})=\left[\frac{\partial\mathcal{E}}{\partial w_1},\frac{\partial\mathcal{E}}{\partial w_2},\dots,\frac{\partial\mathcal{E}}{\partial w_M}\right]^T \tag{3.9}$$

(Differentiation with respect to a vector is discussed in Note 1 at the end of this chapter.)

A class of unconstrained-optimization algorithms that is particularly well suited for the design of adaptive filters is based on the idea of **local iterative descent**:

> [!note] Local iterative descent
> Starting with an initial guess denoted by $\mathbf{w}(0)$, generate a sequence of weight vectors $\mathbf{w}(1),\mathbf{w}(2),\dots$, such that the cost function $\mathcal{E}(\mathbf{w})$ is reduced at each iteration of the algorithm, as shown by
> $$\mathcal{E}(\mathbf{w}(n+1))<\mathcal{E}(\mathbf{w}(n)) \tag{3.10}$$
> where $\mathbf{w}(n)$ is the old value of the weight vector and $\mathbf{w}(n+1)$ is its updated value.

We hope that the algorithm will eventually converge onto the optimal solution $\mathbf{w}^*$. We say "hope" because there is a distinct possibility that the algorithm will diverge (i.e., become unstable) unless special precautions are taken.

In this section, we describe three unconstrained-optimization methods that rely on the idea of iterative descent in one form or another (Bertsekas, 1995).

### Method of Steepest Descent

In the method of steepest descent, the successive adjustments applied to the weight vector $\mathbf{w}$ are in the direction of **steepest descent**, that is, in a direction opposite to the gradient vector $\nabla\mathcal{E}(\mathbf{w})$. For convenience of presentation, we write

$$\mathbf{g}=\nabla\mathcal{E}(\mathbf{w}) \tag{3.11}$$

Accordingly, the steepest-descent algorithm is formally described by

$$\mathbf{w}(n+1)=\mathbf{w}(n)-\eta\mathbf{g}(n) \tag{3.12}$$

where $\eta$ is a positive constant called the **stepsize**, or **learning-rate parameter**, and $\mathbf{g}(n)$ is the gradient vector evaluated at the point $\mathbf{w}(n)$. In going from iteration $n$ to $n+1$, the algorithm applies the **correction**

$$\begin{aligned}
\Delta\mathbf{w}(n)&=\mathbf{w}(n+1)-\mathbf{w}(n)\\
&=-\eta\mathbf{g}(n)
\end{aligned} \tag{3.13}$$

Equation (3.13) is in fact a formal statement of the **error-correction rule** described in the introductory chapter.

To show that the formulation of the steepest-descent algorithm satisfies the condition of Eq. (3.10) for iterative descent, we use a **first-order Taylor series expansion** around $\mathbf{w}(n)$ to approximate $\mathcal{E}(\mathbf{w}(n+1))$ as

$$\mathcal{E}(\mathbf{w}(n+1))\approx\mathcal{E}(\mathbf{w}(n))+\mathbf{g}^T(n)\Delta\mathbf{w}(n)$$

the use of which is justified for small $\eta$. Substituting Eq. (3.13) into this approximate relation yields

$$\begin{aligned}
\mathcal{E}(\mathbf{w}(n+1))&\approx\mathcal{E}(\mathbf{w}(n))-\eta\mathbf{g}^T(n)\mathbf{g}(n)\\
&=\mathcal{E}(\mathbf{w}(n))-\eta\|\mathbf{g}(n)\|^2
\end{aligned}$$

which shows that, for a positive learning-rate parameter $\eta$, the cost function is decreased as the algorithm progresses from one iteration to the next. The reasoning presented here is approximate in that this end result is true only for **small enough learning rates**.

The method of steepest descent converges to the optimal solution $\mathbf{w}^*$ **slowly**. Moreover, the learning-rate parameter $\eta$ has a profound influence on its convergence behavior:

- When $\eta$ is small, the transient response of the algorithm is **overdamped**, in that the trajectory traced by $\mathbf{w}(n)$ follows a smooth path in the $\mathcal{W}$-plane, as illustrated in Fig. 3.2a.
- When $\eta$ is large, the transient response of the algorithm is **underdamped**, in that the trajectory of $\mathbf{w}(n)$ follows a zigzagging (oscillatory) path, as illustrated in Fig. 3.2b.
- When $\eta$ exceeds a certain critical value, the algorithm becomes **unstable** (i.e., it diverges).

![Figure 3.2 — Trajectory of the method of steepest descent in a two-dimensional space for two different values of learning-rate parameter: (a) small $\eta$, (b) large $\eta$. The coordinates $w_1$ and $w_2$ are elements of the weight vector $\mathbf{w}$; they both lie in the $\mathcal{W}$-plane.](images/fig-3-2.png)

### Newton's Method

For a more elaborate optimization technique, we may look to **Newton's method**, the basic idea of which is to minimize the **quadratic approximation** of the cost function $\mathcal{E}(\mathbf{w})$ around the current point $\mathbf{w}(n)$; this minimization is performed at each iteration of the algorithm. Specifically, using a **second-order Taylor series expansion** of the cost function around the point $\mathbf{w}(n)$, we may write

$$\begin{aligned}
\Delta\mathcal{E}(\mathbf{w}(n))&=\mathcal{E}(\mathbf{w}(n+1))-\mathcal{E}(\mathbf{w}(n))\\
&\approx\mathbf{g}^T(n)\Delta\mathbf{w}(n)+\frac{1}{2}\Delta\mathbf{w}^T(n)\mathbf{H}(n)\Delta\mathbf{w}(n)
\end{aligned} \tag{3.14}$$

As before, $\mathbf{g}(n)$ is the $M$-by-$1$ gradient vector of the cost function $\mathcal{E}(\mathbf{w})$ evaluated at the point $\mathbf{w}(n)$. The matrix $\mathbf{H}(n)$ is the $M$-by-$M$ **Hessian** of $\mathcal{E}(\mathbf{w})$, also evaluated at $\mathbf{w}(n)$. The Hessian of $\mathcal{E}(\mathbf{w})$ is defined by

$$\mathbf{H}=\nabla^2\mathcal{E}(\mathbf{w})
=\begin{bmatrix}
\dfrac{\partial^2\mathcal{E}}{\partial w_1^2} & \dfrac{\partial^2\mathcal{E}}{\partial w_1\partial w_2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_1\partial w_M}\\[2mm]
\dfrac{\partial^2\mathcal{E}}{\partial w_2\partial w_1} & \dfrac{\partial^2\mathcal{E}}{\partial w_2^2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_2\partial w_M}\\[2mm]
\vdots & \vdots & & \vdots\\[2mm]
\dfrac{\partial^2\mathcal{E}}{\partial w_M\partial w_1} & \dfrac{\partial^2\mathcal{E}}{\partial w_M\partial w_2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_M^2}
\end{bmatrix} \tag{3.15}$$

Equation (3.15) requires the cost function $\mathcal{E}(\mathbf{w})$ to be **twice continuously differentiable** with respect to the elements of $\mathbf{w}$. Differentiating Eq. (3.14) with respect to $\Delta\mathbf{w}$, we minimize the resulting change $\Delta\mathcal{E}(\mathbf{w})$ when

$$\mathbf{g}(n)+\mathbf{H}(n)\Delta\mathbf{w}(n)=\mathbf{0}$$

Solving this equation for $\Delta\mathbf{w}(n)$ yields

$$\Delta\mathbf{w}(n)=-\mathbf{H}^{-1}(n)\mathbf{g}(n)$$

That is,

$$\begin{aligned}
\mathbf{w}(n+1)&=\mathbf{w}(n)+\Delta\mathbf{w}(n)\\
&=\mathbf{w}(n)-\mathbf{H}^{-1}(n)\mathbf{g}(n)
\end{aligned} \tag{3.16}$$

where $\mathbf{H}^{-1}(n)$ is the inverse of the Hessian of $\mathcal{E}(\mathbf{w})$.

Generally speaking, Newton's method converges **quickly asymptotically** and does **not** exhibit the zigzagging behavior that sometimes characterizes the method of steepest descent. However, for Newton's method to work, the Hessian $\mathbf{H}(n)$ has to be a **positive definite matrix** for all $n$. Unfortunately, in general, there is no guarantee that $\mathbf{H}(n)$ is positive definite at every iteration of the algorithm. If the Hessian $\mathbf{H}(n)$ is not positive definite, modification of Newton's method is necessary (Powell, 1987; Bertsekas, 1995). In any event, a major limitation of Newton's method is its **computational complexity**.

### Gauss–Newton Method

To deal with the computational complexity of Newton's method without seriously compromising its convergence behavior, we may use the **Gauss–Newton method**. To apply this method, we adopt a cost function that is expressed as the **sum of error squares**. Let

$$\mathcal{E}(\mathbf{w})=\frac{1}{2}\sum_{i=1}^{n}e^2(i) \tag{3.17}$$

where the scaling factor $\frac{1}{2}$ is included to simplify matters in subsequent analysis. All the error terms in this formula are calculated on the basis of a weight vector $\mathbf{w}$ that is **fixed** over the entire observation interval $1\le i\le n$.

The error signal $e(i)$ is a function of the adjustable weight vector $\mathbf{w}$. Given an operating point $\mathbf{w}(n)$, we **linearize** the dependence of $e(i)$ on $\mathbf{w}$ by introducing the new term

$$e'(i,\mathbf{w})=e(i)+\left[\frac{\partial e(i)}{\partial\mathbf{w}}\right]^T_{\mathbf{w}=\mathbf{w}(n)}\times(\mathbf{w}-\mathbf{w}(n)),\qquad i=1,2,\dots,n$$

Equivalently, by using matrix notation, we may write

$$\mathbf{e}'(n,\mathbf{w})=\mathbf{e}(n)+\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n)) \tag{3.18}$$

where $\mathbf{e}(n)$ is the **error vector**

$$\mathbf{e}(n)=[e(1),e(2),\dots,e(n)]^T$$

and $\mathbf{J}(n)$ is the $n$-by-$M$ **Jacobian** of $\mathbf{e}(n)$:

$$\mathbf{J}(n)=
\left.\begin{bmatrix}
\dfrac{\partial e(1)}{\partial w_1} & \dfrac{\partial e(1)}{\partial w_2} & \cdots & \dfrac{\partial e(1)}{\partial w_M}\\[2mm]
\dfrac{\partial e(2)}{\partial w_1} & \dfrac{\partial e(2)}{\partial w_2} & \cdots & \dfrac{\partial e(2)}{\partial w_M}\\[2mm]
\vdots & \vdots & & \vdots\\[2mm]
\dfrac{\partial e(n)}{\partial w_1} & \dfrac{\partial e(n)}{\partial w_2} & \cdots & \dfrac{\partial e(n)}{\partial w_M}
\end{bmatrix}\right|_{\mathbf{w}=\mathbf{w}(n)} \tag{3.19}$$

The Jacobian $\mathbf{J}(n)$ is the **transpose** of the $M$-by-$n$ gradient matrix $\nabla\mathbf{e}(n)$, where

$$\nabla\mathbf{e}(n)=[\nabla e(1),\nabla e(2),\dots,\nabla e(n)]$$

The updated weight vector $\mathbf{w}(n+1)$ is now defined by

$$\mathbf{w}(n+1)=\arg\min_{\mathbf{w}}\left\{\frac{1}{2}\|\mathbf{e}'(n,\mathbf{w})\|^2\right\} \tag{3.20}$$

Using Eq. (3.18) to evaluate the squared Euclidean norm of $\mathbf{e}'(n,\mathbf{w})$, we get

$$\begin{aligned}
\frac{1}{2}\|\mathbf{e}'(n,\mathbf{w})\|^2={}&\frac{1}{2}\|\mathbf{e}(n)\|^2+\mathbf{e}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))\\
&+\frac{1}{2}(\mathbf{w}-\mathbf{w}(n))^T\mathbf{J}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))
\end{aligned}$$

Hence, differentiating this expression with respect to $\mathbf{w}$ and setting the result equal to zero, we obtain

$$\mathbf{J}^T(n)\mathbf{e}(n)+\mathbf{J}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))=\mathbf{0}$$

Solving this equation for $\mathbf{w}$, we may thus write, in light of Eq. (3.20),

$$\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T(n)\mathbf{J}(n))^{-1}\mathbf{J}^T(n)\mathbf{e}(n) \tag{3.21}$$

which describes the **pure form** of the Gauss–Newton method.

Unlike Newton's method, which requires knowledge of the Hessian of the cost function $\mathcal{E}(n)$, the Gauss–Newton method requires only the **Jacobian** of the error vector $\mathbf{e}(n)$. However, for the Gauss–Newton iteration to be computable, the matrix product $\mathbf{J}^T(n)\mathbf{J}(n)$ must be **nonsingular**.

With regard to the latter point, we recognize that $\mathbf{J}^T(n)\mathbf{J}(n)$ is always **nonnegative definite**. To ensure that it is nonsingular, the Jacobian $\mathbf{J}(n)$ must have row **rank** $n$; that is, the $n$ rows of $\mathbf{J}(n)$ in Eq. (3.19) must be linearly independent. Unfortunately, there is no guarantee that this condition will always hold. To guard against the possibility that $\mathbf{J}(n)$ is rank deficient, the customary practice is to add the diagonal matrix $\delta\mathbf{I}$ to the matrix $\mathbf{J}^T(n)\mathbf{J}(n)$, where $\mathbf{I}$ is the identity matrix. The parameter $\delta$ is a small positive constant chosen to ensure that

$$\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I}\ \text{is positive definite for all }n$$

On this basis, the Gauss–Newton method is implemented in the slightly modified form

$$\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I})^{-1}\mathbf{J}^T(n)\mathbf{e}(n) \tag{3.22}$$

The effect of the added term $\delta\mathbf{I}$ is progressively reduced as the number of iterations, $n$, is increased. Note also that the recursive equation (3.22) is the solution of the **modified cost function**

$$\mathcal{E}(\mathbf{w})=\frac{1}{2}\left\{\sum_{i=1}^{n}e^2(i)+\delta\|\mathbf{w}-\mathbf{w}(n)\|^2\right\} \tag{3.23}$$

where $\mathbf{w}(n)$ is the **current value** of the weight vector $\mathbf{w}(i)$.

In the literature on signal processing, the addition of the term $\delta\mathbf{I}$ in Eq. (3.22) is referred to as **diagonal loading**. The addition of this term is accounted for by expanding the cost function $\mathcal{E}(\mathbf{w})$ in the manner described in Eq. (3.23), where we now have two terms (ignoring the scaling factor $\frac{1}{2}$):

- The first term, $\sum_{i=1}^{n}e^2(i)$, is the standard **sum of squared errors**, which depends on the training data.
- The second term contains the squared Euclidean norm, $\|\mathbf{w}-\mathbf{w}(n)\|^2$, which depends on the filter structure. In effect, this term acts as a **stabilizer**.

The scaling factor $\delta$ is commonly referred to as a **regularization parameter**, and the resulting modification of the cost function is correspondingly referred to as **structural regularization**. The issue of regularization is discussed in great detail in Chapter 7.

*(Haykin, pp. 95–100)*

---

## 3.4 The Wiener Filter

The ordinary least-squares estimator was discussed in Chapter 2, where the traditional approach to minimization was used to find the least-squares solution from an observation model of the environment. To conform to the terminology adopted in this chapter, we will refer to it as the **least-squares filter**. Moreover, we will rederive the formula for this filter by using the Gauss–Newton method.

To proceed then, we use Eqs. (3.3) and (3.4) to define the **error vector** as

$$\begin{aligned}
\mathbf{e}(n)&=\mathbf{d}(n)-[\mathbf{x}(1),\mathbf{x}(2),\dots,\mathbf{x}(n)]^T\mathbf{w}(n)\\
&=\mathbf{d}(n)-\mathbf{X}(n)\mathbf{w}(n)
\end{aligned} \tag{3.24}$$

where $\mathbf{d}(n)$ is the $n$-by-$1$ **desired response vector**,

$$\mathbf{d}(n)=[d(1),d(2),\dots,d(n)]^T$$

and $\mathbf{X}(n)$ is the $n$-by-$M$ **data matrix**,

$$\mathbf{X}(n)=[\mathbf{x}(1),\mathbf{x}(2),\dots,\mathbf{x}(n)]^T$$

Differentiating the error vector $\mathbf{e}(n)$ with respect to $\mathbf{w}(n)$ yields the gradient matrix

$$\nabla\mathbf{e}(n)=-\mathbf{X}^T(n)$$

Correspondingly, the **Jacobian** of $\mathbf{e}(n)$ is

$$\mathbf{J}(n)=-\mathbf{X}(n) \tag{3.25}$$

Since the error equation (3.18) is already **linear** in the weight vector $\mathbf{w}(n)$, the Gauss–Newton method converges in a **single iteration**, as shown here. Substituting Eqs. (3.24) and (3.25) into (3.21) yields

$$\begin{aligned}
\mathbf{w}(n+1)&=\mathbf{w}(n)+(\mathbf{X}^T(n)\mathbf{X}(n))^{-1}\mathbf{X}^T(n)(\mathbf{d}(n)-\mathbf{X}(n)\mathbf{w}(n))\\
&=(\mathbf{X}^T(n)\mathbf{X}(n))^{-1}\mathbf{X}^T(n)\mathbf{d}(n)
\end{aligned} \tag{3.26}$$

The term $(\mathbf{X}^T(n)\mathbf{X}(n))^{-1}\mathbf{X}^T(n)$ is called the **pseudoinverse** of the data matrix $\mathbf{X}(n)$; that is,

$$\mathbf{X}^+(n)=(\mathbf{X}^T(n)\mathbf{X}(n))^{-1}\mathbf{X}^T(n) \tag{3.27}$$

Hence, we may rewrite Eq. (3.26) in the compact form

$$\mathbf{w}(n+1)=\mathbf{X}^+(n)\mathbf{d}(n) \tag{3.28}$$

This formula represents a convenient way of stating the following:

> [!important] Least-squares solution
> The weight vector $\mathbf{w}(n+1)$ solves the linear least-squares problem, defined over an observation interval of duration $n$, as the product of two terms: the pseudoinverse $\mathbf{X}^+(n)$ and the desired response vector $\mathbf{d}(n)$.

### Wiener Filter: Limiting Form of the Least-Squares Filter for an Ergodic Environment

Let $\mathbf{w}_o$ denote the **limiting form** of the least-squares filter as the number of observations, $n$, is allowed to approach infinity. We may then use Eq. (3.26) to write

$$\begin{aligned}
\mathbf{w}_o&=\lim_{n\to\infty}\mathbf{w}(n+1)\\
&=\lim_{n\to\infty}(\mathbf{X}^T(n)\mathbf{X}(n))^{-1}\mathbf{X}^T(n)\mathbf{d}(n)\\
&=\lim_{n\to\infty}\left(\frac{1}{n}\mathbf{X}^T(n)\mathbf{X}(n)\right)^{-1}\times\lim_{n\to\infty}\frac{1}{n}\mathbf{X}^T(n)\mathbf{d}(n)
\end{aligned} \tag{3.29}$$

Suppose now the input vector $\mathbf{x}(i)$ and the corresponding desired response $d(i)$ are drawn from a **jointly ergodic environment** that is also **stationary**. We may then substitute **time averages** for **ensemble averages**. By definition, the ensemble-averaged form of the **correlation matrix** of the input vector $\mathbf{x}(i)$ is

$$\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(i)\mathbf{x}^T(i)] \tag{3.30}$$

and, correspondingly, the ensemble-averaged form of the **cross-correlation vector** between the input vector $\mathbf{x}(i)$ and the desired response vector $d(i)$ is

$$\mathbf{r}_{dx}=\mathbb{E}[\mathbf{x}(i)d(i)] \tag{3.31}$$

where $\mathbb{E}$ is the **expectation operator**. Therefore, under the ergodicity assumption, we may now write

$$\mathbf{R}_{xx}=\lim_{n\to\infty}\frac{1}{n}\mathbf{X}(n)\mathbf{X}^T(n)$$

and

$$\mathbf{r}_{dx}=\lim_{n\to\infty}\mathbf{X}^T(n)\mathbf{d}(n)$$

Accordingly, we may recast Eq. (3.29) in terms of ensemble-averaged correlation parameters as

$$\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx} \tag{3.32}$$

where $\mathbf{R}_{xx}^{-1}$ is the inverse of the correlation matrix $\mathbf{R}_{xx}$. The formula of Eq. (3.32) is the **ensemble-averaged version** of the least-squares solution defined in Eq. (2.32).

The weight vector $\mathbf{w}_o$ is called the **Wiener solution** to the optimum linear filtering problem (Widrow and Stearns, 1985; Haykin, 2002). Accordingly, we may make the statement:

> [!important] Wiener filter
> For an ergodic process, the least-squares filter asymptotically approaches the Wiener filter as the number of observations approaches infinity.

Designing the Wiener filter requires knowledge of the **second-order statistics**: the correlation matrix $\mathbf{R}_{xx}$ of the input vector $\mathbf{x}(n)$, and the cross-correlation vector $\mathbf{r}_{dx}$ between $\mathbf{x}(n)$ and the desired response $d(n)$. However, this information is **not available** when the environment in which the filter operates is unknown. We may deal with such an environment by using a **linear adaptive filter**, adaptive in the sense that the filter is able to adjust its free parameters in response to statistical variations in the environment. A highly popular algorithm for doing this kind of adjustment on a continuing-time basis is the **least-mean-square algorithm**, discussed next.

*(Haykin, pp. 100–102)*

---

## 3.5 The Least-Mean-Square Algorithm

The **least-mean-square (LMS) algorithm** is configured to minimize the **instantaneous value** of the cost function,

$$\mathcal{E}(\hat{\mathbf{w}})=\frac{1}{2}e^2(n) \tag{3.33}$$

where $e(n)$ is the error signal measured at time $n$. Differentiating $\mathcal{E}(\hat{\mathbf{w}})$ with respect to the weight vector $\hat{\mathbf{w}}$ yields

$$\frac{\partial\mathcal{E}(\hat{\mathbf{w}})}{\partial\hat{\mathbf{w}}}=e(n)\frac{\partial e(n)}{\partial\hat{\mathbf{w}}} \tag{3.34}$$

As with the least-squares filter, the LMS algorithm operates with a **linear neuron**, so we may express the error signal as

$$e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n) \tag{3.35}$$

Hence,

$$\frac{\partial e(n)}{\partial\hat{\mathbf{w}}(n)}=-\mathbf{x}(n)$$

and

$$\frac{\partial\mathcal{E}(\hat{\mathbf{w}})}{\partial\hat{\mathbf{w}}(n)}=-\mathbf{x}(n)e(n)$$

Using this latter result as the **instantaneous estimate** of the gradient vector, we may write

$$\hat{\mathbf{g}}(n)=-\mathbf{x}(n)e(n) \tag{3.36}$$

Finally, using Eq. (3.36) for the gradient vector in Eq. (3.12) for the method of steepest descent, we may formulate the LMS algorithm as follows:

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n) \tag{3.37}$$

It is also noteworthy that the **inverse of the learning-rate parameter** $\eta$ acts as a measure of the **memory** of the LMS algorithm: The smaller we make $\eta$, the longer the memory span over which the LMS algorithm remembers past data will be. Consequently, when $\eta$ is small, the LMS algorithm performs accurately, but the convergence rate of the algorithm is slow.

In deriving Eq. (3.37), we have used $\hat{\mathbf{w}}(n)$ in place of $\mathbf{w}(n)$ to emphasize the fact that the LMS algorithm produces an **instantaneous estimate** of the weight vector that would result from the use of the method of steepest descent. As a consequence, in using the LMS algorithm we sacrifice a distinctive feature of the steepest-descent algorithm. In the steepest-descent algorithm, the weight vector $\mathbf{w}(n)$ follows a **well-defined trajectory** in the weight space $\mathcal{W}$ for a prescribed $\eta$. In contrast, in the LMS algorithm, the weight vector $\hat{\mathbf{w}}(n)$ traces a **random trajectory**. For this reason, the LMS algorithm is sometimes referred to as a **"stochastic gradient algorithm."** As the number of iterations in the LMS algorithm approaches infinity, $\hat{\mathbf{w}}(n)$ performs a **random walk** (Brownian motion) about the Wiener solution $\mathbf{w}_o$. The important point to note, however, is the fact that, unlike the method of steepest descent, the LMS algorithm does **not** require knowledge of the statistics of the environment. This feature of the LMS algorithm is important from a practical perspective.

A summary of the LMS algorithm, based on Eqs. (3.35) and (3.37), is presented in Table 3.1, which clearly illustrates the simplicity of the algorithm. As indicated in this table, **initialization** of the algorithm is done by simply setting the value of the weight vector $\hat{\mathbf{w}}(0)=\mathbf{0}$.

> [!note] Table 3.1 — Summary of the LMS Algorithm
> **Training sample:**
> Input signal vector $=\mathbf{x}(n)$
> Desired response $=d(n)$
>
> **User-selected parameter:** $\eta$
>
> **Initialization:** Set $\hat{\mathbf{w}}(0)=\mathbf{0}$.
>
> **Computation:** For $n=1,2,\dots$, compute
> $$e(n)=d(n)-\hat{\mathbf{w}}^T(n)\mathbf{x}(n)$$
> $$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$$

### Signal-Flow Graph Representation of the LMS Algorithm

By combining Eqs. (3.35) and (3.37), we may express the evolution of the weight vector in the LMS algorithm as

$$\begin{aligned}
\hat{\mathbf{w}}(n+1)&=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)[d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)]\\
&=[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)]\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)d(n)
\end{aligned} \tag{3.38}$$

where $\mathbf{I}$ is the identity matrix. In using the LMS algorithm, we recognize that

$$\hat{\mathbf{w}}(n)=z^{-1}[\hat{\mathbf{w}}(n+1)] \tag{3.39}$$

where $z^{-1}$ is the **unit-time delay operator**, implying storage. Using Eqs. (3.38) and (3.39), we may thus represent the LMS algorithm by the signal-flow graph depicted in Fig. 3.3. This signal-flow graph reveals that the LMS algorithm is an example of a **stochastic feedback system**. The presence of feedback has a profound impact on the convergence behavior of the LMS algorithm.

![Figure 3.3 — Signal-flow graph representation of the LMS algorithm. The graph embodies feedback depicted in color.](images/fig-3-3.png)

*(Haykin, pp. 102–104)*

---

## 3.6 Markov Model Portraying the Deviation of the LMS Algorithm from the Wiener Filter

To perform a statistical analysis of the LMS algorithm, we find it more convenient to work with the **weight-error vector**, defined by

$$\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n) \tag{3.40}$$

where $\mathbf{w}_o$ is the optimum Wiener solution defined by Eq. (3.32) and $\hat{\mathbf{w}}(n)$ is the corresponding estimate of the weight vector computed by the LMS algorithm. Thus, in terms of $\boldsymbol{\varepsilon}(n)$, assuming the role of a **state**, we may rewrite Eq. (3.38) in the compact form

$$\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n) \tag{3.41}$$

Here, we have

$$\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n) \tag{3.42}$$

where $\mathbf{I}$ is the identity matrix. The additive noise term in the right-hand side of Eq. (3.41) is defined by

$$\mathbf{f}(n)=-\eta\mathbf{x}(n)e_o(n) \tag{3.43}$$

where

$$e_o(n)=d(n)-\mathbf{w}_o^T\mathbf{x}(n) \tag{3.44}$$

is the **estimation error** produced by the Wiener filter.

Equation (3.41) represents a **Markov model** of the LMS algorithm, with the model being characterized as follows:

- The **updated state** of the model, denoted by the vector $\boldsymbol{\varepsilon}(n+1)$, depends on the old state $\boldsymbol{\varepsilon}(n)$, with the dependence itself being defined by the **transition matrix** $\mathbf{A}(n)$.
- Evolution of the state over time $n$ is perturbed by the intrinsically generated **noise** $\mathbf{f}(n)$, which acts as a "**driving force**."

Figure 3.4 shows a vector-valued signal-flow graph representation of this model. The branch labeled $z^{-1}\mathbf{I}$ represents the **memory** of the model, with $z^{-1}$ acting as the **unit-time delay operator**, as shown by

$$z^{-1}[\boldsymbol{\varepsilon}(n+1)]=\boldsymbol{\varepsilon}(n) \tag{3.45}$$

This figure highlights the presence of **feedback** in the LMS algorithm in a more compact manner than that in Fig. 3.3.

![Figure 3.4 — Signal-flow graph representation of the Markov model described in Eq. (3.41); the graph embodies feedback depicted in color.](images/fig-3-4.png)

The signal-flow graph of Fig. 3.4 and the accompanying equations provide the framework for the **convergence analysis** of the LMS algorithm under the assumption of a **small learning-rate parameter** $\eta$. However, before proceeding with this analysis, we will digress briefly to present two building blocks with that goal in mind: the **Langevin equation**, presented in Section 3.7, followed by **Kushner's direct-averaging method**, presented in Section 3.8. With those two building blocks in hand, we will then go on to study convergence analysis of the LMS algorithm in Section 3.9.

*(Haykin, pp. 104–105)*

---

## 3.7 The Langevin Equation: Characterization of Brownian Motion

Restating the remarks made towards the end of Section 3.5 in more precise terms insofar as stability or convergence is concerned, we may say that the LMS algorithm (for small enough $\eta$) **never attains a perfectly stable or convergent condition**. Rather, after a large number of iterations, $n$, the algorithm approaches a **"pseudo-equilibrium"** condition, which, in qualitative terms, is described by the algorithm executing **Brownian motion** around the Wiener solution. This kind of stochastic behavior is explained nicely by the **Langevin equation of nonequilibrium thermodynamics**. So, we will make a brief digression to introduce this important equation.

Let $v(t)$ denote the **velocity** of a macroscopic particle of mass $m$ immersed in a viscous fluid. It is assumed that the particle is small enough for its velocity due to thermal fluctuations deemed to be significant. Then, from the **equipartition law of thermodynamics**, the mean energy of the particle is given by

$$\frac{1}{2}\mathbb{E}[v^2(t)]=\frac{1}{2}k_BT\qquad\text{for all continuous time }t \tag{3.46}$$

where $k_B$ is **Boltzmann's constant** and $T$ is the **absolute temperature**. The total force exerted on the particle by the molecules in the viscous fluid is made up of two components:

- **(i)** a continuous **damping force** equal to $-\alpha v(t)$ in accordance with **Stoke's law**, where $\alpha$ is the coefficient of friction;
- **(ii)** a **fluctuating force** $F_f(t)$, whose properties are specified on the average.

The equation of motion of the particle in the absence of an external force is therefore given by

$$m\frac{dv}{dt}=-\alpha v(t)+F_f(t)$$

Dividing both sides of this equation by $m$, we get

$$\frac{dv}{dt}=-\gamma v(t)+\Gamma(t) \tag{3.47}$$

where

$$\gamma=\frac{\alpha}{m} \tag{3.48}$$

and

$$\Gamma(t)=\frac{F_f(t)}{m} \tag{3.49}$$

The term $\Gamma(t)$ is the **fluctuating force per unit mass**; it is a **stochastic force** because it depends on the positions of the incredibly large number of atoms constituting the particle, which are in a state of constant and irregular motion. Equation (3.47) is called the **Langevin equation**, and $\Gamma(t)$ is called the **Langevin force**. The Langevin equation, which describes the motion of the particle in the viscous fluid at all times (if its initial conditions are specified), was the first mathematical equation describing **nonequilibrium thermodynamics**.

*(Haykin, pp. 106–107)*

---

## 3.8 Kushner's Direct-Averaging Method

The Markov model of Eq. (3.41) is a **nonlinear stochastic difference equation**. This equation is **nonlinear** because the transition matrix $\mathbf{A}(n)$ depends on the outer product $\mathbf{x}(n)\mathbf{x}^T(n)$ of the input vector $\mathbf{x}(n)$. Hence, the dependence of the weight-error vector $\boldsymbol{\varepsilon}(n+1)$ on $\mathbf{x}(n)$ violates the principle of superposition, which is a requirement for linearity. Moreover, the equation is **stochastic** because the training sample $\{\mathbf{x}(n),d(n)\}$ is drawn from a stochastic environment. Given these two realities, we find that a rigorous statistical analysis of the LMS algorithm is indeed a very difficult task.

However, under certain conditions, the statistical analysis of the LMS algorithm can be simplified significantly by applying **Kushner's direct-averaging method** to the model of Eq. (3.41). For a formal statement of this method, we write the following (Kushner, 1984):

> [!important] Kushner's direct-averaging method
> Consider a stochastic learning system described by the Markov model
> $$\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n)$$
> where, for some input vector $\mathbf{x}(n)$, we have
> $$\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$$
> and the additive noise $\mathbf{f}(n)$ is linearly scaled by the learning-rate parameter $\eta$. Provided that
> - the learning-rate parameter $\eta$ is sufficiently small, and
> - the additive noise $\mathbf{f}(n)$ is essentially independent of the state $\boldsymbol{\varepsilon}(n)$,
>
> the state evolution of a modified Markov model described by the two equations
> $$\boldsymbol{\varepsilon}_0(n+1)=\bar{\mathbf{A}}(n)\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n) \tag{3.50}$$
> $$\bar{\mathbf{A}}(n)=\mathbf{I}-\eta\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)] \tag{3.51}$$
> is practically the same as that of the original Markov model for all $n$.

The **deterministic matrix** $\bar{\mathbf{A}}(n)$ of Eq. (3.51) is the transition matrix of the modified Markov model. Note also that we have used the symbol $\boldsymbol{\varepsilon}_0(n)$ for the state of the modified Markov model to emphasize the fact that the evolution of this model over time is identically equal to that of the original Markov model **only** for the limiting case of a vanishingly small learning-rate parameter $\eta$.

A proof of the statement embodying Eqs. (3.50) and (3.51) is addressed in Problem 3.7, assuming **ergodicity** (i.e., substituting time averages for ensemble averages). For the discussion presented herein, it suffices to say the following:

1. As mentioned previously, when the learning-rate parameter $\eta$ is small, the LMS algorithm has a **long memory**. Hence, the evolution of the updated state $\boldsymbol{\varepsilon}_0(n+1)$ can be traced in time, step by step, all the way back to the initial condition $\boldsymbol{\varepsilon}(0)$.
2. When $\eta$ is small, we are justified in ignoring all **second- and higher-order terms** in $\eta$ in the series expansion of $\boldsymbol{\varepsilon}_0(n+1)$.
3. Finally, the statement embodied in Eqs. (3.50) and (3.51) is obtained by invoking **ergodicity**, whereby ensemble averages are substituted for time averages.

*(Haykin, pp. 107–108)*

---

## 3.9 Statistical LMS Learning Theory for Small Learning-Rate Parameter

Now that we are equipped with Kushner's direct-averaging method, the stage is set for a principled statistical analysis of the LMS algorithm by making **three justifiable assumptions**:

### Assumption I: The learning-rate parameter $\eta$ is small

By making this assumption, we justify the application of **Kushner's direct-averaging method**—hence the adoption of the modified Markov model of Eqs. (3.50) and (3.51) as the basis for the statistical analysis of the LMS algorithm.

From a practical perspective, the choice of small $\eta$ also makes sense. In particular, the LMS algorithm exhibits its **most robust behavior** with respect to external disturbances when $\eta$ is small; the issue of robustness is discussed in Section 3.12.

### Assumption II: The estimation error $e_o(n)$ produced by the Wiener filter is white

This assumption is satisfied if the generation of the desired response is described by the **linear regression model**

$$d(n)=\mathbf{w}_o^T\mathbf{x}(n)+e_o(n) \tag{3.52}$$

Equation (3.52) is simply a rewrite of Eq. (3.44), which, in effect, implies that the weight vector of the Wiener filter is matched to the weight vector of the regression model describing the stochastic environment of interest.

### Assumption III: The input vector $\mathbf{x}(n)$ and the desired response $d(n)$ are jointly Gaussian

Stochastic processes produced by physical phenomena are frequently mechanized such that a **Gaussian model** is appropriate—hence the justification for the third assumption.

No further assumptions are needed for the statistical analysis of the LMS algorithm (Haykin, 2002, 2006). In what follows, we present a condensed version of that analysis.

### Natural Modes of the LMS Algorithm

Let $\mathbf{R}_{xx}$ denote the ensemble-averaged correlation matrix of the input vector $\mathbf{x}(n)$, drawn from a stationary process; that is,

$$\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)] \tag{3.53}$$

Correspondingly, we may express the **averaged transition matrix** in Eq. (3.51) pertaining to the modified Markov model as

$$\begin{aligned}
\bar{\mathbf{A}}&=\mathbb{E}[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)]\\
&=[\mathbf{I}-\eta\mathbf{R}_{xx}]
\end{aligned} \tag{3.54}$$

We may therefore expand Eq. (3.50) into the form

$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n) \tag{3.55}$$

where $\mathbf{f}_0(n)$ is the addition noise. Henceforth, Eq. (3.55) is the equation on which the statistical analysis of the LMS algorithm is based.

Applying the **orthogonality transformation** of matrix theory to the correlation matrix $\mathbf{R}_{xx}$, we write

$$\mathbf{Q}^T\mathbf{R}_{xx}\mathbf{Q}=\boldsymbol{\Lambda} \tag{3.56}$$

where $\mathbf{Q}$ is an **orthogonal matrix** whose columns are the **eigenvectors** of $\mathbf{R}_{xx}$, and $\boldsymbol{\Lambda}$ is a diagonal matrix whose elements are the associated **eigenvalues**. Extending the application of this transformation to the difference equation Eq. (3.55) yields the corresponding **system of decoupled first-order equations** (Haykin, 2002, 2006)

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n),\qquad k=1,2,\dots,M \tag{3.57}$$

where $M$ is the dimensionality of the weight vector $\hat{\mathbf{w}}(n)$. Moreover, $v_k(n)$ is the $k$th element of the **transformed weight-error vector**

$$\mathbf{v}(n)=\mathbf{Q}^T\boldsymbol{\varepsilon}_0(n) \tag{3.58}$$

and, correspondingly, $\phi_k(n)$ is the $k$th element of the **transformed noise vector**

$$\boldsymbol{\phi}(n)=\mathbf{Q}^T\mathbf{f}_0(n) \tag{3.59}$$

More specifically, $\phi_k(n)$ is the sample function of a **white-noise process** of zero mean and variance $\eta^2J_{\min}\lambda_k$, where $J_{\min}$ is the minimum mean-square error produced by the Wiener filter. In effect, the variance of the zero-mean driving force for the $k$th difference equation Eq. (3.57) is proportional to the $k$th eigenvalue of the correlation matrix $\mathbf{R}_{xx}$, namely, $\lambda_k$.

Define the difference

$$\Delta v_k(n)=v_k(n+1)-v_k(n)\qquad\text{for }k=1,2,\dots,M \tag{3.60}$$

We may then recast Eq. (3.57) in the form

$$\Delta v_k(n)=-\eta\lambda_k v_k(n)+\phi_k(n)\qquad\text{for }k=1,2,\dots,M \tag{3.61}$$

The stochastic equation Eq. (3.61) is now recognized as the **discrete-time version of the Langevin equation** Eq. (3.47). In particular, as we compare these two equations, term by term, we construct the analogies listed in Table 3.2. In light of this table, we may now make the following important statement:

> [!important] LMS as a system of decoupled Langevin equations
> The convergence behavior of the LMS filter resulting from application of the orthogonality transformation to the difference equation Eq. (3.55) is described by a system of $M$ decoupled Langevin equations whose $k$th component is characterized as follows:
> - damping force is defined by $\eta\lambda_k v_k(n)$;
> - Langevin force $\phi_k(n)$ is described by a zero-mean white-noise process with the variance $\eta^2J_{\min}\lambda_k$.

> [!note] Table 3.2 — Analogies between the Langevin equation (in continuous time) and the transformed LMS evolution (in discrete time)
> | Langevin equation, Eq. (3.47) | | LMS evolution, Eq. (3.61) |
> |---|---|---|
> | $\dfrac{dv(t)}{dt}$ | (acceleration) | $\Delta v_k(n)$ |
> | $\gamma v(t)$ | (damping force) | $\eta\lambda_k v_k(n)$ |
> | $\Gamma(t)$ | (stochastic driving force) | $\phi_k(n)$ |

Most important, the **Langevin force** $\phi_k(n)$ is responsible for the **nonequilibrium behavior** of the LMS algorithm, which manifests itself in the form of **Brownian motion** performed by the algorithm around the optimum Wiener solution after a large enough number of iterations $n$. It must, however, be stressed that the findings summarized in Table 3.2 and the foregoing statement rest on the premise that the **learning-rate parameter $\eta$ is small**.

### Learning Curves of the LMS Algorithm

Following through the solution of the transformed difference equation Eq. (3.57), we arrive at the **LMS learning curve** described by Haykin (2002, 2006),

$$\begin{aligned}
J(n)={}&J_{\min}+\eta J_{\min}\sum_{k=1}^{M}\frac{\lambda_k}{2-\eta\lambda_k}\\
&+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2-\eta\lambda_k}\right)(1-\eta\lambda_k)^{2n}
\end{aligned} \tag{3.62}$$

where

$$J(n)=\mathbb{E}[|e(n)|^2]$$

is the **mean-square error** and $v_k(0)$ is the initial value of the $k$th element of the transformed vector $\mathbf{v}(n)$. Under the assumption that the learning-rate parameter $\eta$ is small, Eq. (3.62) simplifies to

$$\begin{aligned}
J(n)\approx{}&J_{\min}+\frac{\eta J_{\min}}{2}\sum_{k=1}^{M}\lambda_k\\
&+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2}\right)(1-\eta\lambda_k)^{2n}
\end{aligned} \tag{3.63}$$

The practical validity of the small-learning-rate-parameter theory presented in this section is demonstrated in the computer experiment presented next.

*(Haykin, pp. 108–110)*

---

## 3.10 Computer Experiment I: Linear Prediction

The objective of this experiment is to verify the statistical learning theory of the LMS algorithm described in Section 3.9, assuming a **small learning-rate parameter** $\eta$.

For the experiment, we consider a generative model defined by

$$x(n)=ax(n-1)+\varepsilon(n) \tag{3.64}$$

which represents an **autoregressive (AR) process of order one**. The model being of first order, $a$ is the only parameter of the model. The explanatory error $\varepsilon(n)$ is drawn from a zero-mean white-noise process of variance $\sigma_\varepsilon^2$. The generative model is parameterized as follows:

$$a=0.99$$
$$\sigma_\varepsilon^2=0.02$$
$$\sigma_x^2=0.995$$

To estimate the model parameter $a$, we use the LMS algorithm characterized by the learning-rate parameter $\eta=0.001$. Starting with the initial condition $\hat{w}(0)=0$, we apply the **scalar version** of Eq. (3.35), where the estimation error is

$$e(n)=x(n)-\hat{a}(n)x(n-1)$$

and where $\hat{a}(n)$ is the estimate of $a$ produced by the LMS algorithm at time $n$. Then, performing **100 statistically independent applications** of the LMS algorithm, we plot the **ensemble-averaged learning curve** of the algorithm. The solid (randomly varying) curve plotted in Fig. 3.5 for **5,000 iterations** is the result of this ensemble-averaging operation.

In Fig. 3.5, we have also included the result of computing the ensemble-averaged learning curve by using the theoretically derived formula of Eq. (3.63), assuming a small $\eta$. It is remarkable to see **perfect agreement between theory and practice**, as evidenced by the results plotted in Fig. 3.5. Indeed, this remarkable agreement should be viewed as the confirmation of two important theoretical principles:

1. **Kushner's method** may be used to tackle the theoretical analysis of the LMS learning behavior under the assumption of a small learning-rate parameter.
2. The LMS algorithm's learning behavior may be explained as an instance of **Langevin's equation**.

![Figure 3.5 — Experimental verification of the small-learning-rate-parameter theory of the LMS algorithm applied to an autoregressive process of order one.](images/fig-3-5.png)

*(Haykin, pp. 110–112)*

---

## 3.11 Computer Experiment II: Pattern Classification

For the second experiment on the LMS algorithm, we study the algorithm's application to the **double-moon configuration** pictured in Fig. 1.8. To be more specific, the performance of the algorithm is evaluated for two settings of the double-moon configuration:

- **(i)** $d=1$, corresponding to **linear separability**;
- **(ii)** $d=-4$, corresponding to **nonlinear separability**.

In doing so, in effect, we are repeating the experiment performed in Section 2.5 on the method of least squares, except this time we use the LMS algorithm.

The results of the experiment pertaining to these two values of $d$ are presented in Figs. 3.6 and 3.7, respectively. Comparing these two figures with Figs. 2.2 and 2.3, we may make the following observations:

- **(a)** Insofar as **classification performance** is concerned, the method of least squares and the LMS algorithm yield results that are **identical for all practical purposes**.
- **(b)** In terms of **convergence**, the LMS algorithm is **much slower** than the method of least squares. This difference is attributed to the fact that the LMS algorithm is **recursive**, whereas the method of least squares operates in a **batch mode** that involves matrix inversion in one time-step.

As a matter of interest, in Chapter 5, we present a **recursive implementation** of the method of least squares. On account of using **second-order information**, recursive implementation of the method of least squares remains faster in its convergence behavior than the LMS algorithm.

![Figure 3.6 — LMS classification with distance $1$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-6.png)

![Figure 3.7 — LMS classification with distance $-4$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-7.png)

*(Haykin, pp. 112–113)*

---

## 3.12 Virtues and Limitations of the LMS Algorithm

### Computational Simplicity and Efficiency

Two virtues of the LMS algorithm are **computational simplicity** and **efficiency**, both of which are exemplified by the following summary of the algorithm presented in Table 3.1:

- Coding of the algorithm is composed of **two or three lines**, which is as simple as anyone could get.
- Computational complexity of the algorithm is **linear** in the number of adjustable parameters.

From a practical perspective, these are important virtues.

### Robustness

Another important virtue of the LMS algorithm is that it is **model independent** and therefore **robust** with respect to disturbances. To explain what we mean by robustness, consider the situation depicted in Fig. 3.8, where a transfer operator $\mathcal{T}$ maps a couple of disturbances at its input into a "generic" estimation error at the output. Specifically, at the input, we have the following:

- An **initial weight-error vector** defined by
  $$\delta\mathbf{w}(0)=\mathbf{w}-\hat{\mathbf{w}}(0) \tag{3.65}$$
  where $\mathbf{w}$ is an unknown parameter vector and $\hat{\mathbf{w}}(0)$ is its "proposed" initial estimate at time $n=0$. In the LMS algorithm, we typically set $\hat{\mathbf{w}}(0)=\mathbf{0}$, which, in a way, is the **worst possible initializing condition** for the algorithm.
- An **explanatory error** $\varepsilon$ that traces back to the regression model of Eq. (2.3), reproduced here for convenience of presentation, where $d$ is the model output produced in response to the regressor $\mathbf{x}$:
  $$d=\mathbf{w}^T\mathbf{x}+\varepsilon \tag{3.66}$$

Naturally, the operator $\mathcal{T}$ is a function of the strategy used to construct the estimate $\hat{\mathbf{w}}(n)$ (e.g., the LMS algorithm). We may now introduce the following definition:

> [!note] Energy gain
> The **energy gain** of the estimator is defined as the ratio of the error energy at the output of the operator $\mathcal{T}$ to the total disturbance energy at the input.

To remove this dependence and thereby make the estimator "**model independent**," we consider the scenario where we have the **largest possible energy gain over all conceivable disturbance sequences** applied to the estimator input. In so doing, we will have defined the **$H^\infty$ norm** of the transfer operator $\mathcal{T}$.

With this brief background, we may now formulate what the $H^\infty$ norm of the transfer operator $\mathcal{T}$ is about:

> [!important] $H^\infty$ optimal estimation problem
> Find a causal estimator that minimizes the $H^\infty$ norm of $\mathcal{T}$, where $\mathcal{T}$ is a transfer operator that maps the disturbances to the estimation errors.

The optimal estimator designed in accordance with the $H^\infty$ criterion is said to be of a **minimax** kind. More specifically, we may view the $H^\infty$ optimal estimation problem as a "**game-theoretic problem**" in the following sense: Nature, acting as the "opponent," has access to the unknown disturbances, thereby maximizing the energy gain. On the other hand, the "designer" of the estimation strategy has the task of finding a causal algorithm for which the error energy is minimized. Note that in introducing the idea of the $H^\infty$ criterion, we made **no assumptions** about the disturbances indicated at the input of Fig. 3.8. We may therefore say that an estimator designed in accordance with the $H^\infty$ criterion is a **worst-case estimator**.

![Figure 3.8 — Formulation of the optimal $H^\infty$ estimation problem. The generic estimation error at the transfer operator's output could be the weight-error vector, the explanatory error, etc.](images/fig-3-8.png)

In precise mathematical terms, the LMS algorithm is **optimal** in accordance with the $H^\infty$ (or minimax) criterion. The basic philosophy of optimality in the $H^\infty$ sense is to cater to the worst-case scenario:

> [!quote] $H^\infty$ philosophy
> If you do not know what you are up against, plan for the worst scenario and optimize.

For a long time, the LMS algorithm was regarded as an **instantaneous approximation** to the gradient-descent algorithm. However, the **$H^\infty$ optimality of the LMS algorithm** provides this widely used algorithm with a **rigorous footing**. Moreover, the $H^\infty$ theory of the LMS algorithm shows that the most robust performance of the algorithm is attained when the **learning-rate parameter $\eta$ is assigned a small value**.

The **model-independent behavior** of the LMS algorithm also explains the ability of the algorithm to work satisfactorily in both a **stationary** and a **nonstationary** environment. By a "nonstationary" environment, we mean an environment in which the statistics vary with time. In such an environment, the optimum Wiener solution takes on a **time-varying form**, and the LMS algorithm has the additional task of **tracking variations** in the minimum mean-square error of the Wiener filter.

### Factors Limiting the LMS Performance

The primary **limitations** of the LMS algorithm are its **slow rate of convergence** and its **sensitivity to variations in the eigenstructure of the input** (Haykin, 2002). The LMS algorithm typically requires a number of iterations equal to about **10 times the dimensionality of the input data space** for it to reach a steady-state condition. The slow rate of convergence of the LMS algorithm becomes particularly serious when the dimensionality of the input data space becomes high.

As for sensitivity to changes in environmental conditions, convergence behavior of the LMS algorithm is particularly sensitive to variations in the **condition number**, or **eigenvalue spread**, of the correlation matrix $\mathbf{R}_{xx}$ of the input vector $\mathbf{x}$. The condition number of $\mathbf{R}_{xx}$, denoted by $\chi(\mathbf{R})$, is defined by

$$\chi(\mathbf{R})=\frac{\lambda_{\max}}{\lambda_{\min}} \tag{3.67}$$

where $\lambda_{\max}$ and $\lambda_{\min}$ are the maximum and minimum eigenvalues of the correlation matrix $\mathbf{R}_{xx}$, respectively. The sensitivity of the LMS algorithm to variations in the condition number $\chi(\mathbf{R})$ becomes particularly acute when the training sample to which the input vector $\mathbf{x}(n)$ belongs is **ill conditioned**—that is, when the condition number of the LMS algorithm is high.

*(Haykin, pp. 113–115)*

---

## 3.13 Learning-Rate Annealing Schedules

The slow-rate convergence encountered with the LMS algorithm may be attributed to the fact that the **learning-rate parameter is maintained constant** at some value $\eta_0$ throughout the computation, as shown by

$$\eta(n)=\eta_0\qquad\text{for all }n \tag{3.68}$$

This is the simplest possible form the learning-rate parameter can assume. In contrast, in **stochastic approximation**, which goes back to the classic paper by Robbins and Monro (1951), the learning-rate parameter is **time varying**. The particular time-varying form most commonly used in the stochastic approximation literature is described by

$$\eta(n)=\frac{c}{n} \tag{3.69}$$

where $c$ is a constant. Such a choice is indeed sufficient to guarantee convergence of the stochastic approximation algorithm (Kushner and Clark, 1978). However, when the constant $c$ is **large**, there is a danger of **parameter blowup** for small $n$.

As an alternative to Eqs. (3.68) and (3.69), we may use the **search-then-converge schedule**, described by Darken and Moody (1992), as

$$\eta(n)=\frac{\eta_0}{1+(n/\tau)} \tag{3.70}$$

where $\eta_0$ and $\tau$ are user-selected constants. In the early stages of adaptation involving a number of iterations $n$ that is **small compared with the search-time constant $\tau$**, the learning-rate parameter $\eta(n)$ is approximately equal to $\eta_0$, and the algorithm operates essentially as the "conventional" LMS algorithm, as indicated in Fig. 3.9. Hence, by choosing a high value for $\eta_0$ within the permissible range, we hope that the adjustable weights of the filter will find and hover about a "good" set of values. Then, for a number of iterations $n$ that is **large compared with the search-time constant $\tau$**, the learning-rate parameter $\eta(n)$ approximates as $c/n$, where $c=\tau\eta_0$, as illustrated in Fig. 3.9. The algorithm now operates as a traditional stochastic approximation algorithm, and the weights may converge to their optimum values. Thus, the **search-then-converge schedule** has the potential to combine the desirable features of the standard LMS algorithm with traditional stochastic approximation theory.

![Figure 3.9 — Learning-rate annealing schedules: The horizontal axis, printed in color, pertains to the standard LMS algorithm.](images/fig-3-9.png)

*(Haykin, pp. 115–117)*

---

## 3.14 Summary and Discussion

In this chapter, we studied the celebrated least-mean-square (LMS) algorithm, developed by Widrow and Hoff in 1960. Since its inception, this algorithm has withstood the test of time for a number of important practical reasons:

1. The algorithm is **simple** to formulate and just as simple to implement, be it in hardware or software form.
2. In spite of its simplicity, the algorithm is **effective** in performance.
3. Computationally speaking, the algorithm is **efficient** in that its complexity follows a **linear law** with respect to the number of adjustable parameters.
4. Last, but by no means least, the algorithm is **model independent** and therefore **robust** with respect to disturbances.

Under the assumption that the learning-rate parameter $\eta$ is a small positive quantity, the convergence behavior of the LMS algorithm—usually difficult to analyze—becomes mathematically tractable, thanks to Kushner's **direct-averaging method**. The theoretical virtue of this method is that when $\eta$ is small, the nonlinear "stochastic" difference equation, which describes the convergence behavior of the LMS algorithm, is replaced by a nonlinear "**deterministic**" version of the original equation. Moreover, through the clever use of **eigendecomposition**, the solution of the resulting nonlinear deterministic equation is replaced by a system of **decoupled first-order difference equations**. The important point to note here is that the first-order difference equation so derived is mathematically identical to the **discrete-time version of the Langevin equation** of nonequilibrium thermodynamics. This equivalence explains the **Brownian motion** executed by the LMS algorithm around the optimum Wiener solution after a large enough number of iterations. The computer experiment presented in Section 3.10 and other computer experiments presented in Haykin (2006) confirm the validity of Eq. (3.63), which describes the ensemble-averaged learning curve of the LMS algorithm.

It is also noteworthy that the LMS algorithm exhibits its most robust performance when the learning-rate parameter $\eta$ is **small**. However, the price paid for this kind of practically important performance is a **relatively slow rate of convergence**. To some extent, this limitation of the LMS algorithm can be alleviated through the use of **learning-rate annealing**, as described in Section 3.13.

One last comment is in order. Throughout the chapter, we focused attention on the **ordinary LMS algorithm**. Needless to say, the algorithm has several variants, each of which offers a practical virtue of its own; for details, the interested reader is referred to Haykin (2002).

*(Haykin, pp. 117–118)*

---

## Mathematical background: differentiation with respect to a vector

The derivations of the gradient, the Hessian, and the LMS update all rely on differentiating a real-valued function of a vector. The book collects the relevant rules in Note 1 at the end of the chapter.

Let $f(\mathbf{w})$ denote a real-valued function of the parameter vector $\mathbf{w}$. The derivative of $f(\mathbf{w})$ with respect to $\mathbf{w}$ is defined by the vector

$$\frac{\partial f}{\partial\mathbf{w}}=\left[\frac{\partial f}{\partial w_1},\frac{\partial f}{\partial w_2},\dots,\frac{\partial f}{\partial w_m}\right]^T$$

where $m$ is the dimension of vector $\mathbf{w}$. Two cases are of special interest.

**Case 1 — inner product.** The function $f(\mathbf{w})$ is defined by the inner product

$$f(\mathbf{w})=\mathbf{x}^T\mathbf{w}=\sum_{i=1}^{m}x_iw_i$$

Hence,

$$\frac{\partial f}{\partial w_i}=x_i,\qquad i=1,2,\dots,m$$

or, equivalently, in matrix form,

$$\frac{\partial f}{\partial\mathbf{w}}=\mathbf{x} \tag{3.71}$$

**Case 2 — quadratic form.** The function $f(\mathbf{w})$ is defined by the quadratic form

$$f(\mathbf{w})=\mathbf{w}^T\mathbf{R}\mathbf{w}=\sum_{i=1}^{m}\sum_{j=1}^{m}w_ir_{ij}w_j$$

Here, $r_{ij}$ is the $ij$th element of the $m$-by-$m$ matrix $\mathbf{R}$. Hence,

$$\frac{\partial f}{\partial w_i}=2\sum_{j=1}^{m}r_{ij}w_j,\qquad i=1,2,\dots,m$$

or, equivalently, in matrix form,

$$\frac{\partial f}{\partial\mathbf{w}}=2\mathbf{R}\mathbf{w} \tag{3.72}$$

Equations (3.71) and (3.72) provide two useful rules for the differentiation of a real-valued function with respect to a vector.

The remaining notes give the sources used in the chapter: the pseudoinverse of a rectangular matrix is discussed in Golub and Van Loan (1996) and Chapter 8 of Haykin (2002); the Langevin equation is discussed in Reif (1965), with a historical account in Cohen (2005); and the orthogonality transformation of Eq. (3.56) follows from the eigendecomposition of a square matrix, treated in Chapter 8.

*(Haykin, pp. 118–119)*

---

## Key takeaways

- The LMS algorithm is an **online, stochastic-gradient** version of steepest descent. It minimizes the **instantaneous** cost $\mathcal{E}(\hat{\mathbf{w}})=\frac12e^2(n)$ rather than the ensemble mean-square error, so it needs no knowledge of the environment's statistics.
- The filtering structure is a **single linear neuron** with input $\mathbf{x}(i)$, output $y(i)=\mathbf{x}^T(i)\mathbf{w}(i)$, error $e(i)=d(i)-y(i)$, and a feedback loop that adjusts the weights.
- **Steepest descent** updates $\mathbf{w}(n+1)=\mathbf{w}(n)-\eta\mathbf{g}(n)$ and decreases the cost by $\eta\|\mathbf{g}(n)\|^2$ to first order. Small $\eta$ gives an overdamped trajectory, large $\eta$ an underdamped zigzag, and too large $\eta$ divergence.
- **Newton's method** uses second-order information, $\mathbf{w}(n+1)=\mathbf{w}(n)-\mathbf{H}^{-1}(n)\mathbf{g}(n)$, and converges fast asymptotically, but it needs a positive-definite Hessian and is computationally expensive.
- The **Gauss–Newton method** replaces the Hessian by $\mathbf{J}^T\mathbf{J}$ and adds **diagonal loading** $\delta\mathbf{I}$ for numerical stability:
$$\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I})^{-1}\mathbf{J}^T(n)\mathbf{e}(n).$$
- For the linear least-squares problem the Gauss–Newton method converges in **one step**, giving the **pseudoinverse** solution $\mathbf{w}(n+1)=\mathbf{X}^+(n)\mathbf{d}(n)$ with $\mathbf{X}^+(n)=(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$.
- As $n\to\infty$ in an ergodic stationary environment, the least-squares filter tends to the **Wiener filter** $\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$, which requires the second-order statistics $\mathbf{R}_{xx}$ and $\mathbf{r}_{dx}$.
- The **LMS update** is
$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n),\qquad e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n),$$
with $\hat{\mathbf{w}}(0)=\mathbf{0}$. The inverse learning rate $1/\eta$ measures the algorithm's **memory**: small $\eta$ means long memory, accurate steady state, slow convergence.
- The **weight-error vector** $\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n)$ obeys the Markov model
$$\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n),$$
with $\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ and $\mathbf{f}(n)=-\eta\mathbf{x}(n)e_o(n)$. It is nonlinear and stochastic, which motivates Kushner's method.
- **Kushner's direct-averaging method** replaces $\mathbf{A}(n)$ by its ensemble average $\bar{\mathbf{A}}=\mathbf{I}-\eta\mathbf{R}_{xx}$ for small $\eta$, giving the modified model
$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n).$$
- The **eigendecomposition** $\mathbf{Q}^T\mathbf{R}_{xx}\mathbf{Q}=\boldsymbol{\Lambda}$ decouples this model into $M$ scalar first-order equations
$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n),$$
i.e. $M$ **discrete-time Langevin equations**. The driving noise $\phi_k(n)$ has variance $\eta^2J_{\min}\lambda_k$ and produces **Brownian motion** around $\mathbf{w}_o$.
- The **learning curve** for small $\eta$ is
$$J(n)\approx J_{\min}+\frac{\eta J_{\min}}{2}\sum_{k=1}^{M}\lambda_k+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2}\right)(1-\eta\lambda_k)^{2n}.$$
- In the **linear-prediction experiment** ($a=0.99$, $\sigma_\varepsilon^2=0.02$, $\sigma_x^2=0.995$, $\eta=0.001$, 100 independent runs, 5,000 iterations), the experimental learning curve agrees perfectly with Eq. (3.63).
- In the **double-moon experiment**, LMS and least squares give the same classification performance for practical purposes ($d=1$ and $d=-4$), but LMS converges much more slowly because it is recursive while least squares is batch and uses matrix inversion.
- **Virtues:** computational simplicity, linear complexity, model independence, robustness, and $H^\infty$ (minimax) optimality. **Limitations:** slow convergence (about $10M$ iterations), sensitivity to the eigenvalue spread $\chi(\mathbf{R})=\lambda_{\max}/\lambda_{\min}$, and poor behavior on ill-conditioned inputs.
- **Learning-rate annealing** replaces the constant $\eta_0$ by $\eta(n)=c/n$ (stochastic approximation) or by the **search-then-converge** schedule
$$\eta(n)=\frac{\eta_0}{1+(n/\tau)},$$
which behaves like ordinary LMS for $n\ll\tau$ and like $c/n$ (with $c=\tau\eta_0$) for $n\gg\tau$, combining fast initial search with asymptotic convergence.

## Syllabus checklist

| Syllabus topic | Where covered |
|---|---|
| Introduction | 3.1 |
| Filtering Structure of the LMS Algorithm | 3.2 |
| Unconstrained Optimization: A Review | 3.3 |
| The Wiener Filter | 3.4 |
| The Least-Mean-Square Algorithm | 3.5 |
| Markov Model Portraying the Deviation of the LMS Algorithm from the Wiener Filter | 3.6 |
| The Langevin Equation: Characterization of Brownian Motion | 3.7 |
| Kushner's Direct-Averaging Method | 3.8 |
| Statistical LMS Learning Theory for Small Learning-Rate Parameter | 3.9 |
| Virtues and Limitations of the LMS Algorithm | 3.12 |
| Learning-Rate Annealing Schedules | 3.13 |
| *Supporting material:* computer experiments | 3.10, 3.11 |
| *Supporting material:* summary and discussion | 3.14 |
