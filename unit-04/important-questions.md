# Unit 4 — The Least-Mean-Square Algorithm

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction | Q1 | Short Q1 |
| Filtering Structure of the LMS Algorithm | Q1 | Short Q2 |
| Unconstrained Optimization: A Review | Q2 | Short Q3 |
| The Wiener Filter | Q3 | Short Q4 |
| The Least-Mean-Square Algorithm | Q4 | Short Q5 |
| Markov Model Portraying the Deviation of the LMS Algorithm from the Wiener Filter | Q5 | Short Q6 |
| The Langevin Equation: Characterization of Brownian Motion | Q6 | Short Q7 |
| Kushner's Direct-Averaging Method | Q5 | Short Q8 |
| Statistical LMS Learning Theory for Small Learning-Rate Parameter | Q7 | Short Q9 |
| Virtues and Limitations of the LMS Algorithm | Q8 | Short Q10 |
| Learning-Rate Annealing Schedules | Q8 | Short Q11 |
| Computer experiments (supporting material) | Q7, Q8 | Short Q12 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain the introduction to the least-mean-square algorithm and its filtering structure. Draw the adaptive-filter signal-flow graph, derive the filtering equations, and compare LMS with the perceptron. [10 marks]

**Answer.**

### 1. Origin and significance of the LMS algorithm

Rosenblatt's perceptron was the first learning algorithm for solving a **linearly separable pattern-classification** problem. The **least-mean-square (LMS) algorithm**, developed by Widrow and Hoff (1960), was the first **linear adaptive-filtering** algorithm for solving problems such as prediction and communication-channel equalization. Its development was inspired by the perceptron. Although the two algorithms have different applications, they share the use of a **linear combiner**, which explains the designation "linear."

The LMS algorithm has become the **workhorse for adaptive-filtering applications** and the **benchmark** against which other adaptive-filtering algorithms are evaluated. Its track record rests on three main reasons:

- Its computational complexity is **linear** with respect to the number of adjustable parameters. It is therefore computationally efficient, yet effective in performance.
- It is **simple to code** and therefore easy to build.
- It is **robust** with respect to external disturbances.

From an engineering perspective these are highly desirable qualities, so it is not surprising that the LMS algorithm has withstood the test of time. In the unit notes, the basic form of the algorithm is derived, its virtues and limitations are discussed, and the material sets the stage for the back-propagation algorithm.

### 2. Comparison of the perceptron and the LMS algorithm

| Aspect | Perceptron | LMS / ADALINE |
|---|---|---|
| Output | Hard limiter, $\operatorname{sign}(v)$ | Linear during training, $y=v$ |
| Application | Pattern classification | Adaptive filtering, prediction, equalization |
| Learning rule | Error-correction, discrete updates | Gradient descent on the mean-square error |
| Common feature | Linear combiner | Linear combiner |

The perceptron was designed for linearly separable classification, whereas the LMS algorithm operates with a **linear neuron** and is designed for filtering and estimation. Both, however, are built around a linear combiner.

### 3. Unknown dynamic system and the training data

Figure 3.1 shows the block diagram of an **unknown dynamic system** stimulated by an input vector consisting of the elements $x_1(i),x_2(i),\dots,x_M(i)$, where $i$ denotes the instant at which the stimulus is applied. The time index runs over $i=1,2,\dots,n$. In response to the stimulus, the system produces an output denoted by $y(i)$; in the adaptive-filtering formulation this output is the **desired response** $d(i)$. The external behavior of the system is described by the data set

$$\mathcal{T}:\{\mathbf{x}(i),d(i);\ i=1,2,\dots,n,\dots\} \tag{3.1}$$

where

$$\mathbf{x}(i)=[x_1(i),x_2(i),\dots,x_M(i)]^T \tag{3.2}$$

The sample pairs composing $\mathcal{T}$ are **identically distributed** according to an unknown probability law. The dimension $M$ of the input vector is called the **dimensionality of the input space**, or simply the **input dimensionality**.

The stimulus vector can arise in one of two fundamentally different ways:

- **Spatial:** the $M$ elements originate at different points in space, so $\mathbf{x}(i)$ is a **snapshot** of data.
- **Temporal:** the $M$ elements represent the present and $(M-1)$ past values of an excitation that are **uniformly spaced in time**.

The design problem is to build a **multiple-input–single-output model** of the unknown dynamic system around a **single linear neuron**. The neural model operates under an algorithm that controls the necessary adjustments to the synaptic weights with three points in mind:

1. The algorithm starts from an **arbitrary setting** of the synaptic weights.
2. Adjustments are made on a **continuous basis**, so time is incorporated into the algorithm.
3. Computations of the weight adjustments are completed inside an interval that is one **sampling period** long.

The resulting neural model is called an **adaptive filter**.

### 4. Adaptive filter and its two continuous processes

Figure 3.1b gives the signal-flow graph of the adaptive filter. Its operation consists of two continuous processes:

1. **Filtering process:** the neuron computes an output $y(i)$ in response to the $M$ elements of the stimulus vector $\mathbf{x}(i)$, and an error signal $e(i)$ by comparing $y(i)$ with the corresponding output $d(i)$ of the unknown system. The signal $d(i)$ acts as the **desired response**, or **target signal**.
2. **Adaptive process:** the synaptic weights of the neuron are adjusted automatically in accordance with the error signal $e(i)$.

The combination of these two processes constitutes a **feedback loop** acting around the neuron.

![Figure 3.1 — (a) Unknown dynamic system. (b) Signal-flow graph of adaptive model for the system; the graph embodies a feedback loop set in color.](images/fig-3-1.png)

### 5. Equations of the linear neuron and error signal

Because the neuron is linear, its output $y(i)$ is exactly the same as the induced local field $v(i)$:

$$y(i)=v(i)=\sum_{k=1}^{M}w_k(i)x_k(i) \tag{3.3}$$

where $w_1(i),w_2(i),\dots,w_M(i)$ are the $M$ synaptic weights measured at time $i$. In matrix form, $y(i)$ is the **inner product** of the vectors $\mathbf{x}(i)$ and $\mathbf{w}(i)$:

$$y(i)=\mathbf{x}^T(i)\mathbf{w}(i) \tag{3.4}$$

where

$$\mathbf{w}(i)=[w_1(i),w_2(i),\dots,w_M(i)]^T$$

No additional subscript is used to identify the neuron because only a single neuron is involved. The neuron output $y(i)$ is compared with the desired output $d(i)$ received from the unknown system. Typically $y(i)$ differs from $d(i)$, so the comparison yields the error signal

$$e(i)=d(i)-y(i) \tag{3.5}$$

The manner in which $e(i)$ controls the weight adjustments is determined by the **cost function** used to derive the adaptive-filtering algorithm. This is closely related to **optimization**, so the notes review unconstrained-optimization methods before deriving the LMS algorithm.

**Conclusion.** The LMS algorithm is the first linear adaptive-filtering algorithm and the benchmark for adaptive filters because it is simple, linearly complex, and robust. Its filtering structure is a single linear neuron inside a feedback loop: the filtering process produces $y(i)=\mathbf{x}^T(i)\mathbf{w}(i)$ and $e(i)=d(i)-y(i)$, while the adaptive process uses the error to adjust the weights continuously within one sampling period. Unlike the hard-limiting perceptron used for classification, LMS trains a linear neuron for adaptive filtering without requiring knowledge of the environment's statistics.

---

### Q2. Review unconstrained optimization: derive the method of steepest descent, Newton's method, and the Gauss–Newton method. Discuss their convergence behavior, computational complexity, and diagonal loading. [10 marks]

**Answer.**

### 1. The unconstrained-optimization problem

Let $\mathcal{E}(\mathbf{w})$ be a **continuously differentiable** cost function of an unknown weight (parameter) vector $\mathbf{w}$. The function maps the elements of $\mathbf{w}$ into real numbers and measures how well a chosen weight vector makes an adaptive-filtering algorithm behave. We seek an **optimal solution** $\mathbf{w}^*$ satisfying

$$\mathcal{E}(\mathbf{w}^*)\le\mathcal{E}(\mathbf{w}) \tag{3.6}$$

The problem is therefore to **minimize the cost function $\mathcal{E}(\mathbf{w})$ with respect to the weight vector $\mathbf{w}$**. The necessary condition for optimality is

$$\nabla\mathcal{E}(\mathbf{w}^*)=\mathbf{0} \tag{3.7}$$

where $\nabla$ is the **gradient operator**,

$$\nabla=\left[\frac{\partial}{\partial w_1},\frac{\partial}{\partial w_2},\dots,\frac{\partial}{\partial w_M}\right]^T \tag{3.8}$$

and $\nabla\mathcal{E}(\mathbf{w})$ is the **gradient vector** of the cost function,

$$\nabla\mathcal{E}(\mathbf{w})=\left[\frac{\partial\mathcal{E}}{\partial w_1},\frac{\partial\mathcal{E}}{\partial w_2},\dots,\frac{\partial\mathcal{E}}{\partial w_M}\right]^T \tag{3.9}$$

### 2. Local iterative descent

A class of unconstrained-optimization algorithms well suited to adaptive filters is based on **local iterative descent**. Starting from an initial guess $\mathbf{w}(0)$, the algorithm generates a sequence $\mathbf{w}(1),\mathbf{w}(2),\dots$ such that the cost decreases at every iteration:

$$\mathcal{E}(\mathbf{w}(n+1))<\mathcal{E}(\mathbf{w}(n)) \tag{3.10}$$

where $\mathbf{w}(n)$ is the old weight vector and $\mathbf{w}(n+1)$ is its updated value. We hope the sequence converges to $\mathbf{w}^*$; however, the algorithm may diverge, that is, become unstable, unless precautions are taken. The three methods reviewed below all rely on iterative descent in one form or another.

### 3. Method of steepest descent

In steepest descent, successive adjustments to $\mathbf{w}$ are made in the direction of **steepest descent**, which is opposite to the gradient vector. Write

$$\mathbf{g}=\nabla\mathcal{E}(\mathbf{w}) \tag{3.11}$$

The steepest-descent algorithm is

$$\mathbf{w}(n+1)=\mathbf{w}(n)-\eta\mathbf{g}(n) \tag{3.12}$$

where $\eta>0$ is the **stepsize**, or **learning-rate parameter**, and $\mathbf{g}(n)$ is the gradient evaluated at $\mathbf{w}(n)$. The **correction** from iteration $n$ to $n+1$ is

$$\begin{aligned}
\Delta\mathbf{w}(n)&=\mathbf{w}(n+1)-\mathbf{w}(n)\\
&=-\eta\mathbf{g}(n)
\end{aligned} \tag{3.13}$$

Equation (3.13) is a formal statement of the **error-correction rule**. To check iterative descent, expand $\mathcal{E}(\mathbf{w}(n+1))$ by a **first-order Taylor series** around $\mathbf{w}(n)$:

$$\mathcal{E}(\mathbf{w}(n+1))\approx\mathcal{E}(\mathbf{w}(n))+\mathbf{g}^T(n)\Delta\mathbf{w}(n)$$

Substituting Eq. (3.13),

$$\begin{aligned}
\mathcal{E}(\mathbf{w}(n+1))&\approx\mathcal{E}(\mathbf{w}(n))-\eta\mathbf{g}^T(n)\mathbf{g}(n)\\
&=\mathcal{E}(\mathbf{w}(n))-\eta\|\mathbf{g}(n)\|^2
\end{aligned}$$

which shows that, for positive $\eta$, the cost decreases from one iteration to the next. The reasoning is approximate: the conclusion holds only for **small enough learning rates**.

Steepest descent converges **slowly** to $\mathbf{w}^*$, and $\eta$ strongly influences its behavior:

- For **small $\eta$**, the transient response is **overdamped** and the trajectory follows a smooth path in the $\mathcal{W}$-plane, as in Fig. 3.2a.
- For **large $\eta$**, the transient response is **underdamped** and the trajectory follows a zigzagging (oscillatory) path, as in Fig. 3.2b.
- When $\eta$ exceeds a certain critical value, the algorithm becomes **unstable** and diverges.

![Figure 3.2 — Trajectory of the method of steepest descent in a two-dimensional space for (a) small $\eta$ and (b) large $\eta$; $w_1$ and $w_2$ lie in the $\mathcal{W}$-plane.](images/fig-3-2.png)

### 4. Newton's method

Newton's method minimizes the **quadratic approximation** of $\mathcal{E}(\mathbf{w})$ around the current point $\mathbf{w}(n)$ at every iteration. Using a **second-order Taylor series** around $\mathbf{w}(n)$,

$$\begin{aligned}
\Delta\mathcal{E}(\mathbf{w}(n))&=\mathcal{E}(\mathbf{w}(n+1))-\mathcal{E}(\mathbf{w}(n))\\
&\approx\mathbf{g}^T(n)\Delta\mathbf{w}(n)+\frac{1}{2}\Delta\mathbf{w}^T(n)\mathbf{H}(n)\Delta\mathbf{w}(n)
\end{aligned} \tag{3.14}$$

where $\mathbf{g}(n)$ is the $M$-by-$1$ gradient vector at $\mathbf{w}(n)$ and $\mathbf{H}(n)$ is the $M$-by-$M$ **Hessian** of $\mathcal{E}(\mathbf{w})$, evaluated at $\mathbf{w}(n)$:

$$\mathbf{H}=\nabla^2\mathcal{E}(\mathbf{w})
=\begin{bmatrix}
\dfrac{\partial^2\mathcal{E}}{\partial w_1^2} & \dfrac{\partial^2\mathcal{E}}{\partial w_1\partial w_2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_1\partial w_M}\\[2mm]
\dfrac{\partial^2\mathcal{E}}{\partial w_2\partial w_1} & \dfrac{\partial^2\mathcal{E}}{\partial w_2^2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_2\partial w_M}\\[2mm]
\vdots & \vdots & & \vdots\\[2mm]
\dfrac{\partial^2\mathcal{E}}{\partial w_M\partial w_1} & \dfrac{\partial^2\mathcal{E}}{\partial w_M\partial w_2} & \cdots & \dfrac{\partial^2\mathcal{E}}{\partial w_M^2}
\end{bmatrix} \tag{3.15}$$

Equation (3.15) requires $\mathcal{E}(\mathbf{w})$ to be **twice continuously differentiable**. Differentiating Eq. (3.14) with respect to $\Delta\mathbf{w}$, the change $\Delta\mathcal{E}(\mathbf{w})$ is minimized when

$$\mathbf{g}(n)+\mathbf{H}(n)\Delta\mathbf{w}(n)=\mathbf{0}$$

Solving gives $\Delta\mathbf{w}(n)=-\mathbf{H}^{-1}(n)\mathbf{g}(n)$, and therefore

$$\begin{aligned}
\mathbf{w}(n+1)&=\mathbf{w}(n)+\Delta\mathbf{w}(n)\\
&=\mathbf{w}(n)-\mathbf{H}^{-1}(n)\mathbf{g}(n)
\end{aligned} \tag{3.16}$$

Newton's method generally converges **quickly asymptotically** and does not exhibit the zigzagging of steepest descent. However, it requires $\mathbf{H}(n)$ to be **positive definite** for all $n$, and there is no guarantee that this holds at every iteration; if it is not positive definite, a modification of Newton's method is necessary. A major limitation is its **computational complexity**, because the inverse Hessian must be computed.

### 5. Gauss–Newton method

To reduce the complexity of Newton's method without seriously compromising convergence, the **Gauss–Newton method** uses a cost function expressed as a sum of error squares:

$$\mathcal{E}(\mathbf{w})=\frac{1}{2}\sum_{i=1}^{n}e^2(i) \tag{3.17}$$

The factor $\frac{1}{2}$ simplifies later analysis. All error terms are calculated for a weight vector $\mathbf{w}$ that is **fixed** over the observation interval $1\le i\le n$.

Given an operating point $\mathbf{w}(n)$, linearize the dependence of $e(i)$ on $\mathbf{w}$:

$$e'(i,\mathbf{w})=e(i)+\left[\frac{\partial e(i)}{\partial\mathbf{w}}\right]^T_{\mathbf{w}=\mathbf{w}(n)}\times(\mathbf{w}-\mathbf{w}(n)),\qquad i=1,2,\dots,n$$

Equivalently, in matrix notation,

$$\mathbf{e}'(n,\mathbf{w})=\mathbf{e}(n)+\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n)) \tag{3.18}$$

where $\mathbf{e}(n)=[e(1),e(2),\dots,e(n)]^T$ is the **error vector** and $\mathbf{J}(n)$ is the $n$-by-$M$ **Jacobian** of $\mathbf{e}(n)$:

$$\mathbf{J}(n)=
\left.\begin{bmatrix}
\dfrac{\partial e(1)}{\partial w_1} & \dfrac{\partial e(1)}{\partial w_2} & \cdots & \dfrac{\partial e(1)}{\partial w_M}\\[2mm]
\dfrac{\partial e(2)}{\partial w_1} & \dfrac{\partial e(2)}{\partial w_2} & \cdots & \dfrac{\partial e(2)}{\partial w_M}\\[2mm]
\vdots & \vdots & & \vdots\\[2mm]
\dfrac{\partial e(n)}{\partial w_1} & \dfrac{\partial e(n)}{\partial w_2} & \cdots & \dfrac{\partial e(n)}{\partial w_M}
\end{bmatrix}\right|_{\mathbf{w}=\mathbf{w}(n)} \tag{3.19}$$

The Jacobian $\mathbf{J}(n)$ is the **transpose** of the $M$-by-$n$ gradient matrix $\nabla\mathbf{e}(n)=[\nabla e(1),\nabla e(2),\dots,\nabla e(n)]$. The updated weight vector is defined by

$$\mathbf{w}(n+1)=\arg\min_{\mathbf{w}}\left\{\frac{1}{2}\|\mathbf{e}'(n,\mathbf{w})\|^2\right\} \tag{3.20}$$

Using Eq. (3.18), the squared norm is

$$\begin{aligned}
\frac{1}{2}\|\mathbf{e}'(n,\mathbf{w})\|^2={}&\frac{1}{2}\|\mathbf{e}(n)\|^2+\mathbf{e}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))\\
&+\frac{1}{2}(\mathbf{w}-\mathbf{w}(n))^T\mathbf{J}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))
\end{aligned}$$

Differentiating with respect to $\mathbf{w}$ and setting the result to zero gives

$$\mathbf{J}^T(n)\mathbf{e}(n)+\mathbf{J}^T(n)\mathbf{J}(n)(\mathbf{w}-\mathbf{w}(n))=\mathbf{0}$$

Together with Eq. (3.20), this yields the **pure form** of the Gauss–Newton method:

$$\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T(n)\mathbf{J}(n))^{-1}\mathbf{J}^T(n)\mathbf{e}(n) \tag{3.21}$$

Unlike Newton's method, Gauss–Newton needs only the **Jacobian** of the error vector, not the Hessian of the cost function. For the iteration to be computable, however, $\mathbf{J}^T(n)\mathbf{J}(n)$ must be **nonsingular**. The product $\mathbf{J}^T\mathbf{J}$ is always **nonnegative definite**; to make it nonsingular, $\mathbf{J}(n)$ must have row **rank** $n$, meaning its $n$ rows are linearly independent. Since this is not guaranteed, the usual practice is to add $\delta\mathbf{I}$, where $\delta$ is a small positive constant chosen so that

$$\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I}\ \text{is positive definite for all }n$$

The modified Gauss–Newton method is therefore

$$\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I})^{-1}\mathbf{J}^T(n)\mathbf{e}(n) \tag{3.22}$$

The effect of $\delta\mathbf{I}$ is progressively reduced as the number of iterations $n$ increases. Equation (3.22) is the solution of the **modified cost function**

$$\mathcal{E}(\mathbf{w})=\frac{1}{2}\left\{\sum_{i=1}^{n}e^2(i)+\delta\|\mathbf{w}-\mathbf{w}(n)\|^2\right\} \tag{3.23}$$

where $\mathbf{w}(n)$ is the current value of $\mathbf{w}(i)$. In signal processing, adding $\delta\mathbf{I}$ is called **diagonal loading**. The two terms of Eq. (3.23), ignoring the factor $\frac{1}{2}$, have distinct roles:

- $\sum_{i=1}^{n}e^2(i)$ is the standard **sum of squared errors** and depends on the training data.
- $\delta\|\mathbf{w}-\mathbf{w}(n)\|^2$ is a squared Euclidean norm depending on the filter structure; it acts as a **stabilizer**.

The scaling factor $\delta$ is a **regularization parameter**, and the modification is called **structural regularization**. Regularization is treated in detail in Chapter 7.

### 6. Vector-differentiation rules used in the derivations

The vector derivatives used above follow two rules from the notes. For $f(\mathbf{w})=\mathbf{x}^T\mathbf{w}=\sum_i x_iw_i$,

$$\frac{\partial f}{\partial\mathbf{w}}=\mathbf{x} \tag{3.71}$$

and for the quadratic form $f(\mathbf{w})=\mathbf{w}^T\mathbf{R}\mathbf{w}=\sum_i\sum_j w_ir_{ij}w_j$,

$$\frac{\partial f}{\partial\mathbf{w}}=2\mathbf{R}\mathbf{w} \tag{3.72}$$

### 7. Comparison of the three methods

| Method | Update rule | Information required | Convergence behaviour | Main limitation |
|---|---|---|---|---|
| Steepest descent | $\mathbf{w}(n+1)=\mathbf{w}(n)-\eta\mathbf{g}(n)$ | Gradient $\mathbf{g}(n)$ | Slow; overdamped for small $\eta$, zigzagging for large $\eta$, unstable beyond a critical $\eta$ | Slow convergence; choice of $\eta$ |
| Newton | $\mathbf{w}(n+1)=\mathbf{w}(n)-\mathbf{H}^{-1}(n)\mathbf{g}(n)$ | Gradient and Hessian | Fast asymptotic convergence; no zigzagging | Needs positive-definite Hessian at every iteration; high computational complexity |
| Gauss–Newton | $\mathbf{w}(n+1)=\mathbf{w}(n)-(\mathbf{J}^T\mathbf{J})^{-1}\mathbf{J}^T\mathbf{e}$; regularized with $+\delta\mathbf{I}$ | Jacobian of the error vector | Uses only first derivatives of errors; pure form needs full-row-rank $\mathbf{J}$ | $\mathbf{J}^T\mathbf{J}$ may be singular; diagonal loading needed |

**Conclusion.** Unconstrained optimization seeks $\mathbf{w}^*$ with $\nabla\mathcal{E}(\mathbf{w}^*)=\mathbf{0}$ by local iterative descent. Steepest descent makes corrections $-\eta\mathbf{g}(n)$ along the negative gradient and decreases the cost only for small enough $\eta$; Newton's method uses curvature through $-\mathbf{H}^{-1}(n)\mathbf{g}(n)$ but is complex and needs a positive-definite Hessian; Gauss–Newton replaces the Hessian by $\mathbf{J}^T\mathbf{J}$, uses only the error Jacobian, and is stabilized by diagonal loading $\delta\mathbf{I}$, with $\delta$ acting as a regularization parameter.

---

---

### Q3. Define the least-squares filter and rederive it using the Gauss–Newton method. Show how the pseudoinverse gives a single-step solution, and prove that in an ergodic stationary environment the least-squares filter tends to the Wiener filter. State the statistics required and explain why an adaptive filter is needed. [10 marks]

**Answer.**

### 1. Least-squares filter and its error vector

The ordinary least-squares estimator of Unit 3 is now viewed as a **filter**. Over an observation interval of duration $n$, the input vector is $\mathbf{x}(i)$, the desired response is $d(i)$, and the weight vector $\mathbf{w}(n)$ is held fixed over the interval. Defining the **error vector** as in Eq. (3.24),

$$\begin{aligned}
\mathbf{e}(n)
&=\mathbf{d}(n)-[\mathbf{x}(1),\mathbf{x}(2),\dots,\mathbf{x}(n)]^T\mathbf{w}(n)\\
&=\mathbf{d}(n)-\mathbf{X}(n)\mathbf{w}(n),
\end{aligned} \tag{3.24}$$

where

$$\mathbf{d}(n)=[d(1),d(2),\dots,d(n)]^T$$

is the $n$-by-$1$ desired-response vector and

$$\mathbf{X}(n)=[\mathbf{x}(1),\mathbf{x}(2),\dots,\mathbf{x}(n)]^T$$

is the $n$-by-$M$ data matrix. The filter output for each sample is $\mathbf{x}^T(i)\mathbf{w}(n)$, and the corresponding error is $e(i)=d(i)-\mathbf{x}^T(i)\mathbf{w}(n)$.

### 2. Gauss–Newton rederivation

Differentiating $\mathbf{e}(n)$ with respect to $\mathbf{w}(n)$ gives the gradient matrix

$$\nabla\mathbf{e}(n)=-\mathbf{X}^T(n),$$

so the **Jacobian** of the error vector is

$$\mathbf{J}(n)=-\mathbf{X}(n). \tag{3.25}$$

The Gauss–Newton update of Eq. (3.21) requires only this Jacobian and the error vector. Because the error equation (3.24) is **linear** in $\mathbf{w}(n)$, the Gauss–Newton method converges in a **single iteration**. Substituting Eqs. (3.24) and (3.25) into the Gauss–Newton formula gives

$$\begin{aligned}
\mathbf{w}(n+1)
&=\mathbf{w}(n)+\bigl(\mathbf{X}^T(n)\mathbf{X}(n)\bigr)^{-1}\mathbf{X}^T(n)\bigl(\mathbf{d}(n)-\mathbf{X}(n)\mathbf{w}(n)\bigr)\\
&=\bigl(\mathbf{X}^T(n)\mathbf{X}(n)\bigr)^{-1}\mathbf{X}^T(n)\mathbf{d}(n).
\end{aligned} \tag{3.26}$$

The matrix

$$\mathbf{X}^+(n)=\bigl(\mathbf{X}^T(n)\mathbf{X}(n)\bigr)^{-1}\mathbf{X}^T(n) \tag{3.27}$$

is the **pseudoinverse** of the data matrix $\mathbf{X}(n)$. Therefore the least-squares solution has the compact form

$$\mathbf{w}(n+1)=\mathbf{X}^+(n)\mathbf{d}(n). \tag{3.28}$$

In words: the least-squares filter solves the linear least-squares problem over the observation interval of duration $n$ by multiplying the pseudoinverse of the data matrix by the desired-response vector. It is a **batch** operation: all data in the interval are processed and the matrix inverse is formed in one step.

### 3. Limiting form: from least squares to the Wiener filter

Let $\mathbf{w}_o$ denote the limiting form of the least-squares filter as the number of observations approaches infinity. From Eq. (3.26),

$$\begin{aligned}
\mathbf{w}_o
&=\lim_{n\to\infty}\mathbf{w}(n+1)\\
&=\lim_{n\to\infty}\bigl(\mathbf{X}^T(n)\mathbf{X}(n)\bigr)^{-1}\mathbf{X}^T(n)\mathbf{d}(n)\\
&=\lim_{n\to\infty}\left(\frac{1}{n}\mathbf{X}^T(n)\mathbf{X}(n)\right)^{-1}
\lim_{n\to\infty}\frac{1}{n}\mathbf{X}^T(n)\mathbf{d}(n).
\end{aligned} \tag{3.29}$$

Suppose now that $\mathbf{x}(i)$ and $d(i)$ come from a **jointly ergodic** and **stationary** environment. Then time averages may replace ensemble averages, and we define

$$\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(i)\mathbf{x}^T(i)] \tag{3.30}$$

as the ensemble-averaged **correlation matrix** of the input vector, and

$$\mathbf{r}_{dx}=\mathbb{E}[\mathbf{x}(i)d(i)] \tag{3.31}$$

as the ensemble-averaged **cross-correlation vector** between input and desired response. By ergodicity,

$$\mathbf{R}_{xx}=\lim_{n\to\infty}\frac{1}{n}\mathbf{X}(n)\mathbf{X}^T(n),
\qquad
\mathbf{r}_{dx}=\lim_{n\to\infty}\frac{1}{n}\mathbf{X}^T(n)\mathbf{d}(n).$$

Substituting these limits into Eq. (3.29) yields

$$\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}. \tag{3.32}$$

This is the **Wiener solution** of the optimum linear filtering problem. Hence the least-squares filter and the Wiener filter are connected by a limiting statement:

> For an ergodic process, the least-squares filter asymptotically approaches the Wiener filter as the number of observations approaches infinity.

### 4. Required statistics and the need for adaptation

Designing the Wiener filter requires the **second-order statistics** of the environment: the correlation matrix $\mathbf{R}_{xx}$ of the input and the cross-correlation vector $\mathbf{r}_{dx}$ between input and desired response. These statistics are generally **unknown** when the environment is unknown, and they may change with time if it is nonstationary. A **linear adaptive filter** overcomes this difficulty by adjusting its free parameters in response to statistical variations in the environment on a continuing-time basis.

**Conclusion.** The least-squares filter is obtained in one Gauss–Newton step as $\mathbf{w}(n+1)=\mathbf{X}^+(n)\mathbf{d}(n)$. In an ergodic stationary environment it tends to the Wiener filter $\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$. Because the Wiener solution depends on unknown second-order statistics, the practical route is an adaptive filter; the least-mean-square algorithm is the classic stochastic-gradient method for that task.

---

### Q4. Derive the least-mean-square (LMS) algorithm from the instantaneous squared error, state the complete algorithm, draw its signal-flow graph, and explain its relation to steepest descent, its memory interpretation, and its computational properties. [10 marks]

**Answer.**

### 1. Instantaneous cost and stochastic gradient

The LMS algorithm minimizes the **instantaneous** cost function

$$\mathcal{E}(\hat{\mathbf{w}})=\frac{1}{2}e^2(n), \tag{3.33}$$

where $e(n)$ is the error measured at time $n$. Differentiating with respect to the weight vector gives

$$\frac{\partial\mathcal{E}(\hat{\mathbf{w}})}{\partial\hat{\mathbf{w}}}
=e(n)\frac{\partial e(n)}{\partial\hat{\mathbf{w}}}. \tag{3.34}$$

The adaptive filter is built around a **linear neuron**, so the error signal is

$$e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n). \tag{3.35}$$

Consequently,

$$\frac{\partial e(n)}{\partial\hat{\mathbf{w}}(n)}=-\mathbf{x}(n),$$

and the gradient of the instantaneous cost is

$$\frac{\partial\mathcal{E}(\hat{\mathbf{w}})}{\partial\hat{\mathbf{w}}(n)}
=-\mathbf{x}(n)e(n).$$

Using this result as the **instantaneous estimate** of the gradient vector,

$$\hat{\mathbf{g}}(n)=-\mathbf{x}(n)e(n). \tag{3.36}$$

Substituting Eq. (3.36) into the steepest-descent update of Eq. (3.12) gives the **LMS algorithm**:

$$\boxed{\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\,\mathbf{x}(n)e(n)} \tag{3.37}$$

with

$$\boxed{e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)}.$$

The parameter $\eta$ is the positive **learning-rate parameter**. The hat on $\hat{\mathbf{w}}(n)$ emphasizes that the LMS weight vector is an **instantaneous estimate**, not the deterministic trajectory of steepest descent.

### 2. Complete algorithm

| Step | LMS algorithm |
|---|---|
| Training sample | Input vector $\mathbf{x}(n)$, desired response $d(n)$ |
| User-selected parameter | Learning rate $\eta$ |
| Initialization | $\hat{\mathbf{w}}(0)=\mathbf{0}$ |
| Computation, $n=1,2,\dots$ | $e(n)=d(n)-\hat{\mathbf{w}}^T(n)\mathbf{x}(n)$ |
| Weight update | $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$ |

The algorithm is recursive: each new sample immediately produces an error and a weight correction, and no matrix inversion or knowledge of $\mathbf{R}_{xx}$ and $\mathbf{r}_{dx}$ is required.

### 3. Signal-flow graph

Substituting the error expression into the update gives

$$\begin{aligned}
\hat{\mathbf{w}}(n+1)
&=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)\bigl[d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)\bigr]\\
&=\bigl[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\bigr]\hat{\mathbf{w}}(n)
+\eta\mathbf{x}(n)d(n).
\end{aligned} \tag{3.38}$$

The update also involves storage through the **unit-time delay operator** $z^{-1}$:

$$\hat{\mathbf{w}}(n)=z^{-1}[\hat{\mathbf{w}}(n+1)]. \tag{3.39}$$

Equations (3.38) and (3.39) yield the signal-flow graph of Fig. 3.3.

![Figure 3.3 — Signal-flow graph representation of the LMS algorithm. The graph embodies feedback depicted in color.](images/fig-3-3.png)

The graph shows that the LMS algorithm is a **stochastic feedback system**: input signals travel forward through the weights to form $y(n)$, the error $e(n)=d(n)-y(n)$ is formed, and the error is fed back to adjust the weights. This feedback profoundly affects convergence behavior.

### 4. Relation to steepest descent and memory interpretation

- The LMS algorithm is the **stochastic-gradient** (instantaneous) version of steepest descent. Steepest descent follows a **well-defined trajectory** in weight space for a prescribed $\eta$; LMS follows a **random trajectory** because the gradient is estimated from the instantaneous sample.
- For a small learning rate, LMS has a **long memory**: the smaller $\eta$ is, the longer the span over which past data influence the weights. Thus small $\eta$ gives accurate steady-state behavior but slow convergence, whereas large $\eta$ gives fast initial adaptation but larger fluctuations and possible instability.
- As the number of iterations grows, $\hat{\mathbf{w}}(n)$ performs a **random walk** (Brownian motion) around the Wiener solution $\mathbf{w}_o$. Unlike steepest descent, it never settles to a perfectly constant point for nonzero $\eta$.
- The important practical advantage is that LMS needs **no knowledge of the environment's statistics**; it uses only the current input and error.

### 5. Computational properties

For each iteration the algorithm computes a dot product for $y(n)$, a subtraction for $e(n)$, and a scalar-vector update $\eta e(n)\mathbf{x}(n)$. The computational complexity is therefore **linear** in the number $M$ of adjustable weights, i.e. $O(M)$ per iteration. Coding requires only a few lines, and no matrix inverse is involved. These properties, together with robustness, explain why LMS became the benchmark adaptive-filtering algorithm.

**Conclusion.** LMS minimizes $\frac12e^2(n)$ by replacing the true gradient by $-\mathbf{x}(n)e(n)$, giving $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$ with $\hat{\mathbf{w}}(0)=\mathbf{0}$. It is a stochastic feedback system whose mean behavior is steepest descent, whose trajectory is a random walk around $\mathbf{w}_o$, and whose per-iteration cost is only $O(M)$.

---

### Q5. Derive the Markov model that portrays the deviation of the LMS algorithm from the Wiener filter. Explain its transition matrix, driving noise, and memory. Then state Kushner's direct-averaging method, its conditions, and how it simplifies LMS analysis. [10 marks]

**Answer.**

### 1. Weight-error vector

Let $\mathbf{w}_o$ be the optimum **Wiener solution** of Eq. (3.32). Define the **weight-error vector** at time $n$ as

$$\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n). \tag{3.40}$$

Thus $\boldsymbol{\varepsilon}(n)$ is the difference between the ideal Wiener weight vector and the current LMS estimate; the goal of the statistical analysis is to characterize how this error evolves and fluctuates.

### 2. Markov model of the LMS algorithm

Subtracting the LMS update from $\mathbf{w}_o$ gives

$$\boldsymbol{\varepsilon}(n+1)=\mathbf{w}_o-\hat{\mathbf{w}}(n+1)
=\boldsymbol{\varepsilon}(n)-\eta\mathbf{x}(n)e(n).$$

Using $e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)$ and $\hat{\mathbf{w}}(n)=\mathbf{w}_o-\boldsymbol{\varepsilon}(n)$,

$$\begin{aligned}
e(n)
&=d(n)-\mathbf{x}^T(n)\bigl[\mathbf{w}_o-\boldsymbol{\varepsilon}(n)\bigr]\\
&=\underbrace{d(n)-\mathbf{w}_o^T\mathbf{x}(n)}_{e_o(n)}
+\mathbf{x}^T(n)\boldsymbol{\varepsilon}(n)\\
&=e_o(n)+\mathbf{x}^T(n)\boldsymbol{\varepsilon}(n).
\end{aligned}$$

Hence

$$\begin{aligned}
\boldsymbol{\varepsilon}(n+1)
&=\boldsymbol{\varepsilon}(n)-\eta\mathbf{x}(n)e_o(n)
-\eta\mathbf{x}(n)\mathbf{x}^T(n)\boldsymbol{\varepsilon}(n)\\
&=\bigl[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\bigr]\boldsymbol{\varepsilon}(n)
-\eta\mathbf{x}(n)e_o(n).
\end{aligned}$$

Therefore the weight error has the compact **Markov model**

$$\boxed{\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n)} \tag{3.41}$$

with

$$\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n), \tag{3.42}$$

$$\mathbf{f}(n)=-\eta\mathbf{x}(n)e_o(n), \tag{3.43}$$

and the **estimation error produced by the Wiener filter** is

$$e_o(n)=d(n)-\mathbf{w}_o^T\mathbf{x}(n). \tag{3.44}$$

Here:

- $\boldsymbol{\varepsilon}(n)$ is the **state**;
- $\mathbf{A}(n)$ is the **transition matrix**, mapping the old state to its new value;
- $\mathbf{f}(n)$ is the intrinsic additive **noise** or "driving force" through which the random data perturb the state.

A signal-flow graph of the model is shown in Fig. 3.4. The branch labeled $z^{-1}\mathbf{I}$ realizes the **memory** of the model:

$$z^{-1}[\boldsymbol{\varepsilon}(n+1)]=\boldsymbol{\varepsilon}(n). \tag{3.45}$$

![Figure 3.4 — Signal-flow graph representation of the Markov model described in Eq. (3.41); the graph embodies feedback depicted in color.](images/fig-3-4.png)

### 3. Why a direct analysis is difficult

Equations (3.41)–(3.44) are a **nonlinear stochastic difference equation**:

1. **Nonlinear:** the transition matrix $\mathbf{A}(n)$ depends on the outer product $\mathbf{x}(n)\mathbf{x}^T(n)$. Thus the state evolution is linear in $\boldsymbol{\varepsilon}(n)$ for a fixed input, but the coefficient matrix itself depends on the random input; the principle of superposition is violated in the overall input–state relation.
2. **Stochastic:** the environment generates the training sample $\{\mathbf{x}(n),d(n)\}$ randomly.

Consequently, a rigorous statistical analysis is very difficult. The model still provides the framework for convergence analysis under the assumption that the learning rate $\eta$ is **small**.

### 4. Kushner's direct-averaging method

To simplify the model, Haykin states Kushner's result as follows (Kushner, 1984). Consider the stochastic learning system

$$\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n),
\qquad
\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n).$$

Provided that

1. the learning-rate parameter $\eta$ is **sufficiently small**, and
2. the additive noise $\mathbf{f}(n)$ is essentially **independent of the state** $\boldsymbol{\varepsilon}(n)$,

the evolution of the **modified Markov model**

$$\boldsymbol{\varepsilon}_0(n+1)=\bar{\mathbf{A}}(n)\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n) \tag{3.50}$$

with the **deterministic** transition matrix

$$\bar{\mathbf{A}}(n)=\mathbf{I}-\eta\,\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)] \tag{3.51}$$

is practically the same as that of the original Markov model for all $n$.

Thus direct averaging replaces the random, sample-dependent transition matrix $\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ by its ensemble average $\mathbf{I}-\eta\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)]$, while retaining the state-forcing noise $\mathbf{f}_0(n)$.

### 5. Justification and role of the three ingredients

The notes give three elements behind the approximation:

1. **Long memory for small $\eta$:** when $\eta$ is small, the LMS algorithm remembers past data over a long span. The state $\boldsymbol{\varepsilon}_0(n+1)$ can therefore be traced back step by step to its initial condition $\boldsymbol{\varepsilon}(0)$, and the noise is treated as a perturbation.
2. **Neglect of higher-order terms:** for small $\eta$, second- and higher-order terms in $\eta$ can be ignored in the series expansion of $\boldsymbol{\varepsilon}_0(n+1)$.
3. **Ergodicity:** time averages can be substituted for ensemble averages, so $\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)]$ becomes the correlation matrix $\mathbf{R}_{xx}$ and the averaged model has the form
   $$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n). \tag{3.55}$$

The state of the modified model is written $\boldsymbol{\varepsilon}_0(n)$ to emphasize that its evolution matches the original model **only in the limiting case of a vanishingly small learning rate**. The resulting deterministic difference equation is the starting point for the statistical LMS learning theory.

**Conclusion.** In terms of the weight error $\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n)$, LMS is the Markov system $\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n)$ with $\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ and $\mathbf{f}(n)=-\eta\mathbf{x}(n)e_o(n)$. It is nonlinear and stochastic. For small $\eta$, Kushner's direct-averaging method replaces $\mathbf{A}(n)$ by $\mathbb{E}[\mathbf{A}(n)]=\mathbf{I}-\eta\mathbf{R}_{xx}$, yielding a tractable deterministic model whose evolution matches LMS for all $n$ in the small-$\eta$ limit.

---

### Q6. Explain the Langevin equation as a characterization of Brownian motion. Derive it from the motion of a particle in a viscous fluid, and show how eigendecomposition of the averaged LMS model leads to a system of decoupled Langevin equations and Brownian motion around the Wiener solution. [10 marks]

**Answer.**

### 1. Physical motivation

For small $\eta$, the LMS weight vector does not attain a perfectly stable or convergent condition. After many iterations it approaches a **pseudo-equilibrium** in which it executes **Brownian motion** around the Wiener solution. The same qualitative behavior is described by the **Langevin equation** of nonequilibrium thermodynamics.

### 2. Derivation of the Langevin equation

Consider a macroscopic particle of mass $m$ immersed in a viscous fluid. Let $v(t)$ be its velocity. The thermal fluctuations of the fluid molecules are significant, and the **equipartition law of thermodynamics** gives the mean kinetic energy

$$\frac{1}{2}\mathbb{E}[v^2(t)]=\frac{1}{2}k_BT \qquad\text{for all continuous time }t, \tag{3.46}$$

where $k_B$ is **Boltzmann's constant** and $T$ is the absolute temperature.

The total force on the particle from the fluid has two components:

1. **Damping force:** $-\alpha v(t)$, a continuous viscous drag with friction coefficient $\alpha$ (Stokes's law).
2. **Fluctuating force:** $F_f(t)$, a random force whose properties are specified on average.

In the absence of an external force, Newton's equation of motion is

$$m\frac{dv}{dt}=-\alpha v(t)+F_f(t).$$

Dividing by $m$ gives the **Langevin equation**

$$\boxed{\frac{dv}{dt}=-\gamma v(t)+\Gamma(t)} \tag{3.47}$$

with

$$\gamma=\frac{\alpha}{m} \tag{3.48}$$

and

$$\Gamma(t)=\frac{F_f(t)}{m}. \tag{3.49}$$

Here $\gamma$ is the **damping coefficient** and $\Gamma(t)$ is the **Langevin force**, i.e. the fluctuating force per unit mass. It is stochastic because it depends on the irregular thermal motion of the very large number of molecules in the fluid. Equation (3.47) was the first mathematical equation describing nonequilibrium thermodynamics. Its structure is important for LMS: a deterministic **damping term** $-\gamma v$ pulls the velocity toward equilibrium, while a stochastic **driving force** $\Gamma(t)$ continually perturbs it, producing fluctuations.

### 3. Decoupling the averaged LMS model

Under the small-$\eta$ assumptions, the averaged LMS state model is Eq. (3.55):

$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n),$$

where $\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)]$. Apply the orthogonal transformation

$$\mathbf{Q}^T\mathbf{R}_{xx}\mathbf{Q}=\boldsymbol{\Lambda}, \tag{3.56}$$

where the columns of $\mathbf{Q}$ are the orthonormal eigenvectors of $\mathbf{R}_{xx}$ and $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\dots,\lambda_M)$ contains its eigenvalues. Define the transformed weight error and noise by

$$\mathbf{v}(n)=\mathbf{Q}^T\boldsymbol{\varepsilon}_0(n), \tag{3.58}$$

$$\boldsymbol{\phi}(n)=\mathbf{Q}^T\mathbf{f}_0(n). \tag{3.59}$$

Then the matrix model decouples into $M$ scalar first-order difference equations:

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n),
\qquad k=1,2,\dots,M. \tag{3.57}$$

The driving term $\phi_k(n)$ is a sample function of a zero-mean **white-noise process** with variance

$$\operatorname{Var}[\phi_k(n)]=\eta^2J_{\min}\lambda_k,$$

where $J_{\min}$ is the minimum mean-square error produced by the Wiener filter. Thus the $k$th mode is damped at a rate proportional to $\eta\lambda_k$ and is simultaneously forced by noise whose strength is proportional to $\lambda_k$ and $\eta^2$.

### 4. Discrete-time Langevin form

Define the first difference

$$\Delta v_k(n)=v_k(n+1)-v_k(n), \qquad k=1,2,\dots,M. \tag{3.60}$$

Then Eq. (3.57) becomes

$$\boxed{\Delta v_k(n)=-\eta\lambda_k v_k(n)+\phi_k(n)}. \tag{3.61}$$

This is the **discrete-time version of the Langevin equation** (3.47). The term-by-term analogy is:

| Continuous Langevin equation, Eq. (3.47) | | LMS evolution, Eq. (3.61) |
|---|---|---|
| $\dfrac{dv(t)}{dt}$ (acceleration) | $\leftrightarrow$ | $\Delta v_k(n)$ |
| $\gamma v(t)$ (damping force) | $\leftrightarrow$ | $\eta\lambda_k v_k(n)$ |
| $\Gamma(t)$ (stochastic driving force, Langevin force) | $\leftrightarrow$ | $\phi_k(n)$ |

For each mode $k$, the deterministic part $-\eta\lambda_k v_k(n)$ damps the error toward zero, while the Langevin force $\phi_k(n)$ continually re-excites it.

### 5. Consequence for LMS behavior

The Langevin force is responsible for the **nonequilibrium behavior** of LMS. After enough iterations, each mode fluctuates about zero rather than converging exactly, and in the original coordinates the weight estimate performs **Brownian motion about the Wiener solution** $\mathbf{w}_o$. The damping rates $\eta\lambda_k$ determine how quickly the modes forget their initial errors, while the noise variances determine the size of the steady-state fluctuations.

The scale of the noise is proportional to $\eta^2J_{\min}\lambda_k$. Therefore the fluctuations decrease with $\eta$, which is why the LMS algorithm exhibits its most robust response for a **small** learning-rate parameter, at the price of slower damping. For a nonzero $\eta$, the noise prevents perfect convergence: the algorithm reaches a pseudo-equilibrium rather than an exact fixed point.

**Conclusion.** The Langevin equation $\frac{dv}{dt}=-\gamma v+\Gamma(t)$ models Brownian motion as a balance between deterministic viscous damping and a fluctuating Langevin force. Under the small-$\eta$ averaged model, the eigendecomposition of $\mathbf{R}_{xx}$ turns LMS into $M$ decoupled equations $\Delta v_k(n)=-\eta\lambda_k v_k(n)+\phi_k(n)$, which are discrete Langevin equations. This is why the LMS weight vector ultimately executes Brownian motion around $\mathbf{w}_o$ instead of converging exactly.

---

### Q7. State the three assumptions of the statistical LMS learning theory for small learning rate. Derive the decoupled modal equations and the ensemble-averaged learning curve. Explain the roles of the eigenvalues and $J_{\min}$, and describe how the AR(1) and double-moon computer experiments verify the theory. [10 marks]

**Answer.**

### 1. The three assumptions

The statistical analysis of LMS for small $\eta$ rests on three assumptions.

**Assumption I — The learning-rate parameter $\eta$ is small.** This justifies applying **Kushner's direct-averaging method** and replacing the stochastic Markov model by the averaged model. It also makes practical sense because LMS shows its most robust behavior with respect to external disturbances when $\eta$ is small.

**Assumption II — The estimation error $e_o(n)$ of the Wiener filter is white.** This holds if the desired response is generated by the linear regression model

$$d(n)=\mathbf{w}_o^T\mathbf{x}(n)+e_o(n), \tag{3.52}$$

where $e_o(n)$ is a zero-mean white-noise process and $\mathbf{w}_o$ matches the Wiener weight vector of the environment.

**Assumption III — The input vector $\mathbf{x}(n)$ and desired response $d(n)$ are jointly Gaussian.** This is justified for many physical stochastic processes.

### 2. Averaged state equation

Let

$$\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)] \tag{3.53}$$

be the ensemble-averaged correlation matrix of the stationary input process. Then from Eq. (3.51),

$$\begin{aligned}
\bar{\mathbf{A}}
&=\mathbb{E}[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)]\\
&=\mathbf{I}-\eta\mathbf{R}_{xx}.
\end{aligned} \tag{3.54}$$

The averaged state equation of the modified Markov model becomes

$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n). \tag{3.55}$$

This is the equation on which the statistical theory is built.

### 3. Orthogonal transformation and decoupled natural modes

Because $\mathbf{R}_{xx}$ is symmetric, it can be diagonalized by an orthogonal matrix $\mathbf{Q}$:

$$\mathbf{Q}^T\mathbf{R}_{xx}\mathbf{Q}=\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\dots,\lambda_M). \tag{3.56}$$

The columns of $\mathbf{Q}$ are the eigenvectors of $\mathbf{R}_{xx}$, and $\lambda_k$ are its eigenvalues. Define the transformed weight-error vector and transformed noise by

$$\mathbf{v}(n)=\mathbf{Q}^T\boldsymbol{\varepsilon}_0(n), \tag{3.58}$$

$$\boldsymbol{\phi}(n)=\mathbf{Q}^T\mathbf{f}_0(n). \tag{3.59}$$

Then Eq. (3.55) becomes the system of **decoupled first-order equations**

$$\boxed{v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n)},\qquad k=1,\dots,M. \tag{3.57}$$

Each $v_k(n)$ is a **natural mode** of the LMS algorithm. The driving noise $\phi_k(n)$ is white, zero mean, with variance

$$\operatorname{Var}[\phi_k(n)]=\eta^2J_{\min}\lambda_k.$$

Thus the $k$th mode has:

- a **damping factor** $1-\eta\lambda_k$;
- a **decay rate** governed by $\eta\lambda_k$;
- a **noise variance** proportional to $\eta^2J_{\min}\lambda_k$.

For convergence of the mode, the damping factor must have magnitude less than one, i.e. $|1-\eta\lambda_k|<1$. In practice the small-$\eta$ theory operates in the range $\eta\lambda_k\ll 1$, where the mode decays approximately exponentially.

### 4. Learning curve of the LMS algorithm

The mean-square error is

$$J(n)=\mathbb{E}[|e(n)|^2].$$

Solving the decoupled system for each mode and substituting into $J(n)$ gives the theoretical **learning curve** (Haykin, 2002, 2006)

$$\begin{aligned}
J(n)={}&J_{\min}+\eta J_{\min}\sum_{k=1}^{M}\frac{\lambda_k}{2-\eta\lambda_k}\\
&+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2-\eta\lambda_k}\right)(1-\eta\lambda_k)^{2n}.
\end{aligned} \tag{3.62}$$

For small $\eta$ this simplifies to

$$\boxed{
\begin{aligned}
J(n)\approx{}&J_{\min}+\frac{\eta J_{\min}}{2}\sum_{k=1}^{M}\lambda_k\\
&+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2}\right)(1-\eta\lambda_k)^{2n}.
\end{aligned}} \tag{3.63}$$

The three contributions are:

- **$J_{\min}$:** the irreducible minimum mean-square error of the Wiener filter.
- **$\frac{\eta J_{\min}}{2}\sum_k\lambda_k$:** a positive steady-state offset created by the Langevin driving noise; it grows with $\eta$, so reducing $\eta$ reduces steady-state fluctuation but slows adaptation.
- **The transient sum:** each mode decays as $(1-\eta\lambda_k)^{2n}$, with time constant roughly $1/(\eta\lambda_k)$. The largest eigenvalue $\lambda_{\max}$ gives the fastest mode and the smallest eigenvalue $\lambda_{\min}$ gives the slowest mode. A large eigenvalue spread therefore produces a long transient dominated by the slowest mode.

### 5. Computer Experiment I: linear prediction with an AR(1) process

To verify the small-$\eta$ theory, Haykin uses the first-order **autoregressive** generative model

$$x(n)=ax(n-1)+\varepsilon(n), \tag{3.64}$$

where $\varepsilon(n)$ is zero-mean white noise of variance $\sigma_\varepsilon^2$. The parameters are

$$a=0.99,\qquad \sigma_\varepsilon^2=0.02,\qquad \sigma_x^2=0.995.$$

The single weight is adapted by scalar LMS with

$$\eta=0.001,\qquad \hat{w}(0)=0,\qquad e(n)=x(n)-\hat{a}(n)x(n-1),$$

so the scalar update is $\hat{a}(n+1)=\hat{a}(n)+\eta e(n)x(n-1)$. The ensemble-averaged learning curve is obtained by **100 statistically independent runs** over **5,000 iterations**. The experimentally averaged curve agrees **perfectly** with the theoretical curve of Eq. (3.63) in Fig. 3.5. This agreement confirms the small-$\eta$ theory and the Langevin interpretation of LMS.

![Figure 3.5 — Experimental verification of the small-learning-rate-parameter theory of the LMS algorithm applied to an autoregressive process of order one.](images/fig-3-5.png)

### 6. Computer Experiment II: pattern classification

The second experiment applies LMS to the **double-moon** pattern-classification problem for two separations:

- $d=1$, linearly separable;
- $d=-4$, nonlinearly separable.

The results are shown in Figs. 3.6 and 3.7.

![Figure 3.6 — LMS classification with distance $1$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-6.png)

![Figure 3.7 — LMS classification with distance $-4$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-7.png)

Comparing these with the least-squares classification results in Figs. 2.2 and 2.3 gives two observations:

1. **Classification performance:** LMS and the method of least squares give results that are **identical for all practical purposes**.
2. **Convergence:** LMS is **much slower** than least squares because LMS is **recursive**, whereas least squares is a **batch** method that forms a matrix inverse in one step. A recursive implementation of least squares (Chapter 5) uses second-order information and remains faster than LMS in convergence.

**Conclusion.** With small $\eta$, white Wiener estimation error, and jointly Gaussian input–desired data, LMS decouples into $M$ modes with damping $1-\eta\lambda_k$ and noise variance $\eta^2J_{\min}\lambda_k$. Its learning curve is Eq. (3.62), simplified to Eq. (3.63) for small $\eta$. The AR(1) experiment confirms the theoretical curve almost perfectly, and the double-moon experiment shows LMS has essentially the same classification performance as batch least squares but converges much more slowly.

---

### Q8. Discuss the virtues and limitations of the LMS algorithm, including $H^\infty$ optimality, model independence, convergence speed, and eigenvalue-spread sensitivity. Then explain the learning-rate annealing schedules and the search-then-converge schedule. [10 marks]

**Answer.**

### 1. Computational simplicity and efficiency

The LMS algorithm has two immediate virtues: **computational simplicity** and **efficiency**. Its complete code consists of only two or three lines:

$$e(n)=d(n)-\hat{\mathbf{w}}^T(n)\mathbf{x}(n),\qquad
\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n).$$

No matrix inversion is needed, and the computational complexity is **linear** in the number $M$ of adjustable parameters, $O(M)$ per iteration. Since the algorithm is also recursive and uses only the current sample, it is well suited to real-time hardware and software implementations.

### 2. Robustness and $H^\infty$ optimality

A deeper virtue is **robustness**: LMS is **model independent** and performs well in the presence of disturbances. To state the property precisely, consider the situation in which a transfer operator $\mathcal{T}$ maps disturbances at its input to a generic estimation error at its output. The input disturbances include:

- an **initial weight-error vector**
  $$\delta\mathbf{w}(0)=\mathbf{w}-\hat{\mathbf{w}}(0), \tag{3.65}$$
  where $\mathbf{w}$ is the unknown parameter vector and $\hat{\mathbf{w}}(0)$ is the initial guess (LMS normally uses $\hat{\mathbf{w}}(0)=\mathbf{0}$, the worst possible initialization);
- an **explanatory error** $\varepsilon$ in the regression model
  $$d=\mathbf{w}^T\mathbf{x}+\varepsilon. \tag{3.66}$$

For an estimator, define the **energy gain** as the ratio of the error energy at the output of $\mathcal{T}$ to the total disturbance energy at its input. The **$H^\infty$ norm** of $\mathcal{T}$ is the largest possible energy gain over all disturbance sequences. The **$H^\infty$ optimal estimation problem** is to find a causal estimator that minimizes this $H^\infty$ norm. The resulting estimator is a **minimax** (worst-case) estimator: nature acts as an opponent that chooses the disturbances to maximize the error energy, while the designer minimizes the worst-case error energy.

![Figure 3.8 — Formulation of the optimal $H^\infty$ estimation problem. The generic estimation error at the transfer operator's output could be the weight-error vector, the explanatory error, etc.](images/fig-3-8.png)

The LMS algorithm is **optimal in the $H^\infty$ sense** (minimax-optimal). This gives the algorithm a rigorous foundation beyond its interpretation as an approximate gradient descent. The philosophy is: if the disturbances are unknown, plan for the worst case and optimize that. Moreover, the $H^\infty$ theory shows that LMS attains its **most robust performance** when $\eta$ is **small**.

Because LMS makes no statistical assumptions in deriving the update, it is model independent. It can operate in both **stationary** environments, where the Wiener solution is fixed, and **nonstationary** environments, where the statistics vary with time. In the latter case the Wiener solution is time varying and LMS tracks the variations while trying to approach it.

### 3. Limitations: slow convergence

The two primary limitations of LMS are:

1. **slow rate of convergence**, and
2. **sensitivity to variations in the eigenstructure of the input**.

LMS typically needs on the order of **10 times the dimensionality** $M$ of the input space to reach a steady-state condition. This slow convergence becomes especially serious as $M$ becomes large. The reason is visible in the modal equation

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n):$$

- the learning rate is limited by the largest eigenvalue because stability requires $\eta\lambda_{\max}<2$;
- the slowest mode decays with factor $1-\eta\lambda_{\min}$, so its time constant is roughly $1/(\eta\lambda_{\min})$.

If $\lambda_{\max}$ is much larger than $\lambda_{\min}$, a single $\eta$ cannot be simultaneously fast for the weak modes and stable for the strong mode.

### 4. Eigenvalue spread (condition number)

The sensitivity is quantified by the **condition number**, or **eigenvalue spread**, of the correlation matrix $\mathbf{R}_{xx}$:

$$\boxed{\chi(\mathbf{R})=\frac{\lambda_{\max}}{\lambda_{\min}}}. \tag{3.67}$$

Here $\lambda_{\max}$ and $\lambda_{\min}$ are the largest and smallest eigenvalues of $\mathbf{R}_{xx}$. When the input data are **ill conditioned**, $\chi(\mathbf{R})$ is large: the eigenvalues are widely spread. In that case:

- LMS convergence is dominated by the slowest mode;
- the mismatch in mode speeds becomes severe;
- making $\eta$ larger to accelerate the slow mode may destabilize the fast mode;
- performance is highly sensitive to changes in the input eigenstructure.

Thus slow convergence and eigenvalue-spread sensitivity are linked aspects of the same modal behavior. This is why LMS is simple and robust but not the best choice when wide eigenvalue spread and fast convergence are critical.

### 5. Learning-rate annealing schedules

One reason for slow convergence is that the learning rate is held **constant**:

$$\eta(n)=\eta_0\qquad\text{for all }n. \tag{3.68}$$

The tradeoff is unavoidable with a constant rate: small $\eta_0$ gives low steady-state misadjustment but slow convergence; large $\eta_0$ gives fast initial convergence but large fluctuations and possible instability.

In **stochastic approximation** (Robbins and Monro, 1951), the learning rate is allowed to vary with time. A common choice is

$$\eta(n)=\frac{c}{n}, \tag{3.69}$$

where $c$ is a constant. Such a schedule is sufficient to guarantee convergence, but if $c$ is large there is a danger of **parameter blowup** at small $n$, because the initial step sizes are then excessive.

### 6. Search-then-converge schedule

Darken and Moody (1992) proposed the **search-then-converge schedule**

$$\boxed{\eta(n)=\frac{\eta_0}{1+(n/\tau)}}, \tag{3.70}$$

where $\eta_0$ and $\tau$ are user-selected constants. Its behavior has two regimes:

- **Early search phase ($n\ll\tau$):** $n/\tau$ is small, so $\eta(n)\approx\eta_0$. The algorithm behaves essentially as the conventional LMS algorithm with a relatively large learning rate, allowing the weights to search for and hover near a good set of values.
- **Late convergence phase ($n\gg\tau$):** $\eta(n)\approx \tau\eta_0/n = c/n$ with $c=\tau\eta_0$. The algorithm then behaves like traditional stochastic approximation and the weights can converge to the optimum.

![Figure 3.9 — Learning-rate annealing schedules: The horizontal axis, printed in color, pertains to the standard LMS algorithm.](images/fig-3-9.png)

The schedule therefore combines the desirable fast initial search of standard LMS with the asymptotic convergence guarantee of stochastic approximation. By choosing a high $\eta_0$ within the permissible range and a suitable search-time constant $\tau$, one can accelerate the early phase without retaining a large step size forever.

### 7. Overall assessment

| Feature | LMS behavior |
|---|---|
| Computation | $O(M)$ per iteration; no matrix inverse |
| Implementation | Two or three lines; recursive |
| Statistical knowledge needed | None; uses current $\mathbf{x}(n)$ and $e(n)$ |
| Robustness | Model independent; $H^\infty$ (minimax) optimal; best for small $\eta$ |
| Stationary environment | Approaches Wiener solution in the mean |
| Nonstationary environment | Tracks a time-varying Wiener solution |
| Convergence | Slow; about $10M$ iterations; sensitive to eigenvalue spread |
| Steady-state behavior | Fluctuates around $\mathbf{w}_o$ (Brownian motion) for nonzero $\eta$ |
| Improvement | Learning-rate annealing, especially search-then-converge |

**Conclusion.** LMS is simple, $O(M)$ per iteration, model independent, and $H^\infty$ optimal, which explains its robustness and longevity. Its main weaknesses are slow convergence, especially when the condition number $\chi(\mathbf{R})=\lambda_{\max}/\lambda_{\min}$ is large, and persistent fluctuations caused by the Langevin driving noise. Learning-rate annealing, and in particular the search-then-converge schedule $\eta(n)=\eta_0/[1+(n/\tau)]$, trades a high initial learning rate for a $c/n$ tail and thus combines fast search with convergence.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Explain the origin and significance of the LMS algorithm and compare it with the perceptron. [5 marks]

**Answer.**

**Origin.** The **least-mean-square (LMS) algorithm** was developed by **Widrow and Hoff (1960)**. It was the first **linear adaptive-filtering** algorithm, created for problems such as **prediction** and **communication-channel equalization**. Its development was inspired by Rosenblatt's perceptron, but the two algorithms were aimed at different problems.

**Comparison.**

| Feature | Perceptron | LMS (ADALINE) |
|---|---|---|
| Neuron output during learning | Hard limiter, $\operatorname{sign}(v)$ | Linear, $y=v$ |
| Main application | Linearly separable pattern classification | Adaptive filtering, prediction, equalization |
| Learning rule | Error-correction, discrete adjustment | Stochastic gradient descent on mean-square error |
| Cost | Classification errors / perceptron criterion | Instantaneous squared error $\frac12e^2(n)$ |

Both algorithms use a **linear combiner**, which is why they share the name "linear." The LMS algorithm is much more than a historical curiosity: it became the **workhorse** of adaptive filtering and the **benchmark** against which new adaptive algorithms are evaluated.

**Reasons for its success.**

1. **Computational simplicity:** only a few lines of code; complexity is linear in the number $M$ of weights.
2. **Efficiency and effectiveness:** simple per-iteration update with good practical performance.
3. **Robustness:** model independent and robust to external disturbances.
4. **No statistics required:** it adapts recursively from current data without knowing $\mathbf{R}_{xx}$ or $\mathbf{r}_{dx}$.

**Conclusion.** LMS is the first linear adaptive-filtering algorithm and a benchmark for adaptive filters. It differs from the perceptron in using a linear output and a squared-error stochastic-gradient rule, and it is valued for simplicity, $O(M)$ cost, and robustness.

---

### Short Q2. Describe the filtering structure of the LMS algorithm and its adaptive-filter signal-flow graph. [5 marks]

**Answer.**

**Unknown dynamic system.** An unknown system is stimulated by the input vector

$$\mathbf{x}(i)=[x_1(i),x_2(i),\dots,x_M(i)]^T, \tag{3.2}$$

where $M$ is the **input dimensionality**. The sample pairs over time are

$$\mathcal{T}:\{\mathbf{x}(i),d(i);\ i=1,2,\dots,n,\dots\}, \tag{3.1}$$

and the system produces the desired output $d(i)$. The input can be a spatial **snapshot** or a temporal vector of present and past values.

**Adaptive model.** The model is a **single linear neuron** with weights $\mathbf{w}(i)$. Its output is the induced local field

$$y(i)=v(i)=\sum_{k=1}^{M}w_k(i)x_k(i)=\mathbf{x}^T(i)\mathbf{w}(i). \tag{3.3, 3.4}$$

The error compares the adaptive output with the desired response:

$$e(i)=d(i)-y(i). \tag{3.5}$$

**Two continuous processes.**

1. **Filtering process:** computes the output $y(i)$ from the input and the current weights, and forms the error $e(i)=d(i)-y(i)$.
2. **Adaptive process:** automatically adjusts the weights according to the error signal, so that the model improves on a continuing-time basis. The algorithm starts from arbitrary weights, and each update is completed within one sampling period.

![Figure 3.1 — (a) Unknown dynamic system. (b) Signal-flow graph of adaptive model for the system; the graph embodies a feedback loop set in color.](images/fig-3-1.png)

**Goal.** The combination of filtering and adaptation forms a **feedback loop** around the linear neuron. The cost function to be minimized is the mean-square error $\mathbb{E}[e^2(i)]$; LMS approximates its gradient using the instantaneous error.

**Conclusion.** The LMS adaptive filter is a single linear neuron driven by $\mathbf{x}(i)$, producing $y(i)=\mathbf{x}^T(i)\mathbf{w}(i)$ and error $e(i)=d(i)-y(i)$. A feedback loop uses $e(i)$ to update the weights, giving an online model of an unknown dynamic system.

---

### Short Q3. Review unconstrained optimization: steepest descent, Newton's method, and Gauss–Newton. Why is diagonal loading used? [5 marks]

**Answer.**

**Problem.** For a continuously differentiable cost function $\mathcal{E}(\mathbf{w})$, unconstrained optimization seeks

$$\mathbf{w}^*=\arg\min_{\mathbf{w}}\mathcal{E}(\mathbf{w}),\qquad \nabla\mathcal{E}(\mathbf{w}^*)=\mathbf{0}. \tag{3.7}$$

**Local iterative descent.** Starting from $\mathbf{w}(0)$, generate updates satisfying

$$\mathcal{E}(\mathbf{w}(n+1))<\mathcal{E}(\mathbf{w}(n)). \tag{3.10}$$

**Method of steepest descent.** With $\mathbf{g}(n)=\nabla\mathcal{E}(\mathbf{w}(n))$,

$$\mathbf{w}(n+1)=\mathbf{w}(n)-\eta\mathbf{g}(n), \tag{3.12}$$

where $\eta>0$ is the learning rate. A first-order Taylor expansion gives

$$\mathcal{E}(\mathbf{w}(n+1))\approx\mathcal{E}(\mathbf{w}(n))-\eta\|\mathbf{g}(n)\|^2,$$

so the cost decreases for small enough $\eta$. A small $\eta$ gives an overdamped trajectory, a large $\eta$ a zigzagging trajectory, and too large an $\eta$ instability (Fig. 3.2).

**Newton's method.** Using a second-order expansion with Hessian $\mathbf{H}(n)$,

$$\mathbf{w}(n+1)=\mathbf{w}(n)-\mathbf{H}^{-1}(n)\mathbf{g}(n). \tag{3.16}$$

It converges fast asymptotically and avoids zigzagging, but needs $\mathbf{H}(n)$ to be positive definite at every iteration and is computationally expensive.

**Gauss–Newton method.** For a sum-of-squares cost $\mathcal{E}(\mathbf{w})=\frac12\sum_i e^2(i)$ with error vector $\mathbf{e}(n)$ and Jacobian $\mathbf{J}(n)$,

$$\mathbf{w}(n+1)=\mathbf{w}(n)-\bigl(\mathbf{J}^T(n)\mathbf{J}(n)\bigr)^{-1}\mathbf{J}^T(n)\mathbf{e}(n). \tag{3.21}$$

It uses only first derivatives of the errors, but $\mathbf{J}^T\mathbf{J}$ may be singular if $\mathbf{J}$ is rank deficient. The stabilized form adds **diagonal loading**:

$$\boxed{\mathbf{w}(n+1)=\mathbf{w}(n)-\bigl(\mathbf{J}^T(n)\mathbf{J}(n)+\delta\mathbf{I}\bigr)^{-1}\mathbf{J}^T(n)\mathbf{e}(n)}. \tag{3.22}$$

**Role of diagonal loading.** $\mathbf{J}^T\mathbf{J}$ is always nonnegative definite. Adding $\delta\mathbf{I}$, with $\delta>0$, ensures that the matrix is positive definite and invertible even when $\mathbf{J}$ is rank deficient. It corresponds to the modified cost

$$\mathcal{E}(\mathbf{w})=\frac12\left\{\sum_{i=1}^{n}e^2(i)+\delta\|\mathbf{w}-\mathbf{w}(n)\|^2\right\}, \tag{3.23}$$

so $\delta$ is a **regularization parameter** (structural regularization). In signal processing, adding $\delta\mathbf{I}$ is called diagonal loading.

**Conclusion.** All three methods are local iterative descent. Steepest descent is simple but slow; Newton is fast but needs a positive-definite Hessian and is expensive; Gauss–Newton uses $\mathbf{J}^T\mathbf{J}$ and is made numerically safe by diagonal loading $\delta\mathbf{I}$.

---

### Short Q4. Define the Wiener filter and explain its relation to the least-squares filter. What statistics are needed? [5 marks]

**Answer.**

**Least-squares filter.** For an observation interval of length $n$, the error vector is

$$\mathbf{e}(n)=\mathbf{d}(n)-\mathbf{X}(n)\mathbf{w}(n). \tag{3.24}$$

Since the error is linear in the weights, one Gauss–Newton step gives the least-squares filter

$$\mathbf{w}(n+1)=\mathbf{X}^+(n)\mathbf{d}(n), \tag{3.28}$$

where

$$\mathbf{X}^+(n)=\bigl(\mathbf{X}^T(n)\mathbf{X}(n)\bigr)^{-1}\mathbf{X}^T(n). \tag{3.27}$$

**Limiting form.** Let $\mathbf{w}_o$ be the limit as $n\to\infty$. Under **ergodicity** and **stationarity**, time averages can be replaced by ensemble averages, with

$$\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(i)\mathbf{x}^T(i)], \tag{3.30}$$

$$\mathbf{r}_{dx}=\mathbb{E}[\mathbf{x}(i)d(i)], \tag{3.31}$$

and the least-squares filter tends to

$$\boxed{\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}}. \tag{3.32}$$

**Wiener filter.** The weight vector $\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$ is the **Wiener solution** of the optimum linear filtering problem. It is the **ensemble-averaged** version of the least-squares solution and requires knowledge of the second-order statistics: the correlation matrix $\mathbf{R}_{xx}$ and the cross-correlation vector $\mathbf{r}_{dx}$.

**Practical consequence.** The Wiener design is **batch** and requires the statistics of the environment, which are usually unknown or time varying. A linear **adaptive filter** avoids this requirement by adjusting its parameters recursively from data; the LMS algorithm is the standard solution.

**Conclusion.** The least-squares filter is $\mathbf{w}(n)=\mathbf{X}^+(n)\mathbf{d}(n)$; in an ergodic stationary environment it approaches the Wiener filter $\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$. The Wiener filter depends on known second-order statistics, which motivates adaptive filtering.

---

### Short Q5. Derive the LMS update rule from the instantaneous cost and state the complete algorithm. [5 marks]

**Answer.**

**Instantaneous cost.** LMS does not minimize the ensemble mean-square error directly. It minimizes the instantaneous squared error

$$\mathcal{E}(\hat{\mathbf{w}})=\frac12e^2(n). \tag{3.33}$$

**Derivation.** With the linear-neuron error

$$e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n), \tag{3.35}$$

we have $\partial e/\partial\hat{\mathbf{w}}=-\mathbf{x}(n)$. Therefore

$$\frac{\partial\mathcal{E}}{\partial\hat{\mathbf{w}}}
=e\frac{\partial e}{\partial\hat{\mathbf{w}}}
=-\mathbf{x}(n)e(n).$$

This is the instantaneous gradient estimate:

$$\hat{\mathbf{g}}(n)=-\mathbf{x}(n)e(n). \tag{3.36}$$

Using it in the steepest-descent rule $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\eta\hat{\mathbf{g}}(n)$ gives the **LMS algorithm**:

$$\boxed{\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)}. \tag{3.37}$$

**Summary of the algorithm.**

| Step | Computation |
|---|---|
| Initialization | $\hat{\mathbf{w}}(0)=\mathbf{0}$ |
| For $n=1,2,\dots$ | $e(n)=d(n)-\hat{\mathbf{w}}^T(n)\mathbf{x}(n)$ |
|  | $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$ |
| User choice | Learning rate $\eta>0$ |

**Signal-flow view.** The LMS algorithm is a stochastic feedback system; the signal-flow graph follows from

$$\hat{\mathbf{w}}(n+1)=\bigl[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\bigr]\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)d(n) \tag{3.38}$$

and the memory relation $\hat{\mathbf{w}}(n)=z^{-1}[\hat{\mathbf{w}}(n+1)]$ (Eq. 3.39).

**Conclusion.** The instantaneous gradient of $\frac12e^2(n)$ is $-\mathbf{x}(n)e(n)$, so steepest descent gives $\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n)$ with error $e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)$ and initialization $\hat{\mathbf{w}}(0)=\mathbf{0}$. No statistical knowledge or matrix inversion is required.

---

### Short Q6. Derive and interpret the Markov model of LMS in terms of the weight-error vector. [5 marks]

**Answer.**

**Weight-error vector.** Let $\mathbf{w}_o$ be the Wiener solution and define

$$\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n). \tag{3.40}$$

**Derivation.** The Wiener estimation error is

$$e_o(n)=d(n)-\mathbf{w}_o^T\mathbf{x}(n). \tag{3.44}$$

Since $e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)$ and $\hat{\mathbf{w}}(n)=\mathbf{w}_o-\boldsymbol{\varepsilon}(n)$,

$$e(n)=e_o(n)+\mathbf{x}^T(n)\boldsymbol{\varepsilon}(n).$$

Subtracting the LMS update from $\mathbf{w}_o$ gives

$$\begin{aligned}
\boldsymbol{\varepsilon}(n+1)
&=\boldsymbol{\varepsilon}(n)-\eta\mathbf{x}(n)e(n)\\
&=\bigl[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\bigr]\boldsymbol{\varepsilon}(n)
-\eta\mathbf{x}(n)e_o(n).
\end{aligned}$$

Therefore

$$\boxed{\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n)}, \tag{3.41}$$

with

$$\mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n), \tag{3.42}$$

$$\mathbf{f}(n)=-\eta\mathbf{x}(n)e_o(n). \tag{3.43}$$

**Interpretation as a Markov model.**

- $\boldsymbol{\varepsilon}(n)$ is the **state** (weight-error vector).
- $\mathbf{A}(n)$ is the **transition matrix**: it specifies how the old error carries to the next instant.
- $\mathbf{f}(n)$ is an additive **driving noise** generated internally by the Wiener estimation error.
- The model has **memory** through $z^{-1}\mathbf{I}$, with $z^{-1}[\boldsymbol{\varepsilon}(n+1)]=\boldsymbol{\varepsilon}(n)$ (Eq. 3.45), as shown in Fig. 3.4.

![Figure 3.4 — Signal-flow graph representation of the Markov model described in Eq. (3.41); the graph embodies feedback depicted in color.](images/fig-3-4.png)

**Why it is hard to analyze.** The model is **nonlinear** because $\mathbf{A}(n)$ depends on the random outer product $\mathbf{x}(n)\mathbf{x}^T(n)$, and it is **stochastic** because the training samples are random. This motivates the small-$\eta$ averaging method of Kushner.

**Conclusion.** In terms of $\boldsymbol{\varepsilon}(n)=\mathbf{w}_o-\hat{\mathbf{w}}(n)$, LMS is the Markov system $\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n)$, with transition matrix $\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ and driving noise $-\eta\mathbf{x}(n)e_o(n)$. It is a nonlinear stochastic feedback model whose averaged form is needed for convergence analysis.

---

### Short Q7. State the Langevin equation and explain its analogy with the LMS weight-error modes. [5 marks]

**Answer.**

**Langevin equation.** For a particle of mass $m$ moving in a viscous fluid, the net force consists of a viscous damping force $-\alpha v$ and a random fluctuating force $F_f(t)$. Newton's law gives

$$m\frac{dv}{dt}=-\alpha v+F_f(t).$$

Dividing by $m$ yields the **Langevin equation**

$$\boxed{\frac{dv}{dt}=-\gamma v(t)+\Gamma(t)}, \tag{3.47}$$

where

$$\gamma=\frac{\alpha}{m}, \tag{3.48}$$

$$\Gamma(t)=\frac{F_f(t)}{m}. \tag{3.49}$$

Here $\gamma$ is the damping coefficient and $\Gamma(t)$ is the **Langevin force**, the fluctuating force per unit mass. The mean kinetic energy satisfies the equipartition relation

$$\frac12\mathbb{E}[v^2(t)]=\frac12k_BT. \tag{3.46}$$

The equation balances deterministic **damping** toward rest with random **driving noise**, producing Brownian motion.

**Analogy with LMS.** For small $\eta$, orthogonal diagonalization of $\mathbf{R}_{xx}$ gives decoupled modal equations

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n), \tag{3.57}$$

or, in first-difference form,

$$\Delta v_k(n)=-\eta\lambda_k v_k(n)+\phi_k(n). \tag{3.61}$$

This is the discrete-time Langevin equation. The correspondence is:

| Langevin equation | LMS mode equation |
|---|---|
| $dv/dt$ | $\Delta v_k(n)$ |
| $\gamma v$ (damping) | $\eta\lambda_k v_k(n)$ |
| $\Gamma(t)$ (Langevin force) | $\phi_k(n)$ |

The modal noise $\phi_k(n)$ is zero-mean white noise with variance $\eta^2J_{\min}\lambda_k$.

**Consequence.** Each LMS mode is a damped mode driven by noise. The damping pulls it toward zero, while the Langevin force sustains fluctuations. This explains why the LMS weight vector executes **Brownian motion** around the Wiener solution rather than converging exactly, and why the fluctuations are smaller for small $\eta$.

**Conclusion.** The Langevin equation $\frac{dv}{dt}=-\gamma v+\Gamma(t)$ describes Brownian motion as damped motion driven by a fluctuating force. LMS modes satisfy the discrete analog $\Delta v_k(n)=-\eta\lambda_kv_k(n)+\phi_k(n)$, so LMS behaves like a system of Brownian particles around $\mathbf{w}_o$.

---

### Short Q8. State Kushner's direct-averaging method and explain its conditions and use for LMS. [5 marks]

**Answer.**

**Purpose.** The LMS Markov model

$$\boldsymbol{\varepsilon}(n+1)=\mathbf{A}(n)\boldsymbol{\varepsilon}(n)+\mathbf{f}(n),
\qquad \mathbf{A}(n)=\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$$

is nonlinear and stochastic, so its exact statistical analysis is difficult. Kushner's **direct-averaging method** replaces the random transition matrix by its average.

**Statement.** If

1. the learning rate $\eta$ is sufficiently small, and
2. the additive noise $\mathbf{f}(n)$ is essentially independent of the state $\boldsymbol{\varepsilon}(n)$,

then the modified Markov model

$$\boldsymbol{\varepsilon}_0(n+1)=\bar{\mathbf{A}}(n)\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n) \tag{3.50}$$

with the deterministic transition matrix

$$\bar{\mathbf{A}}(n)=\mathbf{I}-\eta\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)] \tag{3.51}$$

has practically the same state evolution as the original model for all $n$.

**Underlying justification.** For small $\eta$, the LMS algorithm has **long memory**, so the evolution of $\boldsymbol{\varepsilon}_0(n+1)$ can be traced back step by step to the initial condition. The smallness of $\eta$ allows **second- and higher-order terms in $\eta$** to be neglected. Finally, **ergodicity** lets time averages be replaced by ensemble averages.

**Application to LMS.** With $\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)]$, the averaged model is

$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n). \tag{3.55}$$

Eigendecomposition of $\mathbf{R}_{xx}$ then gives the decoupled modes

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n), \tag{3.57}$$

which are discrete-time Langevin equations. This is the basis of the small-$\eta$ statistical LMS theory.

**Contrast.** The deterministic matrix $\bar{\mathbf{A}}(n)$ is not the actual transition matrix of an individual LMS run; it is the averaged matrix that gives the same statistical behavior for small $\eta$. The equality holds only in the limiting case of a vanishingly small learning rate.

**Conclusion.** Kushner's method replaces $\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ by $\mathbf{I}-\eta\mathbf{R}_{xx}$ when $\eta$ is small and the driving noise is essentially independent of the state. It converts the difficult nonlinear stochastic LMS model into a tractable linear averaged model whose eigenmodes are Langevin equations.

---

### Short Q9. Outline the statistical LMS learning theory for small $\eta$ and explain the learning curve. [5 marks]

**Answer.**

**Three assumptions.**

1. **Small $\eta$:** justifies Kushner's direct-averaging method and ensures robust behavior.
2. **White Wiener estimation error:** the data obey
   $$d(n)=\mathbf{w}_o^T\mathbf{x}(n)+e_o(n), \tag{3.52}$$
   with $e_o(n)$ zero-mean white noise.
3. **Joint Gaussianity:** $\mathbf{x}(n)$ and $d(n)$ are jointly Gaussian.

**Averaged model.** With $\mathbf{R}_{xx}=\mathbb{E}[\mathbf{x}(n)\mathbf{x}^T(n)]$,

$$\boldsymbol{\varepsilon}_0(n+1)=(\mathbf{I}-\eta\mathbf{R}_{xx})\boldsymbol{\varepsilon}_0(n)+\mathbf{f}_0(n). \tag{3.55}$$

**Natural modes.** Using the orthogonal diagonalization

$$\mathbf{Q}^T\mathbf{R}_{xx}\mathbf{Q}=\boldsymbol{\Lambda}, \tag{3.56}$$

and transforming $\mathbf{v}=\mathbf{Q}^T\boldsymbol{\varepsilon}_0$, $\boldsymbol{\phi}=\mathbf{Q}^T\mathbf{f}_0$, gives

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n). \tag{3.57}$$

The driving noise has zero mean and variance $\eta^2J_{\min}\lambda_k$. Thus $\lambda_k$ sets both the damping speed and the noise strength of mode $k$.

**Learning curve.** The mean-square error is $J(n)=\mathbb{E}[|e(n)|^2]$. For small $\eta$ it obeys

$$\begin{aligned}
J(n)\approx{}&J_{\min}+\frac{\eta J_{\min}}{2}\sum_{k=1}^{M}\lambda_k\\
&+\sum_{k=1}^{M}\lambda_k\left(|v_k(0)|^2-\frac{\eta J_{\min}}{2}\right)(1-\eta\lambda_k)^{2n}.
\end{aligned} \tag{3.63}$$

**Interpretation.**

- $J_{\min}$ is the irreducible Wiener minimum mean-square error.
- The constant $\frac{\eta J_{\min}}{2}\sum_k\lambda_k$ is the steady-state excess caused by the Langevin noise; it increases with $\eta$.
- Each transient term decays as $(1-\eta\lambda_k)^{2n}$, so the slowest mode has time constant roughly $1/(\eta\lambda_{\min})$.
- Small $\eta$ reduces the steady-state offset but slows convergence; large eigenvalue spread makes the transient long.

**Conclusion.** Under the three small-$\eta$ assumptions, LMS separates into independent modes with damping $1-\eta\lambda_k$ and noise variance $\eta^2J_{\min}\lambda_k$. The learning curve of Eq. (3.63) consists of a Wiener floor, an $\eta$-proportional steady-state offset, and exponentially decaying transients controlled by the eigenvalues of $\mathbf{R}_{xx}$.

---

### Short Q10. What are the virtues and limitations of the LMS algorithm? Define the condition number and explain its effect. [5 marks]

**Answer.**

**Virtues.**

1. **Computational simplicity:** the algorithm is only a few lines of code; it uses
   $$e(n)=d(n)-\hat{\mathbf{w}}^T(n)\mathbf{x}(n),\qquad
   \hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)e(n).$$
2. **Efficiency:** its computational complexity is **linear** in the number $M$ of adjustable weights, $O(M)$ per iteration, with no matrix inverse.
3. **Robustness and model independence:** LMS is $H^\infty$ (minimax) optimal. It needs no knowledge of the environment's statistics and is robust to disturbances and initial conditions.
4. **Adaptivity:** it works in stationary environments, approaching the Wiener solution in the mean, and in nonstationary environments, where it tracks a time-varying Wiener solution.

**Limitations.**

1. **Slow convergence:** LMS typically needs on the order of **10 times the input dimensionality** $M$ of iterations to reach steady state. The problem worsens as $M$ grows.
2. **Sensitivity to input eigenstructure:** convergence is governed by the eigenvalue spread of $\mathbf{R}_{xx}$.
3. **Nonzero steady-state fluctuations:** for nonzero $\eta$, the Langevin noise causes Brownian motion around $\mathbf{w}_o$ rather than exact convergence.
4. **Learning-rate tradeoff:** small $\eta$ gives accurate steady state but slow adaptation; large $\eta$ gives fast adaptation but larger fluctuations and risk of instability.

**Condition number (eigenvalue spread).** For the correlation matrix $\mathbf{R}_{xx}$ of the input vector,

$$\chi(\mathbf{R})=\frac{\lambda_{\max}}{\lambda_{\min}}, \tag{3.67}$$

where $\lambda_{\max}$ and $\lambda_{\min}$ are its largest and smallest eigenvalues.

**Effect of large $\chi(\mathbf{R})$.** The LMS modes evolve as

$$v_k(n+1)=(1-\eta\lambda_k)v_k(n)+\phi_k(n). \tag{3.57}$$

The largest eigenvalue dictates stability: $|1-\eta\lambda_{\max}|<1$, so $\eta$ must be small. However, the slowest mode decays as $(1-\eta\lambda_{\min})$, so its time constant is about $1/(\eta\lambda_{\min})$. When $\chi$ is large, the fast and slow modes are widely separated, and the single learning rate $\eta$ cannot make the slow mode fast without destabilizing the fast mode. The input is then **ill conditioned**, and LMS convergence is slow and sensitive to variations in the input statistics.

**Conclusion.** LMS is simple, $O(M)$, robust, model independent, and $H^\infty$ optimal, but it converges slowly and is sensitive to the eigenvalue spread $\chi(\mathbf{R})=\lambda_{\max}/\lambda_{\min}$. The learning rate must be small for stability and low steady-state error, which further limits convergence speed.

---

### Short Q11. Explain learning-rate annealing and the search-then-converge schedule. [5 marks]

**Answer.**

**Need for annealing.** The ordinary LMS algorithm keeps the learning rate constant:

$$\eta(n)=\eta_0\qquad\text{for all }n. \tag{3.68}$$

This creates a fixed compromise: small $\eta_0$ gives low steady-state misadjustment but slow convergence; large $\eta_0$ gives fast initial convergence but large fluctuations and possible instability. **Learning-rate annealing** allows the learning rate to decrease with time so that the algorithm can start fast and later settle.

**Stochastic-approximation schedule.** A standard time-varying choice is

$$\eta(n)=\frac{c}{n}, \tag{3.69}$$

where $c$ is a constant. This is sufficient to guarantee convergence of the stochastic approximation algorithm, but if $c$ is large there is a danger of **parameter blowup** for small $n$, because early steps are too large.

**Search-then-converge schedule.** Darken and Moody (1992) proposed

$$\boxed{\eta(n)=\frac{\eta_0}{1+(n/\tau)}}, \tag{3.70}$$

where $\eta_0$ and $\tau$ are user-selected constants.

- **Search phase ($n\ll\tau$):** $n/\tau$ is small, so $\eta(n)\approx\eta_0$. The algorithm behaves like conventional LMS with a relatively large learning rate. Choosing $\eta_0$ within the permissible range lets the weights search and hover near a good set of values.
- **Converge phase ($n\gg\tau$):** $\eta(n)\approx\tau\eta_0/n=c/n$ with $c=\tau\eta_0$. The algorithm behaves like a traditional stochastic approximation algorithm, and the weights may converge to their optimum values.

![Figure 3.9 — Learning-rate annealing schedules: The horizontal axis, printed in color, pertains to the standard LMS algorithm.](images/fig-3-9.png)

**Advantage.** The schedule combines the fast initial search of standard LMS with the asymptotic convergence behavior of $c/n$ stochastic approximation. It does not suffer the immediate large-$c$ blowup problem for small $n$, because it starts from the finite value $\eta_0$ and only later decays as $c/n$.

**Conclusion.** Constant-$\eta$ LMS cannot simultaneously achieve fast adaptation and small steady-state fluctuation. Learning-rate annealing trades a high initial rate for a decaying tail. The search-then-converge schedule $\eta(n)=\eta_0/[1+(n/\tau)]$ uses $\eta_0$ for $n\ll\tau$ and $\tau\eta_0/n$ for $n\gg\tau$, giving fast search followed by convergence.

---

### Short Q12. Summarize the two computer experiments on the LMS algorithm and their conclusions. [5 marks]

**Answer.**

**Experiment I — linear prediction with an AR(1) process.** Haykin tests the small-$\eta$ statistical theory using the first-order autoregressive model

$$x(n)=ax(n-1)+\varepsilon(n), \tag{3.64}$$

with parameters

$$a=0.99,\qquad \sigma_\varepsilon^2=0.02,\qquad \sigma_x^2=0.995,$$

where $\varepsilon(n)$ is zero-mean white noise. The single parameter $a$ is estimated by scalar LMS with $\eta=0.001$ and $\hat{w}(0)=0$:

$$e(n)=x(n)-\hat{a}(n)x(n-1),$$

$$\hat{a}(n+1)=\hat{a}(n)+\eta e(n)x(n-1).$$

The ensemble-averaged learning curve is computed over **100 statistically independent runs** for **5,000 iterations**. The simulated curve agrees **perfectly** with the theoretical small-$\eta$ learning curve of Eq. (3.63), as shown in Fig. 3.5. This confirms both Kushner's direct-averaging method and the Langevin interpretation of LMS.

![Figure 3.5 — Experimental verification of the small-learning-rate-parameter theory of the LMS algorithm applied to an autoregressive process of order one.](images/fig-3-5.png)

**Experiment II — pattern classification with the double-moon data.** The LMS algorithm is applied to the **double-moon** configuration used in Chapter 2, for two vertical separations:

- $d=1$: linearly separable;
- $d=-4$: nonlinearly separable.

The resulting decision boundaries are shown in Figs. 3.6 and 3.7.

![Figure 3.6 — LMS classification with distance $1$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-6.png)

![Figure 3.7 — LMS classification with distance $-4$, based on the double-moon configuration of Fig. 1.8.](images/fig-3-7.png)

Comparison with the least-squares classification of Figs. 2.2 and 2.3 gives two conclusions:

1. **Classification performance is identical for all practical purposes.** LMS and least squares produce essentially the same boundaries and error rates.
2. **LMS converges much more slowly.** LMS is recursive and uses an instantaneous gradient, whereas least squares is a batch method that forms a matrix inverse in one step. A recursive least-squares implementation using second-order information is faster than LMS.

**Conclusion.** The AR(1) experiment verifies the small-$\eta$ learning-curve theory and the Langevin/Brownian-motion model to high accuracy. The double-moon experiment shows that LMS matches batch least squares in classification performance but requires many more iterations to converge because it is a recursive stochastic-gradient algorithm.

