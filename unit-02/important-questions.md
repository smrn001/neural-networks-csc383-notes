# Unit 2 — Rosenblatt's Perceptron

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction and historical development | Q1 | Q11 |
| Perceptron model and linear separability | Q1, Q4 | Q1, Q2 |
| Perceptron convergence theorem | Q2 | Q3, Q4, Q5 |
| Perceptron and Bayes classifier in a Gaussian environment | Q3 | Q6, Q7, Q8 |
| Computer experiment: double-moon classification | Q4 | Q9 |
| Batch perceptron algorithm | Q5 | Q10 |
| Limitations and historical critique | Q6 | Q12 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain the historical development of the perceptron. Draw the signal-flow graph of a single-layer perceptron, derive its induced local field, output, and decision boundary, and explain linear separability geometrically. How does the single-neuron perceptron extend to more than two classes? [10 marks]

**Answer.**

### 1. Historical background

The perceptron occupies a special place in neural-network history: it was the **first algorithmically described neural network**. Three contributions in the formative period 1943–1958 stand out:

- **McCulloch and Pitts (1943)** introduced the idea of neural networks as computing machines.
- **Hebb (1949)** postulated the first rule for **self-organized learning**.
- **Rosenblatt (1958)** proposed the perceptron as the first model for **learning with a teacher**, that is, supervised learning.

Rosenblatt's original perceptron had three types of units: **sensory units**, **association units**, and **response units**. The connections from sensory to association units had fixed weights, while the connections from association to response units had variable weights. The association units acted as preprocessors that extracted a pattern from the environment. As far as the variable weights are concerned, the original perceptron is essentially equivalent to a single response unit — a single neuron.

### 2. Perceptron model and signal-flow graph

Rosenblatt's perceptron is built around a nonlinear neuron of the **McCulloch–Pitts** type. It consists of a **linear combiner** followed by a **hard limiter** that performs the signum function.

![Figure 1.1 — Signal-flow graph of the perceptron.](images/fig-1-1.png)

The inputs are $x_1,x_2,\dots,x_m$, the synaptic weights are $w_1,w_2,\dots,w_m$, and the bias is $b$. The induced local field is

$$v = \sum_{i=1}^{m} w_i x_i + b \tag{1.1}$$

The neuron produces an output equal to $+1$ if the hard-limiter input is positive and $-1$ if it is negative:

$$y = \operatorname{sgn}(v) = \begin{cases} +1, & v > 0 \\ -1, & v < 0. \end{cases}$$

The goal is to classify the input pattern into one of two classes, $\mathcal{C}_1$ or $\mathcal{C}_2$: output $y=+1$ assigns the pattern to $\mathcal{C}_1$, while $y=-1$ assigns it to $\mathcal{C}_2$.

### 3. Decision boundary and decision regions

The perceptron divides the $m$-dimensional input space into two **decision regions** separated by the **hyperplane**

$$\sum_{i=1}^{m} w_i x_i + b = 0. \tag{1.2}$$

For two inputs $x_1$ and $x_2$, the decision boundary is a straight line (Fig. 1.2). Points above the line are assigned to one class and points below it to the other. The **bias $b$ shifts the decision boundary away from the origin**.

![Figure 1.2 — Illustration of the hyperplane (in this example, a straight line) as decision boundary for a two-dimensional, two-class pattern-classification problem.](images/fig-1-2.png)

If the bias is written as an extra weight with an input fixed at $+1$, the boundary can be written compactly as $\mathbf{w}^T\mathbf{x}=0$, where both $\mathbf{x}$ and $\mathbf{w}$ are augmented vectors.

### 4. Linear separability

For the perceptron to function properly, the two classes must be **linearly separable**: the patterns must be sufficiently separated that a hyperplane can place all patterns of one class on one side and all patterns of the other class on the other side.

Let $\mathcal{H}_1$ and $\mathcal{H}_2$ be the sets of training vectors belonging to $\mathcal{C}_1$ and $\mathcal{C}_2$. The classes are linearly separable if there exists a weight vector and bias such that

$$\begin{aligned}
\mathbf{w}^T\mathbf{x} + b &> 0 && \text{for every } \mathbf{x}\in\mathcal{H}_1, \\
\mathbf{w}^T\mathbf{x} + b &\le 0 && \text{for every } \mathbf{x}\in\mathcal{H}_2.
\end{aligned} \tag{1.4}$$

The boundary itself is assigned arbitrarily; Eq. (1.4) assigns $\mathbf{w}^T\mathbf{x}+b=0$ to $\mathcal{C}_2$. Figure 1.4a shows linearly separable classes, while Fig. 1.4b shows classes that are too close together and are therefore **nonlinearly separable** — a situation beyond the capability of a single-layer perceptron.

![Figure 1.4 — (a) A pair of linearly separable patterns. (b) A pair of non-linearly separable patterns.](images/fig-1-4.png)

### 5. Extension from two classes to many classes

A perceptron built around a single neuron is limited to classification with only two classes. Expanding the output layer to include more than one neuron allows classification with more than two classes. However, the classes must still be linearly separable for the perceptron to work properly. For the basic theory, only the single-neuron case need be considered; the extension to several output neurons is straightforward.

**Conclusion.** The perceptron is a single neuron consisting of a weighted linear combiner, a bias, and a hard-limiting signum activation. Its decision surface is a hyperplane, and it can successfully classify only patterns whose classes are linearly separable. Historically, it was the first algorithmically described neural network and the first supervised-learning model.

---

### Q2. Derive the perceptron convergence algorithm using augmented vectors. State the perceptron convergence theorem and prove it using the lower and upper bounds on the squared weight norm. Also explain the absolute error-correction procedure and the role of the learning-rate parameter. [10 marks]

**Answer.**

### 1. Augmented vectors and equivalent model

It is convenient to treat the bias as a weight driven by a fixed input equal to $+1$. Define the $(m+1)$-by-1 input and weight vectors

$$\begin{aligned}
\mathbf{x}(n) &= [+1,\ x_1(n),\ x_2(n),\dots,x_m(n)]^T, \\
\mathbf{w}(n) &= [b,\ w_1(n),\ w_2(n),\dots,w_m(n)]^T.
\end{aligned}$$

The linear combiner output is then

$$v(n) = \sum_{i=0}^{m} w_i(n)x_i(n) = \mathbf{w}^T(n)\mathbf{x}(n) \tag{1.3}$$

where $w_0(n)=b$. Equation $\mathbf{w}^T\mathbf{x}=0$ defines the decision hyperplane.

![Figure 1.3 — Equivalent signal-flow graph of the perceptron; dependence on time has been omitted for clarity.](images/fig-1-3.png)

### 2. Perceptron error-correction rule

Let the desired response be

$$d(n) = \begin{cases} +1, & \mathbf{x}(n)\in\mathcal{C}_1 \\ -1, & \mathbf{x}(n)\in\mathcal{C}_2 \end{cases} \tag{1.21}$$

and let the actual quantized response be

$$y(n) = \operatorname{sgn}[\mathbf{w}^T(n)\mathbf{x}(n)]. \tag{1.20}$$

The perceptron adaptation rule is

$$\mathbf{w}(n+1) = \mathbf{w}(n) + \eta[d(n)-y(n)]\mathbf{x}(n) \tag{1.22}$$

where $\eta$ is the learning-rate parameter, a positive constant with $0<\eta\le1$. Since $d(n)-y(n)$ is $0$ for a correctly classified pattern and $\pm2$ for a misclassified pattern, the weights are updated only when an error occurs. The algorithm is initialized with $\mathbf{w}(0)=\mathbf{0}$ and repeats for $n=1,2,\dots$.

### 3. Perceptron convergence theorem

**Theorem (Rosenblatt, 1962).** Let the subsets of training vectors $\mathcal{H}_1$ and $\mathcal{H}_2$ be linearly separable, and let the inputs presented to the perceptron originate from these two subsets. Then the perceptron converges after some $n_o$ iterations, in the sense that

$$\mathbf{w}(n_o)=\mathbf{w}(n_o+1)=\mathbf{w}(n_o+2)=\cdots$$

is a solution vector, with $n_o\le n_{\max}$.

The proof below uses the fixed-increment rule with a unit correction: when a pattern from $\mathcal{C}_1$ is misclassified, add $\mathbf{x}(n)$; when a pattern from $\mathcal{C}_2$ is misclassified, subtract $\mathbf{x}(n)$. A positive learning rate merely scales the pattern vectors and does not affect separability or the finiteness argument.

### 4. Lower bound on $\|\mathbf{w}(n+1)\|^2$

Assume the initial weight vector is $\mathbf{w}(0)=\mathbf{0}$, and consider $n$ successive corrections, each caused by a misclassified pattern from $\mathcal{C}_1$. Then

$$\mathbf{w}(k+1) = \mathbf{w}(k) + \mathbf{x}(k), \qquad k=1,\dots,n,$$

so

$$\mathbf{w}(n+1) = \mathbf{x}(1)+\mathbf{x}(2)+\cdots+\mathbf{x}(n). \tag{1.8}$$

Because the classes are linearly separable, there exists a solution vector $\mathbf{w}_o$ such that $\mathbf{w}_o^T\mathbf{x}(k)>0$ for the patterns of $\mathcal{H}_1$. Define the positive constant

$$\alpha = \min_{\mathbf{x}(n)\in\mathcal{H}_1}\mathbf{w}_o^T\mathbf{x}(n). \tag{1.9}$$

Multiplying Eq. (1.8) by $\mathbf{w}_o^T$ and using Eq. (1.9),

$$\mathbf{w}_o^T\mathbf{w}(n+1)\ge n\alpha. \tag{1.10}$$

By the Cauchy–Schwarz inequality,

$$\|\mathbf{w}_o\|^2\|\mathbf{w}(n+1)\|^2 \ge [\mathbf{w}_o^T\mathbf{w}(n+1)]^2.$$

Combining with Eq. (1.10),

$$\|\mathbf{w}(n+1)\|^2 \ge \frac{n^2\alpha^2}{\|\mathbf{w}_o\|^2}. \tag{1.12}$$

Thus the squared norm of the weight vector has a lower bound that grows **quadratically** with the number of corrections $n$.

### 5. Upper bound on $\|\mathbf{w}(n+1)\|^2$

For each correction,

$$\mathbf{w}(k+1)=\mathbf{w}(k)+\mathbf{x}(k),$$

so

$$\|\mathbf{w}(k+1)\|^2 = \|\mathbf{w}(k)\|^2 + \|\mathbf{x}(k)\|^2 + 2\mathbf{w}^T(k)\mathbf{x}(k). \tag{1.14}$$

Because the pattern was misclassified, $\mathbf{w}^T(k)\mathbf{x}(k)\le0$. Hence

$$\|\mathbf{w}(k+1)\|^2 \le \|\mathbf{w}(k)\|^2 + \|\mathbf{x}(k)\|^2.$$

Summing for $k=1,\dots,n$ and using $\mathbf{w}(0)=\mathbf{0}$,

$$\|\mathbf{w}(n+1)\|^2 \le \sum_{k=1}^{n}\|\mathbf{x}(k)\|^2 \le n\beta, \tag{1.16}$$

where

$$\beta = \max_{\mathbf{x}(k)\in\mathcal{H}_1}\|\mathbf{x}(k)\|^2. \tag{1.17}$$

Thus the squared norm also has an upper bound that grows **linearly** with $n$.

### 6. Combining the two bounds

For sufficiently large $n$, the quadratic lower bound and the linear upper bound cannot both hold. The largest possible number of corrections satisfies

$$\frac{n_{\max}^2\alpha^2}{\|\mathbf{w}_o\|^2} = n_{\max}\beta,$$

so

$$n_{\max} = \frac{\beta\|\mathbf{w}_o\|^2}{\alpha^2}. \tag{1.18}$$

Therefore the perceptron makes at most $n_{\max}$ corrections and must terminate. The same argument applies to patterns from $\mathcal{C}_2$ by changing signs.

### 7. Absolute error-correction procedure

For a variable learning rate, let $\eta(n)$ be the **smallest integer** satisfying

$$\eta(n)\mathbf{x}^T(n)\mathbf{x}(n) > \left|\mathbf{w}^T(n)\mathbf{x}(n)\right|.$$

If $\mathbf{w}^T(n)\mathbf{x}(n)$ has the wrong sign, the correction in the required direction makes $\mathbf{w}^T(n+1)\mathbf{x}(n)$ have the correct sign. This suggests presenting the same pattern repeatedly until it is classified correctly. Regardless of the initial weight vector $\mathbf{w}(0)$, convergence is assured; a nonzero initial weight merely changes the number of iterations.

In the practical error-correction rule Eq. (1.22), the learning rate satisfies $0<\eta\le1$. A **small** $\eta$ averages past inputs and gives stable weight estimates; a **large** $\eta$ gives fast adaptation to changes in the input distribution. The two requirements conflict, so the choice of $\eta$ is a trade-off.

**Conclusion.** The perceptron convergence theorem proves that if the two classes are linearly separable, the fixed-increment perceptron converges in a finite number of updates, at most $n_{\max}=\beta\|\mathbf{w}_o\|^2/\alpha^2$. The proof combines a quadratic lower bound from Cauchy–Schwarz with a linear upper bound from the update rule. The error-correction form uses a learning rate that trades stability against speed of adaptation.

---

### Q3. Derive the Bayes classifier and the likelihood-ratio test. For a Gaussian environment with equal covariance matrices, show that the Bayes classifier is a linear classifier. Give its weight and bias, and compare the perceptron with the Gaussian Bayes classifier. [10 marks]

**Answer.**

### 1. Bayes decision rule and average risk

The **Bayes classifier** minimizes the **average risk** (average cost of wrong and correct decisions) for a two-class problem.

Let:

- $p_i$ be the prior probability of class $\mathcal{C}_i$, with $p_1+p_2=1$;
- $c_{ij}$ be the cost of deciding class $\mathcal{C}_i$ when class $\mathcal{C}_j$ is true, where $c_{11}<c_{21}$ and $c_{22}<c_{12}$;
- $p_X(\mathbf{x}\mid\mathcal{C}_i)$ be the conditional density of the observation vector $\mathbf{x}$ given class $\mathcal{C}_i$.

The average risk is the sum of the costs of correct and incorrect decisions, each weighted by its prior probability and conditional density. To minimize it, a pattern $\mathbf{x}$ should be assigned to $\mathcal{C}_1$ when

$$p_1(c_{21}-c_{11})p_X(\mathbf{x}\mid\mathcal{C}_1) > p_2(c_{12}-c_{22})p_X(\mathbf{x}\mid\mathcal{C}_2);$$

otherwise it is assigned to $\mathcal{C}_2$. Points for which equality holds may be assigned arbitrarily; the convention assigns them to $\mathcal{C}_2$.

### 2. Likelihood-ratio test

Define the **likelihood ratio**

$$\Lambda(\mathbf{x}) = \frac{p_X(\mathbf{x}\mid\mathcal{C}_1)}{p_X(\mathbf{x}\mid\mathcal{C}_2)} \tag{1.28}$$

and the **threshold**

$$\xi = \frac{p_2(c_{12}-c_{22})}{p_1(c_{21}-c_{11})}. \tag{1.29}$$

Both $\Lambda(\mathbf{x})$ and $\xi$ are positive. The Bayes classifier is:

- if $\Lambda(\mathbf{x})>\xi$, assign $\mathbf{x}$ to $\mathcal{C}_1$;
- otherwise assign $\mathbf{x}$ to $\mathcal{C}_2$.

In this formulation, the data processing is confined to computing $\Lambda(\mathbf{x})$, which is invariant to the prior probabilities and misclassification costs; those quantities affect only the threshold $\xi$.

![Figure 1.5 — Two equivalent implementations of the Bayes classifier: (a) Likelihood ratio test, (b) Log-likelihood ratio test.](images/fig-1-5.png)

It is often more convenient to use the **log-likelihood ratio** $\log\Lambda(\mathbf{x})$. This is permitted because the logarithm is monotonic and because $\Lambda(\mathbf{x})$ and $\xi$ are positive.

### 3. Gaussian environment with common covariance

Assume the observation vector is Gaussian with class-dependent mean but the **same covariance matrix** $\mathbf{C}$ for both classes:

$$p_X(\mathbf{x}\mid\mathcal{C}_i) = \frac{1}{(2\pi)^{m/2}(\det(\mathbf{C}))^{1/2}} \exp\left[-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_i)^T\mathbf{C}^{-1}(\mathbf{x}-\boldsymbol{\mu}_i)\right], \quad i=1,2. \tag{1.30}$$

Here $m$ is the dimension of $\mathbf{x}$, and $\mathbf{C}$ may be nondiagonal, so the features of a class may be correlated. Also assume:

1. the two classes are **equiprobable**, $p_1=p_2=\frac{1}{2}$;
2. misclassifications carry the same cost and correct classifications cost nothing, $c_{21}=c_{12}$ and $c_{11}=c_{22}=0$.

Taking the logarithm of the likelihood ratio gives

$$\log\Lambda(\mathbf{x}) = (\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)^T\mathbf{C}^{-1}\mathbf{x} + \frac{1}{2}\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right). \tag{1.33}$$

The threshold becomes $\xi=1$, so $\log\xi=0$. Therefore the Bayes classifier is the **linear classifier**

$$y = \mathbf{w}^T\mathbf{x} + b \tag{1.35}$$

with

$$\mathbf{w} = \mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2) \tag{1.37}$$

and

$$b = \frac{1}{2}\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right). \tag{1.38}$$

The classification rule is: if $y=\log\Lambda(\mathbf{x})>0$, assign $\mathbf{x}$ to $\mathcal{C}_1$; otherwise assign it to $\mathcal{C}_2$. Thus the Gaussian Bayes classifier is a linear combiner with the above weight vector and bias.

![Figure 1.6 — Signal-flow graph of Gaussian classifier.](images/fig-1-6.png)

### 4. Perceptron versus Gaussian Bayes classifier

Both are **linear classifiers**, but they differ in important ways.

| Aspect | Perceptron | Gaussian Bayes classifier |
|---|---|---|
| Input assumption | Patterns are linearly separable; no distribution assumption | Classes are Gaussian with a common covariance matrix; distributions may overlap |
| Type | Nonparametric, adaptive | Parametric, fixed design (can be made adaptive at extra cost) |
| Decision boundary | Any separating hyperplane, not necessarily minimum-error | Minimum-error hyperplane for the assumed Gaussian distributions |
| Error behaviour | If classes overlap, convergence may fail and the algorithm may oscillate | Minimizes probability of classification error, regardless of overlap |
| Storage and computation | Stores only synaptic weights and bias; simple update | Needs mean vectors and covariance matrix; adapting it requires more storage and computation |

The Gaussian distributions may overlap even when their means are different; overlap is determined by $\boldsymbol{\mu}_1,\boldsymbol{\mu}_2$ and $\mathbf{C}$ (Fig. 1.7). In the scalar case with overlapping Gaussians, the Bayes boundary lies where the two densities cross.

![Figure 1.7 — Two overlapping, one-dimensional Gaussian distributions.](images/fig-1-7.png)

The perceptron, being nonparametric, makes no assumption about the shape of the distributions and concentrates on misclassified patterns where the distributions overlap. It can therefore work well when the input distributions are non-Gaussian or generated by nonlinear mechanisms. Conversely, the Bayes classifier is optimal only under its Gaussian model assumptions.

**Conclusion.** The Bayes classifier chooses the class that minimizes average risk, which leads to the likelihood-ratio test. In a Gaussian environment with a common covariance matrix, equal priors, and equal error costs, the log-likelihood ratio is linear in $\mathbf{x}$, with $\mathbf{w}=\mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$ and $b=\frac{1}{2}(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2-\boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1)$. The perceptron is also linear, but it is adaptive and nonparametric, while the Gaussian Bayes classifier is parametric and minimum-error under its model.

---

### Q4. Describe the double-moon classification experiment. Give the specifications, parameter settings, and results for $d=1$ and $d=-4$. What do the results demonstrate about the perceptron convergence theorem and linear separability? [10 marks]

**Answer.**

### 1. Objectives of the experiment

The computer experiment has two objectives:

1. to specify a **double-moon** classification problem that serves as a prototype for later pattern-classification experiments;
2. to demonstrate that Rosenblatt's perceptron correctly classifies **linearly separable** patterns and breaks down when linear separability is violated.

### 2. Geometry of the double-moon problem

Figure 1.8 shows two “moons” facing each other asymmetrically:

- **Region A** is symmetric about the $y$-axis.
- **Region B** is displaced to the right of the $y$-axis by the radius $r$ and below the $x$-axis by the distance $d$.
- Both moons have the same **width** $w=6$ and **radius** $r=10$.
- The vertical distance $d$ is adjustable. Increasingly positive $d$ increases the separation between the moons; increasingly negative $d$ brings them closer together.

![Figure 1.8 — The double-moon classification problem.](images/fig-1-8.png)

The training sample consists of **1,000 pairs** of data points, each pair containing one point from Region A and one point from Region B chosen randomly. The test sample contains **2,000 pairs**.

### 3. Perceptron parameters

The perceptron parameters were:

- input layer size $=2$;
- $\beta=50$ (the bound parameter in Eq. 1.17);
- learning rate $\eta$ varied linearly from $10^{-1}$ down to $10^{-5}$;
- all synaptic weights initially zero.

### 4. Case $d=1$: linearly separable moons

For $d=1$, the two moons are linearly separable. Figure 1.9a is the **learning curve**, which plots the mean-square error (MSE) against the number of epochs; the algorithm converges in **three iterations**. Figure 1.9b shows the decision boundary obtained by training: it separates the two moons and classifies all 2,000 test points perfectly.

![Figure 1.9 — Perceptron with the double-moon set at distance $d=1$.](images/fig-1-9.png)

This result is consistent with the perceptron convergence theorem: because a separating hyperplane exists, the algorithm reaches a solution in a finite number of updates.

### 5. Case $d=-4$: nonlinearly separable moons

For $d=-4$, the two moons overlap or approach too closely; the classes are **not linearly separable**. Figure 1.10a shows the learning curve **fluctuating continuously**, indicating breakdown of the algorithm. Figure 1.10b confirms this: the decision boundary intersects both moons, so some patterns from each class fall on the wrong side.

The classification error rate is

$$\frac{186}{2000}\times 100\% = 9.3\%.$$

![Figure 1.10 — Perceptron with the double-moon set at distance $d=-4$.](images/fig-1-10.png)

### 6. Interpretation

The experiment gives a direct demonstration of both sides of the perceptron convergence theorem:

- When the two classes are linearly separable ($d=1$), the perceptron converges to a separating hyperplane and generalizes perfectly to the test set.
- When linear separability fails ($d=-4$), no hyperplane can separate the classes, so the perceptron cannot settle to a solution; its learning curve keeps fluctuating and its error remains nonzero.

The **learning curve** is therefore a useful diagnostic: convergence to a stable error indicates a separable problem and a successful solution, while continual fluctuation indicates that the single-layer perceptron cannot represent the required decision boundary.

**Conclusion.** The double-moon experiment shows that the perceptron works perfectly for linearly separable patterns and breaks down for nonlinearly separable patterns. The convergence theorem guarantees finite termination only when a separating hyperplane exists; otherwise the single-layer perceptron has no solution.

---

### Q5. Derive the batch perceptron algorithm from the perceptron cost function. Explain its gradient and steepest-descent update, and compare it with the single-sample perceptron algorithm. [10 marks]

**Answer.**

### 1. Motivation

The derivation of the perceptron convergence algorithm focuses on a **single-sample correction**: the weights are corrected after each misclassified pattern. A batch version can be obtained by defining a cost function whose minimization by gradient descent yields the update rule.

### 2. Perceptron cost function

Define the **perceptron cost function**

$$J(\mathbf{w}) = \sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{w}^T\mathbf{x}(n)d(n)\right) \tag{1.39}$$

where $\mathcal{X}$ is the set of samples **misclassified** by the perceptron using $\mathbf{w}$ as its weight vector. If all samples are classified correctly, $\mathcal{X}$ is empty and $J(\mathbf{w})=0$.

For a misclassified sample, $\mathbf{w}^T\mathbf{x}(n)$ and $d(n)$ have opposite signs, so the term $-\mathbf{w}^T\mathbf{x}(n)d(n)$ is positive. Thus $J(\mathbf{w})$ is a measure of the total violation produced by the currently misclassified samples.

### 3. Gradient of the cost function

The perceptron cost function is **differentiable** with respect to $\mathbf{w}$, because the misclassified set $\mathcal{X}$ is fixed while differentiating. Its gradient is

$$\nabla J(\mathbf{w}) = \sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{x}(n)d(n)\right), \tag{1.40}$$

where the gradient operator is

$$\nabla = \left[\frac{\partial}{\partial w_1},\dots,\frac{\partial}{\partial w_m}\right]^T. \tag{1.41}$$

If the augmented weight vector includes the bias, the gradient includes the corresponding bias component as well.

### 4. Steepest descent and batch update

In the **method of steepest descent**, the adjustment at each time-step is made in a direction **opposite to the gradient**. Therefore

$$\begin{aligned}
\mathbf{w}(n+1) &= \mathbf{w}(n) - \eta(n)\nabla J(\mathbf{w}) \\
&= \mathbf{w}(n) + \eta(n)\sum_{\mathbf{x}(n)\in\mathcal{X}}\mathbf{x}(n)d(n).
\end{aligned} \tag{1.42}$$

This is the **batch perceptron algorithm**. The adjustment applied at time-step $n+1$ is the sum of all samples misclassified by $\mathbf{w}(n)$, scaled by the learning-rate parameter $\eta(n)$. It is called “batch” because at each time-step a batch of misclassified samples is used to compute the adjustment.

The single-sample perceptron algorithm is a special case: if only one misclassified pattern is used in the sum at a time, Eq. (1.42) reduces to the ordinary perceptron error-correction rule. The bias is handled automatically when $\mathbf{w}$ and $\mathbf{x}$ are augmented with the fixed input $+1$.

### 5. Comparison of batch and single-sample perceptron algorithms

| Point | Single-sample (sequential) perceptron | Batch perceptron |
|---|---|---|
| Update timing | After each misclassified pattern | After computing the sum over all currently misclassified patterns |
| Pattern order | Affects the update sequence and trajectory | Sum is order-independent within a batch |
| Trajectory | Can oscillate as individual patterns pull the boundary | Generally smoother, with fewer oscillations |
| Computation | Simple; suitable for on-line learning | More computation per update; easily parallelized |
| Cost function | Implicit error correction | Explicitly minimizes $J(\mathbf{w})$ |
| Convergence | Finite if classes are linearly separable | Also converges under the same linear-separability condition |

### 6. Remarks

The batch update is the exact gradient-descent step for the perceptron cost function. The function is zero if and only if all patterns are correctly classified (for a separable problem), so a stable zero value corresponds to a separating weight vector. In practice, the batch algorithm trades per-step simplicity for a smoother and more parallelizable update.

**Conclusion.** The perceptron cost function $J(\mathbf{w})=\sum[-\mathbf{w}^T\mathbf{x}(n)d(n)]$ over misclassified samples leads, by steepest descent, to the batch perceptron rule $\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\sum\mathbf{x}(n)d(n)$. It includes the single-sample perceptron rule as a special case and converges under the same linear-separability condition.

---

### Q6. Discuss the computational limitations of the single-layer perceptron. Explain the historical critique of Minsky and Papert, the meaning of binary parity and global generalization, and how modern neural networks overcome these limitations. [10 marks]

**Answer.**

### 1. Limitation to linearly separable patterns

A single-layer perceptron consists of a linear combiner followed by a nonlinear activation function. Its computation layer contains a single neuron in the binary-classification case. The perceptron convergence theorem guarantees a solution only when the two classes are **linearly separable**. If they are not, no choice of weights and bias can place a hyperplane between them.

This limitation is not removed by changing the form of the nonlinearity. Haykin notes that the steady-state decision-making characteristics of hard limiting and soft limiting are basically the same (Shynk, 1990; Shynk and Bershad, 1991). Formally, for a neuron consisting of a linear combiner followed by a nonlinear element, **regardless of the form of the nonlinearity**, a single-layer perceptron can classify only linearly separable patterns.

### 2. Historical critique

The first real critique came from **Minsky and Selfridge (1961)**, who pointed out that Rosenblatt's perceptron could not generalize toward the notion of **binary parity**, let alone make general abstractions.

Binary parity is a global property: the desired output depends on the entire input pattern jointly — for example, whether the number of 1s in the input is even or odd — not on individual local features considered separately. A single-layer perceptron with a fixed hyperplane decision boundary cannot represent such a global relationship for arbitrary inputs.

The computational limitations were put on a firm mathematical foundation in the book *Perceptrons* by **Minsky and Papert (1969, 1988)**. They proved that the perceptron is inherently incapable of making some **global generalizations** on the basis of locally learned examples. In the last chapter they conjectured that the limitations would also hold for multilayer networks.

### 3. Historical impact

The critique cast serious doubt on the computational capabilities of the perceptron and of neural networks in general until the mid-1980s. It contributed to a period of reduced enthusiasm for neural-network research. History has shown that the conjecture was largely unjustified: the limitations of the single-layer perceptron do not extend automatically to networks with hidden layers trained by suitable algorithms.

### 4. How modern networks overcome the limitations

Later work overcame the single-layer limitation in different ways:

- **Multilayer perceptrons trained with back-propagation** introduce hidden layers that extract higher-order statistics and form nonlinear decision boundaries. A multilayer network can therefore represent functions that are not linearly separable in the input space.
- **Radial-basis-function (RBF) networks** map the input through nonlinear basis functions in a hidden layer before a linear output layer, giving nonlinear decision boundaries.
- **Support vector machines** use a nonlinear mapping to a higher-dimensional feature space (or kernel functions) in which a linear separating surface corresponds to a nonlinear boundary in the original space.

The single-layer perceptron nevertheless remains important: it is an elegant model for linearly separable classification, historically important as the first algorithmically described neural network, and the foundation of the error-correction and convergence ideas used in later networks.

**Conclusion.** The single-layer perceptron can classify only linearly separable patterns, regardless of its nonlinearity. Minsky and Selfridge pointed out its inability to generalize to binary parity, and Minsky and Papert proved limitations on global generalization from local examples. Multilayer networks with back-propagation, RBF networks, and support vector machines overcome these limitations in different ways, while the perceptron remains the historical and conceptual foundation of neural-network learning.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Define the perceptron. Draw its signal-flow graph and write its induced local field, output, and decision-boundary equations. [5 marks]

**Answer.**

The **perceptron** is a single-layer neural network composed of a linear combiner followed by a hard limiter. It was proposed by Rosenblatt as the first model for supervised learning.

![Figure 1.1 — Signal-flow graph of the perceptron.](images/fig-1-1.png)

The inputs are $x_1,\dots,x_m$, with synaptic weights $w_1,\dots,w_m$ and bias $b$. The linear combiner produces the induced local field

$$v = \sum_{i=1}^{m} w_i x_i + b.$$

The hard limiter applies the signum function:

$$y = \operatorname{sgn}(v) = \begin{cases} +1, & v>0 \\ -1, & v<0. \end{cases}$$

The decision boundary is the hyperplane

$$\sum_{i=1}^{m} w_i x_i + b = 0.$$

Points on one side give $y=+1$ and are assigned to class $\mathcal{C}_1$; points on the other side give $y=-1$ and are assigned to $\mathcal{C}_2$. The bias shifts the boundary away from the origin. A single neuron handles two classes; adding more output neurons allows more classes, but the classes must still be linearly separable.

**Conclusion.** The perceptron is a linear combiner plus a signum hard limiter; its output is binary, its decision surface is a hyperplane, and it is limited to linearly separable classification.

---

### Short Q2. Explain linearly separable classes and the role of the bias in the perceptron decision boundary. [5 marks]

**Answer.**

Two classes $\mathcal{C}_1$ and $\mathcal{C}_2$ are **linearly separable** if a hyperplane can separate them: there exists a weighted sum and bias such that

$$\begin{aligned}
\mathbf{w}^T\mathbf{x} + b &> 0 && \text{for all } \mathbf{x}\in\mathcal{C}_1, \\
\mathbf{w}^T\mathbf{x} + b &\le 0 && \text{for all } \mathbf{x}\in\mathcal{C}_2.
\end{aligned}$$

The boundary is the hyperplane $\mathbf{w}^T\mathbf{x}+b=0$. In two dimensions it is a straight line; in $m$ dimensions it is an $(m-1)$-dimensional hyperplane.

The weight vector $\mathbf{w}$ determines the **orientation** of the boundary. The bias $b$ determines its **position**: changing $b$ shifts the hyperplane parallel to itself, away from or toward the origin, without changing its orientation. Thus a perceptron with bias can place the decision boundary anywhere in the input space, not only through the origin.

![Figure 1.4 — (a) A pair of linearly separable patterns. (b) A pair of non-linearly separable patterns.](images/fig-1-4.png)

If the classes overlap or are intertwined, no straight line or hyperplane can separate them; such classes are **nonlinearly separable**, and a single-layer perceptron has no solution.

**Conclusion.** Linear separability means that a hyperplane can place all patterns of each class on the correct side. The weights set the hyperplane orientation and the bias shifts it parallel to itself.

---

### Short Q3. Write the perceptron convergence algorithm in augmented-vector form and explain the learning-rate parameter. [5 marks]

**Answer.**

**Augmented vectors.** Treat the bias as a weight with an input fixed at $+1$:

$$\begin{aligned}
\mathbf{x}(n) &= [+1,\ x_1(n),\dots,x_m(n)]^T, \\
\mathbf{w}(n) &= [b,\ w_1(n),\dots,w_m(n)]^T.
\end{aligned}$$

Then the induced local field is $v(n)=\mathbf{w}^T(n)\mathbf{x}(n)$, the quantized response is

$$y(n)=\operatorname{sgn}[\mathbf{w}^T(n)\mathbf{x}(n)],$$

and the desired response is $d(n)=+1$ for class $\mathcal{C}_1$ and $-1$ for class $\mathcal{C}_2$.

**Algorithm.**

1. **Initialization:** set $\mathbf{w}(0)=\mathbf{0}$.
2. **Activation:** present input $\mathbf{x}(n)$ and desired response $d(n)$.
3. **Compute output:** $y(n)=\operatorname{sgn}[\mathbf{w}^T(n)\mathbf{x}(n)]$.
4. **Update weights:**
$$\mathbf{w}(n+1)=\mathbf{w}(n)+\eta[d(n)-y(n)]\mathbf{x}(n).$$
5. **Continuation:** increment $n$ and repeat until all patterns are classified correctly.

Because $d(n)-y(n)$ is $0$ for a correct classification and $\pm2$ for an error, the update occurs only for misclassified patterns.

**Learning-rate parameter.** The constant $\eta$ satisfies $0<\eta\le1$. A small $\eta$ averages past inputs and gives stable weight estimates; a large $\eta$ gives faster adaptation to changes in the input distribution. These requirements conflict, so $\eta$ must be chosen as a trade-off. The value of $\eta$ does not affect whether the patterns are linearly separable; a positive rescaling changes only the size of the corrections.

**Conclusion.** The augmented perceptron algorithm initializes zero weights, computes a signum output, and applies the error-correction rule only when the pattern is misclassified. The learning rate controls the trade-off between stable averaging and fast adaptation.

---

### Short Q4. State the perceptron convergence theorem and give the main steps of its proof. [5 marks]

**Answer.**

**Theorem.** Let $\mathcal{H}_1$ and $\mathcal{H}_2$ be linearly separable sets of training vectors, and let the inputs presented to the perceptron come from these sets. Then the perceptron converges after some $n_o$ iterations, in the sense that

$$\mathbf{w}(n_o)=\mathbf{w}(n_o+1)=\mathbf{w}(n_o+2)=\cdots$$

is a solution vector, with $n_o\le n_{\max}$.

**Proof outline (fixed-increment rule, $\mathbf{w}(0)=\mathbf{0}$).** Consider misclassified patterns from $\mathcal{C}_1$; after $n$ corrections,

$$\mathbf{w}(n+1)=\sum_{k=1}^{n}\mathbf{x}(k).$$

Let $\mathbf{w}_o$ be a solution vector and define

$$\alpha=\min_{\mathbf{x}(k)\in\mathcal{H}_1}\mathbf{w}_o^T\mathbf{x}(k)>0, \qquad \beta=\max_{\mathbf{x}(k)\in\mathcal{H}_1}\|\mathbf{x}(k)\|^2.$$

**Lower bound.** Multiplying by $\mathbf{w}_o^T$ gives $\mathbf{w}_o^T\mathbf{w}(n+1)\ge n\alpha$. By Cauchy–Schwarz,

$$\|\mathbf{w}(n+1)\|^2\ge \frac{n^2\alpha^2}{\|\mathbf{w}_o\|^2}.$$

**Upper bound.** For each correction, $\mathbf{w}^T(k)\mathbf{x}(k)\le0$, so

$$\|\mathbf{w}(k+1)\|^2\le \|\mathbf{w}(k)\|^2+\|\mathbf{x}(k)\|^2.$$

Summing gives

$$\|\mathbf{w}(n+1)\|^2\le n\beta.$$

Combining the two bounds,

$$\frac{n^2\alpha^2}{\|\mathbf{w}_o\|^2}\le n\beta
\quad\Rightarrow\quad
n\le \frac{\beta\|\mathbf{w}_o\|^2}{\alpha^2}=n_{\max}.$$

Thus the algorithm must terminate after finitely many corrections. The same argument holds for $\mathcal{C}_2$ by reversing signs.

**Conclusion.** The convergence theorem guarantees finite termination for linearly separable classes because the squared weight norm would otherwise have to grow both at least quadratically and at most linearly with the number of corrections.

---

### Short Q5. Explain the absolute error-correction procedure and the fixed-increment adaptation rule. [5 marks]

**Answer.**

**Fixed-increment rule.** In the fixed-increment perceptron, each misclassified pattern causes a correction of fixed size $\eta=1$ in the direction that reduces the error:

$$\begin{aligned}
\mathbf{w}(n+1) &= \mathbf{w}(n)+\mathbf{x}(n) && \text{for a misclassified pattern of } \mathcal{C}_1, \\
\mathbf{w}(n+1) &= \mathbf{w}(n)-\mathbf{x}(n) && \text{for a misclassified pattern of } \mathcal{C}_2.
\end{aligned}$$

Correctly classified patterns cause no change. A constant positive $\eta\ne1$ merely scales the pattern vectors and does not affect separability or the finiteness of convergence. The proof of the convergence theorem is carried out for this fixed-increment rule.

**Absolute error-correction procedure.** In the variable-learning-rate version, let $\eta(n)$ be the **smallest integer** satisfying

$$\eta(n)\mathbf{x}^T(n)\mathbf{x}(n) > \left|\mathbf{w}^T(n)\mathbf{x}(n)\right|.$$

Then, if $\mathbf{w}^T(n)\mathbf{x}(n)$ has the wrong sign, the correction $\eta(n)\mathbf{x}(n)$ has sufficient magnitude to make $\mathbf{w}^T(n+1)\mathbf{x}(n)$ have the correct sign. This suggests the procedure:

1. Present a pattern to the perceptron.
2. If it is classified correctly, make no change and move to the next pattern.
3. If it is misclassified, apply the smallest correction that reverses the sign of $\mathbf{w}^T\mathbf{x}$ for that pattern.
4. Present the same pattern again until it is classified correctly.

An initial weight vector different from zero changes only the number of iterations required; convergence is still assured when the classes are linearly separable.

**Conclusion.** The fixed-increment rule makes a unit correction for every misclassified pattern, while the absolute error-correction procedure chooses the smallest integer correction that immediately gives the misclassified pattern the correct sign.

---

### Short Q6. Explain the Bayes classifier and the likelihood-ratio test. [5 marks]

**Answer.**

The **Bayes classifier** minimizes the **average risk** — the expected cost of decisions, including both correct and incorrect classifications. For two classes, let $p_i$ be the prior probability of $\mathcal{C}_i$, $c_{ij}$ the cost of deciding $\mathcal{C}_i$ when $\mathcal{C}_j$ is true, and $p_X(\mathbf{x}\mid\mathcal{C}_i)$ the conditional density.

Minimizing the average risk leads to the decision: assign $\mathbf{x}$ to $\mathcal{C}_1$ if

$$p_1(c_{21}-c_{11})p_X(\mathbf{x}\mid\mathcal{C}_1) >
p_2(c_{12}-c_{22})p_X(\mathbf{x}\mid\mathcal{C}_2);$$

otherwise assign it to $\mathcal{C}_2$.

Define the **likelihood ratio** and **threshold**:

$$\Lambda(\mathbf{x}) = \frac{p_X(\mathbf{x}\mid\mathcal{C}_1)}{p_X(\mathbf{x}\mid\mathcal{C}_2)}, \qquad
\xi = \frac{p_2(c_{12}-c_{22})}{p_1(c_{21}-c_{11})}.$$

Both are positive. The Bayes rule becomes:

- if $\Lambda(\mathbf{x})>\xi$, decide $\mathcal{C}_1$;
- otherwise decide $\mathcal{C}_2$.

The data processing is confined to the likelihood ratio, which is independent of the priors and costs; those appear only in the threshold $\xi$. Taking logarithms gives an equivalent **log-likelihood ratio test**, since $\log$ is monotonic and $\Lambda,\xi>0$.

![Figure 1.5 — Two equivalent implementations of the Bayes classifier: (a) Likelihood ratio test, (b) Log-likelihood ratio test.](images/fig-1-5.png)

**Conclusion.** The Bayes classifier minimizes average risk by comparing the likelihood ratio with a threshold determined by the priors and misclassification costs. The log-likelihood form is computationally convenient.

---

### Short Q7. Derive the Bayes classifier for a Gaussian environment with equal covariance matrices and state its weight and bias. [5 marks]

**Answer.**

Assume the observation vector $\mathbf{x}$ is Gaussian with class-dependent mean $\boldsymbol{\mu}_i$ and the **same covariance matrix** $\mathbf{C}$ for both classes:

$$p_X(\mathbf{x}\mid\mathcal{C}_i)=\frac{1}{(2\pi)^{m/2}(\det\mathbf{C})^{1/2}}
\exp\left[-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_i)^T\mathbf{C}^{-1}(\mathbf{x}-\boldsymbol{\mu}_i)\right].$$

Assume equal priors $p_1=p_2=\frac12$, equal misclassification costs $c_{21}=c_{12}$, and zero correct-classification costs. Then the likelihood-ratio threshold is $\xi=1$, so $\log\xi=0$. Taking the logarithm of the likelihood ratio gives

$$\log\Lambda(\mathbf{x}) = (\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)^T\mathbf{C}^{-1}\mathbf{x}
+\frac12\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2-\boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right).$$

Thus the Bayes classifier is the linear classifier

$$y=\mathbf{w}^T\mathbf{x}+b$$

with

$$\mathbf{w}=\mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$$

and

$$b=\frac12\left(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2-\boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1\right).$$

The decision rule is: if $y>0$, assign $\mathbf{x}$ to $\mathcal{C}_1$; otherwise assign it to $\mathcal{C}_2$. The covariance matrix may be nondiagonal, so the features can be correlated.

**Conclusion.** Under the Gaussian, equal-covariance, equal-prior, equal-cost assumptions, the Bayes classifier reduces to a linear combiner whose weight vector is $\mathbf{C}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$ and whose bias is $\frac12(\boldsymbol{\mu}_2^T\mathbf{C}^{-1}\boldsymbol{\mu}_2-\boldsymbol{\mu}_1^T\mathbf{C}^{-1}\boldsymbol{\mu}_1)$.

---

### Short Q8. Differentiate between the perceptron and the Bayes classifier in a Gaussian environment. [5 marks]

**Answer.**

Both the perceptron and the Gaussian Bayes classifier are **linear classifiers**, but they differ in assumptions, optimality, and implementation.

| Point | Perceptron | Gaussian Bayes classifier |
|---|---|---|
| Assumption about classes | Linearly separable; no distribution assumption | Gaussian distributions with a common covariance matrix; distributions may overlap |
| Type | Nonparametric and adaptive | Parametric and fixed (can be made adaptive at extra cost) |
| Decision boundary | Any separating hyperplane | Minimum-error hyperplane for the assumed distributions |
| Error criterion | Correct classification of training patterns; no explicit probability-of-error minimization | Minimizes average risk / probability of classification error |
| Behaviour when classes overlap | May fail to converge and oscillate | Still gives an optimal boundary at the density crossing |
| Storage and computation | Stores only weights and bias; simple update | Requires means and covariance matrix; more storage and computation |

Because the Gaussian classes in the Bayes derivation **overlap**, they are not linearly separable, so the perceptron convergence theorem does not apply to that situation. The perceptron is useful when the distributions are non-Gaussian or unknown and is simple to implement adaptively; the Bayes classifier is optimal only when its Gaussian model is valid.

**Conclusion.** The perceptron is a nonparametric, adaptive linear classifier that needs linear separability for convergence. The Gaussian Bayes classifier is a parametric linear classifier that minimizes error under Gaussian assumptions and can handle overlapping classes.

---

### Short Q9. Describe the double-moon experiment and interpret the results for $d=1$ and $d=-4$. [5 marks]

**Answer.**

The **double-moon** experiment tests whether the perceptron can classify two crescent-shaped regions.

**Specifications.**

- Region A is symmetric about the $y$-axis.
- Region B is displaced to the right by the radius $r$ and below the $x$-axis by distance $d$.
- Both moons have width $w=6$ and radius $r=10$.
- The vertical distance $d$ controls separation: larger positive $d$ separates the moons; negative $d$ brings them closer.
- Training sample: **1,000 pairs**, each with one point from A and one from B.
- Test sample: **2,000 pairs**.
- Perceptron settings: two inputs, $\beta=50$, $\eta$ varied linearly from $10^{-1}$ down to $10^{-5}$, initial weights zero.

![Figure 1.8 — The double-moon classification problem.](images/fig-1-8.png)

**Case $d=1$.** The classes are linearly separable. The learning curve converges in **three iterations**, and the decision boundary separates all 2,000 test points perfectly (Fig. 1.9).

**Case $d=-4$.** The classes are not linearly separable. The learning curve fluctuates continuously and the decision boundary intersects both moons. The error rate is

$$\frac{186}{2000}\times 100\%=9.3\%$$

(Fig. 1.10).

**Conclusion.** The experiment confirms the convergence theorem for linearly separable patterns and demonstrates the perceptron's breakdown when linear separability does not hold.

---

### Short Q10. Define the perceptron cost function and derive the batch perceptron update rule. [5 marks]

**Answer.**

For a perceptron with weight vector $\mathbf{w}$, let $\mathcal{X}$ be the set of training patterns currently **misclassified**. The **perceptron cost function** is

$$J(\mathbf{w})=\sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{w}^T\mathbf{x}(n)d(n)\right).$$

If all patterns are classified correctly, $\mathcal{X}$ is empty and $J(\mathbf{w})=0$. For a misclassified pattern, $\mathbf{w}^T\mathbf{x}(n)$ and $d(n)$ have opposite signs, so the term is positive. The function is differentiable, with gradient

$$\nabla J(\mathbf{w})=\sum_{\mathbf{x}(n)\in\mathcal{X}}\left(-\mathbf{x}(n)d(n)\right).$$

Using steepest descent, the weight adjustment is in the direction opposite to the gradient:

$$\begin{aligned}
\mathbf{w}(n+1)
&=\mathbf{w}(n)-\eta(n)\nabla J(\mathbf{w}) \\
&=\mathbf{w}(n)+\eta(n)\sum_{\mathbf{x}(n)\in\mathcal{X}}\mathbf{x}(n)d(n).
\end{aligned}$$

This is the **batch perceptron algorithm**: at each step the corrections from all currently misclassified patterns are summed and scaled by the learning rate $\eta(n)$. The bias is included by augmenting $\mathbf{x}$ with $+1$ and $\mathbf{w}$ with $b$.

The single-sample perceptron update is the special case in which the sum contains one misclassified pattern at a time. The batch version generally gives a smoother trajectory, is less sensitive to pattern order within a batch, and can be parallelized.

**Conclusion.** The batch perceptron update is gradient descent on the perceptron cost function; it sums the corrections of all currently misclassified patterns and includes the single-sample perceptron rule as a special case.

---

### Short Q11. Write short notes on the historical development of the perceptron (1943–1958) and Rosenblatt's original perceptron. [5 marks]

**Answer.**

The perceptron was the **first algorithmically described neural network**. Its development rests on three contributions:

1. **McCulloch and Pitts (1943)** introduced the idea of neural networks as computing machines.
2. **Hebb (1949)** postulated the first rule for **self-organized learning**.
3. **Rosenblatt (1958)** proposed the perceptron as the first model for **learning with a teacher**, that is, supervised learning.

Rosenblatt's original perceptron had three types of units:

- **Sensory units** — receive the input.
- **Association units** — act as preprocessors that extract a pattern from the environmental input.
- **Response units** — produce the output.

The connections from sensory to association units had **fixed weights**, while the connections from association to response units had **variable weights** that were adjusted during learning. As far as the variable weights are concerned, the original perceptron is essentially equivalent to a single response unit — a single neuron.

The basic perceptron is limited to binary classification. Expanding the output layer to more than one neuron allows classification with more than two classes, but the classes must still be linearly separable. For the basic theory, the single-neuron case is sufficient.

**Conclusion.** The perceptron arose from the McCulloch–Pitts computing model and Hebb's self-organization idea, and Rosenblatt made it the first supervised-learning neural network. Its original preprocessor was fixed; only the response-layer connections were adjustable.

---

### Short Q12. What are the main limitations of the single-layer perceptron? Why did Minsky and Papert's critique matter, and how were the limitations overcome? [5 marks]

**Answer.**

**Linear separability.** A single-layer perceptron can classify only **linearly separable** patterns. This is true regardless of the form of the nonlinearity: a linear combiner followed by a nonlinear element still produces a single hyperplane decision surface. If the classes overlap or are intertwined, the perceptron has no solution.

**Minsky–Selfridge critique.** Minsky and Selfridge (1961) pointed out that the perceptron could not generalize toward the notion of **binary parity**, let alone make general abstractions. Parity is a global property because the output depends on the entire input pattern, not on local features independently.

**Minsky–Papert critique.** Minsky and Papert (1969, 1988) proved that the perceptron is inherently incapable of some **global generalizations** based on locally learned examples. They conjectured that the limitations would also hold for multilayer networks. This critique cast serious doubt on neural-network research until the mid-1980s.

**How the limitations were overcome.** The conjecture was largely unjustified. Modern approaches overcome the limitations in different ways:

- **Multilayer perceptrons trained with back-propagation** introduce hidden layers that extract higher-order statistics and produce nonlinear decision boundaries.
- **Radial-basis-function networks** use nonlinear hidden-layer basis functions before a linear output layer.
- **Support vector machines** map data to higher-dimensional feature spaces where a linear separator corresponds to a nonlinear boundary in the original space.

**Conclusion.** The single-layer perceptron is limited to linearly separable problems and cannot perform some global generalizations. The Minsky–Papert critique was historically influential, but multilayer networks, RBF networks, and support vector machines overcame the limitation.
