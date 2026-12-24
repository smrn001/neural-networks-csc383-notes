# CSC383 Neural Networks — 2078 Board Exam: Worked Solutions

> **Question source:** [2078 Board Exam, CSC383 Neural Networks](https://notes.samirniroula.com.np/bsc-csit/semester-6/csc383-neural-networks/question-bank/pastpaper-bsc-csit-sem6-csc372-2078) — question text only.  
> **Answer source:** This vault's Unit 1–8 notes and Haykin, *Neural Networks and Learning Machines*, 3rd ed. The answers below are not taken from any solution published on the website.

---

## Section A — Long-answer questions

### Q1. Differentiate between Quasi-Newton method and nonlinear conjugate gradient algorithm for supervised training of multilayer perceptron and explain conjugate gradient algorithm. [10 marks]

> Differentiate between Quasi-Newton method and nonlinear conjugate gradient algorithm for supervised training of multilayer perceptron and explain conjugate gradient algorithm.

#### 1. Setting: supervised training as nonlinear optimization

Training a multilayer perceptron (MLP) by supervised learning means choosing the weight vector $\mathbf{w}$ to minimize the average error over the training sample, $\mathcal{E}_{\text{av}}(\mathbf{w})$. Expanding the cost about the current point $\mathbf{w}(n)$ by Taylor series gives

$$\mathcal{E}_{\text{av}}(\mathbf{w}(n)+\Delta\mathbf{w}(n))
=\mathcal{E}_{\text{av}}(\mathbf{w}(n))+\mathbf{g}^T(n)\Delta\mathbf{w}(n)
+\frac{1}{2}\Delta\mathbf{w}^T(n)\mathbf{H}(n)\Delta\mathbf{w}(n)+\text{higher-order terms}, \tag{4.111}$$

where

$$\mathbf{g}(n)=\left.\frac{\partial\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}}\right|_{\mathbf{w}=\mathbf{w}(n)},\qquad
\mathbf{H}(n)=\left.\frac{\partial^2\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}^2}\right|_{\mathbf{w}=\mathbf{w}(n)}. \tag{4.112, 4.113}$$

Steepest descent (ordinary back-propagation) uses only $\mathbf{g}(n)$:

$$\Delta\mathbf{w}(n)=-\eta\mathbf{g}(n). \tag{4.114}$$

It is simple but converges slowly because it ignores the curvature $\mathbf{H}$. Newton's method uses the exact inverse Hessian,

$$\Delta\mathbf{w}^{*}(n)=\mathbf{H}^{-1}(n)\mathbf{g}(n), \tag{4.115}$$

*(Sign note: Eq. (4.115) is printed this way in Haykin and in Unit 5's notes. With the gradient convention of Eq. (4.112), the minimizing Newton step actually carries a minus sign, $\Delta\mathbf{w}^{*}(n)=-\mathbf{H}^{-1}(n)\mathbf{g}(n)$; the book's printed form is retained here for consistency with the source.)*

but computing and inverting $\mathbf{H}$ is expensive, $\mathbf{H}$ may not be positive definite, and the method is not guaranteed to converge for a nonquadratic cost. Both quasi-Newton and conjugate-gradient methods are **second-order-like** methods that try to capture curvature while avoiding the explicit Hessian.

#### 2. Quasi-Newton method

A quasi-Newton method has the form

$$\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\mathbf{s}(n), \tag{4.132}$$

$$\mathbf{s}(n)=-\mathbf{S}(n)\mathbf{g}(n), \tag{4.133}$$

where $\mathbf{S}(n)$ is a positive-definite matrix that is updated from iteration to iteration so that it approximates the inverse Hessian $\mathbf{H}^{-1}$ **without ever computing or inverting $\mathbf{H}$**. Curvature information is extracted from the gradient change

$$\mathbf{q}(n)=\mathbf{g}(n+1)-\mathbf{g}(n) \tag{4.134}$$

and the weight change

$$\Delta\mathbf{w}(n)=\mathbf{w}(n+1)-\mathbf{w}(n), \tag{4.135}$$

using the secant relation

$$\mathbf{q}(n)\simeq\left(\frac{\partial}{\partial\mathbf{w}}\mathbf{g}(n)\right)\Delta\mathbf{w}(n). \tag{4.136}$$

The widely used Broyden–Fletcher–Goldfarb–Shanno (BFGS) and Davidon–Fletcher–Powell (DFP) algorithms update $\mathbf{S}(n)$ recursively; in Haykin's notation the update is Eq. (4.139), with

$$\mathbf{v}(n)=\frac{\Delta\mathbf{w}(n)}{\Delta\mathbf{w}^T(n)\Delta\mathbf{w}(n)}
-\frac{\mathbf{S}(n)\mathbf{q}(n)}{\mathbf{q}^T(n)\mathbf{S}(n)\mathbf{q}(n)}, \tag{4.140}$$

$$0\le\xi(n)\le 1. \tag{4.141}$$

The choice $\xi(n)=0$ gives DFP; $\xi(n)=1$ gives BFGS, generally regarded as the best quasi-Newton member.

**Cost and behaviour.** $\mathbf{S}(n)$ is a $W\times W$ matrix, where $W$ is the number of weights. The method therefore has **$O(W^2)$** storage and matrix–vector cost per iteration. It converges faster than conjugate gradients when the line search is accurate and the operating point is near a local minimum with positive-definite Hessian, and it is less sensitive to line-search inaccuracy. This cost restricts quasi-Newton methods to **small networks**.

#### 3. Nonlinear conjugate-gradient algorithm

The conjugate-gradient (CG) method is intermediate between steepest descent and Newton's method. It was developed first for the quadratic function

$$f(\mathbf{x})=\frac{1}{2}\mathbf{x}^T\mathbf{A}\mathbf{x}-\mathbf{b}^T\mathbf{x}+c, \tag{4.116}$$

whose minimizer is $\mathbf{x}^*=\mathbf{A}^{-1}\mathbf{b}$. A set of nonzero direction vectors $\mathbf{s}(0),\mathbf{s}(1),\dots,\mathbf{s}(W-1)$ is **$\mathbf{A}$-conjugate** if

$$\mathbf{s}^T(n)\mathbf{A}\mathbf{s}(j)=0\qquad\text{for all }n\ne j. \tag{4.118}$$

If $\mathbf{A}=\mathbf{I}$, conjugacy reduces to ordinary orthogonality. In the transformed space $\mathbf{v}=\mathbf{A}^{1/2}\mathbf{x}$, the elliptic level sets of $f$ become circular, and a pair of $\mathbf{A}$-conjugate directions becomes a pair of orthogonal directions (Fig. 4.20). Since $\mathbf{A}$ is positive definite, the $\mathbf{A}$-conjugate vectors are linearly independent and span the weight space.

The conjugate-direction iteration is

$$\mathbf{x}(n+1)=\mathbf{x}(n)+\eta(n)\mathbf{s}(n),\qquad n=0,1,\dots,W-1, \tag{4.119}$$

where $\eta(n)$ is chosen by a **line search**:

$$f(\mathbf{x}(n)+\eta(n)\mathbf{s}(n))=\min_{\eta}f(\mathbf{x}(n)+\eta\mathbf{s}(n)). \tag{4.120}$$

For the quadratic case, the minimizing learning rate is

$$\eta(n)=\frac{\mathbf{s}^T(n)\mathbf{A}\mathbf{e}(n)}{\mathbf{s}^T(n)\mathbf{A}\mathbf{s}(n)},\qquad
\mathbf{e}(n)=\mathbf{x}(n)-\mathbf{x}^*. \tag{4.121, 4.122}$$

At iteration $n$ the method minimizes $f$ over the expanding linear space spanned by $\mathbf{s}(0),\dots,\mathbf{s}(n)$, and for a quadratic function it reaches the optimum in **at most $W$ iterations**.

For a multilayer perceptron, replace $\mathbf{x}$ by $\mathbf{w}$, $\mathbf{A}$ by the local Hessian $\mathbf{H}$, and $\mathbf{b}$ by the gradient data. The cost is approximated by a quadratic near a local minimum, and the directions are generated sequentially from the gradients.

**Direction generation.** Define the residual

$$\mathbf{r}(n)=-\mathbf{g}(n)$$

(the negative gradient, which is the steepest-descent direction). For $n\ge 1$, choose

$$\mathbf{s}(n)=\mathbf{r}(n)+\beta(n)\mathbf{s}(n-1), \tag{4.126}$$

where $\beta(n)$ is chosen so that successive directions are $\mathbf{A}$-conjugate. In the quadratic case,

$$\beta(n)=-\frac{\mathbf{s}^T(n-1)\mathbf{A}\mathbf{r}(n)}
{\mathbf{s}^T(n-1)\mathbf{A}\mathbf{s}(n-1)}, \tag{4.127}$$

which still contains $\mathbf{A}$. To avoid evaluating $\mathbf{A}$ (or the Hessian), two gradient-only formulas are used:

$$\beta_{\text{PR}}(n)=
\frac{\mathbf{r}^T(n)\left(\mathbf{r}(n)-\mathbf{r}(n-1)\right)}
{\mathbf{r}^T(n-1)\mathbf{r}(n-1)}
\quad\text{(Polak–Ribière)}, \tag{4.128}$$

$$\beta_{\text{FR}}(n)=
\frac{\mathbf{r}^T(n)\mathbf{r}(n)}
{\mathbf{r}^T(n-1)\mathbf{r}(n-1)}
\quad\text{(Fletcher–Reeves)}. \tag{4.129}$$

The two are equivalent for a quadratic cost but differ for a nonquadratic MLP cost. Polak–Ribière is usually superior because it breaks the "jamming" that can occur when conjugacy is lost through line-search inaccuracies. Convergence is guaranteed by the restart rule

$$\beta(n)=\max\{\beta_{\text{PR}}(n),0\}, \tag{4.130}$$

which restarts the search in the steepest-descent direction whenever $\beta_{\text{PR}}$ would be negative.

**Line search.** Each iteration requires minimizing $\mathcal{E}_{\text{av}}(\mathbf{w}+\eta\mathbf{s})$ with respect to $\eta$ for fixed $\mathbf{w}$ and $\mathbf{s}$ (Fig. 4.21). A line-search algorithm first finds a **bracket** $\eta_1<\eta_2<\eta_3$ with

$$\mathcal{E}_{\text{av}}(\eta_1)\ge\mathcal{E}_{\text{av}}(\eta_3)\ge\mathcal{E}_{\text{av}}(\eta_2), \tag{4.131}$$

then performs **sectioning**, often by inverse parabolic interpolation through three points (Fig. 4.22). Brent's method is a robust refinement of this procedure.

**Algorithm (Table 4.3).**

1. Choose $\mathbf{w}(0)$; use back-propagation to compute $\mathbf{g}(0)$.
2. Set $\mathbf{s}(0)=\mathbf{r}(0)=-\mathbf{g}(0)$.
3. At step $n$, use a line search to find $\eta(n)$ minimizing $\mathcal{E}_{\text{av}}(\mathbf{w}(n)+\eta\mathbf{s}(n))$.
4. If $\|\mathbf{r}(n)\|\le\varepsilon\|\mathbf{r}(0)\|$, stop.
5. Update $\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\mathbf{s}(n)$.
6. Compute $\mathbf{g}(n+1)$ by back-propagation and set $\mathbf{r}(n+1)=-\mathbf{g}(n+1)$.
7. Compute $\beta(n+1)=\max\left\{\dfrac{\mathbf{r}^T(n+1)(\mathbf{r}(n+1)-\mathbf{r}(n))}
{\mathbf{r}^T(n)\mathbf{r}(n)},0\right\}$.
8. Set $\mathbf{s}(n+1)=\mathbf{r}(n+1)+\beta(n+1)\mathbf{s}(n)$, increment $n$, and return to step 3.

The CG method needs only $O(W)$ memory and $O(W)$ operations per iteration because it stores vectors such as $\mathbf{g}$, $\mathbf{r}$, and $\mathbf{s}$, not a $W\times W$ matrix.

#### 4. Comparison

| Point | Quasi-Newton (BFGS/DFP) | Nonlinear conjugate gradient |
|---|---|---|
| Second-order information | Builds and stores an approximation $\mathbf{S}(n)\approx\mathbf{H}^{-1}$ | Generates conjugate direction vectors from successive gradients |
| Storage/complexity | $O(W^2)$ | $O(W)$ |
| Direction rule | $\mathbf{s}(n)=-\mathbf{S}(n)\mathbf{g}(n)$ | $\mathbf{s}(n)=\mathbf{r}(n)+\beta(n)\mathbf{s}(n-1)$ |
| Line search | Line search used, but method is less sensitive to its accuracy | Relies critically on line-search accuracy; inaccurate search causes jamming |
| Convergence | Faster near a local minimum; approximates Newton's method | Between steepest descent and Newton; at most $W$ steps for a quadratic cost |
| Practical scale | Small-scale networks only | Suitable for much larger networks |
| Restart/robustness | Positive-definite $\mathbf{S}$ helps descent; BFGS update | Clamped Polak–Ribière coefficient restarts as steepest descent |

*Source: Unit 5, §4.16; Haykin pp. 186–201, Eqs. (4.111)–(4.141), Figs. 4.20–4.22, Table 4.3.*

![Figure 4.20 — Interpretation of A-conjugate vectors.](../unit-05/images/fig-4-20.png)

*Figure 4.20 — (a) Elliptic locus in two-dimensional weight space; (b) transformed into a circular locus, where conjugate directions become orthogonal.*

![Figure 4.21 — Line search along direction s.](../unit-05/images/fig-4-21.png)

*Figure 4.21 — Line search along the direction $\mathbf{s}$ in weight space.*

---

### Q2. How XOR problem can be solved by Radial-Basis Function networks. Draw necessary figures and perform required calculations to complete the specification of the RBF network. [10 marks]

> How XOR (Exclusive OR) problem can be solved by Radial-Basis Function networks. Draw necessary figures and perform required calculations to complete the specification of the RBF network.

#### 1. Why XOR is not solvable by a single linear neuron

The XOR problem has four input patterns in $\mathbb{R}^2$:

| Pattern $\mathbf{x}$ | Desired output $d$ |
|---|---|
| $(0,0)$ | $0$ |
| $(0,1)$ | $1$ |
| $(1,1)$ | $0$ |
| $(1,0)$ | $1$ |

The two classes are $\mathcal{C}_0=\{(0,0),(1,1)\}$ and $\mathcal{C}_1=\{(0,1),(1,0)\}$. No straight line (hyperplane) in the input plane separates them: the two class-1 points lie on opposite sides of the diagonal through the two class-0 points. Hence a single-layer perceptron cannot solve XOR. This is the standard example of a **non-linearly separable** dichotomy (Unit 5 §4.5; Unit 6 §5.2).

![Figure 5.2 — (a) The four patterns of the XOR problem; (b) decision-making diagram in hidden space.](../unit-06/images/fig-5-2.png)

*Figure 5.2 — (a) The four patterns of the XOR problem; (b) after the Gaussian hidden-unit mapping, the two classes are linearly separable in the $(\varphi_1,\varphi_2)$ plane.*

#### 2. RBF network used

A radial-basis-function (RBF) network has the three-layer structure of Fig. 5.3:

- **input layer:** $m_0=2$ source nodes carrying $\mathbf{x}=(x_1,x_2)^T$;
- **hidden layer:** $K$ units, each computing a radial-basis function of the distance from the input to a center $\mathbf{t}_j$;
- **output layer:** a linear combiner (or a linear threshold unit) whose output is

$$F(\mathbf{x})=\sum_{j=1}^{K}w_j\,\varphi_j(\mathbf{x}),\qquad
\varphi_j(\mathbf{x})=\exp\left(-\frac{\|\mathbf{x}-\mathbf{t}_j\|^2}{2\sigma^2}\right). \tag{5.20, 5.21}$$

For XOR the two classes are left/right corners of the unit square, so **two Gaussian hidden units** are sufficient. Following Haykin's Example 1 in §5.2, place the centers at the two opposite corners:

$$\mathbf{t}_1=(1,1),\qquad \mathbf{t}_2=(0,0).$$

Choose the width so that $2\sigma^2=1$, i.e.

$$\sigma^2=\frac{1}{2},\qquad \sigma=\frac{1}{\sqrt{2}}\approx 0.7071.$$

Then the hidden functions are simply

$$\varphi_1(\mathbf{x})=\exp\left(-\|\mathbf{x}-(1,1)\|^2\right),\qquad
\varphi_2(\mathbf{x})=\exp\left(-\|\mathbf{x}-(0,0)\|^2\right).$$

(If the labels of $\varphi_1$ and $\varphi_2$ are interchanged, the two columns of the table below are interchanged and the output weights are interchanged; the network is equivalent.)

![Figure 5.3 — Structure of an RBF network based on interpolation theory.](../unit-06/images/fig-5-3.png)

*Figure 5.3 — Structure of an RBF network: input layer, Gaussian hidden layer, and linear output unit.*

#### 3. Calculation of the hidden-unit responses

For each input pattern, compute the squared Euclidean distances to the two centers and substitute in the Gaussian functions. For example,

$$\varphi_1(0,1)=\exp\left(-\|(0,1)-(1,1)\|^2\right)=e^{-1}=0.3678,$$

$$\varphi_2(0,1)=\exp\left(-\|(0,1)-(0,0)\|^2\right)=e^{-1}=0.3678,$$

$$\varphi_1(0,0)=\exp\left(-\|(0,0)-(1,1)\|^2\right)=e^{-2}=0.1353,$$

$$\varphi_1(1,1)=\exp(0)=1.$$

The complete hidden-layer response table is:

| Input $\mathbf{x}$ | $\varphi_1(\mathbf{x})$ (center $(1,1)$) | $\varphi_2(\mathbf{x})$ (center $(0,0)$) | Desired $d$ |
|---|---:|---:|---:|
| $(1,1)$ | $1.0000$ | $0.1353$ | $0$ |
| $(0,1)$ | $0.3678$ | $0.3678$ | $1$ |
| $(0,0)$ | $0.1353$ | $1.0000$ | $0$ |
| $(1,0)$ | $0.3678$ | $0.3678$ | $1$ |

This is Table 5.1 of Haykin/Unit 6. In the $(\varphi_1,\varphi_2)$ plane the four input patterns map to:

- class $0$: $(1,0.1353)$ and $(0.1353,1)$;
- class $1$: $(0.3678,0.3678)$ (both class-1 patterns coincide by symmetry).

The two classes are now linearly separable. The line

$$\varphi_1+\varphi_2=1$$

puts the class-1 point on the low side because $0.3678+0.3678=0.7356<1$, and the two class-0 points on the high side because $1+0.1353=1.1353>1$.

#### 4. Specification of the output layer

The output layer is a linear threshold unit (a perceptron) acting on the hidden outputs:

$$v=w_1\varphi_1+w_2\varphi_2+b.$$

**Simple threshold choice.** Set

$$w_1=w_2=-1,\qquad b=+1,$$

so that

$$v=1-(\varphi_1+\varphi_2).$$

Then:

- $(0,1)$ or $(1,0)$: $v=1-0.7356=+0.2644>0$;
- $(0,0)$ or $(1,1)$: $v=1-1.1353=-0.1353<0$.

The decision boundary is exactly $\varphi_1+\varphi_2=1$. Taking the hard-limiter output as $1$ for $v\ge0$ and $0$ for $v<0$ gives the XOR truth table. Thus the RBF network is completely specified as:

| Layer | Parameters |
|---|---|
| Hidden centers | $\mathbf{t}_1=(1,1)$, $\mathbf{t}_2=(0,0)$ |
| Hidden width | $\sigma^2=1/2$, $2\sigma^2=1$ |
| Hidden functions | $\varphi_1=e^{-\|\mathbf{x}-(1,1)\|^2}$, $\varphi_2=e^{-\|\mathbf{x}-(0,0)\|^2}$ |
| Output weights | $w_1=w_2=-1$ |
| Output bias | $b=+1$ |
| Output rule | $y=1$ if $v\ge0$, else $0$ (or $y=\operatorname{sgn}(v)$ with classes $\pm1$) |

**Exact linear-output fit (optional check).** If the output is required to be a real linear combination $F=w(\varphi_1+\varphi_2)+b$ equal to $0$ or $1$ exactly, symmetry $w_1=w_2=w$ gives two effective equations:

$$0.3678(2w)+b=1,\qquad 1.1353w+b=0.$$

Subtracting, $(0.7356-1.1353)w=1$, so

$$w\approx -2.5027,\qquad b\approx 2.8414.$$

Then $F(\mathbf{x})=-2.5027(\varphi_1+\varphi_2)+2.8414$ returns $0.000$ on class 0 and $1.000$ on class 1 (to rounding). This shows that the same two hidden units can be completed either as a threshold classifier or as an exact linear-output interpolator.

#### 5. Interpretation

- The nonlinear hidden mapping does not need to increase the input dimension here: $m_0=m_1=2$. A nonlinear transformation alone is sufficient to make the XOR dichotomy linearly separable, exactly as illustrated by Haykin's XOR example.
- In a practical RBF network, the number of hidden units $K$ is usually much smaller than the training-sample size $N$, and the centers are found by clustering (e.g. K-means) rather than placed at every sample; the output weights are then found by linear least squares or recursive least squares (Unit 6 §5.4–§5.7).
- The RBF network trains in two stages: centers and widths first, then linear output weights. There is no back-propagation through the hidden layer, which is the main structural and training difference from an MLP.

*Source: Unit 6 §5.2, §5.4; Haykin pp. 231–242, Example 1, Table 5.1, Figs. 5.2–5.3, Eqs. (5.20)–(5.21).*

---

### Q3. Explain real-time recurrent learning algorithm for training a recurrent network with a practical example. [10 marks]

> Explain real-time recurrent learning algorithm for training a recurrent network with a practical example.

#### 1. Why recurrent learning is different

In a recurrent network the state at time $n+1$ depends on the state at time $n$:

$$\mathbf{x}(n+1)=\boldsymbol{\varphi}\!\left(\mathbf{W}_a\mathbf{x}(n)+\mathbf{W}_b\mathbf{u}(n)\right), \tag{15.10}$$

$$\mathbf{y}(n)=\mathbf{W}_c\mathbf{x}(n). \tag{15.11}$$

Here $\mathbf{u}(n)$ is the $m$-by-1 input, $\mathbf{x}(n)$ the $q$-by-1 state, $\mathbf{y}(n)$ the $p$-by-1 output, and $\mathbf{W}_a,\mathbf{W}_b,\mathbf{W}_c$ are the feedback, input, and output weight matrices. Because of the feedback, a change in a weight affects not only the present output but also future states and future outputs. The gradient of the error must therefore account for **all temporal paths** through which a weight influences the output.

Three standard approaches are:

1. **Back-propagation through time (BPTT):** unfold the recurrent network in time and back-propagate through the unfolded graph.
2. **Real-time recurrent learning (RTRL):** propagate the sensitivities $\partial\mathbf{x}(n)/\partial\mathbf{w}$ **forward in time**, while the network runs.
3. **Extended Kalman filter (EKF):** treat the weights as states to be estimated.

RTRL is derived by Williams and Zipser (1989). Its name comes from the fact that the weights are adjusted in **real time**, i.e. while the network continues to perform its signal-processing function.

#### 2. State-space form and weight vectors

For the fully connected recurrent network of $q$ neurons and $m$ external inputs, define the augmented input–state vector

$$\boldsymbol{\xi}_n=
\begin{bmatrix}
\mathbf{x}_n\\[1pt]
1\\[1pt]
\mathbf{u}_n
\end{bmatrix}
\in\mathbb{R}^{q+m+1}. \tag{15.44}$$

The first element of $\mathbf{u}_n$ is fixed at $+1$, and the corresponding first weight in each neuron's input-weight vector represents the bias. For neuron $j$, collect its feedback and input weights into

$$\mathbf{w}_j=
\begin{bmatrix}
\mathbf{w}_{a,j}\\[1pt]
\mathbf{w}_{b,j}
\end{bmatrix}
\in\mathbb{R}^{q+m+1},\qquad j=1,2,\dots,q. \tag{15.43}$$

The state equation in component form is

$$x_{j,n+1}=\varphi\!\left(\mathbf{w}_j^T\boldsymbol{\xi}_n\right),
\qquad j=1,2,\dots,q. \tag{15.42}$$

The output error vector is

$$\mathbf{e}_n=\mathbf{d}_n-\mathbf{y}_n
=\mathbf{d}_n-\mathbf{W}_c\mathbf{x}_n, \tag{15.49}$$

and the instantaneous error energy is

$$\mathcal{E}_n=\frac{1}{2}\mathbf{e}_n^T\mathbf{e}_n. \tag{15.50}$$

#### 3. Sensitivity matrices

For neuron $j$, define the **sensitivity matrix**

$$\boldsymbol{\Lambda}_{j,n}=\frac{\partial\mathbf{x}_n}{\partial\mathbf{w}_j}.$$

It has $q$ rows (one for each state component) and $q+m+1$ columns (one for each component of $\mathbf{w}_j$). Its $(k,l)$ element is

$$\lambda_{j,kl,n}=\frac{\partial x_{k,n}}{\partial w_{j,l}},$$

where $w_{j,l}$ is the $l$th component of the weight vector of neuron $j$.

Differentiate the state equation (15.42) with respect to $\mathbf{w}_j$ and use the chain rule. The result is the **RTRL recursion**:

$$\boldsymbol{\Lambda}_{j,n+1}
=\mathbf{D}_n\left(\mathbf{W}_a\boldsymbol{\Lambda}_{j,n}+\mathbf{U}_{j,n}\right),
\qquad j=1,2,\dots,q, \tag{15.48}$$

where

$$\mathbf{D}_n=\operatorname{diag}\!\left(
\varphi'(\mathbf{w}_1^T\boldsymbol{\xi}_n),\dots,
\varphi'(\mathbf{w}_q^T\boldsymbol{\xi}_n)
\right)$$

is the diagonal matrix of activation derivatives, and $\mathbf{U}_{j,n}$ is the input-forcing matrix whose $j$th row is $\boldsymbol{\xi}_n^T$ and whose other rows are zero; it accounts for the direct dependence of neuron $j$'s state on its own weights. In component form,

$$\lambda_{j,kl,n+1}
=\varphi'\!\left(v_{j,n}\right)
\left(
\sum_{i=1}^{q}w_{a,ji}\,\lambda_{i,kl,n}
+\delta_{kj}\,\xi_{l,n}
\right), \tag{15.48'} $$

where $v_{j,n}=\mathbf{w}_j^T\boldsymbol{\xi}_n$ and $\delta_{kj}$ is the Kronecker delta. The sensitivity matrices are initialized as

$$\boldsymbol{\Lambda}_{j,0}=\mathbf{0}\qquad\text{for all }j, \tag{15.53}$$

which expresses the fact that the network initially resides in a constant state.

The error gradient with respect to the weights of neuron $j$ is obtained by differentiating Eq. (15.50):

$$\frac{\partial\mathcal{E}_n}{\partial\mathbf{w}_j}
=-\boldsymbol{\Lambda}_{j,n}^T\mathbf{W}_c^T\mathbf{e}_n.$$

Hence the steepest-descent weight adjustment is

$$\Delta\mathbf{w}_{j,n}
=\eta\,\boldsymbol{\Lambda}_{j,n}^T\mathbf{W}_c^T\mathbf{e}_n, \tag{15.51, 15.52}$$

where $\eta$ is the learning-rate parameter. In the scalar-output case ($p=1$), this reduces to

$$\Delta w_{kl,n}=\eta\,(d_{1,n}-x_{1,n})\,\lambda_{1,kl,n}$$

when the output is the first state, $y_n=x_{1,n}$.

Because RTRL uses the **instantaneous** gradient at time $n$, it is an approximation to steepest descent on the total error over all time, analogous to the stochastic gradient used by LMS and on-line back-propagation. The practical differences from the true gradient are small when $\eta$ is small; a small $\eta$ also keeps the time scale of weight changes much slower than the time scale of the network dynamics, which is necessary for stability.

#### 4. Summary of the RTRL algorithm (Table 15.1)

| Step | Operation |
|---|---|
| Initialization | Set weights to small random values; set $\mathbf{x}(0)=\mathbf{0}$; set $\boldsymbol{\Lambda}_{j,0}=\mathbf{0}$ for all $j$. |
| 1 | At time $n$, form $\boldsymbol{\xi}_n=[\mathbf{x}_n,1,\mathbf{u}_n]^T$. |
| 2 | Compute output $\mathbf{y}_n=\mathbf{W}_c\mathbf{x}_n$ and error $\mathbf{e}_n=\mathbf{d}_n-\mathbf{y}_n$. |
| 3 | Compute gradient/update using the current sensitivities: $\Delta\mathbf{w}_{j,n}=\eta\boldsymbol{\Lambda}_{j,n}^T\mathbf{W}_c^T\mathbf{e}_n$. |
| 4 | Propagate the state: $\mathbf{x}_{n+1}=\boldsymbol{\varphi}(\mathbf{W}_a\mathbf{x}_n+\mathbf{W}_b\mathbf{u}_n)$. |
| 5 | Propagate the sensitivities: $\boldsymbol{\Lambda}_{j,n+1}=\mathbf{D}_n(\mathbf{W}_a\boldsymbol{\Lambda}_{j,n}+\mathbf{U}_{j,n})$ for all $j$. |
| 6 | Update the weights $\mathbf{w}_j\leftarrow\mathbf{w}_j+\Delta\mathbf{w}_{j,n}$ and repeat for $n+1$. |

**Complexity.** Each step updates $q$ sensitivity matrices, each of size $q\times(q+m+1)$, so there are $q\cdot q(q+m+1)=q^2(q+m+1)$ sensitivity entries in total. Each entry requires a sum over the $q$ feedback weights, so the time complexity is

$$O\!\left(q^3(q+m+1)\right)=O\!\left(q^2W_{\text{total}}\right)$$

per time step, where $W_{\text{total}}=q(q+m+1)$ is the total number of weights; memory is $O(q^2(q+m+1))=O(qW_{\text{total}})$. This is expensive for large $q$, but the method is fully **on-line and causal**: it does not store the entire past history as BPTT does, and it can run while the network processes a continuous signal.

#### 5. Practical example: fully connected recurrent network with 2 inputs and 3 neurons (Haykin Example 5)

Consider the fully connected recurrent network of Fig. 15.6/15.10 with

$$m=2,\qquad q=3,\qquad p=1.$$

The matrices are (Example 1 of §15.2):

$$\mathbf{W}_a=
\begin{bmatrix}
w_{11}&w_{12}&w_{13}\\
w_{21}&w_{22}&w_{23}\\
w_{31}&w_{32}&w_{33}
\end{bmatrix},\qquad
\mathbf{W}_b=
\begin{bmatrix}
b_1&w_{14}&w_{15}\\
b_2&w_{24}&w_{25}\\
b_3&w_{34}&w_{35}
\end{bmatrix},$$

$$\mathbf{W}_c=[1,\ 0,\ 0].$$

Thus the output is simply the first state, $y_n=x_{1,n}$. The augmented vector is

$$\boldsymbol{\xi}_n=
\begin{bmatrix}
x_{1,n}\\ x_{2,n}\\ x_{3,n}\\ 1\\ u_{1,n}\\ u_{2,n}
\end{bmatrix}
\in\mathbb{R}^{6}.$$

Each neuron has a 6-component weight vector $\mathbf{w}_j=[w_{j1},w_{j2},w_{j3},b_j,w_{j5},w_{j6}]^T$, with the first three entries being feedback weights, the fourth the bias, and the last two the input weights.

For this example the RTRL equations become, with $j,k=1,2,3$ and $l=1,\dots,6$:

$$\lambda_{j,kl,n+1}
=\varphi'(v_{j,n})
\left(
\sum_{i=1}^{3}w_{a,ji}\,\lambda_{i,kl,n}
+\delta_{kj}\,\xi_{l,n}
\right),$$

$$\Delta w_{kl,n}
=\eta\,(d_{1,n}-x_{1,n})\,\lambda_{1,kl,n}.$$

At every time step:

1. present the two inputs and desired output $(u_{1,n},u_{2,n},d_{1,n})$;
2. run the three recurrent neurons forward to get $x_{1,n},x_{2,n},x_{3,n}$ and output $y_n=x_{1,n}$;
3. compute the output error $e_{1,n}=d_{1,n}-x_{1,n}$;
4. propagate the three sensitivity matrices $\boldsymbol{\Lambda}_{j,n}$ ($j=1,2,3$), each a $3\times 6$ matrix, i.e. all $3\cdot 3\cdot 6=54$ entries $\lambda_{j,kl}$ ($18$ per matrix), using the recursion above;
5. update the 18 weights $w_{kl}$ using the 18 sensitivity entries $\lambda_{1,kl}$ of the output neuron.

The sensitivity graph of Fig. 15.11 displays the same computation: each state node feeds its local derivative $\varphi'(v_{j,n})$ and the feedback weights $w_{a,ji}$; the error term $\partial\mathcal{E}/\partial w_{kl}$ collects the sensitivity $\lambda_{1,kl}$ from the output neuron. This example illustrates both the strength of RTRL — it is an exact forward sensitivity recursion usable online — and its cost — the number of sensitivity entries grows as $q^2(q+m+1)$ ($54$ here) and the update time as $O(q^3(q+m+1))$.

![Figure 15.10 — Fully connected recurrent network for formulation of the RTRL algorithm.](../unit-08/images/fig-15-10.png)

*Figure 15.10 — Fully connected recurrent network with 2 inputs, 3 neurons and 1 output, used for the RTRL formulation.*

![Figure 15.11 — Sensitivity graph of the fully recurrent network.](../unit-08/images/fig-15-11.png)

*Figure 15.11 — Sensitivity graph for the fully recurrent network of Fig. 15.6; it determines the evolution of the weight adjustments.*

*Source: Unit 8 §15.8; Haykin pp. 812–817, Eqs. (15.42)–(15.53), Table 15.1, Example 5, Figs. 15.10–15.11.*

---

## Section B — Short-answer questions

### Q4. What are the three basic rules that depict the flow of signal in a neural network viewed as a directed graph? [5 marks]

> What are the three basic rules that depict the flow of signal in a neural network viewed as a directed graph?

A neural network can be represented as a **signal-flow graph**: a network of directed links (branches) joined at nodes. A typical node $j$ carries a node signal $x_j$; a directed link from node $j$ to node $k$ has a transfer function (transmittance) that determines how the signal $y_k$ at node $k$ depends on $x_j$. Three rules govern the flow:

1. **Rule 1 — Direction of flow.** A signal flows along a link **only in the direction defined by the arrow**. There are two kinds of links:
   - a **synaptic link** has a linear relation, $y_k=w_{kj}x_j$, where $w_{kj}$ is the synaptic weight;
   - an **activation link** has in general a nonlinear relation, $y_k=\varphi(x_j)$.

2. **Rule 2 — Summing at a node (fan-in).** A node signal equals the **algebraic sum of all signals entering that node** through its incoming links. This represents synaptic convergence, or fan-in. For example, a linear combiner gives
   $$v_k=\sum_{j} w_{kj}x_j+b_k.$$

3. **Rule 3 — Transmission to outgoing links (fan-out).** The signal at a node is transmitted to **each outgoing link independently** of the transfer functions of those outgoing links. This represents synaptic divergence, or fan-out; the same node signal feeds every branch leaving the node without being divided or altered by the other branches.

Applying these three rules to the neuron model gives its signal-flow graph (Fig. 10): synaptic links apply the weights, the node sums the weighted signals and adds the bias (with $x_0=+1$, $w_{k0}=b_k$), and the activation link applies the nonlinearity $\varphi(\cdot)$ to produce the output.

![Figure 9 — Basic rules for signal-flow graphs.](../unit-01/images/fig-9.png)

*Figure 9 — Illustration of the basic rules for constructing signal-flow graphs: (a) synaptic link, (b) activation link, (c) fan-in, (d) fan-out.*

*Source: Unit 1 §1.4; Haykin pp. 15–18, Fig. 9.*

---

### Q5. What are the assumptions that need to be considered while estimating parameters in a Gaussian environment? [5 marks]

> What are the assumptions that need to be considered while estimating parameters in a Gaussian environment?

In the Bayesian/ML treatment of the linear regression model $d_i=\mathbf{w}^T\mathbf{x}_i+\varepsilon_i$, the training sample is $\mathcal{T}=\{\mathbf{x}_i,d_i\}_{i=1}^{N}$. Three assumptions define the **Gaussian environment**:

1. **Independent and identically distributed (iid) examples.** The $N$ examples constituting the training sample are statistically independent and identically distributed.

2. **Gaussianity.** The environment generating the training sample is Gaussian. Specifically, the expectational error $\varepsilon_i$ in the linear regression model has a Gaussian density with zero mean and common variance $\sigma^2$:
   $$p_E(\varepsilon_i)=\frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{\varepsilon_i^2}{2\sigma^2}\right),\qquad i=1,\dots,N. \tag{2.14}$$
   Hence $\mathbb{E}[E_i]=0$ and $\operatorname{var}[E_i]=\sigma^2$ for every $i$ (Eqs. 2.17–2.18). The regressor and desired response are assumed noiseless; the randomness enters through $\varepsilon_i$.

3. **Stationarity.** The parameter vector $\mathbf{w}$ is **fixed but unknown** throughout the $N$ trials. The $M$ elements of $\mathbf{w}$ are themselves assumed iid, each governed by a zero-mean Gaussian prior with common variance $\sigma_w^2$:
   $$\pi(w_k)=\frac{1}{\sqrt{2\pi}\,\sigma_w}\exp\!\left(-\frac{w_k^2}{2\sigma_w^2}\right),\qquad k=1,\dots,M. \tag{2.15}$$

**Consequences.** Under Assumptions 1–2, the likelihood of the full sample is the product of the individual Gaussians:

$$l(\mathbf{w}\mid d,\mathbf{x})
=\frac{1}{(\sqrt{2\pi}\sigma)^N}
\exp\!\left(-\frac{1}{2\sigma^2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2\right). \tag{2.22}$$

Combining this likelihood with the Gaussian prior Eq. (2.23) and using Bayes' rule gives the posterior density, which is proportional to likelihood times prior. Maximizing the posterior (MAP) is equivalent to minimizing the regularized least-squares cost

$$\mathcal{E}(\mathbf{w})
=\frac{1}{2}\sum_{i=1}^{N}\left(d_i-\mathbf{w}^T\mathbf{x}_i\right)^2
+\frac{\lambda}{2}\|\mathbf{w}\|^2,
\qquad \lambda=\frac{\sigma^2}{\sigma_w^2}, \tag{2.27, 2.28}$$

whose solution is

$$\hat{\mathbf{w}}_{\mathrm{MAP}}(N)
=\left[\hat{\mathbf{R}}_{xx}(N)+\lambda\mathbf{I}\right]^{-1}
\hat{\mathbf{r}}_{dx}(N). \tag{2.29}$$

If the prior variance $\sigma_w^2$ is very large, then $\lambda\to0$ and the MAP estimate reduces to the maximum-likelihood/ordinary least-squares estimate

$$\hat{\mathbf{w}}_{\mathrm{ML}}(N)=\hat{\mathbf{R}}_{xx}^{-1}(N)\hat{\mathbf{r}}_{dx}(N). \tag{2.32}$$

Thus the Gaussian assumptions make the likelihood tractable, show that MAP estimation is regularized least squares, and expose the **stability–bias trade-off**: regularization stabilizes the solution but makes the estimator biased, whereas ML is unbiased in the large-sample limit when the process is jointly ergodic.

*Source: Unit 3 §2.3; Haykin pp. 71–76, Eqs. (2.13)–(2.32).*

---

### Q6. Draw the block diagram of signal-flow graph representation of the LMS algorithm and express the evolution of the weight vector. [5 marks]

> Draw the block diagram of signal-flow graph representation of the LMS algorithm and express the evolution of the weight vector.

#### 1. LMS filtering and adaptation equations

The LMS algorithm uses a single linear neuron. With input vector $\mathbf{x}(n)=[x_1(n),\dots,x_M(n)]^T$ and weight vector $\hat{\mathbf{w}}(n)=[\hat w_1(n),\dots,\hat w_M(n)]^T$,

$$y(n)=\mathbf{x}^T(n)\hat{\mathbf{w}}(n), \tag{3.4}$$

$$e(n)=d(n)-y(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n). \tag{3.35}$$

The instantaneous cost is

$$\mathcal{E}(\hat{\mathbf{w}})=\frac{1}{2}e^2(n). \tag{3.33}$$

Differentiating gives the instantaneous gradient estimate

$$\hat{\mathbf{g}}(n)=\frac{\partial\mathcal{E}}{\partial\hat{\mathbf{w}}}
=-\mathbf{x}(n)e(n), \tag{3.36}$$

and the LMS update is

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta\,\mathbf{x}(n)e(n). \tag{3.37}$$

The algorithm starts from $\hat{\mathbf{w}}(0)=\mathbf{0}$ and, for each $n$, computes $e(n)$ and then the update. It requires no correlation matrix or cross-correlation vector; the price is that $\hat{\mathbf{w}}(n)$ follows a **random trajectory** rather than a deterministic steepest-descent trajectory.

#### 2. Evolution of the weight vector

Substitute $e(n)$ from Eq. (3.35) into Eq. (3.37):

$$\begin{aligned}
\hat{\mathbf{w}}(n+1)
&=\hat{\mathbf{w}}(n)+\eta\mathbf{x}(n)\left[d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)\right]\\
&=\left[\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)\right]\hat{\mathbf{w}}(n)
+\eta\mathbf{x}(n)d(n).
\end{aligned} \tag{3.38}$$

This is the **evolution equation** of the LMS weight vector. It shows that the new weight vector is obtained from the old one by a linear transformation $\mathbf{I}-\eta\mathbf{x}(n)\mathbf{x}^T(n)$ plus the input-dependent term $\eta\mathbf{x}(n)d(n)$. Because the transformation depends on the current input vector, the LMS algorithm is a **stochastic feedback system**.

To represent the one-step storage explicitly, introduce the unit-time delay operator $z^{-1}$:

$$\hat{\mathbf{w}}(n)=z^{-1}\left[\hat{\mathbf{w}}(n+1)\right]. \tag{3.39}$$

#### 3. Signal-flow graph

Figure 3.3 is the signal-flow graph of the LMS algorithm. It contains two coupled loops:

- the **filtering process**: $\mathbf{x}(n)$ is weighted by $\hat{\mathbf{w}}(n)$ to form $y(n)$, which is compared with $d(n)$ to produce $e(n)$;
- the **adaptive process**: $e(n)$ and $\mathbf{x}(n)$ form the correction $\eta\mathbf{x}(n)e(n)$, which is added to $\hat{\mathbf{w}}(n)$ and stored through the delay $z^{-1}$ to produce the next weight vector.

![Figure 3.3 — Signal-flow graph representation of the LMS algorithm.](../unit-04/images/fig-3-3.png)

*Figure 3.3 — Signal-flow graph of the LMS algorithm; the feedback loop makes the algorithm a stochastic feedback system.*

**Interpretation.** The feedback in Eq. (3.38) is responsible for the convergence behaviour of LMS. For a small learning rate $\eta$, the weight estimate moves slowly and the inverse of $\eta$ acts as a measure of memory: smaller $\eta$ gives longer memory and more accurate but slower adaptation. For a stationary ergodic environment, the LMS estimate performs a random walk around the Wiener solution $\mathbf{w}_o$; with time-varying statistics it can track slow changes in the optimum, unlike a fixed Wiener filter. Its limitations are slow convergence and sensitivity to the eigenvalue spread of the input correlation matrix.

*Source: Unit 4 §3.5; Haykin pp. 102–104, Eqs. (3.33)–(3.39), Fig. 3.3.*

---

### Q7. Describe four heuristics that provide guidelines for accelerating the convergence of back-propagation learning through learning rate adaptation. [5 marks]

> Describe four heuristics that provide guidelines for accelerating the convergence of back-propagation learning through learning rate adaptation.

The four heuristics are those proposed by Jacobs (1988) for accelerating **on-line back-propagation**; they are stated in Haykin, Problem 4.11, p. 224. Let $w_{ji}$ be an adjustable synaptic weight and $\eta_{ji}$ its learning-rate parameter. The back-propagation update is

$$\Delta w_{ji}(n)=-\eta_{ji}(n)\frac{\partial\mathcal{E}(n)}{\partial w_{ji}}.$$

The heuristics are:

1. **Every adjustable parameter should have its own learning rate.**  
   Each weight $w_{ji}$ gets its own $\eta_{ji}$ instead of one global $\eta$. Different weights may lie in regions of the error surface with different curvature and different sensitivity, so a single rate cannot be optimal for all of them.

2. **Every learning rate should be allowed to vary from one iteration to the next.**  
   The appropriate step size changes as learning proceeds: early in training large steps may be useful, whereas near a minimum small steps are needed. Thus $\eta_{ji}=\eta_{ji}(n)$ is a time-varying quantity, not a fixed constant.

3. **If the derivative has the same algebraic sign for several consecutive iterations, increase that weight's learning rate.**  
   If $\partial\mathcal{E}/\partial w_{ji}$ keeps the same sign, the weight is moving consistently downhill in that direction; a larger $\eta_{ji}$ accelerates progress along that direction. For example, multiply $\eta_{ji}$ by a factor $a>1$ after several consecutive same-sign gradients.

4. **If the sign of the derivative alternates for several consecutive iterations, decrease that weight's learning rate.**  
   Alternating signs mean the update is overshooting and oscillating across a steep valley or minimum. Reducing $\eta_{ji}$ damps the oscillation and stabilizes convergence (multiply by a factor $b\in(0,1)$).

These four rules satisfy the **locality constraint** of back-propagation: each weight's rate is adjusted using only information local to that weight (the history of its own gradient), so no global line search or Hessian computation is needed. They are the conceptual basis of adaptive learning-rate methods such as delta-bar-delta and resilient back-propagation (RPROP). Momentum can also be viewed as a related mechanism: when consecutive gradients have the same sign, the momentum term accumulates and speeds descent; when signs alternate, the momentum term shrinks and stabilizes the update. In practice, the per-weight rates are bounded to a permissible range to prevent overflow or vanishing.

*Source: Haykin, Problem 4.11, p. 224; Unit 5 §4.4 and §4.6 for the back-propagation/momentum context, and §4.10 for adaptive control of the learning rate.*

---

### Q8. Differentiate between RBF network and MLP network. [5 marks]

> Differentiate between RBF network and MLP network.

| Basis of comparison | Radial-basis-function (RBF) network | Multilayer perceptron (MLP) |
|---|---|---|
| **Architecture** | Three layers: input, one hidden layer of radial-basis units, linear output layer. Input-to-hidden connections are direct, with no weights; each hidden unit is centered at a prototype $\mathbf{t}_j$ and computes $\varphi_j(\mathbf{x})=\exp(-\|\mathbf{x}-\mathbf{t}_j\|^2/2\sigma_j^2)$. | Input, one or more hidden layers, output layer; every layer is fully connected by adjustable weights. Hidden neurons compute a weighted sum followed by a sigmoid/tanh threshold nonlinearity. |
| **Form of hidden unit** | **Local** radial-basis function of distance $\|\mathbf{x}-\mathbf{t}_j\|$: response is largest near its center and decays with distance. | **Global** sigmoid/tanh of the inner product $\mathbf{w}_j^T\mathbf{x}+b_j$: response changes across a hyperplane and saturates far away. |
| **Output layer** | Linear combination $F(\mathbf{x})=\sum_j w_j\varphi_j(\mathbf{x})$; output weights are linear parameters. | Usually nonlinear sigmoid/tanh in hidden layers; output may be sigmoid or linear. All layers contain nonlinear-in-weight parameters. |
| **Training procedure** | **Hybrid two-stage learning:** (1) unsupervised K-means clustering finds hidden centers $\mathbf{t}_j$ and spreads $\sigma_j$; (2) supervised least-squares/RLS finds output weights $w_j$ with centers fixed. | Single-stage supervised **back-propagation**: error is propagated backward through all layers; all weights are adjusted iteratively by gradient descent. |
| **Speed and optimization** | Fast: linear output problem solved by least squares/RLS; no back-propagation through hidden layer; output layer has a unique global least-squares solution. | Often slow; back-propagation may converge to local minima and requires many epochs; sensitive to learning-rate choice. |
| **Decision mechanism** | Hidden units act as **prototypes** or local clusters; the output forms a weighted sum of localized bumps. Interpretable centers/widths. | Hidden units act as distributed **feature detectors**; knowledge is distributed across weights; less directly interpretable. |
| **Approximation character** | Local approximation; good for interpolation and localized features; performance depends strongly on center placement and width. | Global approximation; good for large-scale and high-dimensional pattern classification; shares features across the input space. |
| **Scalability** | Best for small/medium problems; number of centers and distance computations may become costly in very high dimensions. | Scales better to large networks; can be combined with structural constraints (e.g. convolutional networks). |
| **Complexity per update** | K-means $O(NKm_0)$ for $N$ samples, $K$ centers, $m_0$ inputs; RLS $O(K^2)$ per pattern. | Back-propagation cost is $O(W)$ per pattern per epoch for gradient computation, multiplied by number of epochs. |

Both are universal approximators and can realize nonlinear input–output mappings, but they embody different inductive biases: RBF networks build a function from **local distance-based kernels** and train the output linearly, whereas MLPs build a function from **global weighted sums and sigmoids** and train all layers jointly by back-propagation.

*Source: Unit 6 §5.4, §5.7, §5.11; Unit 5 §4.4; Haykin pp. 239–251, 259–261.*

---

### Q9. Differentiate between Willshaw–von der Malsburg's model and Kohonen model. [5 marks]

> Differentiate between Willshaw-von der Malsburg's model and Kohonen model.

Both models are **feature-mapping models**: they form a topographic map on a two-dimensional lattice of output (postsynaptic) neurons, so that nearby inputs tend to activate nearby output neurons. They differ in biological detail, mechanism, and generality.

| Point | Willshaw–von der Malsburg model (1976) | Kohonen self-organizing map (1982) |
|---|---|---|
| **Original motivation** | Biological explanation of retinotopic mapping from retina to visual cortex in higher vertebrates. | Computational model that captures the essential features of cortical maps while remaining computationally tractable. |
| **Network structure** | **Two separate two-dimensional lattices**: a presynaptic (input) lattice and a postsynaptic (output) lattice, connected by modifiable Hebbian synapses. | A single input layer fully connected to a two-dimensional lattice of output neurons; no separate input lattice and no explicit lateral connections. |
| **Lateral interactions** | Postsynaptic lattice has **short-range excitation** and **long-range inhibition**; these lateral mechanisms are local and crucial for self-organization. | Lateral interaction is replaced by an explicit **neighborhood function** $h_{j,i}$, usually Gaussian in lattice distance; cooperation is imposed algorithmically. |
| **Winner selection** | Postsynaptic neurons are **not strictly winner-takes-all**: a threshold ensures only a few postsynaptic neurons fire at a time. | Strict **winner-takes-all competition**: the neuron with minimum distance (or maximum inner product) is the winner $i(\mathbf{x})=\arg\min_j\|\mathbf{x}-\mathbf{w}_j\|$. |
| **Weight constraint** | Total weight associated with each postsynaptic neuron is bounded above to prevent steady buildup and instability; some weights increase while others decrease. | Weights are updated toward the input by $\Delta\mathbf{w}_j=\eta h_{j,i}(\mathbf{x}-\mathbf{w}_j)$; learning rate and neighborhood width decay over time. |
| **Scope** | Specialized to mappings where **input dimension equals output dimension**; mainly explains topographic mapping, not compression. | More general: performs **vector quantization/data compression and dimensionality reduction**; maps a higher-dimensional input space onto a lower-dimensional lattice. |
| **Learning phases** | Self-organization through Hebbian modification plus lateral excitation/inhibition and normalization. | Two phases: **ordering phase** (large neighborhood, high learning rate) followed by **convergence phase** (small neighborhood, low learning rate), with exponential decay of $\eta(n)$ and $\sigma(n)$. |
| **Status in practice** | Historically important biological model; less used computationally. | Much more widely studied and used; basis of practical SOM algorithms and kernel SOM. |

In short, Willshaw–von der Malsburg explain **how** topographic order might arise from biological lateral interactions in a two-sheet network, while Kohonen abstracts the essential result into a simple, general, computationally efficient competitive-learning algorithm with an explicit neighborhood function and without requiring equal input/output dimensions.

![Figure 9.1 — Two self-organized feature maps.](../unit-07/images/fig-9-1.png)

*Figure 9.1 — (a) Willshaw–von der Malsburg model; (b) Kohonen model.*

*Source: Unit 7 §9.2–§9.3; Haykin pp. 427–432, Fig. 9.1.*

---

### Q10. Explain Theorem 1 with respect to the computational power of a recurrent network. [5 marks]

> Explain Theorem 1 with respect to the computational power of a recurrent network.

**Theorem I (Siegelmann and Sontag, 1991).** *All Turing machines may be simulated by fully connected recurrent networks built on neurons with sigmoidal activation functions.*

This theorem concerns the **computational power** of recurrent networks, i.e. what class of machines they can emulate when allowed enough neurons and appropriate weights.

#### 1. What a Turing machine is

A Turing machine is an abstract computing device invented by Turing in 1936. It has three functional blocks (Fig. 15.7):

1. a **control unit** that can assume any one of a finite number of states;
2. a **linear tape**, infinitely long in both directions and divided into discrete squares, each storing one symbol from a finite alphabet;
3. a **read–write head** that moves along the tape, reads the current symbol, writes a symbol, and transmits information to and from the control unit.

The Turing machine is more general than a finite-state automaton because the tape gives it unbounded memory. A function $f(x)$ is **computable** if some Turing machine, started with a tape representing $x$, eventually halts with the tape representing $f(x)$. The Church–Turing thesis states that the Turing machine can compute any computable function.

#### 2. Meaning of Theorem I

A fully connected recurrent network with sigmoidal activation functions has feedback connections that give it an internal state evolving in time. The state of the recurrent network at each time step can encode the current configuration of the Turing machine: the control state, the symbols on the tape, and the head position. Because the network has enough neurons and suitable rational/sigmoidal weights, its state transition can reproduce the tape read/write/move operations of the Turing machine step by step. Hence the recurrent network can simulate the Turing machine — and, by the Church–Turing thesis, any computable function.

Earlier work established that recurrent networks can simulate **finite-state automata** (Minsky, 1967). Theorem I is stronger: it extends this to Turing machines, whose tape is unbounded. It is the basis for describing recurrent networks as **Turing equivalent** or computationally universal. (The unit notes also record the related result of Siegelmann & Sontag, 1995, that recurrent networks with rational weights can simulate a Turing machine.)

#### 3. Qualifications

- The theorem is an **existence** result: it says that for any Turing machine there exists a recurrent network with suitable weights that simulates it. It does **not** say that a learning algorithm can find those weights, nor that the network will learn the computation from finite examples.
- The result relies on the network being **fully connected** and having suitable activation and weight precision. If the architecture is constrained, the computational power may be lower (Sperduti, 1997).
- A companion result, **Theorem II** (Siegelmann et al., 1997), states that NARX networks with one hidden layer of bounded, one-sided saturated (BOSS) activation functions and a linear output neuron can simulate fully connected recurrent networks, with at most a linear slowdown. As a corollary, such NARX networks are Turing equivalent (Fig. 15.8).

![Figure 15.7 — Turing machine.](../unit-08/images/fig-15-7.png)

*Figure 15.7 — The three functional blocks of a Turing machine: control unit, linear tape, and read–write head.*

*Source: Unit 8 §15.5; Haykin pp. 803–805, Theorem I, Theorem II, Figs. 15.7–15.8.*

---

### Q11. Write short notes on: (a) Wiener filter (b) Supervised learning. [5 marks]

> Write short notes on: (a) Wiener filter (b) Supervised learning.

#### (a) Wiener filter

The Wiener filter is the **optimum linear filter** for a stationary ergodic environment in the mean-square-error sense. Consider a linear neuron whose output is

$$y(n)=\mathbf{x}^T(n)\mathbf{w},$$

where $\mathbf{x}(n)$ is the input vector and $\mathbf{w}$ the weight vector. The error relative to the desired response $d(n)$ is

$$e(n)=d(n)-y(n)=d(n)-\mathbf{x}^T(n)\mathbf{w},$$

and the mean-square-error cost is

$$J(\mathbf{w})=\mathbb{E}\left[e^2(n)\right].$$

Setting the gradient of $J$ with respect to $\mathbf{w}$ to zero gives the **Wiener–Hopf normal equation**

$$\mathbf{R}_{xx}\mathbf{w}_o=\mathbf{r}_{dx},$$

where

$$\mathbf{R}_{xx}=\mathbb{E}\left[\mathbf{x}(n)\mathbf{x}^T(n)\right],\qquad
\mathbf{r}_{dx}=\mathbb{E}\left[\mathbf{x}(n)d(n)\right].$$

The Wiener solution is therefore

$$\mathbf{w}_o=\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}. \tag{3.32}$$

Equivalently, the Wiener filter is the limiting form of the least-squares filter as the number of observations $n\to\infty$ in an ergodic, stationary environment: the time-averaged least-squares solution approaches Eq. (3.32) (Eqs. 3.29–3.32).

**Key properties and limitations.** Designing the Wiener filter requires knowledge of the **second-order statistics** $\mathbf{R}_{xx}$ and $\mathbf{r}_{dx}$ of the environment. When the environment is unknown or nonstationary, these statistics are not available and the optimum is time-varying. The LMS algorithm avoids this requirement by using instantaneous estimates, producing a weight vector that performs a random walk about the Wiener solution. The Wiener filter itself is not adaptive; it is a fixed optimal filter for a stationary statistical environment.

*Source: Unit 4 §3.4–§3.5; Haykin pp. 100–104, Eqs. (3.24)–(3.32).*

#### (b) Supervised learning

**Supervised learning** (learning with a teacher) is a learning process in which a teacher provides the network with a set of labeled input–output examples:

$$\mathcal{T}=\left\{(\mathbf{x}_i,\mathbf{d}_i)\right\}_{i=1}^{N},$$

where $\mathbf{x}_i$ is the input and $\mathbf{d}_i$ is the desired (target) response. The teacher knows the environment; the network does not.

For each presented input $\mathbf{x}_i$, the network produces an actual output $\mathbf{y}_i$. The error signal is

$$\mathbf{e}_i=\mathbf{d}_i-\mathbf{y}_i.$$

The network's free parameters (synaptic weights and biases) are adjusted iteratively so as to minimize a cost function of the error, typically the mean-square error

$$\mathcal{E}_{\text{av}}(\mathbf{w})
=\frac{1}{2N}\sum_{i=1}^{N}\left\|\mathbf{d}_i-\mathbf{F}(\mathbf{x}_i;\mathbf{w})\right\|^2.$$

Adjustment is usually by **error-correction** or **gradient descent**: information about the gradient of the error surface with respect to the weights is used to move the operating point toward a minimum. The process is a closed-loop feedback system, but the unknown environment remains outside the loop; the teacher supplies the desired response.

Knowledge acquired from the environment is stored in the synaptic weights as **long-term memory**. Once training is complete, the teacher can be removed and the trained network can respond to new inputs drawn from the same environment. The aim is **generalization**: producing correct outputs for inputs not encountered during training. Supervised learning underlies pattern classification, regression, function approximation, system identification, inverse modeling, and control tasks. It is distinguished from unsupervised learning (no labeled teacher; task-independent quality measure) and reinforcement learning (learning from scalar evaluative feedback through interaction with an environment, with delayed reinforcement).

![Figure 24 — Block diagram of learning with a teacher.](../unit-01/images/fig-24.png)

*Figure 24 — Learning with a teacher: the teacher supplies the desired response $d_k$, the network produces $y_k$, and the error $e_k=d_k-y_k$ drives the learning system.*

*Source: Unit 1 §1.8–§1.9; Unit 5 §4.3; Haykin pp. 34–44.*
