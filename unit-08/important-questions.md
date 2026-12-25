# Unit 8 — Dynamic Driven Recurrent Networks

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction | Q1 | Short Q1 |
| Recurrent network architectures | Q1 | Short Q2, Short Q3 |
| Universal approximation theorem | Q2 | Short Q4 |
| Controllability and observability | Q3 | Short Q5 |
| Computational power of recurrent networks | Q2 | Short Q6 |
| Learning algorithms | Q4 | Short Q7 |
| Back-propagation through time (BPTT) | Q4 | Short Q8 |
| Real-time recurrent learning (RTRL) | Q5 | Short Q9 |
| Vanishing gradients in recurrent networks | Q6 | Short Q10 |
| Supervised training framework using non-state estimators | Q7 | Short Q11 |
| Computer experiment: dynamic reconstruction | Q7 | Short Q11 |
| Adaptivity considerations | Q8 | Short Q12 |
| Case study: model reference applied to neurocontrol | Q8 | Short Q12 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain why feedback is needed in neural networks and describe the main recurrent network architectures — state-space model, NARX model, simple recurrent network (Elman), recurrent multilayer perceptron, second-order recurrent network, and fully connected recurrent network — with their equations and diagrams. [10 marks]

**Answer.**

### 1. Introduction: why recurrent networks are needed

**Recurrent neural networks (RNNs)** are distinguished from feedforward networks by **feedback connections** that give them **dynamic memory**. Unlike feedforward networks such as the multilayer perceptron (MLP) and the radial-basis-function (RBF) network, RNNs can model **temporal sequences**, **dynamical systems**, and **time-varying patterns**. The feedback connections allow the response of the network at time $n$ to depend not only on the current input $\mathbf{u}(n)$ but also on the history of past inputs stored in the network's internal state.

The key characteristics of recurrent networks are:

- **Internal state:** the state vector $\mathbf{x}(n)$ evolves over time.
- **Feedback loops:** recurrent connections create memory of past inputs.
- **Approximation capability:** recurrent networks are universal approximators for dynamical systems.
- **Training challenges:** vanishing or exploding gradients and non-convex optimization.

Applications include **time-series prediction**, **system identification**, **control**, **speech recognition**, and **natural language processing**.

### 2. General nonlinear state-space model

The most general description of a recurrent network is the nonlinear state-space model

$$\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n)) \tag{15.1}$$

$$\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n)) \tag{15.2}$$

where $\mathbf{x}(n)$ is the state vector, $\mathbf{u}(n)$ is the input vector, and $\mathbf{y}(n)$ is the output vector. Figure 15.2 shows the corresponding state-space model, with the feedback part drawn in red.

![Figure 15.2 — State-space model](images/fig-15-2.png)

*Figure 15.2 — State-space model; feedback part in red.*

For a recurrent network with a hyperbolic tangent activation function, the state map takes the form

$$\mathbf{f}(\mathbf{x}, \mathbf{u}) = \tanh(\mathbf{W}_a \mathbf{x} + \mathbf{W}_b \mathbf{u}) \tag{15.13}$$

and with a logistic activation function it takes the form

$$\mathbf{f}(\mathbf{x}, \mathbf{u}) = \frac{1}{1 + \exp(-\mathbf{W}_a \mathbf{x} - \mathbf{W}_b \mathbf{u})}. \tag{15.14}$$

Here $\mathbf{W}_a$, $\mathbf{W}_b$, and $\mathbf{W}_c$ are the state, input, and output weight matrices.

### 3. Nonlinear autoregressive with exogenous inputs (NARX) model

The **NARX model** is a discrete-time nonlinear state-space model given by

$$\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n)) \tag{15.10}$$

$$\mathbf{y}(n) = \mathbf{W}_c \mathbf{x}(n). \tag{15.11}$$

The model combines an **autoregressive** dependence on the recurrent state $\mathbf{x}(n)$ with an **exogenous** dependence on the external input $\mathbf{u}(n)$; the output is produced by the linear output matrix $\mathbf{W}_c$. Figure 15.1 shows the architecture, with feedback highlighted in red.

![Figure 15.1 — NARX model](images/fig-15-1.png)

*Figure 15.1 — Nonlinear autoregressive with exogenous inputs (NARX) model; feedback shown in red.*

### 4. Simple recurrent network (SRN, Elman network)

The **simple recurrent network (SRN)**, also called the **Elman network**, consists of an input layer, a hidden layer, and an output layer. In addition, the hidden layer is equipped with **context units** that hold a copy of the **previous hidden state**. The context units feed this stored state back into the hidden layer, so they provide **short-term memory**. Figure 15.3 shows the architecture with the feedback connections in red.

![Figure 15.3 — Simple recurrent network (SRN)](images/fig-15-3.png)

*Figure 15.3 — Simple recurrent network (SRN); feedback in red.*

### 5. Recurrent multilayer perceptron (RMLP)

The **recurrent multilayer perceptron (RMLP)** contains **multiple hidden layers with feedback connections** from later layers back to earlier layers. It is the most general recurrent architecture among the multilayer structures. Figure 15.4 shows the RMLP with feedback paths in red.

![Figure 15.4 — Recurrent multilayer perceptron](images/fig-15-4.png)

*Figure 15.4 — Recurrent multilayer perceptron; feedback paths in red.*

### 6. Second-order recurrent network

A **second-order recurrent network** computes **pairwise products** of the inputs before applying the activation function:

$$\mathbf{x}(n+1) = \varphi\!\left(\sum w_{ijk}\, x_i x_j\right).$$

Because the induced local field contains multiplicative interactions $x_i x_j$, the network has **higher representational power for the same number of neurons** than an ordinary first-order recurrent network. Bias connections are omitted in the figure.

![Figure 15.5 — Second-order recurrent network](images/fig-15-5.png)

*Figure 15.5 — Second-order recurrent network; bias connections omitted.*

### 7. Fully connected recurrent network

In a **fully connected recurrent network**, every neuron connects to **every other neuron**, including a connection to itself. It therefore has the most general recurrent structure. Figure 15.6 shows the example of a fully connected recurrent network with two inputs, two hidden neurons, and one output.

![Figure 15.6 — Fully connected recurrent network](images/fig-15-6.png)

*Figure 15.6 — Fully connected recurrent network with 2 inputs, 2 hidden neurons, 1 output.*

### 8. Comparison of recurrent architectures

| Architecture | Defining equations or feature | Role of feedback | Key point |
|---|---|---|---|
| **State-space** | Eqs. (15.1), (15.2), with (15.13) or (15.14) | General state feedback from past state to next state | General nonlinear dynamical model |
| **NARX** | Eqs. (15.10), (15.11) | Autoregressive state plus exogenous input | Discrete-time nonlinear state-space model |
| **SRN (Elman)** | Hidden layer with context units | Context units copy previous hidden state | Provides short-term memory |
| **RMLP** | Multiple hidden layers with feedback | Feedback paths between hidden layers | Most general recurrent architecture |
| **Second-order** | Pairwise products $x_i x_j$ in the induced field | Recurrent second-order interactions | Higher representational power per neuron |
| **Fully connected** | Every neuron connected to every other, including itself | Complete recurrent connectivity | Most general recurrent structure |

**Conclusion.** Feedback connections turn a static feedforward mapping into a dynamic system with an evolving internal state $\mathbf{x}(n)$. The state-space and NARX models provide the mathematical description (Eqs. 15.1–15.2 and 15.10–15.11), while the SRN, RMLP, second-order, and fully connected recurrent networks provide progressively richer recurrent architectures (Figs. 15.1–15.6).

---

### Q2. State the universal approximation theorem for recurrent networks. Explain the fading-memory property, and discuss the computational power of recurrent networks — Turing-machine equivalence, state-space richness, chaos and attractors, and computational complexity. [10 marks]

**Answer.**

### 1. Universal approximation theorem

**Theorem (Funahashi and Nakamura, 1993; Schäfer and Zimmermann, 2006).** A recurrent network with **sigmoid activation** can approximate **any dynamical system** to arbitrary accuracy, provided that:

1. it has a **sufficient number of hidden neurons**;
2. it is given a **sufficient number of time steps** (through unfolding of the recurrent network); and
3. it satisfies the **fading-memory property**.

The theorem establishes that recurrent networks are not merely pattern classifiers but are capable of representing dynamical input–output behaviour to arbitrary accuracy.

### 2. Fading-memory property

A recurrent network with $q$ state variables can approximate any **fading-memory filter**: the effect of past inputs on the present output **decays over time**. In other words, recent inputs have a stronger influence on the state and output than inputs from the distant past.

The three conditions of the theorem have clear roles:

- **Sufficient hidden neurons** provide the approximation capacity needed to represent the nonlinear mapping.
- **Sufficient time steps (unfolding)** allow the recurrent computation to be unrolled over time so that the temporal mapping can be realized.
- **Fading memory** ensures that the dependence on the past decays, so that a finite window of past inputs and states carries the essential information.

### 3. Turing-machine connection

A recurrent network with **rational weights** can simulate a **Turing machine** (Siegelmann and Sontag, 1995). The network's state evolution encodes the tape and head position of the Turing machine. Thus, in the computational sense, recurrent networks with rational weights are **computationally equivalent to Turing machines**. Figure 15.7 illustrates a Turing machine simulated by a recurrent network.

![Figure 15.7 — Turing machine simulated by a recurrent network](images/fig-15-7.png)

*Figure 15.7 — Turing machine simulation by recurrent network.*

### 4. State-space richness, chaos, and attractors

Recurrent networks also exhibit rich nonlinear state-space dynamics:

- **State-space richness:** with piecewise-linear activation functions, $q$ neurons can produce $2^q$ distinct regions in the state space.
- **Chaotic behaviour:** recurrent networks can exhibit **limit cycles**, **strange attractors**, and **chaos**, in addition to stable equilibria.

These properties show that recurrent networks can capture complex nonlinear dynamics, but they also explain why training them is difficult: the error surface is non-convex and the temporal dynamics can be complex.

### 5. Computational complexity

For a fully connected recurrent network with $q$ neurons, the main computational costs are:

| Resource | Complexity | Meaning |
|---|---|---|
| **Time complexity** | $O(q^2)$ per step | Cost of propagating the state through the recurrent connections |
| **Memory** | $O(q)$ state variables | Storage required for the network state |
| **Expressiveness** | Exponential in the state dimension $q$ | Number of distinct state-space regions grows as $2^q$ |

### 6. Summary of the computational power of recurrent networks

| Key result | Statement |
|---|---|
| **Universal approximation** | RNNs can approximate any fading-memory dynamical system |
| **Computational equivalence** | RNNs with rational weights are equivalent to Turing machines |
| **State-space richness** | $q$ neurons lead to $2^q$ distinct regions with piecewise-linear activation |
| **Chaos and attractors** | RNNs can exhibit limit cycles, strange attractors, and chaos |

**Conclusion.** Recurrent networks with sigmoid activations are universal approximators for fading-memory dynamical systems, and with rational weights they are Turing-complete. Their $q$-dimensional state space supports exponentially many regions and rich dynamics such as limit cycles, strange attractors, and chaos, while their per-step computation scales as $O(q^2)$ with $O(q)$ state memory.

---

### Q3. Derive the linearized state-space model of a recurrent network and state the rank conditions for controllability and observability. State and explain the nonlinear versions — Theorem I and Theorem II — and illustrate their meaning. [10 marks]

**Answer.**

### 1. Linearized state-space model

To analyze controllability and observability, linearize the nonlinear state equation around the equilibrium point $\mathbf{x} = \mathbf{0}$. The linearized system is

$$\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x}(n) + \mathbf{a}_2 \mathbf{u}(n) \tag{15.19}$$

$$\mathbf{y}(n) = \mathbf{W}_c^T \mathbf{x}(n) \tag{15.20}$$

where

$$\mathbf{A}_1 = \varphi'(\mathbf{0})\,\mathbf{W}_a, \qquad \mathbf{a}_2 = \varphi'(\mathbf{0})\,\mathbf{W}_b.$$

Here $\mathbf{A}_1$ governs the feedback dynamics of the linearized state, and $\mathbf{a}_2$ describes how the external input enters the linearized state. The term $\varphi'(\mathbf{0})$ comes from the slope of the activation function at the equilibrium point.

### 2. Controllability of the linearized system

For the linearized system of order $q$, form the **controllability matrix**

$$\mathcal{M}_c = \left[\mathbf{A}_1^{q-1}\mathbf{a}_2,\ \dots,\ \mathbf{A}_1\mathbf{a}_2,\ \mathbf{a}_2\right]. \tag{15.23}$$

The linearized system is **controllable** if and only if

$$\operatorname{rank}(\mathcal{M}_c) = q.$$

The matrix $\mathcal{M}_c$ is built from the input vector $\mathbf{a}_2$ and its images under successive powers of the state matrix $\mathbf{A}_1$. Full rank $q$ means these vectors span the entire $q$-dimensional state space.

### 3. Nonlinear controllability: Theorem I

For the nonlinear recurrent network, local controllability at the origin is established by considering the mapping

$$G(\mathbf{x}_n, \mathbf{u}_{q,n}) = (\mathbf{x}_n, \mathbf{x}_{n+q}).$$

**Theorem I.** The recurrent network is **locally controllable at the origin** if the mapping $G$ has a **full-rank Jacobian** at $(0,0)$:

$$\mathbf{J}_G(0,0) = \frac{\partial(\mathbf{x}_n, \mathbf{x}_{n+q})}{\partial(\mathbf{x}_n, \mathbf{u}_{q,n})}. \tag{15.26}$$

Thus the rank test of the linearized controllability matrix is generalized to a Jacobian rank test of the state-input-to-state mapping over $q$ time steps.

### 4. Observability of the linearized system

For the same linearized system, form the **observability matrix**

$$\mathcal{M}_o = \left[\mathbf{W}_c^T,\ \mathbf{W}_c^T \mathbf{A}_1^T,\ \dots,\ \mathbf{W}_c^T (\mathbf{A}_1^T)^{q-1}\right]^T. \tag{15.28}$$

The system is **observable** if and only if

$$\operatorname{rank}(\mathcal{M}_o) = q.$$

The observability matrix stacks the output matrix $\mathbf{W}_c^T$ and its successive transformations by powers of $\mathbf{A}_1^T$. Full rank $q$ is the condition for the state to be determined from the output sequence.

### 5. Nonlinear observability: Theorem II

For the nonlinear network, consider the mapping

$$H(\mathbf{u}_{q-1,n}, \mathbf{x}_n) = (\mathbf{u}_{q-1,n}, \mathbf{y}_{q,n}).$$

**Theorem II.** The network is **locally observable** if the mapping $H$ has a **full-rank Jacobian**. This is the nonlinear counterpart of the rank condition on $\mathcal{M}_o$: the output sequence over $q$ steps must contain enough independent information to recover the state.

### 6. Illustration and corollary

Figure 15.8 illustrates Theorems I and II and their corollary. The theorem conditions are local, so they describe the network's controllability and observability in a neighbourhood of the origin.

![Figure 15.8 — Illustration of Theorems I and II and their corollary](images/fig-15-8.png)

*Figure 15.8 — Illustration of Theorems I and II and their corollary.*

### 7. Comparison of linear and nonlinear tests

| Property | Linearized test | Nonlinear test | Full-rank condition |
|---|---|---|---|
| **Controllability** | Matrix $\mathcal{M}_c$ from Eq. (15.23) | Theorem I: Jacobian of $G$ at $(0,0)$, Eq. (15.26) | $\operatorname{rank}(\mathcal{M}_c) = q$; Jacobian full rank |
| **Observability** | Matrix $\mathcal{M}_o$ from Eq. (15.28) | Theorem II: Jacobian of $H$ | $\operatorname{rank}(\mathcal{M}_o) = q$; Jacobian full rank |

**Conclusion.** Linearization around $\mathbf{x}=\mathbf{0}$ gives the system of Eqs. (15.19)–(15.20). The linearized system is controllable iff $\operatorname{rank}(\mathcal{M}_c)=q$ and observable iff $\operatorname{rank}(\mathcal{M}_o)=q$. The nonlinear counterparts are Theorem I, requiring the Jacobian of $G$ at $(0,0)$ to have full rank, and Theorem II, requiring the Jacobian of $H$ to have full rank.

---

### Q4. Formulate the supervised training objective for recurrent networks. Explain why gradient computation is difficult, describe back-propagation through time (BPTT) in its epochwise and truncated variants, and derive the ordered-derivative formulation of Williams and Peng. [10 marks]

**Answer.**

### 1. Supervised training objective

Given a target sequence $\{\mathbf{d}(n)\}$ for $n = n_0, \dots, n_1$, the supervised training problem is to minimize the total squared error

$$\mathcal{E}_{\text{total}} = \frac{1}{2} \sum_{n=n_0}^{n_1} \lVert \mathbf{e}(n) \rVert^2, \qquad \mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n). \tag{15.34}$$

The error at time $n$ is the difference between the desired output $\mathbf{d}(n)$ and the network output $\mathbf{y}(n)$.

### 2. Why gradient computation is difficult

In a recurrent network, the weights affect the output **indirectly through time** via the recurrent connections. To minimize $\mathcal{E}_{\text{total}}$, one needs the derivative $\partial \mathbf{y}(n)/\partial \mathbf{w}$ that accounts for **all temporal paths** through which a weight influences the output.

There are three main algorithms for computing the required gradients:

1. **Back-Propagation Through Time (BPTT)**
2. **Real-Time Recurrent Learning (RTRL)**
3. **Extended Kalman Filter (EKF)**

### 3. Unfolding in time

Because the network is recurrent, the same weight appears repeatedly at every time step. To apply back-propagation, the network is **unfolded in time** over $n_1 - n_0 + 1$ time steps into a **deep feedforward network with shared weights**. The unfolded network has one layer for each time step, and the shared weights are copied across layers. Figure 15.9(a) shows the architectural graph of a two-neuron recurrent network, and Fig. 15.9(b) shows its signal-flow graph unfolded in time.

![Figure 15.9 — Two-neuron recurrent network: (a) architecture, (b) unfolded signal-flow](images/fig-15-9.png)

*Figure 15.9 — (a) Architectural graph of a two-neuron recurrent network. (b) Signal-flow graph unfolded in time.*

### 4. Epochwise BPTT

In **epochwise BPTT**, gradients are accumulated over the entire sequence and the weights are updated **once per epoch**:

$$\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \frac{\partial \mathcal{E}(n)}{\partial w_{ji}}.$$

The gradient at time $n$ is

$$\frac{\partial \mathcal{E}(n)}{\partial w_{ji}} = \sum_{l=n_0}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}}\, \varphi'(v_{j,l})\, y_{i,l-1}. \tag{15.36}$$

Here the sum over $l$ accumulates the contributions of the weight at all past time steps $l = n_0, \dots, n$.

- **Advantage:** the gradient is exact and accurate.
- **Disadvantages:** high memory requirement and **non-causal** (batch) operation, because the complete sequence must be stored and processed before an update.

### 5. Truncated BPTT($h$)

In **truncated BPTT($h$)**, back-propagation is limited to a horizon of $h$ steps:

$$\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \sum_{l=\max(n_0,\, n-h)}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}}\, \varphi'(v_{j,l})\, y_{i,l-1}. \tag{15.39}$$

Instead of summing back to $n_0$, the inner sum starts at $\max(n_0, n-h)$, so only the most recent $h$ steps contribute.

- **Advantages:** online operation and lower memory requirement.
- **Disadvantage:** the gradient is **biased** because contributions older than $h$ steps are neglected.

### 6. Ordered derivatives (Williams and Peng, 1990)

Williams and Peng (1990) compute the gradients **recursively forward in time** using **ordered derivatives**:

$$\frac{\partial \mathbf{y}(n)}{\partial \mathbf{w}} = \frac{\partial \mathbf{y}(n)}{\partial \mathbf{v}(n)} \left(\frac{\partial \mathbf{v}(n)}{\partial \mathbf{w}} + \frac{\partial \mathbf{v}(n)}{\partial \mathbf{x}(n-1)}\, \frac{\partial \mathbf{x}(n-1)}{\partial \mathbf{w}}\right). \tag{15.41}$$

The term inside the parentheses combines the direct dependence of the induced field on the weights with the indirect dependence through the previous state $\mathbf{x}(n-1)$ and its derivative with respect to the weights.

- It requires a **single forward pass** through time.
- Its computational cost is $O(q^2)$ per step, comparable to RTRL.
- Figure 15.11 shows the sensitivity graph of the fully recurrent network of Fig. 15.6, which organizes these derivative dependencies.

![Figure 15.11 — Sensitivity graph of the fully recurrent network](images/fig-15-11.png)

*Figure 15.11 — Sensitivity graph of the fully recurrent network of Fig. 15.6.*

### 7. Comparison of BPTT variants and ordered derivatives

| Method | Gradient information used | Mode | Main advantage | Main limitation |
|---|---|---|---|---|
| **Epochwise BPTT** | Full sum over $l=n_0,\dots,n$, Eq. (15.36) | Batch (non-causal) | Accurate gradient | High memory; non-causal |
| **Truncated BPTT($h$)** | Sum over the last $h$ steps, Eq. (15.39) | Online | Lower memory | Biased gradient |
| **Ordered derivatives** | Recursive forward update, Eq. (15.41) | Forward in time | Single forward pass; $O(q^2)$ per step | Similar cost to RTRL |

**Conclusion.** Supervised training minimizes the total squared error of Eq. (15.34), but the recurrent weight influence must be tracked through all temporal paths. Unfolding in time yields epochwise BPTT with exact but batch gradients (Eq. 15.36), truncated BPTT($h$) with online but biased gradients (Eq. 15.39), and ordered derivatives with a single forward recursive pass (Eq. 15.41).

---

### Q5. Describe real-time recurrent learning (RTRL). Define the sensitivity matrix, give its recursive update and the gradient computation, analyze its complexity, summarize the algorithm (Table 15.1), and compare RTRL with BPTT. [10 marks]

**Answer.**

### 1. Forward-mode gradient computation

**Real-Time Recurrent Learning (RTRL)** computes $\partial \mathbf{x}(n)/\partial \mathbf{w}$ **forward in time**, alongside the state update of the network. Unlike BPTT, which unfolds the network and propagates errors backward over time, RTRL propagates the sensitivity of the current state with respect to the weights forward at each time step. As a result, RTRL is a **fully online** and **causal** algorithm. Figure 15.10 shows the fully connected recurrent network used for the RTRL formulation.

![Figure 15.10 — Fully connected recurrent network for RTRL formulation](images/fig-15-10.png)

*Figure 15.10 — Fully connected recurrent network for formulation of the RTRL algorithm.*

### 2. Sensitivity matrix

For neuron $j$, the **sensitivity matrix** is defined as

$$\mathbf{U}_{j,n} = \frac{\partial \mathbf{x}_j(n)}{\partial \mathbf{w}} \in \mathbb{R}^{q \times W},$$

where $q$ is the number of state variables and $W$ is the total number of weights. The matrix $\mathbf{U}_{j,n}$ measures how the state of neuron $j$ at time $n$ depends on every weight in the network.

### 3. Recursive update of the sensitivity matrix

The sensitivity matrices are updated recursively as the state advances:

$$\mathbf{U}_{j,n+1} = \varphi'_j(n) \left[\mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}}\right] \tag{15.48}$$

where $\mathbf{U}_{j,n}^{\text{input}}$ is the **direct derivative** of the state with respect to the weights. The term $\mathbf{W}_a \mathbf{U}_{j,n}$ propagates the existing sensitivities through the recurrent state matrix, $\mathbf{U}_{j,n}^{\text{input}}$ adds the direct dependence on the weights, and multiplication by $\varphi'_j(n)$ passes the result through the derivative of the activation function.

### 4. Gradient of the error

Using the sensitivities, the gradient of the error with respect to the weight vector is

$$\frac{\partial \mathcal{E}(n)}{\partial \mathbf{w}} = -\sum_{j=1}^{q} e_j(n)\, \varphi'_j(n)\, \mathbf{U}_{j,n}. \tag{15.35, 15.36}$$

The error components $e_j(n)$ weight the sensitivities of each neuron, and the activation derivatives $\varphi'_j(n)$ account for the nonlinearity at time $n$. The weights are then updated in the negative gradient direction with learning rate $\eta$.

### 5. Complexity and trade-offs

| Aspect | RTRL complexity or property |
|---|---|
| **Time per step** | $O(q^2 W)$ — very high for large $q$ |
| **Memory** | $O(qW)$ |
| **Online capability** | Fully online and causal |
| **Main limitation** | Prohibitively expensive for large networks |

Thus RTRL avoids the batch storage of epochwise BPTT, but its computational cost grows rapidly with the number of neurons $q$ and weights $W$.

### 6. Summary of the RTRL algorithm (Table 15.1)

| Step | Operation |
|---|---|
| 1 | Initialize $\mathbf{w}(0)$, $\mathbf{U}_{j,0} = \mathbf{0}$ |
| 2 | For $n = 0, 1, \dots$: present $\mathbf{u}(n)$ |
| 3 | Compute state $\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n))$ |
| 4 | Update sensitivity matrices $\mathbf{U}_{j,n+1}$ via Eq. (15.48) |
| 5 | Compute error $\mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n)$ |
| 6 | Compute gradient $\partial \mathcal{E}/\partial \mathbf{w}$ via Eq. (15.36) |
| 7 | Update weights: $\mathbf{w} \leftarrow \mathbf{w} - \eta\, \partial \mathcal{E}/\partial \mathbf{w}$ |

*Table 15.1 — Summary of the RTRL algorithm.*

### 7. Comparison of RTRL with BPTT

| Feature | BPTT | RTRL |
|---|---|---|
| **Direction of gradient computation** | Unfold in time and back-propagate | Forward in time via sensitivity matrices |
| **Online or batch** | Epochwise BPTT is batch/non-causal; truncated BPTT($h$) is online | Fully online and causal |
| **Memory** | Epochwise high; truncated lower | $O(qW)$ |
| **Gradient accuracy** | Epochwise accurate; truncated biased | Exact forward sensitivity recursion |
| **Computational cost** | Ordered-derivative form $O(q^2)$ per step | $O(q^2 W)$ per step |
| **Scalability** | Truncation trades accuracy for memory | Prohibitively expensive for large networks |

**Conclusion.** RTRL computes the sensitivity matrices $\mathbf{U}_{j,n}$ forward in time using Eq. (15.48), obtains the gradient from Eq. (15.36), and updates the weights online. It is causal and well suited to real-time operation, but its $O(q^2 W)$ per-step cost and $O(qW)$ memory make it expensive for large recurrent networks, in contrast to BPTT variants that trade memory or exactness for efficiency.

---

### Q6. Explain the vanishing-gradient problem in recurrent networks. Derive the long-term Jacobian product, analyze the roles of $\varphi'(v)$ and $\mathbf{W}_a$, and discuss the mitigation strategies. [10 marks]

**Answer.**

### 1. Origin of the problem

In recurrent networks, training requires gradients that are propagated **through time**. Because the same recurrent weight matrix and activation derivative appear at every time step, the influence of an earlier state on a later state is a product of many factors. Depending on the magnitudes of these factors, the gradient can **decay exponentially** or **explode**. Figure 15.12 illustrates the vanishing-gradient problem: (a) the state may lie in the basin of attraction but outside the region of attraction of learning, and (b) gradient flow in a recurrent network.

![Figure 15.12 — Illustration of the vanishing-gradient problem](images/fig-15-12.png)

*Figure 15.12 — Illustration of vanishing-gradient problem: (a) State in basin of attraction but outside region of attraction of learning; (b) Gradient flow in recurrent network.*

### 2. Long-term Jacobian product

The sensitivity of the state at time $n$ to the state $k$ steps earlier is

$$\frac{\partial \mathbf{x}(n)}{\partial \mathbf{x}(n-k)} = \prod_{i=1}^{k} \varphi'(\mathbf{v}(n-i))\, \mathbf{W}_a^T.$$

This is a product of $k$ factors, each containing the activation derivative $\varphi'(\mathbf{v}(n-i))$ and the transpose of the recurrent weight matrix $\mathbf{W}_a$. As $k$ grows, the product can shrink toward zero or grow without bound.

### 3. Role of the activation derivative

For sigmoid and hyperbolic tangent activations, the derivative satisfies

$$\varphi'(v) \le 1,$$

with a maximum of **$0.25$ for the logistic function** and a maximum of **$1$ for the hyperbolic tangent at the origin**. Because the derivatives are at most $1$ (and often much smaller away from the origin), each factor in the product tends to **contract** the gradient. Repeated multiplication over many time steps therefore drives the gradient toward zero.

### 4. Role of the recurrent weight matrix

The recurrent weight matrix $\mathbf{W}_a$ determines whether the overall product contracts or expands:

- If $\lVert \mathbf{W}_a \rVert < 1$, the gradients **vanish**, and the network loses **long-term dependencies**.
- If $\lVert \mathbf{W}_a \rVert > 1$, the gradients **explode**, leading to **instability** in training.

Thus training requires a balance: the recurrent weights must be large enough to preserve information over time but not so large that gradients become unstable.

### 5. Mitigation strategies

The notes list five strategies for mitigating the vanishing-gradient problem:

1. **Gradient clipping:** cap the norm of the gradient at a threshold, preventing exploding gradients from destabilizing the updates.
2. **Proper initialization:** use **orthogonal initialization** with spectral radius $\rho(\mathbf{W}_a) \approx 1$, so that the recurrent dynamics neither decay too quickly nor explode.
3. **Gated architectures:** use **LSTM** and **GRU** networks (not in Haykin Ch. 15), whose gates control the flow of information and gradients through time.
4. **Echo State Networks (ESN):** fix the recurrent weights and train only the output weights, avoiding the difficult recurrent gradient computation.
5. **BPTT with truncation:** limit the back-propagation horizon $h$, as in truncated BPTT($h$), so that only short-term dependencies contribute to the gradient.

### 6. Summary of mitigation strategies

| Strategy | How it addresses the problem |
|---|---|
| **Gradient clipping** | Bounds exploding gradients |
| **Orthogonal initialization, $\rho(\mathbf{W}_a)\approx 1$** | Keeps recurrent dynamics near the stable boundary |
| **Gated architectures (LSTM, GRU)** | Control information and gradient flow over time |
| **Echo State Networks** | Fix recurrent weights; train only output weights |
| **Truncated BPTT** | Restricts back-propagation to $h$ steps |

**Conclusion.** The long-term Jacobian product contains $k$ factors of $\varphi'(\mathbf{v})$ and $\mathbf{W}_a^T$. Since $\varphi'\le 1$ (at most $0.25$ for logistic and $1$ for tanh at the origin), repeated multiplication tends to shrink gradients; $\lVert\mathbf{W}_a\rVert<1$ makes them vanish and lose long-term dependencies, while $\lVert\mathbf{W}_a\rVert>1$ makes them explode. Gradient clipping, orthogonal initialization, gated architectures, echo state networks, and truncated BPTT are the standard mitigations.

---

### Q7. Explain the supervised training framework for recurrent networks using non-state estimators. Formulate the EKF-based training algorithm, explain the DEKF block-diagonal approximation, and describe the dynamic reconstruction computer experiment and its results. [10 marks]

**Answer.**

### 1. Framework: treating the weights as the state

In the **EKF-based supervised training framework**, the weight vector $\mathbf{w}$ is treated as the **state** of an extended Kalman filter (EKF). Instead of estimating the internal signal state of the network directly, the framework uses a **non-state estimator**: the EKF estimates the network parameters (the weights), while the recurrent network (an RMLP) propagates the signal state. The desired outputs $\mathbf{d}(n)$ provide the measurements from which the weight state is estimated.

### 2. State-space model for the EKF

The EKF state-space model for the weights is

$$\mathbf{w}(n+1) = \mathbf{w}(n) + \boldsymbol{\xi}(n) \tag{15.55}$$

$$\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n), \mathbf{w}(n)) \tag{15.56}$$

where $\boldsymbol{\xi}(n)$ is the process noise in the weight evolution, $\mathbf{x}(n)$ is the recurrent network state, and $\mathbf{h}(\cdot)$ is the output mapping of the RMLP. Equation (15.55) models the weights as a random walk, while Eq. (15.56) gives the measurement (network output) as a nonlinear function of the network state and weights.

### 3. EKF algorithm

The EKF training algorithm proceeds in three stages:

**Predict:**

$$\hat{\mathbf{w}}(n|n-1) = \hat{\mathbf{w}}(n-1|n-1)$$

$$\mathbf{P}(n|n-1) = \mathbf{P}(n-1|n-1) + \mathbf{Q}$$

**Linearize:** compute the Jacobians

$$\mathbf{F}(n) = \frac{\partial \mathbf{h}}{\partial \mathbf{w}}, \qquad \mathbf{H}(n) = \frac{\partial \mathbf{h}}{\partial \mathbf{x}}.$$

**Update:**

$$\mathbf{K}(n) = \mathbf{P}(n|n-1)\mathbf{H}^T(n)\left[\mathbf{H}(n)\mathbf{P}(n|n-1)\mathbf{H}^T(n) + \mathbf{R}\right]^{-1}$$

$$\hat{\mathbf{w}}(n|n) = \hat{\mathbf{w}}(n|n-1) + \mathbf{K}(n)\left[\mathbf{d}(n) - \mathbf{y}(n)\right]$$

$$\mathbf{P}(n|n) = \left[\mathbf{I} - \mathbf{K}(n)\mathbf{H}(n)\right]\mathbf{P}(n|n-1)$$

Here $\mathbf{K}(n)$ is the Kalman gain, $\mathbf{P}$ is the error covariance matrix, $\mathbf{Q}$ is the process-noise covariance, and $\mathbf{R}$ is the measurement-noise covariance. The weight update adds the Kalman gain times the output error $\mathbf{d}(n)-\mathbf{y}(n)$, so the weights are corrected in proportion to the filtered uncertainty.

### 4. Closed-loop interpretation

Figure 15.13 depicts the nonlinear state-space model underlying the dynamics of a recurrent network under supervised training. Figure 15.14 shows the closed-loop feedback system formed by the RMLP and the EKF: (a) the RMLP with weight vector $\mathbf{w}$, and (b) the EKF estimator.

![Figure 15.13 — Nonlinear state-space model](images/fig-15-13.png)

*Figure 15.13 — Nonlinear state-space model depicting underlying dynamics of a recurrent network under supervised training.*

![Figure 15.14 — Closed-loop feedback system: RMLP + EKF](images/fig-15-14.png)

*Figure 15.14 — Closed-loop feedback system embodying the RMLP and the EKF: (a) The RMLP with weight vector $\mathbf{w}$. (b) The EKF estimator.*

### 5. Decoupled EKF (DEKF): block-diagonal approximation

The full EKF manipulates a covariance matrix whose size grows with the square of the number of weights. The **decoupled EKF (DEKF)** approximates the covariance matrix as block diagonal by decoupling neurons:

$$\mathbf{P} \approx \operatorname{block\text{-}diag}(\mathbf{P}_1, \dots, \mathbf{P}_q).$$

This approximation reduces the computational complexity from $O(W^2)$ to $O(W)$, where $W$ is the number of weights. Figure 15.15 shows the block-diagonal representation of the filtering-error covariance matrix for the decoupled Kalman filter.

![Figure 15.15 — Block-diagonal representation of filtering-error covariance](images/fig-15-15.png)

*Figure 15.15 — Block-diagonal representation of the filtering-error covariance matrix for the decoupled Kalman filter.*

### 6. Summary of the EKF algorithm (Table 15.2)

| Step | Operation |
|---|---|
| 1 | Initialize $\hat{\mathbf{w}}(0)$, $\mathbf{P}(0)$, $\mathbf{Q}$, $\mathbf{R}$ |
| 2 | For each time step: propagate state through RMLP |
| 3 | Compute Jacobians $\mathbf{F}(n)$, $\mathbf{H}(n)$ |
| 4 | EKF predict step |
| 5 | EKF update step with measurement $\mathbf{d}(n)$ |
| 6 | Repeat |

*Table 15.2 — Summary of the EKF algorithm for supervised training of the RMLP.*

### 7. Computer experiment: dynamic reconstruction

The computer experiment in Section 15.11 tests the DEKF framework on **dynamic reconstruction** of a chaotic time series from the **Mackey–Glass equation**.

| Item | Specification |
|---|---|
| **Task** | Reconstruct the dynamics of a chaotic time series (Mackey–Glass equation) |
| **Network** | RMLP with 2 inputs, 10 hidden neurons, 1 output |
| **Training data** | 500 samples |
| **Training algorithm** | DEKF with block-diagonal covariance |
| **Testing** | Autonomous prediction (free-running) |

The results shown in Fig. 15.16 demonstrate that DEKF achieves:

- **Fast convergence:** fewer epochs than BPTT and RTRL;
- **Accurate prediction:** accurate prediction for several steps ahead;
- **Robustness:** robust to initial weight conditions.

![Figure 15.16 — Ensemble-averaged cumulative absolute error curves](images/fig-15-16.png)

*Figure 15.16 — Ensemble-averaged cumulative absolute error curves during the autonomous prediction phase of dynamic reconstruction.*

### 8. Comparison of supervised training methods

| Method | Core idea | Main advantage | Main limitation |
|---|---|---|---|
| **BPTT** | Unfold in time and back-propagate; epochwise or truncated | Exact gradient with epochwise; online with truncated | High memory/non-causal, or biased with truncation |
| **RTRL** | Forward-mode sensitivity matrices | Fully online and causal | $O(q^2 W)$ per step; expensive for large networks |
| **EKF / DEKF** | Treat weights as state; Kalman filtering; DEKF decouples neurons | Fast convergence (fewer epochs than BPTT/RTRL in the experiment); DEKF $O(W)$ | Requires Jacobians and covariance matrices; block-diagonal approximation |

**Conclusion.** The EKF framework treats the weight vector as a state in Eqs. (15.55)–(15.56), predicts and linearizes the network through Jacobians $\mathbf{F}(n)$ and $\mathbf{H}(n)$, and updates the weights using the Kalman gain. The DEKF makes this practical by approximating $\mathbf{P}$ as block diagonal and reducing cost from $O(W^2)$ to $O(W)$. In the Mackey–Glass dynamic reconstruction experiment, DEKF trained the 2–10–1 RMLP with fast convergence, accurate multi-step prediction, and robustness to initial weights.

---

### Q8. Discuss adaptivity considerations for recurrent networks — the adaptive critic and tracking of nonstationary dynamics — and describe the model-reference adaptive control (MRAC) case study applied to neurocontrol and its results. [10 marks]

**Answer.**

### 1. Why adaptivity matters

A recurrent network trained for control or system identification must operate in an environment that may change over time. **Adaptivity considerations** address how the network can continue to learn and adjust when the dynamics are **nonstationary**. The notes identify **real-time adaptation** under computational budget constraints as one of the open challenges of recurrent networks.

### 2. Adaptive critic for recurrent networks

The **adaptive critic** applies ideas from **reinforcement learning** to the control of recurrent networks:

- A **critic network** estimates the value function $J(\mathbf{x})$.
- An **actor (RNN)** learns the control policy.
- The **temporal difference (TD) error** drives the learning process.

In this architecture, the critic evaluates the actor's behaviour instead of relying on an explicit teacher, and the TD error provides the signal for improving the control policy. Figure 15.17 is a block diagram illustrating the use of an adaptive critic for the control of recurrent node activities $v_n$.

![Figure 15.17 — Adaptive critic for control of recurrent node activities](images/fig-15-17.png)

*Figure 15.17 — Block diagram illustrating the use of an adaptive critic for the control of recurrent node activities $v_n$.*

### 3. Tracking nonstationary dynamics

Three mechanisms support adaptation to changing dynamics:

1. **Forgetting factor in the EKF covariance:** the covariance prediction is modified to

   $$\mathbf{P}(n|n-1) = \frac{\mathbf{P}(n-1|n-1)}{\lambda} + \mathbf{Q}.$$

   Dividing the previous covariance by the forgetting factor $\lambda$ increases the uncertainty assigned to past information, allowing the filter to respond to new data.

2. **Adaptive learning rate:** the learning rate is adjusted based on the **prediction error**, so that learning responds to the current quality of prediction.

3. **Structural adaptation:** neurons can be **added or removed** based on their **significance**, allowing the network structure itself to adapt.

### 4. Case study: model-reference adaptive control (MRAC)

The case study in Section 15.13 applies **model-reference adaptive control (MRAC)** to neurocontrol. Its components are:

- **Reference model:** specifies the **desired closed-loop dynamics**.
- **Neurocontroller (RNN):** learns the **inverse dynamics of the plant**.
- **Error:** the tracking error is

  $$\mathbf{e}(n) = \mathbf{y}_{\text{ref}}(n) - \mathbf{y}_{\text{plant}}(n),$$

  the difference between the reference-model output and the plant output.
- **Adaptation:** the controller is adapted by minimizing $\lVert \mathbf{e}(n) \rVert^2$ using **EKF or BPTT**.

Figure 15.18 shows the model-reference adaptive control system, with the feedback loop in red.

![Figure 15.18 — Model-reference adaptive control system](images/fig-15-18.png)

*Figure 15.18 — Model-reference adaptive control system; feedback loop in red.*

### 5. Results of the case study

The MRAC neurocontrol case study reports three main results:

- The neurocontroller learns the **inverse dynamics** of the nonlinear plant.
- The closed-loop system achieves **stable performance**.
- The learned controller **generalizes to unseen operating conditions**.

### 6. Link to the overall summary and open challenges

The summary of the unit places adaptivity and neurocontrol alongside the other core ideas:

| Topic | Key point |
|---|---|
| **Adaptive critic** | Critic estimates value; actor (RNN) learns policy; TD error drives learning |
| **Nonstationary tracking** | Forgetting factor, adaptive learning rate, structural adaptation |
| **Neurocontrol** | MRAC with an RNN inverse model and error minimization via EKF or BPTT |

The open challenges identified in the notes remain relevant to adaptive recurrent networks:

- **Scalability:** BPTT, RTRL, and EKF are expensive for large $q$.
- **Long-term dependencies:** vanishing gradients limit memory.
- **Non-convex optimization:** many local minima.
- **Real-time adaptation:** computational budget constraints.

**Conclusion.** Adaptivity for recurrent networks is achieved through the adaptive critic (critic, actor RNN, TD error) and through forgetting-factor EKF covariance, adaptive learning rates, and structural adaptation for nonstationary dynamics. In the MRAC case study, the RNN neurocontroller minimizes $\lVert \mathbf{e}(n) \rVert^2$ to learn the plant's inverse dynamics, yielding stable closed-loop control and generalization to unseen operating conditions.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Define a recurrent neural network. Why are feedback connections important, and what are its key characteristics, applications, and training challenges? [5 marks]

**Answer.**

**Definition.** A **recurrent neural network (RNN)** is a neural network distinguished by **feedback connections**. Unlike feedforward networks such as the MLP and RBF network, it has an **internal state** $\mathbf{x}(n)$ that evolves over time.

**Role of feedback.** Feedback loops create **dynamic memory**: the response at time $n$ depends not only on the current input but also on the past history of inputs stored in the state. This allows RNNs to model **temporal sequences**, **dynamical systems**, and **time-varying patterns**.

**General state update.** A recurrent network is described by

$$\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n)), \qquad \mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n)),$$

where $\mathbf{x}(n)$ is the state, $\mathbf{u}(n)$ is the input, and $\mathbf{y}(n)$ is the output.

**Key characteristics.**

- Internal state $\mathbf{x}(n)$ evolves over time.
- Feedback loops create memory of past inputs.
- Universal approximators for dynamical systems.
- Training challenges: vanishing/exploding gradients and non-convex optimization.

**Applications.** Time-series prediction, system identification, control, speech recognition, and natural language processing.

**Conclusion.** Recurrent networks use feedback to maintain a dynamic state, giving them memory and the ability to model temporal and dynamical behaviour; this power comes with the training difficulties of vanishing/exploding gradients and non-convex optimization.

---

### Short Q2. Write the general state-space model and the NARX model of a recurrent network, and give the tanh and logistic activation forms. [5 marks]

**Answer.**

**General state-space model.** A nonlinear recurrent network is described by

$$\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n)) \tag{15.1}$$

$$\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n)) \tag{15.2}$$

where $\mathbf{x}(n)$ is the state, $\mathbf{u}(n)$ the input, and $\mathbf{y}(n)$ the output. Figure 15.2 shows the block diagram with feedback in red.

![Figure 15.2 — State-space model](images/fig-15-2.png)

*Figure 15.2 — State-space model; feedback part in red.*

**NARX model.** The nonlinear autoregressive with exogenous inputs model is

$$\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n)) \tag{15.10}$$

$$\mathbf{y}(n) = \mathbf{W}_c \mathbf{x}(n) \tag{15.11}$$

where $\mathbf{W}_a$, $\mathbf{W}_b$, and $\mathbf{W}_c$ are the state, input, and output weight matrices. It combines autoregressive state feedback with exogenous input. Figure 15.1 shows the architecture.

![Figure 15.1 — NARX model](images/fig-15-1.png)

*Figure 15.1 — Nonlinear autoregressive with exogenous inputs (NARX) model; feedback shown in red.*

**Activation forms.** The state map can use

$$\mathbf{f}(\mathbf{x}, \mathbf{u}) = \tanh(\mathbf{W}_a \mathbf{x} + \mathbf{W}_b \mathbf{u}) \tag{15.13}$$

for the hyperbolic tangent, or

$$\mathbf{f}(\mathbf{x}, \mathbf{u}) = \frac{1}{1 + \exp(-\mathbf{W}_a \mathbf{x} - \mathbf{W}_b \mathbf{u})} \tag{15.14}$$

for the logistic function.

**Conclusion.** Equations (15.1)–(15.2) give the general nonlinear state-space description, Eqs. (15.10)–(15.11) specialize it to the NARX model, and Eqs. (15.13)–(15.14) give the tanh and logistic forms of the state map.

---

### Short Q3. Describe the simple recurrent network (Elman), recurrent multilayer perceptron, second-order recurrent network, and fully connected recurrent network. [5 marks]

**Answer.**

**Simple recurrent network (SRN, Elman network).** The SRN has an input layer, a hidden layer, and an output layer. The hidden layer is equipped with **context units** that copy the **previous hidden state** and feed it back to the hidden layer. The context units therefore provide **short-term memory**. Figure 15.3 shows the SRN.

![Figure 15.3 — Simple recurrent network (SRN)](images/fig-15-3.png)

*Figure 15.3 — Simple recurrent network (SRN); feedback in red.*

**Recurrent multilayer perceptron (RMLP).** The RMLP has **multiple hidden layers with feedback connections** and is the most general recurrent architecture. Figure 15.4 shows the RMLP with feedback paths in red.

![Figure 15.4 — Recurrent multilayer perceptron](images/fig-15-4.png)

*Figure 15.4 — Recurrent multilayer perceptron; feedback paths in red.*

**Second-order recurrent network.** It computes **pairwise products** of inputs in the induced local field:

$$\varphi\!\left(\sum w_{ijk}\, x_i x_j\right).$$

The multiplicative terms give higher representational power for the same number of neurons. Figure 15.5 shows the architecture (bias connections omitted).

![Figure 15.5 — Second-order recurrent network](images/fig-15-5.png)

*Figure 15.5 — Second-order recurrent network; bias connections omitted.*

**Fully connected recurrent network.** Every neuron connects to **every other neuron**, including itself; it has the most general recurrent structure. Figure 15.6 shows an example with two inputs, two hidden neurons, and one output.

![Figure 15.6 — Fully connected recurrent network](images/fig-15-6.png)

*Figure 15.6 — Fully connected recurrent network with 2 inputs, 2 hidden neurons, 1 output.*

| Architecture | Distinguishing feature |
|---|---|
| **SRN (Elman)** | Context units copy the previous hidden state; short-term memory |
| **RMLP** | Multiple hidden layers with feedback |
| **Second-order** | Pairwise products $x_i x_j$; higher representational power |
| **Fully connected** | Every neuron connects to every other, including itself |

**Conclusion.** Recurrent architectures differ in how feedback is introduced: context-unit feedback in the SRN, multilayer feedback in the RMLP, multiplicative second-order interactions, or complete neuron-to-neuron connectivity in the fully connected network.

---

### Short Q4. State the universal approximation theorem for recurrent networks and explain its three conditions and the fading-memory property. [5 marks]

**Answer.**

**Theorem (Funahashi and Nakamura, 1993; Schäfer and Zimmermann, 2006).** A recurrent network with **sigmoid activation** can approximate **any dynamical system** to arbitrary accuracy, provided that:

1. it has a **sufficient number of hidden neurons**;
2. it receives a **sufficient number of time steps** (unfolding); and
3. it satisfies the **fading-memory property**.

**Meaning of the conditions.** Sufficient hidden neurons supply the approximation capacity; sufficient time steps allow the recurrent computation to be unfolded so that temporal behaviour can be represented; and fading memory ensures that the effect of past inputs **decays over time**, so the network's present behaviour is governed mainly by recent history.

**Fading-memory filter.** A recurrent network with $q$ state variables can approximate any **fading-memory filter** — the effect of past inputs decays over time. This is the key restriction on the memory of the dynamical system that the network can approximate.

**Conclusion.** Recurrent networks with sigmoid activation are universal approximators for dynamical systems: a sufficient width, sufficient unfolding in time, and fading memory allow approximation to arbitrary accuracy.

---

### Short Q5. Explain controllability and observability of a recurrent network: give the linearized equations, the matrices $\mathcal{M}_c$ and $\mathcal{M}_o$, the rank conditions, and nonlinear Theorems I and II. [5 marks]

**Answer.**

**Linearized system.** Linearizing around the equilibrium $\mathbf{x}=\mathbf{0}$ gives

$$\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x}(n) + \mathbf{a}_2 \mathbf{u}(n) \tag{15.19}$$

$$\mathbf{y}(n) = \mathbf{W}_c^T \mathbf{x}(n) \tag{15.20}$$

with $\mathbf{A}_1 = \varphi'(\mathbf{0})\mathbf{W}_a$ and $\mathbf{a}_2 = \varphi'(\mathbf{0})\mathbf{W}_b$.

**Controllability.** The controllability matrix is

$$\mathcal{M}_c = \left[\mathbf{A}_1^{q-1}\mathbf{a}_2,\ \dots,\ \mathbf{A}_1\mathbf{a}_2,\ \mathbf{a}_2\right] \tag{15.23}$$

and the system is controllable iff $\operatorname{rank}(\mathcal{M}_c) = q$.

**Nonlinear controllability (Theorem I).** The network is locally controllable at the origin if the mapping

$$G(\mathbf{x}_n, \mathbf{u}_{q,n}) = (\mathbf{x}_n, \mathbf{x}_{n+q})$$

has a full-rank Jacobian at $(0,0)$:

$$\mathbf{J}_G(0,0) = \frac{\partial(\mathbf{x}_n, \mathbf{x}_{n+q})}{\partial(\mathbf{x}_n, \mathbf{u}_{q,n})}. \tag{15.26}$$

**Observability.** The observability matrix is

$$\mathcal{M}_o = \left[\mathbf{W}_c^T,\ \mathbf{W}_c^T \mathbf{A}_1^T,\ \dots,\ \mathbf{W}_c^T (\mathbf{A}_1^T)^{q-1}\right]^T \tag{15.28}$$

and the system is observable iff $\operatorname{rank}(\mathcal{M}_o) = q$.

**Nonlinear observability (Theorem II).** The network is locally observable if the mapping

$$H(\mathbf{u}_{q-1,n}, \mathbf{x}_n) = (\mathbf{u}_{q-1,n}, \mathbf{y}_{q,n})$$

has a full-rank Jacobian.

![Figure 15.8 — Illustration of Theorems I and II and their corollary](images/fig-15-8.png)

*Figure 15.8 — Illustration of Theorems I and II and their corollary.*

**Conclusion.** Linear controllability and observability are rank-$q$ conditions on $\mathcal{M}_c$ and $\mathcal{M}_o$. Their nonlinear counterparts, Theorem I and Theorem II, replace the linear rank tests by full-rank conditions on the Jacobians of $G$ at $(0,0)$ and of $H$.

---

### Short Q6. Discuss the computational power of recurrent networks: universal approximation, Turing-machine equivalence, state-space richness, chaos, and complexity. [5 marks]

**Answer.**

**Universal approximation.** Recurrent networks can approximate **any fading-memory dynamical system** to arbitrary accuracy.

**Turing-machine equivalence.** A recurrent network with **rational weights** can simulate a **Turing machine** (Siegelmann and Sontag, 1995), making it computationally equivalent to a Turing machine. The network's state evolution encodes the tape and head position. Figure 15.7 illustrates the Turing-machine connection.

![Figure 15.7 — Turing machine simulated by a recurrent network](images/fig-15-7.png)

*Figure 15.7 — Turing machine simulation by recurrent network.*

**State-space richness.** With piecewise-linear activation, $q$ neurons produce $2^q$ distinct regions in the state space, so expressiveness grows exponentially with the state dimension $q$.

**Chaos and attractors.** Recurrent networks can exhibit **limit cycles**, **strange attractors**, and **chaos**.

**Computational complexity.**

| Resource | Complexity for a fully connected RNN |
|---|---|
| Time per step | $O(q^2)$ |
| Memory | $O(q)$ state variables |
| Expressiveness | Exponential in the state dimension $q$ |

**Conclusion.** Recurrent networks are universal approximators for fading-memory systems and Turing-complete with rational weights; their $q$-dimensional state space supports $2^q$ regions and rich dynamics including limit cycles, strange attractors, and chaos, at $O(q^2)$ time per step and $O(q)$ state memory.

---

### Short Q7. Write the supervised training objective for recurrent networks and explain the gradient computation problem and the three main learning algorithms. [5 marks]

**Answer.**

**Objective.** Given target sequence $\{\mathbf{d}(n)\}$, the recurrent network is trained by minimizing

$$\mathcal{E}_{\text{total}} = \frac{1}{2} \sum_{n=n_0}^{n_1} \lVert \mathbf{e}(n) \rVert^2, \qquad \mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n). \tag{15.34}$$

**Gradient computation problem.** The weights affect the outputs **indirectly through time** via the recurrent connections. Computing $\partial \mathbf{y}(n)/\partial \mathbf{w}$ must therefore account for **all temporal paths** by which a weight influences the output.

**Three main learning algorithms.**

| Algorithm | Core idea |
|---|---|
| **Back-Propagation Through Time (BPTT)** | Unfold the network in time over $n_1-n_0+1$ steps into a deep feedforward network with shared weights, then back-propagate |
| **Real-Time Recurrent Learning (RTRL)** | Compute the state sensitivities forward in time alongside the state update |
| **Extended Kalman Filter (EKF)** | Treat the weight vector as the state of a Kalman filter and update the weights with the Kalman gain |

**Variants of BPTT.** Epochwise BPTT accumulates gradients over the whole sequence and updates once per epoch; truncated BPTT($h$) limits back-propagation to $h$ steps.

**Conclusion.** Recurrent training minimizes the summed squared error of Eq. (15.34); the indirect temporal influence of the weights is handled by unfolding and back-propagating (BPTT), by forward sensitivity propagation (RTRL), or by treating the weights as a state in an EKF.

---

### Short Q8. Explain back-propagation through time: unfolding in time, epochwise versus truncated BPTT($h$), and ordered derivatives. [5 marks]

**Answer.**

**Unfolding in time.** A recurrent network is unfolded over $n_1-n_0+1$ time steps into a **deep feedforward network with shared weights**, so that back-propagation can be applied. Figure 15.9 shows a two-neuron recurrent network (a) and its signal-flow graph unfolded in time (b).

![Figure 15.9 — Two-neuron recurrent network: (a) architecture, (b) unfolded signal-flow](images/fig-15-9.png)

*Figure 15.9 — (a) Architectural graph of a two-neuron recurrent network. (b) Signal-flow graph unfolded in time.*

**Epochwise BPTT.** Gradients are accumulated over the entire sequence and weights are updated once per epoch:

$$\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \frac{\partial \mathcal{E}(n)}{\partial w_{ji}},$$

with

$$\frac{\partial \mathcal{E}(n)}{\partial w_{ji}} = \sum_{l=n_0}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}}\, \varphi'(v_{j,l})\, y_{i,l-1}. \tag{15.36}$$

It gives an accurate gradient, but requires high memory and is non-causal (batch).

**Truncated BPTT($h$).** Back-propagation is limited to $h$ steps:

$$\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \sum_{l=\max(n_0,\, n-h)}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}}\, \varphi'(v_{j,l})\, y_{i,l-1}. \tag{15.39}$$

It is online with lower memory, but the gradient is **biased**.

**Ordered derivatives (Williams and Peng, 1990).** Gradients are computed recursively forward in time:

$$\frac{\partial \mathbf{y}(n)}{\partial \mathbf{w}} = \frac{\partial \mathbf{y}(n)}{\partial \mathbf{v}(n)} \left(\frac{\partial \mathbf{v}(n)}{\partial \mathbf{w}} + \frac{\partial \mathbf{v}(n)}{\partial \mathbf{x}(n-1)}\, \frac{\partial \mathbf{x}(n-1)}{\partial \mathbf{w}}\right). \tag{15.41}$$

This needs a single forward pass and costs $O(q^2)$ per step, like RTRL.

**Conclusion.** Unfolding in time enables BPTT: epochwise BPTT gives an exact but batch gradient, truncated BPTT($h$) gives an online but biased gradient, and ordered derivatives compute the gradient recursively in a single forward pass.

---

### Short Q9. Describe real-time recurrent learning (RTRL): sensitivity matrix, recursive update, gradient, complexity, and algorithm summary. [5 marks]

**Answer.**

**Idea.** RTRL computes $\partial \mathbf{x}(n)/\partial \mathbf{w}$ **forward in time**, alongside the state update, so it is fully online and causal. Figure 15.10 shows the fully connected recurrent network used for the RTRL formulation.

![Figure 15.10 — Fully connected recurrent network for RTRL formulation](images/fig-15-10.png)

*Figure 15.10 — Fully connected recurrent network for formulation of the RTRL algorithm.*

**Sensitivity matrix.** For neuron $j$,

$$\mathbf{U}_{j,n} = \frac{\partial \mathbf{x}_j(n)}{\partial \mathbf{w}} \in \mathbb{R}^{q \times W},$$

where $q$ is the state dimension and $W$ is the total number of weights.

**Recursive update.**

$$\mathbf{U}_{j,n+1} = \varphi'_j(n)\left[\mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}}\right] \tag{15.48}$$

where $\mathbf{U}_{j,n}^{\text{input}}$ is the direct derivative of the state with respect to the weights.

**Gradient.**

$$\frac{\partial \mathcal{E}(n)}{\partial \mathbf{w}} = -\sum_{j=1}^{q} e_j(n)\, \varphi'_j(n)\, \mathbf{U}_{j,n}. \tag{15.35, 15.36}$$

**Complexity.** Time is $O(q^2 W)$ per step and memory is $O(qW)$. RTRL is fully online and causal, but prohibitively expensive for large networks.

**Algorithm summary (Table 15.1).**

| Step | Operation |
|---|---|
| 1 | Initialize $\mathbf{w}(0)$, $\mathbf{U}_{j,0} = \mathbf{0}$ |
| 2 | For $n = 0, 1, \dots$: present $\mathbf{u}(n)$ |
| 3 | Compute $\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n))$ |
| 4 | Update $\mathbf{U}_{j,n+1}$ via Eq. (15.48) |
| 5 | Compute $\mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n)$ |
| 6 | Compute $\partial \mathcal{E}/\partial \mathbf{w}$ via Eq. (15.36) |
| 7 | Update $\mathbf{w} \leftarrow \mathbf{w} - \eta\, \partial \mathcal{E}/\partial \mathbf{w}$ |

**Conclusion.** RTRL propagates the sensitivity matrices forward using Eq. (15.48) and forms the gradient with Eq. (15.36). It is online and causal but costs $O(q^2 W)$ per step and $O(qW)$ memory.

---

### Short Q10. Explain the vanishing-gradient problem in recurrent networks and the mitigation strategies. [5 marks]

**Answer.**

**Problem.** Gradients propagated through time decay exponentially (or explode):

$$\frac{\partial \mathbf{x}(n)}{\partial \mathbf{x}(n-k)} = \prod_{i=1}^{k} \varphi'(\mathbf{v}(n-i))\, \mathbf{W}_a^T.$$

**Role of the activation derivative.** For sigmoid and tanh activations, $\varphi'(v) \le 1$, with a maximum of **$0.25$ for the logistic function** and **$1$ for tanh at the origin**. Since each factor tends to shrink the product, repeated multiplication over many steps makes the gradient vanish.

**Role of the recurrent weight matrix.**

- If $\lVert \mathbf{W}_a \rVert < 1$, gradients **vanish**, so **long-term dependencies are lost**.
- If $\lVert \mathbf{W}_a \rVert > 1$, gradients **explode**, causing **instability**.

Figure 15.12 illustrates the vanishing-gradient problem: (a) the state is in the basin of attraction but outside the region of attraction of learning; (b) gradient flow in a recurrent network.

![Figure 15.12 — Illustration of the vanishing-gradient problem](images/fig-15-12.png)

*Figure 15.12 — Illustration of vanishing-gradient problem: (a) State in basin of attraction but outside region of attraction of learning; (b) Gradient flow in recurrent network.*

**Mitigation strategies.**

1. **Gradient clipping:** cap the gradient norm at a threshold.
2. **Proper initialization:** orthogonal initialization with spectral radius $\rho(\mathbf{W}_a) \approx 1$.
3. **Gated architectures:** LSTM and GRU (not in Haykin Ch. 15).
4. **Echo State Networks (ESN):** fix the recurrent weights and train only the output weights.
5. **BPTT with truncation:** limit back-propagation to $h$ steps.

**Conclusion.** The product of $k$ factors of $\varphi'(\mathbf{v})$ and $\mathbf{W}_a^T$ makes long-term gradients vanish when $\lVert\mathbf{W}_a\rVert<1$ and explode when $\lVert\mathbf{W}_a\rVert>1$. Clipping, orthogonal initialization, gated networks, echo state networks, and truncated BPTT mitigate the problem.

---

### Short Q11. Describe EKF-based supervised training and DEKF, and summarize the dynamic reconstruction experiment and its results. [5 marks]

**Answer.**

**Framework.** In EKF-based supervised training, the weight vector $\mathbf{w}$ is treated as the **state** of an extended Kalman filter. The state-space model is

$$\mathbf{w}(n+1) = \mathbf{w}(n) + \boldsymbol{\xi}(n) \tag{15.55}$$

$$\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n), \mathbf{w}(n)). \tag{15.56}$$

**EKF algorithm.** Predict

$$\hat{\mathbf{w}}(n|n-1) = \hat{\mathbf{w}}(n-1|n-1), \qquad \mathbf{P}(n|n-1) = \mathbf{P}(n-1|n-1) + \mathbf{Q};$$

linearize by computing the Jacobians $\mathbf{F}(n) = \partial \mathbf{h}/\partial \mathbf{w}$ and $\mathbf{H}(n) = \partial \mathbf{h}/\partial \mathbf{x}$; update

$$\mathbf{K}(n) = \mathbf{P}(n|n-1)\mathbf{H}^T(n)\left[\mathbf{H}(n)\mathbf{P}(n|n-1)\mathbf{H}^T(n) + \mathbf{R}\right]^{-1}$$

$$\hat{\mathbf{w}}(n|n) = \hat{\mathbf{w}}(n|n-1) + \mathbf{K}(n)\left[\mathbf{d}(n) - \mathbf{y}(n)\right]$$

$$\mathbf{P}(n|n) = \left[\mathbf{I} - \mathbf{K}(n)\mathbf{H}(n)\right]\mathbf{P}(n|n-1).$$

Figure 15.14 shows the closed-loop RMLP + EKF system. Table 15.2 summarizes the algorithm: initialize $\hat{\mathbf{w}}(0), \mathbf{P}(0), \mathbf{Q}, \mathbf{R}$; propagate the state through the RMLP; compute Jacobians; perform the predict and update steps with measurement $\mathbf{d}(n)$; repeat.

![Figure 15.14 — Closed-loop feedback system: RMLP + EKF](images/fig-15-14.png)

*Figure 15.14 — Closed-loop feedback system embodying the RMLP and the EKF: (a) The RMLP with weight vector $\mathbf{w}$. (b) The EKF estimator.*

**Decoupled EKF (DEKF).** The covariance matrix is approximated as block diagonal:

$$\mathbf{P} \approx \operatorname{block\text{-}diag}(\mathbf{P}_1, \dots, \mathbf{P}_q).$$

This decouples neurons and reduces complexity from $O(W^2)$ to $O(W)$; Fig. 15.15 shows the block-diagonal covariance.

![Figure 15.15 — Block-diagonal representation of filtering-error covariance](images/fig-15-15.png)

*Figure 15.15 — Block-diagonal representation of the filtering-error covariance matrix for the decoupled Kalman filter.*

**Dynamic reconstruction experiment.** The experiment reconstructs the dynamics of the **Mackey–Glass chaotic time series** using an RMLP with **2 inputs, 10 hidden neurons, 1 output**, trained on **500 samples** with DEKF (block-diagonal covariance), and tested on **autonomous prediction (free-running)**. The ensemble-averaged cumulative absolute error curves in Fig. 15.16 show:

- **fast convergence** — fewer epochs than BPTT and RTRL;
- **accurate prediction** for several steps ahead;
- **robustness** to initial weight conditions.

![Figure 15.16 — Ensemble-averaged cumulative absolute error curves](images/fig-15-16.png)

*Figure 15.16 — Ensemble-averaged cumulative absolute error curves during the autonomous prediction phase of dynamic reconstruction.*

**Conclusion.** EKF training treats the weights as state, updates them using the Kalman gain and the output error, and DEKF reduces the covariance cost from $O(W^2)$ to $O(W)$. In the Mackey–Glass experiment, DEKF-trained RMLP converged faster than BPTT/RTRL, predicted accurately several steps ahead, and was robust to initial weights.

---

### Short Q12. Explain adaptivity considerations for recurrent networks and the MRAC neurocontrol case study. [5 marks]

**Answer.**

**Adaptive critic.** Applying reinforcement-learning ideas to recurrent networks gives the adaptive critic:

- a **critic network** estimates the value function $J(\mathbf{x})$;
- an **actor (RNN)** learns the control policy;
- the **temporal difference (TD) error** drives learning.

Figure 15.17 is a block diagram of the adaptive critic used for the control of recurrent node activities $v_n$.

![Figure 15.17 — Adaptive critic for control of recurrent node activities](images/fig-15-17.png)

*Figure 15.17 — Block diagram illustrating the use of an adaptive critic for the control of recurrent node activities $v_n$.*

**Tracking nonstationary dynamics.** Three mechanisms are used:

1. **Forgetting factor** in the EKF covariance:
   $$\mathbf{P}(n|n-1) = \frac{\mathbf{P}(n-1|n-1)}{\lambda} + \mathbf{Q}.$$
2. **Adaptive learning rate** based on the prediction error.
3. **Structural adaptation:** add or remove neurons based on their significance.

**Model-reference adaptive control (MRAC) case study.**

- **Reference model:** defines the desired closed-loop dynamics.
- **Neurocontroller (RNN):** learns the **inverse dynamics** of the plant.
- **Error:** $\mathbf{e}(n) = \mathbf{y}_{\text{ref}}(n) - \mathbf{y}_{\text{plant}}(n)$.
- **Adaptation:** minimize $\lVert \mathbf{e}(n) \rVert^2$ via **EKF or BPTT**.

Figure 15.18 shows the model-reference adaptive control system with the feedback loop in red.

![Figure 15.18 — Model-reference adaptive control system](images/fig-15-18.png)

*Figure 15.18 — Model-reference adaptive control system; feedback loop in red.*

**Results.** The neurocontroller learns the **inverse dynamics** of the nonlinear plant, achieves **stable closed-loop** performance, and **generalizes** to unseen operating conditions.

**Conclusion.** Adaptivity is supported by the adaptive critic (critic, actor RNN, TD error) and by forgetting-factor covariance, adaptive learning rate, and structural adaptation for nonstationary dynamics. In MRAC neurocontrol, minimizing $\lVert \mathbf{e}(n) \rVert^2$ by EKF or BPTT yields a stable inverse-dynamics controller that generalizes to unseen conditions.
