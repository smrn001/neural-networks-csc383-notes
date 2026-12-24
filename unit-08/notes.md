# Unit 8 — Dynamic Driven Recurrent Networks

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 7
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 15, pp. 790–846
**Numbering:** section, equation, figure, and table numbers below are the book's own (Chapter 15).

> [!info] Syllabus topics for this unit
> Introduction · Recurrent Network Architectures · Universal Approximation Theorem · Controllability and Observability · Computational Power of Recurrent Networks · Learning Algorithms · Back Propagation Through Time · Real-Time Recurrent Learning · Vanishing Gradients in Recurrent Networks · Supervised Training Framework for Recurrent Networks Using Non-State Estimators · Adaptivity Considerations · Case Study: Model Reference Applied to Neurocontrol.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $\mathbf{x}(n)$ | state vector at time $n$ |
| $\mathbf{u}(n)$ | input (control) vector at time $n$ |
| $\mathbf{y}(n)$ | output vector at time $n$ |
| $\mathbf{w}$ | synaptic weight vector |
| $\mathbf{W}_a, \mathbf{W}_b, \mathbf{W}_c$ | state, input, output weight matrices |
| $\varphi(\cdot)$ | activation function (tanh or logistic) |
| $q$ | order of the recurrent network (state dimension) |
| $n$ | discrete time index |
| $\eta$ | learning-rate parameter |
| $\mathbf{e}(n)$ | error vector at time $n$ |
| $\mathbf{P}(n)$ | error covariance matrix (EKF) |
| $\mathbf{K}(n)$ | Kalman gain |
| $\mathbf{F}(n)$ | state transition Jacobian |
| $\mathbf{H}(n)$ | measurement Jacobian |
| $\mathbf{U}_{j,n}$ | sensitivity matrix for neuron $j$ at time $n$ |
| $h$ | truncation horizon for BPTT($h$) |
| $\lambda$ | Lyapunov exponent / eigenvalue |

---

## 15.1 Introduction

**Recurrent neural networks (RNNs)** are distinguished by **feedback connections** that give them **dynamic memory**. Unlike feedforward networks (MLP, RBF), RNNs can model **temporal sequences**, **dynamical systems**, and **time-varying patterns**.

Key characteristics:
- **Internal state** $\mathbf{x}(n)$ evolves over time
- **Feedback loops** create memory of past inputs
- **Universal approximators** for dynamical systems
- **Training challenges**: vanishing/exploding gradients, non-convex optimization

Applications: time-series prediction, system identification, control, speech recognition, natural language processing.

*(Haykin, pp. 790–791)*

---

## 15.2 Recurrent Network Architectures

### 15.2.1 Nonlinear Autoregressive with Exogenous Inputs (NARX) Model

The NARX model is a discrete-time nonlinear state-space model:
$$
\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n)) \tag{15.10}
$$
$$
\mathbf{y}(n) = \mathbf{W}_c \mathbf{x}(n) \tag{15.11}
$$
where $\mathbf{x}(n)$ = state, $\mathbf{u}(n)$ = input, $\mathbf{y}(n)$ = output.

![Figure 15.1 — NARX model](images/fig-15-1.png)

*Figure 15.1 — Nonlinear autoregressive with exogenous inputs (NARX) model; feedback shown in red.*

### 15.2.2 State-Space Model

General nonlinear state-space form:
$$
\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n)) \tag{15.1}
$$
$$
\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n)) \tag{15.2}
$$

For the RNN with tanh activation:
$$
\mathbf{f}(\mathbf{x}, \mathbf{u}) = \tanh(\mathbf{W}_a \mathbf{x} + \mathbf{W}_b \mathbf{u}) \tag{15.13}
$$
or logistic:
$$
\mathbf{f}(\mathbf{x}, \mathbf{u}) = \frac{1}{1 + \exp(-\mathbf{W}_a \mathbf{x} - \mathbf{W}_b \mathbf{u})} \tag{15.14}
$$

![Figure 15.2 — State-space model](images/fig-15-2.png)

*Figure 15.2 — State-space model; feedback part in red.*

### 15.2.3 Simple Recurrent Network (SRN, Elman Network)

- Input layer, hidden layer with **context units** (copy of previous hidden state), output layer
- Context units provide **short-term memory**

![Figure 15.3 — Simple recurrent network (SRN)](images/fig-15-3.png)

*Figure 15.3 — Simple recurrent network (SRN); feedback in red.*

### 15.2.4 Recurrent Multilayer Perceptron (RMLP)

- Multiple hidden layers with feedback connections
- Most general recurrent architecture

![Figure 15.4 — Recurrent multilayer perceptron](images/fig-15-4.png)

*Figure 15.4 — Recurrent multilayer perceptron; feedback paths in red.*

### 15.2.5 Second-Order Recurrent Network

- Computes **pairwise products** of inputs: $\varphi(\sum w_{ijk} x_i x_j)$
- Higher representational power for same number of neurons

![Figure 15.5 — Second-order recurrent network](images/fig-15-5.png)

*Figure 15.5 — Second-order recurrent network; bias connections omitted.*

### 15.2.6 Fully Connected Recurrent Network

- Every neuron connects to every other neuron (including self)
- Most general recurrent structure

![Figure 15.6 — Fully connected recurrent network](images/fig-15-6.png)

*Figure 15.6 — Fully connected recurrent network with 2 inputs, 2 hidden neurons, 1 output.*

*(Haykin, pp. 791–803)*

---

## 15.3 Universal Approximation Theorem

**Theorem (Funahashi & Nakamura, 1993; Schäfer & Zimmermann, 2006):** A recurrent network with sigmoid activation can approximate **any dynamical system** to arbitrary accuracy, provided:
1. Sufficient number of hidden neurons
2. Sufficient time steps (unfolding)
3. Fading memory property

The RNN with $q$ state variables can approximate any **fading-memory filter** — the effect of past inputs decays over time.

*(Haykin, pp. 798–800)*

---

## 15.4 Controllability and Observability

### Linearized System

Linearize the state equation around equilibrium $\mathbf{x} = \mathbf{0}$:
$$
\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x}(n) + \mathbf{a}_2 \mathbf{u}(n) \tag{15.19}
$$
$$
\mathbf{y}(n) = \mathbf{W}_c^T \mathbf{x}(n) \tag{15.20}
$$
where $\mathbf{A}_1 = \varphi'(\mathbf{0}) \mathbf{W}_a$, $\mathbf{a}_2 = \varphi'(\mathbf{0}) \mathbf{W}_b$.

### Controllability

**Controllability matrix:**
$$
\mathcal{M}_c = [\mathbf{A}_1^{q-1}\mathbf{a}_2, \dots, \mathbf{A}_1 \mathbf{a}_2, \mathbf{a}_2] \tag{15.23}
$$
The linearized system is **controllable** iff $\text{rank}(\mathcal{M}_c) = q$.

**Nonlinear controllability** (Theorem I): The recurrent network is locally controllable at the origin if the mapping $G(\mathbf{x}_n, \mathbf{u}_{q,n}) = (\mathbf{x}_n, \mathbf{x}_{n+q})$ has full-rank Jacobian at $(0,0)$:
$$
\mathbf{J}_G(0,0) = \frac{\partial(\mathbf{x}_n, \mathbf{x}_{n+q})}{\partial(\mathbf{x}_n, \mathbf{u}_{q,n})} \tag{15.26}
$$

### Observability

**Observability matrix:**
$$
\mathcal{M}_o = [\mathbf{W}_c^T, \mathbf{W}_c^T \mathbf{A}_1^T, \dots, \mathbf{W}_c^T (\mathbf{A}_1^T)^{q-1}]^T \tag{15.28}
$$
The system is **observable** iff $\text{rank}(\mathcal{M}_o) = q$.

**Nonlinear observability** (Theorem II): The network is locally observable if the mapping $H(\mathbf{u}_{q-1,n}, \mathbf{x}_n) = (\mathbf{u}_{q-1,n}, \mathbf{y}_{q,n})$ has full-rank Jacobian.

![Figure 15.8 — Illustration of Theorems I and II](images/fig-15-8.png)

*Figure 15.8 — Illustration of Theorems I and II and their corollary.*

### Turing Machine Connection

A recurrent network with rational weights can simulate a **Turing machine** (Siegelmann & Sontag, 1995). The network's state evolution encodes the tape and head position.

![Figure 15.7 — Turing machine](images/fig-15-7.png)

*Figure 15.7 — Turing machine simulation by recurrent network.*

*(Haykin, pp. 803–810)*

---

## 15.5 Computational Power of Recurrent Networks

### Key Results

1. **Universal approximation**: RNNs can approximate any fading-memory dynamical system.
2. **Computational equivalence**: RNNs with rational weights $\equiv$ Turing machines.
3. **State-space richness**: $q$ neurons $\to$ $2^q$ distinct regions in state space (with piecewise-linear activation).
4. **Chaos and attractors**: RNNs can exhibit limit cycles, strange attractors, chaos.

### Computational Complexity

- **Time complexity**: $O(q^2)$ per step for fully connected RNN
- **Memory**: $O(q)$ state variables
- **Expressiveness**: Exponential in state dimension $q$

*(Haykin, pp. 805–812)*

---

## 15.6 Learning Algorithms

### Supervised Training Objective

Given target sequence $\{\mathbf{d}(n)\}$, minimize:
$$
\mathcal{E}_{\text{total}} = \frac{1}{2} \sum_{n=n_0}^{n_1} \|\mathbf{e}(n)\|^2, \quad \mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n) \tag{15.34}
$$

### Gradient Computation Challenge

Weights affect outputs **indirectly through time** via recurrent connections. Need $\partial \mathbf{y}(n) / \partial \mathbf{w}$ accounting for all temporal paths.

Three main algorithms:
1. **Back-Propagation Through Time (BPTT)**
2. **Real-Time Recurrent Learning (RTRL)**
3. **Extended Kalman Filter (EKF)**

---

## 15.7 Back-Propagation Through Time (BPTT)

### Unfolding in Time

Unfold the recurrent network over $n_1 - n_0 + 1$ time steps into a **deep feedforward network** with shared weights.

### Two Variants

**Epochwise BPTT:**
- Accumulate gradients over entire sequence
- Update weights once per epoch
- $\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \frac{\partial \mathcal{E}(n)}{\partial w_{ji}}$
- Gradient:
  $$
  \frac{\partial \mathcal{E}(n)}{\partial w_{ji}} = \sum_{l=n_0}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}} \varphi'(v_{j,l}) y_{i,l-1} \tag{15.36}
  $$
- **Pros**: Accurate gradient; **Cons**: High memory, non-causal (batch)

**Truncated BPTT($h$):**
- Limit back-propagation to $h$ steps
- 
$$
\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \sum_{l=\max(n_0, n-h)}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}} \varphi'(v_{j,l}) y_{i,l-1} \tag{15.39}
$$
- **Pros**: Online, lower memory; **Cons**: Biased gradient

### Ordered Derivatives (Williams & Peng, 1990)

Compute gradients **recursively forward in time**:
$$
\frac{\partial \mathbf{y}(n)}{\partial \mathbf{w}} = \frac{\partial \mathbf{y}(n)}{\partial \mathbf{v}(n)} \left( \frac{\partial \mathbf{v}(n)}{\partial \mathbf{w}} + \frac{\partial \mathbf{v}(n)}{\partial \mathbf{x}(n-1)} \frac{\partial \mathbf{x}(n-1)}{\partial \mathbf{w}} \right) \tag{15.41}
$$
- Single forward pass
- $O(q^2)$ per step (like RTRL)

![Figure 15.9 — Two-neuron recurrent network: (a) architecture, (b) unfolded signal-flow](images/fig-15-9.png)

*Figure 15.9 — (a) Architectural graph of a two-neuron recurrent network. (b) Signal-flow graph unfolded in time.*

![Figure 15.11 — Sensitivity graph of fully recurrent network](images/fig-15-11.png)

*Figure 15.11 — Sensitivity graph of the fully recurrent network of Fig. 15.6.*

*(Haykin, pp. 812–820)*

---

## 15.8 Real-Time Recurrent Learning (RTRL)

### Forward-Mode Gradient Computation

RTRL computes $\partial \mathbf{x}(n) / \partial \mathbf{w}$ **forward in time** alongside state update.

### Sensitivity Matrix

For neuron $j$:
$$
\mathbf{U}_{j,n} = \frac{\partial \mathbf{x}_j(n)}{\partial \mathbf{w}} \in \mathbb{R}^{q \times W}
$$
where $W$ = total weights.

### Recursive Update

$$
\mathbf{U}_{j,n+1} = \varphi'_j(n) \left[ \mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}} \right] \tag{15.48}
$$
where $\mathbf{U}_{j,n}^{\text{input}}$ is the direct derivative of state w.r.t weights.

### Gradient of Error

$$
\frac{\partial \mathcal{E}(n)}{\partial \mathbf{w}} = -\sum_{j=1}^q e_j(n) \varphi'_j(n) \mathbf{U}_{j,n} \tag{15.35, 15.36}
$$

### Complexity

- **Time**: $O(q^2 W)$ per step (very high for large $q$)
- **Memory**: $O(q W)$
- **Pros**: Fully online, causal; **Cons**: Prohibitively expensive for large networks

![Figure 15.10 — Fully connected recurrent network for RTRL formulation](images/fig-15-10.png)

*Figure 15.10 — Fully connected recurrent network for formulation of the RTRL algorithm.*

**Table 15.1 — Summary of the RTRL Algorithm**

| Step | Operation |
|------|-----------|
| 1 | Initialize $\mathbf{w}(0)$, $\mathbf{U}_{j,0} = \mathbf{0}$ |
| 2 | For $n = 0, 1, \dots$: present $\mathbf{u}(n)$ |
| 3 | Compute state $\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n))$ |
| 4 | Update sensitivity matrices $\mathbf{U}_{j,n+1}$ via Eq. (15.48) |
| 5 | Compute error $\mathbf{e}(n) = \mathbf{d}(n) - \mathbf{y}(n)$ |
| 6 | Compute gradient $\partial \mathcal{E}/\partial \mathbf{w}$ via Eq. (15.36) |
| 7 | Update weights: $\mathbf{w} \leftarrow \mathbf{w} - \eta \partial \mathcal{E}/\partial \mathbf{w}$ |

*(Haykin, pp. 813–816)*

---

## 15.9 Vanishing Gradients in Recurrent Networks

### Problem

Gradients propagated through time **decay exponentially** (or explode):
$$
\frac{\partial \mathbf{x}(n)}{\partial \mathbf{x}(n-k)} = \prod_{i=1}^k \varphi'(\mathbf{v}(n-i)) \mathbf{W}_a^T
$$

For sigmoid/tanh, $\varphi'(v) \le 1$ (max 0.25 for logistic, 1 for tanh at origin).
- If $\|\mathbf{W}_a\| < 1$, gradients **vanish** $\to$ long-term dependencies lost
- If $\|\mathbf{W}_a\| > 1$, gradients **explode** $\to$ instability

![Figure 15.12 — Illustration of vanishing-gradient problem](images/fig-15-12.png)

*Figure 15.12 — Illustration of vanishing-gradient problem: (a) State in basin of attraction but outside region of attraction of learning; (b) Gradient flow in recurrent network.*

### Mitigation Strategies

1. **Gradient clipping**: Cap gradient norm at threshold
2. **Proper initialization**: Orthogonal initialization, spectral radius $\rho(\mathbf{W}_a) \approx 1$
3. **Gated architectures**: LSTM, GRU (not in Haykin Ch. 15)
4. **Echo State Networks (ESN)**: Fix recurrent weights, train only output
5. **BPTT with truncation**: Limit back-propagation horizon

*(Haykin, pp. 819–822)*

---

## 15.10 Supervised Training Framework Using Non-State Estimators

### EKF-Based Training

Treat weight vector $\mathbf{w}$ as **state** in an extended Kalman filter.

### State-Space Model for EKF

**State (weights):**
$$
\mathbf{w}(n+1) = \mathbf{w}(n) + \boldsymbol{\xi}(n) \tag{15.55}
$$
**Measurement (output):**
$$
\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n), \mathbf{w}(n)) \tag{15.56}
$$

### EKF Algorithm

1. **Predict:**
   $$
   \hat{\mathbf{w}}(n|n-1) = \hat{\mathbf{w}}(n-1|n-1)
   $$
   $$
   \mathbf{P}(n|n-1) = \mathbf{P}(n-1|n-1) + \mathbf{Q}
   $$
2. **Linearize:** Compute Jacobians $\mathbf{F}(n) = \partial \mathbf{h}/\partial \mathbf{w}$, $\mathbf{H}(n) = \partial \mathbf{h}/\partial \mathbf{x}$
3. **Update:**
   $$
   \mathbf{K}(n) = \mathbf{P}(n|n-1) \mathbf{H}^T(n) [\mathbf{H}(n) \mathbf{P}(n|n-1) \mathbf{H}^T(n) + \mathbf{R}]^{-1}
   $$
   $$
   \hat{\mathbf{w}}(n|n) = \hat{\mathbf{w}}(n|n-1) + \mathbf{K}(n) [\mathbf{d}(n) - \mathbf{y}(n)]
   $$
   $$
   \mathbf{P}(n|n) = [\mathbf{I} - \mathbf{K}(n) \mathbf{H}(n)] \mathbf{P}(n|n-1)
   $$

### Block-Diagonal Approximation (DEKF)

Decouple neurons to reduce complexity from $O(W^2)$ to $O(W)$:
$$
\mathbf{P} \approx \text{block-diag}(\mathbf{P}_1, \dots, \mathbf{P}_q) \tag{15.56}
$$

![Figure 15.13 — Nonlinear state-space model](images/fig-15-13.png)

*Figure 15.13 — Nonlinear state-space model depicting underlying dynamics of a recurrent network under supervised training.*

![Figure 15.14 — Closed-loop feedback system: RMLP + EKF](images/fig-15-14.png)

*Figure 15.14 — Closed-loop feedback system embodying the RMLP and the EKF: (a) The RMLP with weight vector $\mathbf{w}$. (b) The EKF estimator.*

![Figure 15.15 — Block-diagonal representation of filtering-error covariance](images/fig-15-15.png)

*Figure 15.15 — Block-diagonal representation of the filtering-error covariance matrix for the decoupled Kalman filter.*

**Table 15.2 — Summary of the EKF Algorithm for Supervised Training of the RMLP**

| Step | Operation |
|------|-----------|
| 1 | Initialize $\hat{\mathbf{w}}(0)$, $\mathbf{P}(0)$, $\mathbf{Q}$, $\mathbf{R}$ |
| 2 | For each time step: propagate state through RMLP |
| 3 | Compute Jacobians $\mathbf{F}(n)$, $\mathbf{H}(n)$ |
| 4 | EKF predict step |
| 5 | EKF update step with measurement $\mathbf{d}(n)$ |
| 6 | Repeat |

*(Haykin, pp. 823–830)*

---

## 15.11 Computer Experiment: Dynamic Reconstruction

### Task

Reconstruct the dynamics of a **chaotic time series** (Mackey-Glass equation) using an RMLP trained with DEKF.

### Setup

- RMLP: 2 inputs, 10 hidden neurons, 1 output
- Training: 500 samples, DEKF with block-diagonal covariance
- Testing: Autonomous prediction (free-running)

### Results (Fig. 15.16)

- DEKF achieves **fast convergence** (fewer epochs than BPTT/RTRL)
- **Accurate prediction** for several steps ahead
- **Robust** to initial weight conditions

![Figure 15.16 — Ensemble-averaged cumulative absolute error curves](images/fig-15-16.png)

*Figure 15.16 — Ensemble-averaged cumulative absolute error curves during the autonomous prediction phase of dynamic reconstruction.*

*(Haykin, pp. 830–832)*

---

## 15.12 Adaptivity Considerations

### Adaptive Critic for Recurrent Networks

Use **reinforcement learning** ideas:
- **Critic network** estimates value function $J(\mathbf{x})$
- **Actor (RNN)** learns control policy
- **Temporal difference (TD) error** drives learning

![Figure 15.17 — Adaptive critic for control of recurrent node activities](images/fig-15-17.png)

*Figure 15.17 — Block diagram illustrating the use of an adaptive critic for the control of recurrent node activities $v_n$.*

### Tracking Nonstationary Dynamics

- **Forgetting factor** in EKF covariance: $\mathbf{P}(n|n-1) = \mathbf{P}(n-1|n-1)/\lambda + \mathbf{Q}$
- **Adaptive learning rate** based on prediction error
- **Structural adaptation**: Add/remove neurons based on significance

*(Haykin, pp. 832–834)*

---

## 15.13 Case Study: Model Reference Applied to Neurocontrol

### Model-Reference Adaptive Control (MRAC)

- **Reference model**: Desired closed-loop dynamics
- **Neurocontroller (RNN)**: Learns inverse dynamics of plant
- **Error**: $\mathbf{e}(n) = \mathbf{y}_{\text{ref}}(n) - \mathbf{y}_{\text{plant}}(n)$
- **Adaptation**: Minimize $\|\mathbf{e}(n)\|^2$ via EKF or BPTT

![Figure 15.18 — Model-reference adaptive control system](images/fig-15-18.png)

*Figure 15.18 — Model-reference adaptive control system; feedback loop in red.*

### Results

- Neurocontroller learns **inverse dynamics** of nonlinear plant
- **Stable closed-loop** performance
- **Generalization** to unseen operating conditions

*(Haykin, pp. 834–836)*

---

## 15.14 Summary and Discussion

### Key Takeaways

| Topic | Key Points |
|-------|------------|
| **Architectures** | NARX, SRN, RMLP, second-order, fully connected |
| **Approximation** | Universal for fading-memory systems |
| **Control/Observability** | Linearized rank conditions; nonlinear via inverse function theorem |
| **Computational power** | Turing-complete with rational weights |
| **BPTT** | Unfold in time; epochwise or truncated; ordered derivatives |
| **RTRL** | Forward-mode sensitivity; $O(q^2 W)$ complexity |
| **Vanishing gradients** | Exponential decay through time; mitigated by gating/clipping |
| **EKF training** | Treat weights as state; DEKF for efficiency |
| **Neurocontrol** | MRAC with RNN inverse model |

### Open Challenges

- **Scalability**: BPTT/RTRL/EKF expensive for large $q$
- **Long-term dependencies**: Vanishing gradients limit memory
- **Non-convex optimization**: Many local minima
- **Real-time adaptation**: Computational budget constraints

*(Haykin, pp. 836–846)*

---

## Key Equations Summary

| Topic | Equation |
|-------|----------|
| NARX model | $\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n))$ \tag{15.10} |
| State-space | $\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n))$ \tag{15.1} |
| Linearized | $\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x}(n) + \mathbf{a}_2 \mathbf{u}(n)$ \tag{15.19} |
| Controllability | $\mathcal{M}_c = [\mathbf{A}_1^{q-1}\mathbf{a}_2, \dots, \mathbf{a}_2]$ \tag{15.23} |
| Observability | $\mathcal{M}_o = [\mathbf{W}_c, \mathbf{W}_c\mathbf{A}_1, \dots]^T$ \tag{15.28} |
| BPTT gradient | $\partial \mathcal{E}/\partial w = \sum_n \sum_l \partial \mathcal{E}(n)/\partial v_l \cdot \varphi'(v_l) y_{l-1}$ \tag{15.36, 15.39} |
| Ordered derivatives | $\partial \mathbf{y}(n)/\partial \mathbf{w} = \partial \mathbf{y}/\partial \mathbf{v} (\partial \mathbf{v}/\partial \mathbf{w} + \partial \mathbf{v}/\partial \mathbf{x} \cdot \partial \mathbf{x}/\partial \mathbf{w})$ \tag{15.41} |
| RTRL sensitivity | $\mathbf{U}_{j,n+1} = \varphi'_j(n) [\mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}}]$ \tag{15.48} |
| EKF weight update | $\hat{\mathbf{w}} \leftarrow \hat{\mathbf{w}} + \mathbf{K} (\mathbf{d} - \mathbf{y})$ |
| EKF covariance | $\mathbf{P} \leftarrow (\mathbf{I} - \mathbf{K}\mathbf{H}) \mathbf{P}$ |

---

## Figures to Know

| Figure | Content |
|--------|---------|
| 15.1 | NARX model |
| 15.2 | State-space model |
| 15.3 | SRN (Elman network) |
| 15.4 | RMLP |
| 15.5 | Second-order RNN |
| 15.6 | Fully connected RNN |
| 15.7 | Turing machine |
| 15.8 | Theorems I & II (controllability/observability) |
| 15.9 | Two-neuron RNN unfolded |
| 15.10 | RTRL network formulation |
| 15.11 | Sensitivity graph |
| 15.12 | Vanishing gradient illustration |
| 15.13 | Nonlinear state-space for EKF |
| 15.14 | Closed-loop RMLP + EKF |
| 15.15 | Block-diagonal covariance |
| 15.16 | Dynamic reconstruction error curves |
| 15.17 | Adaptive critic block diagram |
| 15.18 | Model-reference neurocontrol |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 15.1 | RTRL algorithm summary |
| 15.2 | EKF algorithm summary for RMLP training |

---

## Syllabus Checklist

| Syllabus topic | Section | Key equations/figures |
|---|---|---|
| Introduction | 15.1 | — |
| Recurrent Network Architectures | 15.2 | Eqs. (15.1)–(15.14); Figs. 15.1–15.6 |
| Universal Approximation Theorem | 15.3 | Theorem statement |
| Controllability and Observability | 15.4 | Eqs. (15.19)–(15.28); Fig. 15.8 |
| Computational Power | 15.5 | Turing machine equivalence; Fig. 15.7 |
| Learning Algorithms | 15.6 | Overview of BPTT, RTRL, EKF |
| Back Propagation Through Time | 15.7 | Eqs. (15.34)–(15.41); Fig. 15.9, 15.11 |
| Real-Time Recurrent Learning | 15.8 | Eqs. (15.48), (15.35); Table 15.1 |
| Vanishing Gradients | 15.9 | Gradient decay analysis; Fig. 15.12 |
| Supervised Training (EKF) | 15.10 | EKF equations; Figs. 15.13–15.15; Table 15.2 |
| Computer Experiment | 15.11 | Fig. 15.16 |
| Adaptivity Considerations | 15.12 | Fig. 15.17 |
| Case Study: Neurocontrol | 15.13 | Fig. 15.18 |