# Unit 8 — Dynamic Driven Recurrent Networks (Exam-Focused)

**Source:** Haykin, Ch. 15, pp. 790–846

---

## 1. Introduction

**Recurrent Neural Networks (RNNs)** have **feedback connections** giving them **dynamic memory**.
- Internal state $\mathbf{x}(n)$ evolves over time
- Model temporal sequences, dynamical systems
- Universal approximators for fading-memory systems

---

## 2. Recurrent Network Architectures

### NARX Model (Eqs. 15.10–15.11)
$$\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x}(n) + \mathbf{W}_b \mathbf{u}(n))$$
$$\mathbf{y}(n) = \mathbf{W}_c \mathbf{x}(n)$$

### State-Space Model (Eqs. 15.1–15.2)
$$\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}(n), \mathbf{u}(n))$$
$$\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n))$$

### Key Architectures (Figs. 15.1–15.6)
| Architecture | Key Feature |
|--------------|-------------|
| **NARX** | Exogenous inputs + autoregressive state |
| **SRN (Elman)** | Context units = copy of prev hidden state |
| **RMLP** | Multiple hidden layers + feedback |
| **Second-order** | Pairwise products of inputs |
| **Fully connected** | Every neuron → every neuron |

### Activation Functions
- $\tanh$: $\varphi(v) = \tanh(v)$ \tag{15.13}
- Logistic: $\varphi(v) = 1/(1+e^{-v})$ \tag{15.14}

---

## 3. Universal Approximation Theorem

RNN with sigmoid activation can approximate **any fading-memory dynamical system** to arbitrary accuracy given sufficient hidden neurons and time steps.

---

## 4. Controllability & Observability

### Linearized System (Eqs. 15.19–15.20)
$$\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x}(n) + \mathbf{a}_2 \mathbf{u}(n)$$
$$\mathbf{y}(n) = \mathbf{W}_c^T \mathbf{x}(n)$$
$\mathbf{A}_1 = \varphi'(\mathbf{0}) \mathbf{W}_a$, $\mathbf{a}_2 = \varphi'(\mathbf{0}) \mathbf{W}_b$

### Controllability (Eq. 15.23)
$$\mathcal{M}_c = [\mathbf{A}_1^{q-1}\mathbf{a}_2, \dots, \mathbf{A}_1\mathbf{a}_2, \mathbf{a}_2]$$
Rank $= q$ $\to$ controllable.

**Nonlinear (Theorem I):** Jacobian of $G(\mathbf{x}_n, \mathbf{u}_{q,n}) = (\mathbf{x}_n, \mathbf{x}_{n+q})$ full rank at $(0,0)$ \tag{15.26}.

### Observability (Eq. 15.28)
$$\mathcal{M}_o = [\mathbf{W}_c, \mathbf{W}_c\mathbf{A}_1, \dots, \mathbf{W}_c(\mathbf{A}_1)^{q-1}]^T$$
Rank $= q$ $\to$ observable.

**Nonlinear (Theorem II):** Mapping $H(\mathbf{u}_{q-1,n}, \mathbf{x}_n) = (\mathbf{u}_{q-1,n}, \mathbf{y}_{q,n})$ has full-rank Jacobian \tag{15.32}.

### Turing Machine (Fig. 15.7)
RNN with rational weights $\equiv$ Turing machine (Siegelmann & Sontag).

---

## 5. Computational Power

- Universal approximation for fading-memory systems
- Turing-complete with rational weights
- $q$ neurons $\to$ $2^q$ regions (piecewise-linear activation)
- Chaos, limit cycles, strange attractors possible

---

## 6. Learning Algorithms Overview

**Objective:** Minimize $\mathcal{E}_{\text{total}} = \frac{1}{2}\sum_{n=n_0}^{n_1} \|\mathbf{e}(n)\|^2$ \tag{15.34}

Three main algorithms:
1. **BPTT** — Unfold in time, back-prop
2. **RTRL** — Forward-mode sensitivity
3. **EKF** — Treat weights as state

---

## 7. Back-Propagation Through Time (BPTT)

### Epochwise BPTT
$$\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \frac{\partial \mathcal{E}(n)}{\partial w_{ji}}$$
$$\frac{\partial \mathcal{E}(n)}{\partial w_{ji}} = \sum_{l=n_0}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}} \varphi'(v_{j,l}) y_{i,l-1} \tag{15.36}$$

### Truncated BPTT($h$)
Limit back-prop to $h$ steps:
$$
\Delta w_{ji} = -\eta \sum_{n=n_0}^{n_1} \sum_{l=\max(n_0, n-h)}^{n} \frac{\partial \mathcal{E}(n)}{\partial v_{j,l}} \varphi'(v_{j,l}) y_{i,l-1} \tag{15.39}
$$

### Ordered Derivatives (Williams & Peng)
Forward-mode recursive gradient:
$$\frac{\partial \mathbf{y}(n)}{\partial \mathbf{w}} = \frac{\partial \mathbf{y}}{\partial \mathbf{v}} \left( \frac{\partial \mathbf{v}}{\partial \mathbf{w}} + \frac{\partial \mathbf{v}}{\partial \mathbf{x}} \frac{\partial \mathbf{x}}{\partial \mathbf{w}} \right) \tag{15.41}$$

---

## 8. Real-Time Recurrent Learning (RTRL)

### Sensitivity Matrix
$$\mathbf{U}_{j,n} = \frac{\partial \mathbf{x}_j(n)}{\partial \mathbf{w}}$$

### Recursive Update (Eq. 15.48)
$$\mathbf{U}_{j,n+1} = \varphi'_j(n) [\mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}}]$$

### Gradient
$$\frac{\partial \mathcal{E}(n)}{\partial \mathbf{w}} = -\sum_{j=1}^q e_j(n) \varphi'_j(n) \mathbf{U}_{j,n}$$

**Complexity:** $O(q^2 W)$ per step — high for large $q$.

**Table 15.1** summarizes RTRL algorithm.

---

## 9. Vanishing Gradients

### Problem
$$\frac{\partial \mathbf{x}(n)}{\partial \mathbf{x}(n-k)} = \prod_{i=1}^k \varphi'(\mathbf{v}(n-i)) \mathbf{W}_a^T$$
- If $\|\mathbf{W}_a\| < 1$ $\to$ **vanish**
- If $\|\mathbf{W}_a\| > 1$ $\to$ **explode**

### Mitigation
1. Gradient clipping
2. Orthogonal initialization, $\rho(\mathbf{W}_a) \approx 1$
3. Gated architectures (LSTM, GRU)
4. Echo State Networks (fixed recurrent weights)
5. Truncated BPTT

---

## 10. EKF-Based Supervised Training

### State-Space for EKF
**State (weights):** $\mathbf{w}(n+1) = \mathbf{w}(n) + \boldsymbol{\xi}(n)$ \tag{15.55}
**Measurement:** $\mathbf{y}(n) = \mathbf{h}(\mathbf{x}(n), \mathbf{w}(n))$ \tag{15.56}

### EKF Update
$$\mathbf{K}(n) = \mathbf{P}(n|n-1)\mathbf{H}^T(n)[\mathbf{H}(n)\mathbf{P}(n|n-1)\mathbf{H}^T(n) + \mathbf{R}]^{-1}$$
$$\hat{\mathbf{w}}(n|n) = \hat{\mathbf{w}}(n|n-1) + \mathbf{K}(n)[\mathbf{d}(n) - \mathbf{y}(n)]$$
$$\mathbf{P}(n|n) = [\mathbf{I} - \mathbf{K}(n)\mathbf{H}(n)]\mathbf{P}(n|n-1)$$

### DEKF (Block-Diagonal)
Decouple neurons: $\mathbf{P} \approx \text{block-diag}(\mathbf{P}_1, \dots, \mathbf{P}_q)$ \tag{15.56}
Reduces complexity from $O(W^2)$ to $O(W)$.

**Table 15.2** summarizes EKF algorithm.

---

## 11. Computer Experiment: Dynamic Reconstruction

**Task:** Mackey-Glass chaotic time series prediction
- RMLP: 2 inputs, 10 hidden, 1 output
- DEKF training
- **Result:** Fast convergence, accurate multi-step prediction (Fig. 15.16)

---

## 12. Adaptivity & Neurocontrol

### Adaptive Critic (Fig. 15.17)
- Critic estimates value function
- Actor (RNN) learns policy
- TD error drives learning

### Model-Reference Adaptive Control (Fig. 15.18)
- Reference model = desired dynamics
- Neurocontroller learns plant inverse
- MRAC with RNN inverse model

---

## Exam Equations Summary

| Topic | Equation |
|-------|----------|
| NARX | $\mathbf{x}(n+1) = \varphi(\mathbf{W}_a \mathbf{x} + \mathbf{W}_b \mathbf{u})$ \tag{15.10} |
| State-space | $\mathbf{x}(n+1) = \mathbf{f}(\mathbf{x}, \mathbf{u})$ \tag{15.1} |
| Linearized | $\mathbf{x}(n+1) = \mathbf{A}_1 \mathbf{x} + \mathbf{a}_2 \mathbf{u}$ \tag{15.19} |
| Controllability | $\mathcal{M}_c = [\mathbf{A}_1^{q-1}\mathbf{a}_2, \dots, \mathbf{a}_2]$ \tag{15.23} |
| Observability | $\mathcal{M}_o = [\mathbf{W}_c, \mathbf{W}_c\mathbf{A}_1, \dots]^T$ \tag{15.28} |
| BPTT gradient | $\partial \mathcal{E}/\partial w = \sum_n \sum_l \partial \mathcal{E}/\partial v_l \cdot \varphi'(v_l) y_{l-1}$ \tag{15.36, 15.39} |
| Ordered derivs | $\partial \mathbf{y}/\partial \mathbf{w} = \partial \mathbf{y}/\partial \mathbf{v} (\partial \mathbf{v}/\partial \mathbf{w} + \partial \mathbf{v}/\partial \mathbf{x} \cdot \partial \mathbf{x}/\partial \mathbf{w})$ \tag{15.41} |
| RTRL sensitivity | $\mathbf{U}_{j,n+1} = \varphi'_j(n) [\mathbf{W}_a \mathbf{U}_{j,n} + \mathbf{U}_{j,n}^{\text{input}}]$ \tag{15.48} |
| EKF update | $\hat{\mathbf{w}} \leftarrow \hat{\mathbf{w}} + \mathbf{K}(\mathbf{d} - \mathbf{y})$ |
| EKF covariance | $\mathbf{P} \leftarrow (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}$ |

---

## Figures to Know

| Fig | Content |
|-----|---------|
| 15.1 | NARX model |
| 15.2 | State-space model |
| 15.3 | SRN (Elman) |
| 15.4 | RMLP |
| 15.5 | Second-order RNN |
| 15.6 | Fully connected RNN |
| 15.7 | Turing machine |
| 15.8 | Theorems I & II |
| 15.9 | BPTT unfolding (a) arch, (b) signal-flow |
| 15.10 | RTRL network |
| 15.11 | Sensitivity graph |
| 15.12 | Vanishing gradient |
| 15.13 | Nonlinear state-space (EKF) |
| 15.14 | Closed-loop RMLP + EKF |
| 15.15 | Block-diagonal covariance |
| 15.16 | Dynamic reconstruction error |
| 15.17 | Adaptive critic |
| 15.18 | Model-reference neurocontrol |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 15.1 | RTRL algorithm summary |
| 15.2 | EKF algorithm summary for RMLP |