# Unit 1 — Introduction to Neural Networks (Exam-Focused)

**Source:** Haykin, Introduction, pp. 1–46

---

## 1. Basics of Neural Networks and Human Brain

**Key facts for exam:**
- Neuron: basic unit; ~10¹¹ neurons, ~10¹⁵ synapses in brain
- Synapse = adjustable weight (learning = weight adjustment)
- Neural networks: adaptive, fault-tolerant, parallel, nonlinear

---

## 2. Models of a Neuron

### McCulloch-Pitts (1943)
$$y = \begin{cases} 1 & \sum w_i x_i \ge \theta \\ 0 & \text{otherwise} \end{cases}$$
- Binary inputs/weights, fixed threshold, **no learning**

### Perceptron (Rosenblatt, 1958)
$$y = \text{sign}(\mathbf{w}^T\mathbf{x} + b)$$
- **Learning rule:** $\Delta w_i = \eta (d - y) x_i$
- $d \in \{-1,+1\}$ target, $\eta$ = learning rate

### ADALINE (Widrow & Hoff, 1960)
$$y = \mathbf{w}^T\mathbf{x} + b \quad \text{(linear during training)}$$
- **LMS rule:** $\Delta w_i = \eta (d - y) x_i$ (minimizes MSE)
- Output quantized for decision

### General Neuron Model (Fig. 1)
- Inputs: $x_1,\dots,x_m$
- Weights: $w_{k1},\dots,w_{km}$, bias $b_k$
- Induced local field: $v_k = \sum w_{ki}x_i + b_k$
- Activation: $y_k = \varphi(v_k)$

### Activation Functions (Fig. 2) — Know these
| Function | Formula | Range | Derivative |
|----------|---------|-------|------------|
| Threshold | $\text{sign}(v)$ | $\{-1,+1\}$ | 0 a.e. |
| Logistic | $\frac{1}{1+e^{-av}}$ | $(0,1)$ | $a y(1-y)$ |
| Tanh | $\tanh(v)$ | $(-1,1)$ | $1-y^2$ |

**Exam tip:** Tanh preferred (zero-centered); logistic outputs $[0,1]$ cause bias in deeper layers.

---

## 3. Neural Network as Directed Graphs

- **Nodes** = neurons; **Edges** = weights
- **Source nodes** = input layer (no computation)
- **Feedforward** = DAG (no cycles); **Recurrent** = cycles
- **Layered** = partitioned into input/hidden/output

---

## 4. Feedback

| Type | Description | Example |
|------|-------------|---------|
| Self-feedback | Output → own input | IIR filter |
| Lateral | Same layer connections | SOM, competitive |
| Backward | Output → hidden | Back-prop, RNN |

**Stability:** Lyapunov energy function $E(\mathbf{x})$ decreases over time.

---

## 5. Network Architectures

| Architecture | Key Feature | Use |
|--------------|-------------|-----|
| Single-layer | Perceptron, ADALINE | Linear problems |
| MLP | Hidden layers + nonlinearity | Universal approximation |
| Recurrent | Feedback loops | Sequences, memory |
| RBF | Gaussian hidden units | Fast hybrid training |
| SOM | Competitive unsupervised | Topological mapping |
| CNN | Local receptive fields + weight sharing | Images |

---

## 6. Knowledge Representation

| | Distributed | Local |
|--|-------------|-------|
| Encoding | Pattern across neurons | Single neuron = concept |
| Robustness | High (graceful degradation) | Low |
| Capacity | Exponential | Linear |
| In NN | MLP hidden layer | "Grandmother cell" |

**Exam:** Knowledge is **implicit in weights**, not explicit rules.

---

## 7. Learning Processes

### Three Paradigms
| Paradigm | Signal | Objective |
|----------|--------|-----------|
| Supervised | Desired $d$ | Min error $d-y$ |
| Unsupervised | None | Find structure |
| Reinforcement | Scalar reward $r$ | Max cumulative reward |

### Learning Rules (Memorize These)
| Rule | Formula | Type |
|------|---------|------|
| **Hebbian** | $\Delta w_{ij} = \eta y_i y_j$ | Unsupervised (correlation) |
| **Perceptron** | $\Delta w_i = \eta (d - y) x_i$ | Supervised (error-correction) |
| **LMS** | $\Delta w_i = \eta (d - y) x_i$ | Supervised (MSE, linear $y$) |
| **Back-prop** | $\Delta w_{ji} = \eta \delta_j y_i$ | Supervised (gradient) |
| **Competitive** | Winner-take-all | Unsupervised (clustering) |

### Batch vs On-line
- **Batch:** Update after epoch → accurate gradient
- **On-line:** Update per pattern → noisy gradient, escapes local minima

---

## 8. Learning Tasks

| Task | Architecture |
|------|--------------|
| Pattern Classification | MLP, RBF |
| Function Approximation | MLP, RBF |
| Prediction/Forecasting | RNN, TDNN |
| Pattern Association | Hopfield, BAM |
| Clustering/Vector Quantization | SOM, k-means |
| Dimensionality Reduction | Autoencoder, PCA, SOM |
| Control/Neurocontrol | Recurrent, MLP |

---

## Summary: Exam Equations

| Topic | Key Equation |
|-------|--------------|
| Perceptron | $y = \text{sign}(\mathbf{w}^T\mathbf{x} + b)$, $\Delta w = \eta(d-y)x$ |
| ADALINE/LMS | $y = \mathbf{w}^T\mathbf{x} + b$, $\Delta w = \eta e x$ |
| Hebbian | $\Delta w_{ij} = \eta y_i y_j$ |
| General neuron | $v = \sum w_i x_i + b$, $y = \varphi(v)$ |

---

## Figures to Know (Haykin)

| Fig | Content |
|-----|---------|
| 1 | General neuron model (inputs → weights → Σ → φ → output) |
| 2 | Activation functions (threshold, sigmoid, tanh) |
| 5 | ADALINE signal-flow graph |
| 1.1 | Perceptron signal-flow |
| 1.4 | Decision boundary geometry |
| Directed graphs | Feedforward vs recurrent vs lattice |