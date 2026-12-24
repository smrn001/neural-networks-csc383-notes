# Unit 7 — Self-Organizing Maps

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 6
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 9, pp. 425–474
**Numbering:** section, equation, figure, and table numbers below are the book's own (Chapter 9).

> [!info] Syllabus topics for this unit
> Introduction · Two Basic Feature-Mapping Models · Self-Organizing Map · Properties of the Feature Map · Contextual Maps · Hierarchical Vector Quantization · Kernel Self-Organizing Map · Relationship between Kernel SOM and Kullback-Leibler Divergence.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $\mathbf{x}$ | input vector, dimension $m_0$ |
| $\mathbf{w}_j$ | synaptic weight vector of neuron $j$, dimension $m_0$ |
| $i(\mathbf{x})$ | index of winning (best-matching) neuron for input $\mathbf{x}$ |
| $h_{j,i}$ | neighborhood function centered on winning neuron $i$ |
| $\eta(n)$ | learning-rate parameter at iteration $n$ |
| $\sigma(n)$ | width of neighborhood function at iteration $n$ |
| $\mathcal{L}$ | lattice of neurons (1D or 2D) |
| $d(\mathbf{x}, \mathbf{w}_j)$ | distance (usually Euclidean) between $\mathbf{x}$ and $\mathbf{w}_j$ |
| $\mathcal{D}$ | average distortion measure |
| $\mathbf{c}$ | codebook vector (decoder output) |
| $\hat{p}_{\mathbf{X}}(\mathbf{x})$ | estimated probability density of input |
| $k(\mathbf{x}, \mathbf{w}_i, \sigma_i)$ | kernel function for kernel SOM |
| $H(Y_i)$ | differential entropy of output $Y_i$ |
| $I(\mathbf{X}; Y_i)$ | mutual information between input and output |

---

## 9.1 Introduction

**Self-organizing maps (SOMs)**, also known as **Kohonen maps**, are a class of unsupervised neural networks that perform **vector quantization** and **topology preservation**. They map high-dimensional input data onto a low-dimensional (typically 1D or 2D) lattice of neurons while preserving the topological structure of the input space.

Key properties:
- **Unsupervised learning**: No target outputs provided.
- **Competitive learning**: Neurons compete to respond to input.
- **Cooperation**: Winning neuron excites its neighbors via neighborhood function.
- **Adaptation**: Winning neuron and neighbors update weights toward input.
- **Topology preservation**: Similar inputs map to nearby neurons on the lattice.

Applications: Data visualization, clustering, dimensionality reduction, feature extraction, semantic mapping.

*(Haykin, pp. 425–426)*

---

## 9.2 Two Basic Feature-Mapping Models

### 1. Self-Organizing Feature Map (Willshaw & von der Malsburg, 1976)

A 2D lattice of neurons with lateral connections (excitatory short-range, inhibitory long-range). Input patterns activate a "bubble" of activity that moves across the lattice. The final activity pattern represents the feature map.

### 2. Kohonen's Self-Organizing Map (1982)

Simplifies the Willshaw-von der Malsburg model by:
- Using a **neighborhood function** $h_{j,i}$ instead of explicit lateral connections.
- Updating weights of winning neuron and its neighbors directly.
- Two-phase learning: **ordering** (large neighborhood) → **convergence** (small neighborhood).

![Figure 9.1 — Two self-organized feature maps](images/fig-9-1.png)

*Figure 9.1 — Two self-organized feature maps (schematic).*

### Kohonen's SOM Algorithm (Core)

For each input $\mathbf{x}(n)$:
1. **Competition**: Find winning neuron $i(\mathbf{x})$ with minimum distance:
   $$
   i(\mathbf{x}) = \arg\min_j \|\mathbf{x} - \mathbf{w}_j\| \tag{9.3}
   $$
2. **Cooperation**: Neighborhood function $h_{j,i}$ (e.g., Gaussian):
   $$
   h_{j,i}(\mathbf{x}) = \exp\left(-\frac{d_{j,i}^2}{2\sigma^2}\right) \tag{9.11}
   $$
   where $d_{j,i}$ is lattice distance between neurons $j$ and $i$.
3. **Adaptation**: Update weights of all neurons:
   $$
   \Delta \mathbf{w}_j = \eta h_{j,i(\mathbf{x})} (\mathbf{x} - \mathbf{w}_j) \tag{9.13}
   $$
   Explicitly:
   $$
   \mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n) (\mathbf{x}(n) - \mathbf{w}_j(n)) \tag{9.13}
   $$

### Learning Parameters

- **Learning rate** $\eta(n)$: Decays exponentially.
  $$
  \eta(n) = \eta_0 \exp(-n/\tau_\eta) \tag{9.6, 9.14}
  $$
- **Neighborhood width** $\sigma(n)$: Decays exponentially.
  $$
  \sigma(n) = \sigma_0 \exp(-n/\tau_\sigma) \tag{9.14}
  $$
- Two phases:
  - **Ordering phase** (first ~1000 iterations): Large $\sigma$, high $\eta$ — global ordering.
  - **Convergence phase**: Small $\sigma$, low $\eta$ — fine-tuning.

![Figure 9.2 — Two-dimensional lattice of neurons](images/fig-9-2.png)

*Figure 9.2 — Two-dimensional lattice of neurons, illustrated for a three-dimensional input and four-by-four dimensional output.*

![Figure 9.3 — Gaussian neighborhood function](images/fig-9-3.png)

*Figure 9.3 — Gaussian neighborhood function $h_{j,i}$.*

*(Haykin, pp. 426–432)*

---

## 9.3 Self-Organizing Map

### Detailed Algorithm

1. **Initialize** weights $\mathbf{w}_j(0)$ randomly (small values).
2. **For each epoch** (iterate through training samples):
   - Present input $\mathbf{x}(n)$.
   - Find winner: $i(\mathbf{x}) = \arg\min_j \|\mathbf{x}(n) - \mathbf{w}_j(n)\|$.
   - Update all neurons:
     $$
     \mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n) (\mathbf{x}(n) - \mathbf{w}_j(n))
     $$
   - Decay $\eta(n)$ and $\sigma(n)$ per schedule.
3. **Stop** after fixed iterations or convergence.

### Batch SOM Variant

Instead of online update, accumulate updates per epoch:
$$
\mathbf{w}_j^{\text{new}} = \frac{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))} \mathbf{x}(n)}{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))}} \tag{9.23}
$$
Faster convergence, no learning-rate schedule needed.

![Figure 9.4 — Relationship between feature map and weight vector of winning neuron](images/fig-9-4.png)

*Figure 9.4 — Illustration of the relationship between feature map $\mathcal{L}$ and weight vector $\mathbf{w}_i$ of winning neuron $i$.*

![Figure 9.5 — Encoder–decoder model for Property 1](images/fig-9-5.png)

*Figure 9.5 — Encoder–decoder model for describing Property 1 of the SOM model.*

*(Haykin, pp. 429–437)*

---

## 9.4 Properties of the Feature Map

Four fundamental properties (Kohonen, 1982; Ritter & Schulten, 1986):

### Property 1: Approximation of Input Space (Density Matching)
The feature map $\mathcal{L}$ approximates the input probability density $p_{\mathbf{X}}(\mathbf{x})$.
- Neurons distribute themselves to match input density.
- Regions with high $p_{\mathbf{X}}(\mathbf{x})$ get more neurons.
- **Encoder–decoder view** (Fig. 9.5): SOM = encoder $\mathbf{x} \to i(\mathbf{x})$ + decoder $i \to \mathbf{w}_i$.

### Property 2: Topology Preservation (Topological Ordering)
The mapping $\mathbf{x} \to i(\mathbf{x})$ is **continuous**.
- Similar inputs $\to$ nearby neurons on lattice.
- **Topological defect**: If mapping folds, topology violated.

### Property 3: Feature Selection
SOM selects most significant features for mapping (like PCA but nonlinear).
- Sensitive to directions of high variance in input space.

### Property 4: Distortion Minimization
SOM minimizes average **quantization error** (distortion):
$$
\mathcal{D} = \int p_{\mathbf{X}}(\mathbf{x}) \min_j \|\mathbf{x} - \mathbf{w}_j\|^2 d\mathbf{x} \tag{9.16}
$$
For discrete lattice, this is **vector quantization**.

### Noisy Encoder–Decoder Model (Property 1 Derivation)

Additive noise model: $\mathbf{y} = \mathbf{x} + \boldsymbol{\varepsilon}$, $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$.
- Encoder: $\mathbf{x} \to i(\mathbf{x})$ (quantization).
- Decoder: $i \to \mathbf{c}(i) = \mathbf{w}_i$ (reconstruction).
- **Average distortion**:
  $$
  \mathcal{D}_1 = \mathbb{E}[\|\mathbf{x} - \mathbf{c}(i(\mathbf{x}+\boldsymbol{\varepsilon}))\|^2] \tag{9.19}
  $$
- Minimizing $\mathcal{D}_1$ yields SOM update (Eq. 9.13) — **stochastic gradient descent** on $\mathcal{D}_1$.

### Table 9.1 — Correspondence Between SOM and Noisy Encoder–Decoder

| SOM Element | Encoder–Decoder Counterpart |
|-------------|----------------------------|
| Input $\mathbf{x}$ | Source signal |
| Winning neuron $i(\mathbf{x})$ | Encoder output (quantized index) |
| Weight $\mathbf{w}_i$ | Decoder codebook vector $\mathbf{c}(i)$ |
| Neighborhood $h_{j,i}$ | Noise-induced cooperation |
| Update $\Delta \mathbf{w}_j$ | Gradient descent on distortion |

![Figure 9.6 — Noisy encoder–decoder model](images/fig-9-6.png)

*Figure 9.6 — Noisy encoder–decoder model.*

![Figure 9.7 — (a) Linear mapping distribution; (b) Nonlinear mapping distribution](images/fig-9-7.png)

*Figure 9.7 — (a) Two-dimensional distribution from linear input–output mapping. (b) Two-dimensional distribution from nonlinear input–output mapping.*

### Density Matching (Magnification Factor)

For a 1D lattice and scalar input:
$$
m(x) \propto p_X(x)^{1/3} \tag{9.27, 9.28, 9.29}
$$
where $m(x)$ = magnification factor (neurons per unit input space). In higher dimensions, $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$ for $d$-dimensional lattice.

### Batch SOM
$$
\mathbf{w}_j^{\text{new}} = \frac{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))} \mathbf{x}(n)}{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))}} \tag{9.23}
$$
Equivalent to **Lloyd's algorithm** for vector quantization with neighborhood smoothing.

![Figure 9.8 — 2D lattice evolution: (a) input data, (b) initial, (c) ordering phase end, (d) convergence phase end](images/fig-9-8.png)

*Figure 9.8 — (a) Distribution of input data. (b) Initial 2D lattice. (c) Lattice after ordering phase. (d) Lattice after convergence phase.*

![Figure 9.9 — 1D lattice evolution](images/fig-9-9.png)

*Figure 9.9 — (a) Distribution of 2D input data. (b) Initial 1D lattice. (c) End of ordering phase. (d) End of convergence phase.*

*(Haykin, pp. 437–443)*

---

## 9.5 Computer Experiments: Disentangling Lattice Dynamics

Two experiments on 2D lattice (24×24 neurons) with 2D input data.

### Experiment 1: Uniform Input Distribution
- Input: Uniform in $[0,1]^2$.
- Initial: Random weights.
- Result: Lattice evolves from random to ordered, matching input density (uniform).
- **Ordering phase**: Large $\sigma$ organizes global topology.
- **Convergence phase**: Small $\sigma$ fine-tunes.

### Experiment 2: Non-Uniform (Gaussian) Input
- Input: Gaussian distribution.
- Result: Lattice contracts toward high-density region (center).
- Magnification factor $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/3}$ observed.

![Figure 9.15 — Evolution of 24×24 lattice over time](images/fig-9-15.png)

*Figure 9.15 — Evolution of a 24-by-24 lattice over time. Left: kernel weights. Right: kernel widths. Uniform input distribution. Time = iteration number.*

*(Haykin, pp. 445–448)*

---

## 9.6 Contextual Maps

### Concept
Contextual maps use **temporal context** (past inputs) to influence current map formation. The input is augmented with a **context vector** representing recent history.

### Architecture
- Input: $\mathbf{x}(n)$ (current) + $\mathbf{c}(n)$ (context).
- Context: $\mathbf{c}(n) = \alpha \mathbf{c}(n-1) + (1-\alpha) \mathbf{x}(n-1)$ (leaky integrator).
- SOM trained on augmented input $[\mathbf{x}(n); \mathbf{c}(n)]$.

### Application: Semantic Maps
Train on animal names + attributes (Table 9.2). Result: **semantic map** where similar animals cluster together (birds, peaceful, hunters).

**Table 9.2 — Animal Names and Attributes**

| Animal | Size | Speed | ... |
|--------|------|-------|-----|
| Eagle  | Small | Fast | ... |
| Lion   | Large | Fast | ... |
| ...    | ...  | ...   | ... |

![Figure 9.10 — Feature map with labeled neurons](images/fig-9-10.png)

*Figure 9.10 — Feature map containing labeled neurons with strongest responses to their respective inputs.*

![Figure 9.11 — Semantic map (birds=white, peaceful=grey, hunters=red)](images/fig-9-11.png)

*Figure 9.11 — Semantic map obtained through simulated electrode penetration mapping. White=birds, grey=peaceful, red=hunters.*

*(Haykin, pp. 448–452)*

---

## 9.7 Hierarchical Vector Quantization

### Motivation
Single-stage VQ (SOM) requires many codebook vectors for high-dimensional data. **Hierarchical VQ** splits into multiple stages, reducing complexity.

### Two-Stage VQ (Luttrell, 1989)
1. **First stage**: Vector quantizer $Q_1$ maps input $\mathbf{x} \to$ index $i$.
2. **Second stage**: Vector quantizer $Q_2$ maps residual $\mathbf{x} - \mathbf{w}_i \to$ index $j$.
3. **Codebook**: $\mathbf{w}_i + \mathbf{v}_j$ (two-stage codevector).

![Figure 9.12 — (a) Single-stage VQ; (b) Two-stage hierarchical VQ](images/fig-9-12.png)

*Figure 9.12 — (a) Single-stage vector quantizer with four-dimensional input. (b) Two-stage hierarchical VQ using two-input vector quantizers.*

### Two-Stage Encoding–Decoding
- **Encoder**: $\mathbf{x} \to (i, j)$
- **Decoder**: $(i, j) \to \mathbf{w}_i + \mathbf{v}_j$
- Reduces codebook size from $K$ to $K_1 + K_2$ for same distortion.

![Figure 9.13 — Two-stage encoding–decoding results](images/fig-9-13.png)

*Figure 9.13 — Two-stage encoding–decoding results using binary tree from Fig. 9.12, for compression of correlated Gaussian noise ($\rho=0.85$).*

*(Haykin, pp. 453–455)*

---

## 9.8 Kernel Self-Organizing Map

### Motivation
Standard SOM uses Euclidean distance $\|\mathbf{x} - \mathbf{w}_j\|$. **Kernel SOM** uses a **kernel-induced distance** in feature space $\mathcal{F}$:
$$
d^2(\mathbf{x}, \mathbf{w}_j) = \|\varphi(\mathbf{x}) - \varphi(\mathbf{w}_j)\|^2 = k(\mathbf{x}, \mathbf{x}) + k(\mathbf{w}_j, \mathbf{w}_j) - 2k(\mathbf{x}, \mathbf{w}_j)
$$
where $k(\cdot, \cdot)$ is a positive definite kernel (e.g., Gaussian).

### Gaussian Kernel
$$
k(\mathbf{x}, \mathbf{w}_i) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.44}
$$

### Kernel SOM Algorithm
1. **Competition**: Find winner maximizing kernel output:
   $$
   i(\mathbf{x}) = \arg\max_j y_j(\mathbf{x}), \quad y_j = k(\mathbf{x}, \mathbf{w}_j, \sigma_j) \tag{9.61}
   $$
2. **Weight update** (gradient ascent on mutual information):
   $$
   \Delta \mathbf{w}_j = \eta h_{j,i} \frac{\partial y_i}{\partial \mathbf{w}_i} \tag{9.55, 9.56}
   $$
3. **Kernel width update**:
   $$
   \Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \tag{9.58, 9.59}
   $$

### Objective: Maximize Mutual Information
Output entropy $H(Y_i)$ maximized when outputs are uniformly distributed.
- Differential entropy: $H(Y_i) = -\int p_{Y_i}(y_i) \log p_{Y_i}(y_i) dy_i$ \tag{9.34}
- Kernel density estimate: $p_{Y_i}(y) = \frac{1}{N} \sum k(y, y_j)$ \tag{9.46}

![Figure 9.14 — Plots vs distance $r$ for unit variance, increasing $m$](images/fig-9-14.png)

*Figure 9.14 — Two different sets of plots versus distance $r$ for unit variance and increasing dimensionality $m = 1, 2, 3, \dots$.*

### Kernel Width Adaptation
Width update:
$$
\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \approx \eta \frac{1}{\sigma_i} \left[ \frac{\mathbb{E}[\|\mathbf{x} - \mathbf{w}_i\|^2]}{m \sigma_i^2} - 1 \right] \tag{9.57, 9.58}
$$
- Increases $\sigma_i$ if output too concentrated.
- Decreases $\sigma_i$ if output too spread.

![Figure 9.15 — Evolution of 24×24 kernel SOM lattice](images/fig-9-15.png)

*Figure 9.15 — Evolution of a 24-by-24 lattice over time. Left: kernel weights. Right: kernel widths. Uniform input distribution. Time = iteration number.*

*(Haykin, pp. 455–458)*

---

## 9.9 Relationship Between Kernel SOM and Kullback-Leibler Divergence

### KL Divergence as Objective
Minimize Kullback-Leibler divergence between true input density $p_X(\mathbf{x})$ and estimated density $\hat{p}_X(\mathbf{x})$:
$$
D_{KL}(p_X \| \hat{p}_X) = \int p_X(\mathbf{x}) \log \frac{p_X(\mathbf{x})}{\hat{p}_X(\mathbf{x})} d\mathbf{x} \tag{9.65}
$$

### Estimated Density (Parzen Window)
$$
\hat{p}_X(\mathbf{x}; \mathbf{w}_i, \sigma_i) = \frac{1}{l} \sum_{i=1}^l \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.66}
$$

### Gradient Descent on KL Divergence
Updates for weights and widths:
$$
\Delta \mathbf{w}_i = \eta \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} | \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \frac{\mathbf{x} - \mathbf{w}_i}{\sigma_i^2} d\mathbf{x} \tag{9.69}
$$
$$
\Delta \sigma_i = \eta \frac{1}{\sigma_i^3} \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} | \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \left(\|\mathbf{x} - \mathbf{w}_i\|^2 - m\sigma_i^2\right) d\mathbf{x} \tag{9.70}
$$

### Connection to Kernel SOM
The kernel SOM updates (Eqs. 9.55, 9.56, 9.58, 9.59) approximate the KL divergence gradient when:
- Neighborhood function $h_{j,i}$ is broad.
- Kernel outputs $y_i$ approximate posterior probabilities.

**Key correspondence** (Table 9.1 extended):
| Kernel SOM | KL Divergence Minimization |
|------------|---------------------------|
| Winner-take-all | Responsibility $\frac{\hat{p}_X(\mathbf{x} | \mathbf{w}_i)}{\hat{p}_X(\mathbf{x})}$ |
| Weight update | Gradient w.r.t $\mathbf{w}_i$ |
| Width update | Gradient w.r.t $\sigma_i$ |

*(Haykin, pp. 465–467)*

---

## 9.10 Summary and Discussion

### Summary of SOM Properties

| Property | Description |
|----------|-------------|
| **Vector Quantization** | Minimizes distortion $\mathcal{D} = \int p_X(\mathbf{x}) \min_j \|\mathbf{x} - \mathbf{w}_j\|^2 d\mathbf{x}$ |
| **Topology Preservation** | Continuous mapping $\mathbf{x} \to i(\mathbf{x})$ |
| **Density Matching** | $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$ |
| **Feature Selection** | Picks most significant input features |
| **Unsupervised** | No labeled data needed |

### Kernel SOM Advantages
- **Nonlinear distance** via kernel trick.
- **Adaptive kernel widths** $\sigma_i$ per neuron.
- **Information-theoretic objective** (maximize output entropy / minimize KL divergence).
- **Soft competition** via kernel outputs.

### Practical Guidelines

| Parameter | Recommendation |
|-----------|----------------|
| Lattice size | 5×5 to 50×50; 1D for simple, 2D for visualization |
| Neighborhood $\sigma_0$ | Start with $\sigma_0 \approx \max(\text{lattice dim})/2$ |
| Learning rate $\eta_0$ | $0.1$–$0.5$; decay to $0.01$ |
| Iterations | $100\times$ neurons for ordering, $500\times$ for convergence |
| Kernel type | Gaussian (most common) |
| Kernel width init | $\sigma_i \approx$ average neighbor distance |

### SOM vs Other Methods

| Aspect | SOM | K-means | PCA | MLP |
|--------|-----|---------|-----|-----|
| Topology | Yes | No | No | No |
| Nonlinear | Yes | No | Linear | Yes |
| Supervision | Unsupervised | Unsupervised | Unsupervised | Supervised |
| Visualization | Excellent | Poor | Good | Poor |
| Scaling | $O(N)$ | $O(N)$ | $O(N)$ | $O(N^2)$ |

### Open Issues
- **Convergence proof**: Only for 1D lattice (Cottrell & Fort, 1987).
- **Metastable states**: Can get trapped in non-optimal topology.
- **Parameter sensitivity**: $\eta$, $\sigma$ schedules critical.
- **High-dimensional data**: Curse of dimensionality; kernel SOM helps.

*(Haykin, pp. 467–470)*

---

## Key Takeaways

- **SOM = Competitive learning + Cooperation + Adaptation**.
- **Algorithm**: Winner-take-all → neighborhood cooperation → weight update toward input.
- **Two phases**: Ordering (large $\sigma$, high $\eta$) → Convergence (small $\sigma$, low $\eta$).
- **Key properties**: Vector quantization, topology preservation, density matching, feature selection.
- **Batch SOM** = Lloyd's algorithm with neighborhood smoothing.
- **Contextual maps** add temporal context for semantic mapping.
- **Hierarchical VQ** reduces codebook complexity via multi-stage encoding.
- **Kernel SOM** uses kernel-induced distance; adaptive widths; info-theoretic objective.
- **KL divergence** provides theoretical foundation for kernel SOM updates.

---

## Syllabus Checklist

| Syllabus topic | Section | Key equations/figures |
|---|---|---|
| Introduction | 9.1 | — |
| Two Basic Feature-Mapping Models | 9.2 | Eqs. (9.3), (9.11), (9.13), (9.14); Figs. 9.1–9.3 |
| Self-Organizing Map | 9.3 | Algorithm summary; Fig. 9.4 |
| Properties of the Feature Map | 9.4 | $\mathcal{D}$ (9.16), $\mathcal{D}_1$ (9.19), $m(x) \propto p^{1/3}$ (9.27); Figs. 9.5–9.9; Table 9.1 |
| Contextual Maps | 9.6 | Semantic map; Figs. 9.10–9.11; Table 9.2 |
| Hierarchical Vector Quantization | 9.7 | Two-stage VQ; Figs. 9.12–9.13 |
| Kernel Self-Organizing Map | 9.8 | Kernel distance (9.44), updates (9.55–9.59); Figs. 9.14–9.15 |
| Kernel SOM ↔ KL Divergence | 9.10 | $D_{KL}$ (9.65), density (9.66), updates (9.69–9.70) |

---

## Figures to Know

| Figure | Content |
|--------|---------|
| 9.1 | Two self-organized feature maps (schematic) |
| 9.2 | 2D lattice of neurons with 3D input / 4×4 output |
| 9.3 | Gaussian neighborhood function $h_{j,i}$ |
| 9.4 | Feature map $\mathcal{L}$ and winning neuron weight $\mathbf{w}_i$ |
| 9.5 | Encoder–decoder model (Property 1) |
| 9.6 | Noisy encoder–decoder model |
| 9.7 | Linear vs nonlinear mapping distributions |
| 9.8 | 2D lattice evolution (uniform input) |
| 9.9 | 1D lattice evolution (Gaussian input) |
| 9.10 | Feature map with labeled neurons |
| 9.11 | Semantic map (birds/peaceful/hunters) |
| 9.12 | Single-stage vs two-stage hierarchical VQ |
| 9.13 | Two-stage encoding–decoding results |
| 9.14 | Kernel SOM: plots vs distance $r$ for $m=1,2,3,\dots$ |
| 9.15 | 24×24 kernel SOM evolution (weights + widths) |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 9.1 | Correspondence between SOM algorithm and noisy encoder–decoder model |
| 9.2 | Animal names and attributes (for semantic map experiment) |