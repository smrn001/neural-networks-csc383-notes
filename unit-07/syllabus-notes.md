# Unit 7 — Self-Organizing Maps (Exam-Focused)

**Source:** Haykin, Ch. 9, pp. 425–474

---

## 1. Introduction

**Self-Organizing Map (SOM)** = Unsupervised neural network for:
- Vector quantization (data compression)
- Topology preservation (similar inputs → nearby neurons)
- Density matching (neurons distribute per input density)
- Feature selection

**Kohonen's SOM (1982)** simplifies Willshaw-von der Malsburg model:
- Neighborhood function instead of lateral connections
- Two-phase learning: ordering → convergence

---

## 2. Two Basic Feature-Mapping Models

### Kohonen's SOM Algorithm (Core)

**For each input x(n):**

1. **Competition** — Find winner (best-matching unit):
   $$i(\mathbf{x}) = \arg\min_j \|\mathbf{x} - \mathbf{w}_j\| \tag{9.3}$$

2. **Cooperation** — Neighborhood function (Gaussian):
   $$h_{j,i}(\mathbf{x}) = \exp\left(-\frac{d_{j,i}^2}{2\sigma^2}\right) \tag{9.11}$$
   $d_{j,i}$ = lattice distance between neurons $j$ and winner $i$.

3. **Adaptation** — Update winner and neighbors:
   $$\mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n) (\mathbf{x}(n) - \mathbf{w}_j(n)) \tag{9.13}$$

**Learning parameters:**
- $\eta(n) = \eta_0 \exp(-n/\tau_\eta)$ \tag{9.6, 9.14}
- $\sigma(n) = \sigma_0 \exp(-n/\tau_\sigma)$ \tag{9.14}

**Two phases:**
- **Ordering** (~1000 iters): Large $\sigma$, high $\eta$ → global topology
- **Convergence**: Small $\sigma$, low $\eta$ → fine-tuning

---

## 3. Self-Organizing Map

### Batch SOM (Alternative)
$$\mathbf{w}_j^{\text{new}} = \frac{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))} \mathbf{x}(n)}{\sum_{n=1}^N h_{j,i(\mathbf{x}(n))}} \tag{9.23}$$
Faster, no learning-rate schedule.

---

## 4. Properties of the Feature Map

| Property | Description | Key Equation |
|----------|-------------|--------------|
| **Vector Quantization** | Minimizes distortion | $\mathcal{D} = \int p_X(\mathbf{x}) \min_j \|\mathbf{x} - \mathbf{w}_j\|^2 d\mathbf{x}$ \tag{9.16} |
| **Topology Preservation** | Continuous mapping $\mathbf{x} \to i(\mathbf{x})$ | — |
| **Density Matching** | $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$ | $m(x) \propto p_X(x)^{1/3}$ \tag{9.27, 9.28, 9.29} |
| **Feature Selection** | Picks most significant input features | — |

### Noisy Encoder–Decoder Derivation (Fig. 9.6)
- Encoder: $\mathbf{x} \to i(\mathbf{x})$ (quantization)
- Decoder: $i \to \mathbf{c}(i) = \mathbf{w}_i$ (reconstruction)
- Noise: $\mathbf{y} = \mathbf{x} + \boldsymbol{\varepsilon}$
- Minimize distortion $\mathcal{D}_1 = \mathbb{E}[\|\mathbf{x} - \mathbf{c}(i(\mathbf{x}+\boldsymbol{\varepsilon}))\|^2]$ \tag{9.19}
- Gradient descent on $\mathcal{D}_1$ → SOM update (9.13)

### Table 9.1 — SOM ↔ Encoder–Decoder Correspondence

| SOM | Encoder–Decoder |
|-----|-----------------|
| Input $\mathbf{x}$ | Source signal |
| Winner $i(\mathbf{x})$ | Encoder output |
| Weight $\mathbf{w}_i$ | Codebook vector $\mathbf{c}(i)$ |
| Neighborhood $h_{j,i}$ | Noise-induced cooperation |
| Update $\Delta \mathbf{w}_j$ | Gradient on distortion |

### Magnification Factor (1D lattice)
$$m(x) \propto p_X(x)^{1/3} \tag{9.27, 9.28, 9.29}$$
Higher dimensions: $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$

---

## 5. Computer Experiments

**Experiment 1 (Fig. 9.8):** Uniform 2D input → 24×24 lattice
- Ordering phase: global organization
- Convergence phase: fine-tuning

**Experiment 2 (Fig. 9.9):** Gaussian input → 1D lattice
- Lattice contracts to high-density region

**Experiment 3 (Fig. 9.15):** Kernel SOM evolution (weights + widths)

---

## 6. Contextual Maps

**Idea:** Augment input with temporal context vector:
$$\mathbf{c}(n) = \alpha \mathbf{c}(n-1) + (1-\alpha) \mathbf{x}(n-1)$$
Train SOM on $[\mathbf{x}(n); \mathbf{c}(n)]$.

### Semantic Map (Fig. 9.11)
- Input: Animal names + attributes (Table 9.2)
- Output: Map with regions for birds (white), peaceful (grey), hunters (red)

![Figure 9.11 — Semantic map](images/fig-9-11.png)

---

## 7. Hierarchical Vector Quantization

**Problem:** Single-stage VQ needs large codebook for high-dim data.

**Two-Stage VQ (Fig. 9.12):**
1. Stage 1: $Q_1$ maps $\mathbf{x} \to$ index $i$
2. Stage 2: $Q_2$ maps residual $\mathbf{x} - \mathbf{w}_i \to$ index $j$
3. Codebook: $\mathbf{w}_i + \mathbf{v}_j$

**Complexity:** $K_1 + K_2$ vs $K_1 \times K_2$

![Figure 9.12 — Single vs two-stage VQ](images/fig-9-12.png)
![Figure 9.13 — Two-stage results](images/fig-9-13.png)

---

## 8. Kernel Self-Organizing Map

### Kernel Distance (Gaussian)
$$k(\mathbf{x}, \mathbf{w}_i) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.44}$$

### Competition
Winner maximizes kernel output:
$$i(\mathbf{x}) = \arg\max_j y_j(\mathbf{x}), \quad y_j = k(\mathbf{x}, \mathbf{w}_j, \sigma_j) \tag{9.61}$$

### Updates (from Mutual Information Maximization)

**Weight update:**
$$\Delta \mathbf{w}_j = \eta h_{j,i} \frac{\partial y_i}{\partial \mathbf{w}_i} \tag{9.55, 9.56}$$

**Width update:**
$$\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \approx \eta \frac{1}{\sigma_i} \left[ \frac{\mathbb{E}[\|\mathbf{x} - \mathbf{w}_i\|^2]}{m \sigma_i^2} - 1 \right] \tag{9.57, 9.58}$$

**Objective:** Maximize output entropy $H(Y_i)$ \tag{9.34}

![Figure 9.14 — Kernel SOM plots vs distance](images/fig-9-14.png)
![Figure 9.15 — 24×24 kernel SOM evolution](images/fig-9-15.png)

---

## 9. Kernel SOM ↔ Kullback-Leibler Divergence

### KL Divergence Objective
$$D_{KL}(p_X \| \hat{p}_X) = \int p_X(\mathbf{x}) \log \frac{p_X(\mathbf{x})}{\hat{p}_X(\mathbf{x})} d\mathbf{x} \tag{9.65}$$

### Estimated Density (Parzen Window)
$$\hat{p}_X(\mathbf{x}; \mathbf{w}_i, \sigma_i) = \frac{1}{l} \sum_{i=1}^l \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.66}$$

### Gradient Updates
$$\Delta \mathbf{w}_i = \eta \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} | \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \frac{\mathbf{x} - \mathbf{w}_i}{\sigma_i^2} d\mathbf{x} \tag{9.69}$$
$$\Delta \sigma_i = \eta \frac{1}{\sigma_i^3} \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} | \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \left(\|\mathbf{x} - \mathbf{w}_i\|^2 - m\sigma_i^2\right) d\mathbf{x} \tag{9.70}$$

### Correspondence: Kernel SOM ↔ KL Minimization
| Kernel SOM | KL Minimization |
|------------|-----------------|
| Winner-take-all | Responsibility $\frac{\hat{p}_X(\mathbf{x}|\mathbf{w}_i)}{\hat{p}_X(\mathbf{x})}$ |
| Weight update | Gradient w.r.t $\mathbf{w}_i$ |
| Width update | Gradient w.r.t $\sigma_i$ |

---

## Exam Equations Summary

| Topic | Key Equation |
|-------|--------------|
| Competition | $i(\mathbf{x}) = \arg\min_j \|\mathbf{x} - \mathbf{w}_j\|$ \tag{9.3} |
| Neighborhood | $h_{j,i} = \exp(-d_{j,i}^2 / 2\sigma^2)$ \tag{9.11} |
| Weight update | $\mathbf{w}_j \leftarrow \mathbf{w}_j + \eta h_{j,i} (\mathbf{x} - \mathbf{w}_j)$ \tag{9.13} |
| Annealing | $\eta(n) = \eta_0 e^{-n/\tau}$, $\sigma(n) = \sigma_0 e^{-n/\tau}$ \tag{9.6, 9.14} |
| Batch SOM | $\mathbf{w}_j^{\text{new}} = \frac{\sum h_{j,i} \mathbf{x}}{\sum h_{j,i}}$ \tag{9.23} |
| Distortion | $\mathcal{D} = \int p_X \min_j \|\mathbf{x} - \mathbf{w}_j\|^2$ \tag{9.16} |
| Magnification | $m(x) \propto p_X(x)^{1/3}$ \tag{9.27, 9.28, 9.29} |
| Kernel distance | $k(\mathbf{x}, \mathbf{w}_i) = \exp(-\|\mathbf{x}-\mathbf{w}_i\|^2 / 2\sigma_i^2)$ \tag{9.44} |
| Kernel competition | $i(\mathbf{x}) = \arg\max_j k(\mathbf{x}, \mathbf{w}_j, \sigma_j)$ \tag{9.61} |
| Width update | $\Delta \sigma_i \propto \frac{\mathbb{E}[\|\mathbf{x}-\mathbf{w}_i\|^2]}{m\sigma_i^2} - 1$ \tag{9.57, 9.58} |
| KL divergence | $D_{KL} = \int p_X \log \frac{p_X}{\hat{p}_X}$ \tag{9.65} |
| Parzen density | $\hat{p}_X = \frac{1}{l} \sum \exp(-\|\mathbf{x}-\mathbf{w}_i\|^2 / 2\sigma_i^2)$ \tag{9.66} |
| KL gradient (w) | $\Delta \mathbf{w}_i \propto \int p_X \frac{\hat{p}_X(\mathbf{x}|\mathbf{w}_i)}{\hat{p}_X(\mathbf{x})} \frac{\mathbf{x}-\mathbf{w}_i}{\sigma_i^2}$ \tag{9.69} |

---

## Figures to Know

| Fig | Content |
|-----|---------|
| 9.1 | Two self-organized feature maps |
| 9.2 | 2D lattice with 3D input, 4×4 output |
| 9.3 | Gaussian neighborhood function |
| 9.4 | Feature map $\mathcal{L}$ and weight $\mathbf{w}_i$ |
| 9.5 | Encoder–decoder model |
| 9.6 | Noisy encoder–decoder model |
| 9.7 | Linear vs nonlinear mapping |
| 9.8 | 2D lattice evolution (uniform) |
| 9.9 | 1D lattice evolution (Gaussian) |
| 9.10 | Feature map with labeled neurons |
| 9.11 | Semantic map (birds/peaceful/hunters) |
| 9.12 | Single vs two-stage VQ |
| 9.13 | Two-stage encoding results |
| 9.14 | Kernel SOM: plots vs distance r |
| 9.15 | 24×24 kernel SOM evolution |

---

## Tables to Know

| Table | Content |
|-------|---------|
| 9.1 | SOM ↔ Encoder–decoder correspondence |
| 9.2 | Animal names and attributes (semantic map) |