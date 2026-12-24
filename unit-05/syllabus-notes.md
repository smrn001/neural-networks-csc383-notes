# Unit 5 — Multilayer Perceptron (Exam-Focused)

**Source:** Haykin, Ch. 4, pp. 122–229

---

## 1. Introduction

**Limitation of single-layer:** Perceptron & LMS only solve linear problems.

**MLP:** One or more hidden layers, differentiable nonlinear activation, high connectivity.

**Two-phase training (Back-propagation):**
1. **Forward:** Fixed weights, propagate input → output (function signals)
2. **Backward:** Error = target - output → back-propagate → adjust weights

**Credit-assignment problem:** Hidden neurons have no target → back-prop solves by propagating error backward.

---

## 2. Batch & On-line Learning

### Training Sample
$$\mathcal{T} = \{(\mathbf{x}(n), \mathbf{d}(n))\}_{n=1}^N$$

### Error Definitions
- Output neuron $j$: $e_j(n) = d_j(n) - y_j(n)$
- Instantaneous error energy: $\mathcal{E}_j(n) = \frac{1}{2}e_j^2(n)$
- Total: $\mathcal{E}(n) = \frac{1}{2}\sum_{j\in C} e_j^2(n)$
- Average (empirical risk): $\mathcal{E}_{\text{av}} = \frac{1}{N}\sum_{n=1}^N \mathcal{E}(n)$

### Batch Learning
- Update once per epoch
- Cost: $\mathcal{E}_{\text{av}}$
- Accurate gradient, parallelizable, high storage

### On-line (Stochastic) Learning
- Update per pattern
- Cost: $\mathcal{E}(n)$
- Stochastic gradient, escapes local minima, low storage, tracks nonstationary
- **Preferred for large-scale**

---

## 3. Back-Propagation Algorithm

### Neuron Model
- Induced local field: $v_j(n) = \sum_{i=0}^m w_{ji}(n) y_i(n)$ ($y_0=+1$, $w_{j0}=b_j$)
- Activation: $y_j(n) = \varphi_j(v_j(n))$

### Chain Rule Derivation
$$\frac{\partial \mathcal{E}}{\partial w_{ji}} = \frac{\partial \mathcal{E}}{\partial e_j} \frac{\partial e_j}{\partial y_j} \frac{\partial y_j}{\partial v_j} \frac{\partial v_j}{\partial w_{ji}} = -e_j \varphi_j'(v_j) y_i$$

### Delta Rule
$$\Delta w_{ji} = -\eta \frac{\partial \mathcal{E}}{\partial w_{ji}} = \eta\, \delta_j\, y_i$$
**Local gradient:** $\delta_j = e_j \varphi_j'(v_j)$

### Two Cases
| Neuron | Local Gradient $\delta_j$ |
|--------|---------------------------|
| **Output** ($j \in C$) | $\delta_j = e_j \varphi_j'(v_j) = (d_j - y_j)\varphi_j'(v_j)$ |
| **Hidden** | $\delta_j = \varphi_j'(v_j) \sum_k \delta_k w_{kj}$ |

### Generalized Delta Rule (Momentum)
$$\Delta w_{ji}(n) = \alpha \Delta w_{ji}(n-1) + \eta \delta_j(n) y_i(n)$$
$\alpha \in [0,1)$ accelerates consistent directions, stabilizes oscillations.

### Activation Functions
| Function | Formula | Derivative | Use |
|----------|---------|------------|-----|
| Logistic | $\frac{1}{1+e^{-av}}$ | $a y(1-y)$ | — |
| Tanh | $a \tanh(bv)$ | $\frac{b}{a}(a-y)(a+y)$ | **Recommended** |

**Recommended:** $a=1.7159$, $b=2/3$, targets $\pm 1$ (Fig. 4.10)

### Forward Pass
$y_j = \varphi(v_j)$, $v_j = \sum_i w_{ji} y_i$; Input: $y_i=x_i$; Output: $y_j=o_j$, $e_j=d_j-o_j$

### Backward Pass
- Output $\delta$: $\delta_j = e_j \varphi'(v_j)$
- Hidden $\delta$: $\delta_j = \varphi'(v_j) \sum_k \delta_k w_{kj}$
- Update: $w_{ji} \leftarrow w_{ji} + \Delta w_{ji}$

---

## 4. XOR Problem

**Single-layer cannot solve XOR** (not linearly separable).

**Solution:** 2 hidden neurons, 1 output (Fig. 4.8, 4.9)

| Neuron | Weights | Bias |
|--------|---------|------|
| Hidden 1 | $w_{11}=w_{12}=+1$ | $b_1 = -1.5$ |
| Hidden 2 | $w_{21}=w_{22}=+1$ | $b_2 = -0.5$ |
| Output | $w_{31}=-2, w_{32}=+1$ | $b_3 = -0.5$ |

Hidden 1 separates $(1,1)$; Hidden 2 separates $(0,0)$; Output combines both.

---

## 5. Heuristics for Better Back-Propagation (Sec 4.6)

| # | Heuristic | Rule |
|---|-----------|------|
| 1 | **On-line > Batch** | Faster, escapes local minima |
| 2 | **Maximize info** | Shuffle patterns/epoch; use high-error or diverse patterns |
| 3 | **Activation** | **Odd symmetric:** $\varphi(-v)=-\varphi(v)$ → **tanh** |
| 4 | **Targets** | Inside sigmoid range: $d = \pm 1$ for tanh |
| 5 | **Normalize inputs** | Zero mean, unit variance, decorrelated (PCA), equalized covariance (Fig. 4.11) |
| 6 | **Weight init** | $\sigma_w = m^{-1/2}$ ($m$ = fan-in) |
| 7 | **Learning from hints** | Incorporate prior knowledge (invariances, symmetries) |
| 8 | **Learning rates** | Smaller in later layers; $\eta \propto 1/\sqrt{\text{fan-in}}$ |

---

## 6. Back-Propagation & Differentiation

### Network as Function
$$F(\mathbf{w},\mathbf{x}) = \varphi\left(\sum_k w_{ok} \varphi\left(\sum_j w_{kj} \varphi\left(\cdots \varphi\left(\sum_i w_{li} x_i\right)\right)\right)\right)$$

### Sensitivity (Chain Rule)
$$\frac{\partial F}{\partial w_{ji}} = \varphi'(\text{output}) \cdot \varphi'(\text{hidden}) \cdots x_i \cdot \prod \text{weights along path}$$

### Jacobian
$N \times W$ matrix of $\partial F/\partial w$ per pattern. Rank deficiency → ill-conditioned, slow training.

---

## 7. Hessian & On-line Learning

### Hessian
$$\mathbf{H} = \frac{\partial^2 \mathcal{E}_{\text{av}}(\mathbf{w})}{\partial \mathbf{w}^2}$$

### Roles
1. Eigenvalues govern on-line dynamics
2. $\mathbf{H}^{-1}$ used for pruning (OBS)
3. Second-order optimization alternative

### Eigenvalue Spread
- Small $\lambda$ → slow learning in those directions
- Large $\lambda$ → need small $\eta$ for stability
- **Condition number** $\chi = \lambda_{\max}/\lambda_{\min}$ → large $\chi$ = slow convergence

### Avoid Nonzero-Mean Inputs
- Logistic: output $\in [0,1]$ → nonzero mean → bias in deeper layers
- **Tanh:** output $\in [-1,1]$ → zero mean

### Asymptotic On-line (near local min $\mathbf{w}^*$)
- **Stability:** $\eta < 1/\lambda_{\max}$
- **Speed:** dominated by $\lambda_{\min}$
- Tradeoff: large spread → small $\eta$ → slow learning

---

## 8. Optimal Annealing & Adaptive Learning Rate

### Optimal Annealing (Darken & Moody / Murata)
$$\eta(n) = \frac{n_{\text{sw}}}{n+n_{\text{sw}}}\eta_0, \quad \eta_0 = \alpha/\lambda_{\min}$$
**Robbins-Monro:** $\sum \eta(n) = \infty$, $\sum \eta^2(n) < \infty$

### Adaptive Control (Murata) — Nonstationary
- Running average: $\mathbf{r}(n+1) = \mathbf{r}(n) + \delta \mathbf{f}(\cdot)$
- $\eta(n+1) = \eta(n) + \alpha \eta(n)(\beta \|\mathbf{r}(n+1)\| - \eta(n))$
- Tracks moving optimum; suboptimal annealing but practical

---

## 9. Generalization

**Definition:** Correct outputs for unseen test data from same distribution.

**Occam's Razor:** Choose simplest (smoothest) function.

**Sample Size Rule (Widrow):**
$$N \approx \frac{10 W}{\varepsilon} \quad (W=\text{params}, \varepsilon=\text{test error})$$

**Overfitting (Fig. 4.16):** Train error ↓, Test error ↑

---

## 10. Approximations of Functions

### Universal Approximation Theorem (Cybenko)
**Single hidden layer** with sigmoid $\varphi$ (nonconstant, bounded, monotone) uniformly approximates any continuous function on unit hypercube.

**Form:**
$$F(x_1,\dots,x_{m_0}) = \sum_{i=1}^{m_1} \alpha_i \varphi\left(\sum_{j=1}^{m_0} w_{ij} x_j + b_i\right)$$

### Practical
- Existence theorem — doesn't give construction
- **One hidden layer sufficient, not necessarily optimal**
- **Two hidden layers better:** Layer 1 = local features, Layer 2 = global features

### Barron's Bound (Smoothness)
$$C_f = \int |\tilde{f}(\boldsymbol{\omega})| \|\boldsymbol{\omega}\|^{1/2} d\boldsymbol{\omega}$$
$$\mathcal{E}_{\text{av}}(N) \le O(C_f^2/m_1) + O(m_0 m_1 \log N / N)$$

### Curse of Dimensionality
- Traditional: $(1/N)^{2s/(2s+m_0)}$
- MLP: $(1/N)^{1/2}$ if $C_f$ finite → **breaks curse for smooth functions**

---

## 11. Cross-Validation

### Holdout
Train/Estimate/Validate split; Test set separate for final eval.

### K-Fold (Fig. 4.18)
Split into $K$ folds; train on $K-1$, validate on 1; repeat $K$ times; average.
**Leave-one-out:** $K=N$ (small $N$).

### Early Stopping (Fig. 4.17)
Monitor validation error; stop at **minimum**.

### Choosing $r$ (validation split)
- Simple problem: insensitive to $r$
- Complex: smaller $r$ optimal
- **Fixed $r=0.2$ works nearly optimally**

---

## 12. Complexity Regularization & Network Pruning

### Total Risk
$$R(\mathbf{w}) = \mathcal{E}_{\text{av}}(\mathbf{w}) + \lambda \mathcal{E}_c(\mathbf{w})$$

### Weight Decay
$$\mathcal{E}_c = \|\mathbf{w}\|^2 \;\Rightarrow\; \Delta w_i = -\eta \frac{\partial \mathcal{E}}{\partial w_i} - \lambda w_i$$

### Optimal Brain Surgeon (OBS) — Hessian-Based
**Saliency of $w_i$:**
$$S_i = \frac{w_i^2}{2[\mathbf{H}^{-1}]_{ii}}$$
Prune smallest $S_i$; update survivors:
$$\Delta \mathbf{w} = -\frac{w_i}{[\mathbf{H}^{-1}]_{ii}} \mathbf{H}^{-1} \mathbf{1}_i$$

### Recursive Inverse Hessian
$$\mathbf{H}^{-1}(n) = \mathbf{H}^{-1}(n-1) - \frac{\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)}{1 + \boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)}$$
$\boldsymbol{\xi}(n) = \frac{1}{\sqrt{N}} \frac{\partial F}{\partial \mathbf{w}}$

**Result:** NETtalk 18k weights → 1,560 weights

---

## 13. Virtues & Limitations of Back-Propagation

### Virtues
| Virtue | Description |
|--------|-------------|
| Connectionism | Local computation → bio plausibility, fault tolerance, parallelism |
| Replicator/Identity Map | Bottleneck hidden layer → encoder/decoder, data compression |
| Function Approximation | Nested sigmoidal = universal approximator |
| **Computational Efficiency** | **$O(W)$ complexity** (linear in weights) |
| Sensitivity Analysis | $\partial F/\partial w_i$ from backward pass |
| Robustness | Locally $H^\infty$-optimal filter (like LMS) |

### Limitations
| Limitation | Description |
|------------|-------------|
| Slow Convergence | Ill-conditioning, wrong gradient direction |
| Local Minima | Many on error surface; stochastic helps not guaranteed |
| **Scaling Problem** | **Parity: time $\propto$ exponential in predicate order** |

**Remedy:** Don't use fully connected MLP; constrain architecture with prior knowledge (e.g., CNN).

---

## 14. Supervised Learning as Optimization

### Taylor Expansion
$$\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w}) \approx \mathcal{E}_{\text{av}} + \mathbf{g}^T\Delta\mathbf{w} + \frac{1}{2}\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}$$

### Methods
| Method | Update | Notes |
|--------|--------|-------|
| **Steepest Descent** (Backprop) | $\Delta\mathbf{w} = -\eta \mathbf{g}$ | Linear approx, slow |
| **Newton** | $\Delta\mathbf{w} = \mathbf{H}^{-1}\mathbf{g}$ | 1-step for quadratic; $\mathbf{H}^{-1}$ expensive |
| **Conjugate Gradient** | $\mathbf{s}(n) = \mathbf{r}(n) + \beta \mathbf{s}(n-1)$ | Polak-Ribière $\beta = \frac{\mathbf{r}^T(\mathbf{r}-\mathbf{r}_{\text{prev}})}{\mathbf{r}_{\text{prev}}^T\mathbf{r}_{\text{prev}}}$; restart if $\beta<0$ |
| **BFGS (Quasi-Newton)** | Approx $\mathbf{H}^{-1}$ via rank-2 | $\xi=1$ best; $O(W^2)$ small nets only |
| **Levenberg-Marquardt** | $\Delta\mathbf{w} = (\mathbf{H}+\lambda\mathbf{I})^{-1}\mathbf{g}$ | Interpolates Newton/GD |

### Second-Order On-line
$$\hat{\mathbf{w}}(n+1) = \hat{\mathbf{w}}(n) - \frac{1}{n}\mathbf{H}^{-1}\mathbf{g}$$
Approximations: **diagonal**, **low-rank (SVD)**, **stochastic BFGS**

---

## 15. Convolutional Networks

### Three Constraints
1. **Local receptive fields** — feature extraction
2. **Weight sharing (feature maps)** — shift invariance + parameter reduction
3. **Subsampling** — reduce resolution, distortion tolerance

### Architecture (Fig. 4.23, LeCun)
| Layer | Type | Maps | Size | Receptive Field |
|-------|------|------|------|-----------------|
| Input | — | 1 | $28\times28$ | — |
| H1 | Conv | 4 | $24\times24$ | $5\times5$ |
| H2 | Subsample | 4 | $12\times12$ | $2\times2$ |
| H3 | Conv | 12 | $8\times8$ | $5\times5$ |
| H4 | Subsample | 12 | $4\times4$ | $2\times2$ |
| Output | Conv | 26 | $1\times1$ | $4\times4$ |

**Result:** 100k connections → 2.6k free parameters (weight sharing)

---

## 16. Nonlinear Filtering

### Static Net + Memory = Dynamic Filter
- **Memory** (tapped-delay line, gamma) = time dimension
- **Static MLP** = nonlinearity
- Clean separation

### Memory Structures
| Type | Kernel $h(n)$ | Depth $D$ | Resolution $R$ |
|------|---------------|-----------|----------------|
| Tapped-delay line | $\delta(n)$ | $p$ | 1 |
| Gamma memory | $\mu(1-\mu)^{n-1}$ | $p/\mu$ | $\mu$ |

### Universal Myopic Mapping Theorem (Fig. 4.27)
**Any shift-invariant fading-memory map** $\approx$ **bank of linear filters** → **static MLP**

### NETtalk (Fig. 4.28)
- Text-to-phonemes: 203 inputs, 80 hidden, 26 outputs, 18k weights
- 7-letter window, center = target
- Human-like: power law, generalization, graceful degradation

---

## 17. Small-Scale vs Large-Scale Learning

### Three Errors
| Error | Definition |
|-------|------------|
| Approximation | Model limitation (finite hidden layer) |
| Estimation | Finite $N$ (generalization error) |
| Optimization | Imperfect computation within time $T$ |

### Small-Scale (SRM applies)
- Active constraint: Sample size $N$
- Optimization error $\approx 0$
- Tradeoff: Approximation vs Estimation (VC dimension)
- Best alg: Batch GD ($O(\log 1/\rho)$)

### Large-Scale
- Active constraint: Computing time $T$
- Optimization error significant
- Total: Opt + Est + Approx
- Convergence rates matter
- **Best alg: 2nd-order on-line ($O(\log\log 1/\rho)$)**

### Algorithm Comparison (Table 4.4, Fig. 4.30)
| Algorithm | Cost/iter | Time to $\rho$ | Class |
|-----------|-----------|----------------|-------|
| Stochastic GD (on-line) | $O(m)$ | $O(1/\rho)$ | Bad |
| Batch GD | $O(Nm)$ | $O(\log 1/\rho)$ | Mediocre |
| **2nd-order on-line** | $O(m(m+N))$ | $O(\log\log 1/\rho)$ | **Good** |

---

## Exam Equations Summary

| Topic | Key Equation |
|-------|--------------|
| Forward pass | $v_j = \sum w_{ji} y_i$, $y_j = \varphi(v_j)$ |
| Output $\delta$ | $\delta_j = e_j \varphi'(v_j)$ |
| Hidden $\delta$ | $\delta_j = \varphi'(v_j) \sum_k \delta_k w_{kj}$ |
| Weight update | $\Delta w_{ji} = \eta \delta_j y_i$ |
| Momentum | $\Delta w_{ji}(n) = \alpha \Delta w_{ji}(n-1) + \eta \delta_j y_i$ |
| Tanh params | $a=1.7159$, $b=2/3$, targets $\pm 1$ |
| Weight init | $\sigma_w = m^{-1/2}$ |
| Hessian stability | $\eta < 1/\lambda_{\max}$ |
| Optimal annealing | $\eta(n) = \frac{n_{\text{sw}}}{n+n_{\text{sw}}}\eta_0$, $\eta_0 = \alpha/\lambda_{\min}$ |
| Generalization | $N \approx 10W/\varepsilon$ |
| OBS saliency | $S_i = w_i^2 / 2[\mathbf{H}^{-1}]_{ii}$ |
| CG $\beta$ (PR) | $\beta = \frac{\mathbf{r}^T(\mathbf{r}-\mathbf{r}_{\text{prev}})}{\mathbf{r}_{\text{prev}}^T\mathbf{r}_{\text{prev}}}$ |
| CNN params | Weight sharing: 100k conn → 2.6k params |
| Small-scale | Batch GD: $O(\log 1/\rho)$ |
| Large-scale | 2nd-order on-line: $O(\log\log 1/\rho)$ |

---

## Figures (Haykin Ch. 4)

| Fig | Content |
|-----|---------|
| 4.3 | Output neuron signal-flow |
| 4.4 | Hidden neuron back-prop |
| 4.7 | Full backprop (forward + backward) |
| 4.8 / 4.9 | XOR network + decision boundaries |
| 4.10 | Tanh with targets $\pm 1$ |
| 4.11 | Input normalization pipeline |
| 4.15 | Estimator trajectory on ellipses |
| 4.16 | Generalization vs overfitting |
| 4.17 | Early stopping (validation min) |
| 4.18 | K-fold cross-validation ($K=4$) |
| 4.20 | A-conjugate vectors (ellipse → circle) |
| 4.23 | Convolutional net architecture |
| 4.24 | Nonlinear filter (memory + static net) |
| 4.25 / 4.26 | Tapped-delay & gamma memory |
| 4.27 | Universal myopic mapping structure |
| 4.28 | NETtalk architecture |
| 4.29 | Approx vs estimation error vs $K$ |
| 4.30 | $\log\rho$ vs $\log T$: bad/mediocre/good |