# Unit 4 — Least-Mean-Square (LMS) Algorithm (Exam-Focused)

**Source:** Haykin, Ch. 3, pp. 91–121

---

## 1. Introduction

**LMS vs Perceptron:**
| | Perceptron | LMS / ADALINE |
|--|------------|---------------|
| Output | $\text{sign}(v)$ (hard limiter) | $y = v$ (linear during training) |
| Application | Classification | Adaptive filtering, prediction, equalization |
| Learning | Error-correction (discrete) | Gradient descent on MSE |

**LMS:** First linear adaptive filter (Widrow & Hoff, 1960). Benchmark for all adaptive filters.
- Complexity: $O(m)$ per iteration
- Robust, simple, no matrix inverse

---

## 2. Filtering Structure of LMS Algorithm

### Adaptive Filter Configuration (Fig. 3.1)
- **Unknown system:** $d(n)$ from $\mathbf{x}(n)$
- **Adaptive model:** FIR filter $\hat{\mathbf{w}}(n)$, output $y(n) = \hat{\mathbf{w}}^T(n)\mathbf{x}(n)$
- **Error:** $e(n) = d(n) - y(n)$
- **Goal:** Minimize $J(n) = \mathbb{E}[e^2(n)]$

### LMS Update (Core Algorithm)
$$\hat{\mathbf{w}}(n+1) = \hat{\mathbf{w}}(n) + \eta\, e(n)\, \mathbf{x}(n)$$
where $e(n) = d(n) - \hat{\mathbf{w}}^T(n)\mathbf{x}(n)$

### Signal-Flow Graph (Fig. 3.3)
- Feedforward: $\mathbf{x} \to$ weights $\to y$
- Feedback: $e \to$ weight update
- **Stochastic gradient descent** on $e^2(n)$

---

## 3. Unconstrained Optimization Review

### Steepest Descent (Batch)
$$\mathbf{w}(n+1) = \mathbf{w}(n) - \eta \nabla \mathcal{E}(\mathbf{w})|_{\mathbf{w}(n)}$$
$\Delta\mathbf{w} = -\eta \mathbf{g}$, $\mathbf{g} = \nabla \mathcal{E}$

### Newton's Method
$$\Delta\mathbf{w} = -\mathbf{H}^{-1}\mathbf{g}, \quad \mathbf{H} = \nabla^2 \mathcal{E}$$

### LMS as Stochastic Steepest Descent
- True gradient: $\nabla J(\mathbf{w}) = -2\mathbf{r}_{dx} + 2\mathbf{R}_{xx}\mathbf{w}$
- LMS uses **instantaneous estimate**: $\hat{\nabla} = -2e(n)\mathbf{x}(n)$
- **No ensemble averaging** — online adaptation

---

## 4. The Wiener Filter

### Optimal Linear Estimator (Wiener-Hopf)
$$\mathbf{R}_{xx}\mathbf{w}_o = \mathbf{r}_{dx} \;\Rightarrow\; \mathbf{w}_o = \mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$$
**Minimum MSE:** $J_{\min} = \sigma_d^2 - \mathbf{r}_{dx}^T\mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$

**Properties:** Needs known statistics (or infinite data), batch, benchmark for adaptive algorithms.

---

## 5. LMS Algorithm

### Algorithm
1. Initialize $\hat{\mathbf{w}}(0) = \mathbf{0}$
2. For $n = 1,2,\dots$:
   - $y(n) = \hat{\mathbf{w}}^T(n)\mathbf{x}(n)$
   - $e(n) = d(n) - y(n)$
   - $\hat{\mathbf{w}}(n+1) = \hat{\mathbf{w}}(n) + \eta\, e(n)\, \mathbf{x}(n)$

### LMS vs Wiener
| | Wiener | LMS |
|--|--------|-----|
| Statistics | Needs $\mathbf{R}_{xx}, \mathbf{r}_{dx}$ | None |
| Mode | Batch | Online |
| Computation | $O(m^3)$ | $O(m)$/step |
| Tracking | No | Yes |
| Convergence | Exact | Asymptotic |

---

## 6. Markov Model: Deviation from Wiener Filter

### Weight-Error Vector
$$\boldsymbol{\varepsilon}(n) = \mathbf{w}_o - \hat{\mathbf{w}}(n)$$

### Markov Model
$$\boldsymbol{\varepsilon}(n+1) = \mathbf{A}(n)\boldsymbol{\varepsilon}(n) + \mathbf{f}(n)$$
$$\mathbf{A}(n) = \mathbf{I} - \eta\mathbf{x}(n)\mathbf{x}^T(n), \quad \mathbf{f}(n) = -\eta\mathbf{x}(n)e_o(n)$$
$e_o(n) = d(n) - \mathbf{w}_o^T\mathbf{x}(n)$ (Wiener error)

### Mean Convergence
$$\mathbb{E}[\boldsymbol{\varepsilon}(n+1)] = (\mathbf{I} - \eta\mathbf{R}_{xx})\mathbb{E}[\boldsymbol{\varepsilon}(n)]$$
**Stable if:** $0 < \eta < \frac{2}{\lambda_{\max}(\mathbf{R}_{xx})}$

---

## 7. Langevin Equation & Brownian Motion

**Analogy:** LMS weight error ≈ Brownian particle in potential well.

**Langevin:** $\frac{dv}{dt} = -\gamma v + \Gamma(t)$

**Equipartition:** $\frac{1}{2}\mathbb{E}[v^2] = \frac{1}{2}k_B T$ per degree

**Misadjustment (excess MSE):**
$$M = \frac{J_{\text{excess}}}{J_{\min}} = \eta\, \text{tr}(\mathbf{R}_{xx}) \quad \text{(small $\eta$)}$$

---

## 8. Kushner's Direct-Averaging Method

**Averaged ODE:**
$$\frac{d}{dt}\hat{\mathbf{w}} = \eta \mathbb{E}[\mathbf{x}(d - \hat{\mathbf{w}}^T\mathbf{x})]$$

**Near $\mathbf{w}_o$:** $\frac{d}{dt}\boldsymbol{\varepsilon} = -\eta\mathbf{R}_{xx}\boldsymbol{\varepsilon}$

**Modal decomposition:** $\mathbf{R}_{xx} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T$
$$\frac{d}{dt}\boldsymbol{\varepsilon}_0 = -\eta\boldsymbol{\Lambda}\boldsymbol{\varepsilon}_0$$
Modes decay as $\exp(-\eta\lambda_i t)$

**Time constants:**
- Slowest: $\tau_{\text{conv}} = 1/(\eta\lambda_{\min})$
- Fastest: $\tau_{\text{search}} = 1/(\eta\lambda_{\max})$
- **Eigenvalue spread:** $\chi = \lambda_{\max}/\lambda_{\min}$ = conditioning

---

## 9. Statistical LMS Theory (Small $\eta$)

**Assumptions:** Small $\eta$, independence, stationary.

**Asymptotic ($n\to\infty$):**
- $\mathbb{E}[\hat{\mathbf{w}}] \to \mathbf{w}_o$ (unbiased)
- Weight-error covariance: $\mathbf{K}(\infty) = \frac{\eta}{2} J_{\min} \mathbf{I}$ (modal coords)
- **Misadjustment:** $M = \eta\, \text{tr}(\mathbf{R}_{xx})$

**Tradeoff:**
| Small $\eta$ | Large $\eta$ |
|--------------|--------------|
| Low $M$ | High $M$ |
| Slow convergence | Fast convergence |
| Stable | Risk of instability |

---

## 10. Virtues & Limitations of LMS

### Virtues
1. **Simple:** $O(m)$, no matrix inverse
2. **Robust:** Stable for $0 < \eta < 2/\lambda_{\max}$
3. **Adaptive:** Tracks nonstationary
4. **No statistics needed**

### Limitations
1. **Slow convergence** for large eigen-spread $\chi$
2. **Misadjustment** $M = \eta\text{tr}(\mathbf{R}_{xx})$
3. **$\eta$ tradeoff:** Can't optimize speed + accuracy
4. **Sensitive to input scaling**

---

## 11. Learning-Rate Annealing Schedules

**Need:** Fixed $\eta$ forces compromise → decrease $\eta$ over time.

### Common Schedules (Fig. 3.9)
1. **Search-then-converge (recommended):**
   $$\eta(n) = \frac{\tau}{n+\tau}\eta_0 \quad \text{or} \quad \eta(n) = \frac{\eta_0}{1+n/\tau}$$
2. **Robbins-Monro (optimal):**
   $$\sum \eta(n) = \infty, \quad \sum \eta^2(n) < \infty$$
   Satisfied by $\eta(n) \propto 1/n$

**Parameters:** $\eta_0 < 1/\text{tr}(\mathbf{R}_{xx})$, $\tau \approx 100$–$1000$ iterations

---

## Exam Equations Summary

| Topic | Key Equation |
|-------|--------------|
| LMS Update | $\hat{\mathbf{w}}(n+1) = \hat{\mathbf{w}}(n) + \eta e(n)\mathbf{x}(n)$ |
| Error | $e(n) = d(n) - \hat{\mathbf{w}}^T(n)\mathbf{x}(n)$ |
| Wiener | $\mathbf{w}_o = \mathbf{R}_{xx}^{-1}\mathbf{r}_{dx}$ |
| Mean Convergence | $0 < \eta < 2/\lambda_{\max}$ |
| Misadjustment | $M = \eta\, \text{tr}(\mathbf{R}_{xx})$ |
| Eigen-spread | $\chi = \lambda_{\max}/\lambda_{\min}$ |
| Mode time constant | $\tau_i = 1/(\eta\lambda_i)$ |
| Annealing (search-then-converge) | $\eta(n) = \frac{\tau}{n+\tau}\eta_0$ |
| Robbins-Monro | $\sum\eta=\infty$, $\sum\eta^2<\infty$ |

---

## Figures (Haykin Ch. 3)

| Fig | Content |
|-----|---------|
| 3.1 | Adaptive filtering config (unknown system + adaptive model) |
| 3.3 | LMS signal-flow graph (feedback in color) |
| 3.6 / 3.7 | LMS classification on double-moon ($d=1$ and $d=-4$) |
| 3.9 | Learning-rate annealing schedules |