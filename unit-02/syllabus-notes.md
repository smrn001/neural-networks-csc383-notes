# Unit 2 — Rosenblatt's Perceptron (Exam-Focused)

**Source:** Haykin, Ch. 1, pp. 47–67

---

## 1. Introduction

**Perceptron:** Single-layer, adjustable weights, hard-limiting activation.
- Input: $\mathbf{x} = [x_1,\dots,x_m]^T$
- Weights: $\mathbf{w} = [w_1,\dots,w_m]^T$, bias $b$
- Output: $y = \text{sign}(\mathbf{w}^T\mathbf{x} + b) \in \{-1,+1\}$
- **Decision boundary:** Hyperplane $\mathbf{w}^T\mathbf{x} + b = 0$
- **Only solves linearly separable problems**

---

## 2. Perceptron Algorithm

### Sequential (On-line) Learning
1. Initialize: $\mathbf{w}(0) = \mathbf{0}$, $b(0) = 0$
2. For each pattern $(\mathbf{x}(n), d(n))$, $d \in \{-1,+1\}$:
   - $y(n) = \text{sign}(\mathbf{w}^T(n)\mathbf{x}(n) + b(n))$
   - $e(n) = d(n) - y(n) \in \{-2, 0, +2\}$
   - **Update:**
     $$
     \mathbf{w}(n+1) = \mathbf{w}(n) + \eta\, e(n)\, \mathbf{x}(n)
     $$
     $$
     b(n+1) = b(n) + \eta\, e(n)
     $$
3. Stop when no errors in full epoch.

**Key:** Update only on misclassified patterns ($e \ne 0$). $\eta$ scales weights but doesn't affect final solution (usually $\eta=1$).

---

## 3. Perceptron Convergence Theorem

**Theorem:** If data linearly separable, algorithm converges in **finite steps**.

**Proof sketch (Novikoff):**
- Let $\mathbf{w}^*$ be solution with $\|\mathbf{w}^*\|=1$, margin $\gamma > 0$:
  $d_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*) \ge \gamma$
- $R = \max \|\mathbf{x}_i\|$
- After $k$ updates:
  1. $\mathbf{w}^T(k)\mathbf{w}^* \ge k\eta\gamma$ (grows linearly)
  2. $\|\mathbf{w}(k)\|^2 \le k\eta^2 R^2$ (grows quadratically)
- Combine: $k\eta\gamma \le \sqrt{k}\eta R \;\Rightarrow\; k \le (R/\gamma)^2$

**Exam:** State theorem, give bound $k_{\max} \le (R/\gamma)^2$, mention $\eta$ cancels out.

---

## 4. Perceptron vs Bayes Classifier (Gaussian Environment)

### Bayes Classifier (min error probability)
For Gaussian classes with **common covariance $\mathbf{\Sigma}$**:
$$
\mathbf{w}_B = \mathbf{\Sigma}^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2)
$$
$$
w_{B0} = -\frac{1}{2}(\boldsymbol{\mu}_1+\boldsymbol{\mu}_2)^T\mathbf{\Sigma}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2) + \ln\frac{P(\mathcal{C}_1)}{P(\mathcal{C}_2)}
$$

### Relation
| Perceptron | Bayes (Gaussian) |
|--------------|------------------|
| Finds **any** separating hyperplane | Finds **minimum-error** hyperplane |
| No distribution assumptions | Assumes Gaussian, common $\mathbf{\Sigma}$ |
| Finite steps | Needs statistics / infinite data |

**Exam:** Both are linear classifiers. Perceptron converges to *some* separator; Bayes gives *optimal* $\mathbf{w}_B = \mathbf{\Sigma}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$.

---

## 5. Batch Perceptron Algorithm

### Update per Epoch
1. Find misclassified set: $\mathcal{M}(k) = \{i : d_i(\mathbf{w}^T(k)\mathbf{x}_i + b(k)) \le 0\}$
2. **Batch correction:**
   $$
   \Delta \mathbf{w}(k) = \eta \sum_{i \in \mathcal{M}(k)} d_i \mathbf{x}_i
   $$
   $$
   \Delta b(k) = \eta \sum_{i \in \mathcal{M}(k)} d_i
   $$
3. $\mathbf{w}(k+1) = \mathbf{w}(k) + \Delta \mathbf{w}(k)$

### Properties
- Same convergence theorem applies
- Smoother trajectory, fewer oscillations
- Parallelizable
- Minimizes perceptron criterion: $J(\mathbf{w}) = -\sum_{i \in \mathcal{M}} d_i(\mathbf{w}^T\mathbf{x}_i + b)$

---

## Exam Equations Summary

| Topic | Key Equation |
|-------|--------------|
| Perceptron output | $y = \text{sign}(\mathbf{w}^T\mathbf{x} + b)$ |
| Sequential update | $\mathbf{w} \leftarrow \mathbf{w} + \eta (d-y)\mathbf{x}$, $b \leftarrow b + \eta(d-y)$ |
| Convergence bound | $k_{\max} \le (R/\gamma)^2$ |
| Bayes (Gaussian) | $\mathbf{w}_B = \mathbf{\Sigma}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$ |
| Batch update | $\Delta\mathbf{w} = \eta \sum_{i\in\mathcal{M}} d_i\mathbf{x}_i$ |
| Perceptron criterion | $J(\mathbf{w}) = -\sum_{i\in\mathcal{M}} d_i(\mathbf{w}^T\mathbf{x}_i + b)$ |

---

## Figures (Haykin Ch. 1)

| Fig | Content |
|-----|---------|
| 1.1 | Perceptron signal-flow graph |
| 1.4 | Decision boundary geometry (linearly separable) |
| 1.5 | Learning curves (convergence) |
| 1.8 | XOR pattern (4 corners of square — not separable) |
| 1.9 | Batch vs sequential trajectory |