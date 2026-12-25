# Unit 7 — Self-Organizing Maps

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction to self-organizing maps | Q1, Q8 | Short Q1 |
| Two basic feature-mapping models | Q1 | Short Q2, Short Q3 |
| Kohonen's SOM algorithm and learning parameters | Q1, Q2 | Short Q3, Short Q4 |
| Self-organizing map: algorithm, batch SOM, lattice dynamics | Q2 | Short Q4 |
| Properties of the feature map | Q3 | Short Q5, Short Q6, Short Q7 |
| Contextual maps and semantic maps | Q4 | Short Q8 |
| Hierarchical vector quantization | Q5 | Short Q9 |
| Kernel self-organizing map | Q6 | Short Q10, Short Q11 |
| Relationship between kernel SOM and KL divergence | Q7 | Short Q12 |
| Summary, practical guidelines, comparisons, open issues | Q8 | — |

---

# Section A — 10-mark long-answer questions

### Q1. Introduce self-organizing maps (Kohonen maps). Describe the two basic feature-mapping models, and explain Kohonen's SOM algorithm in terms of competition, cooperation, and adaptation, together with the neighborhood function and the learning-rate and neighborhood-width schedules. [10 marks]

**Answer.**

### 1. What is a self-organizing map?

**Self-organizing maps (SOMs)**, also known as **Kohonen maps**, are a class of **unsupervised neural networks** that perform **vector quantization** and **topology preservation**. They map high-dimensional input data onto a low-dimensional (typically 1D or 2D) lattice of neurons while preserving the topological structure of the input space.

An SOM is characterized by the following key properties:

- **Unsupervised learning:** no target outputs are provided.
- **Competitive learning:** neurons compete to respond to the input.
- **Cooperation:** the winning neuron excites its neighbors through a neighborhood function.
- **Adaptation:** the winning neuron and its neighbors update their weights toward the input.
- **Topology preservation:** similar inputs map to nearby neurons on the lattice.

Because of these properties, SOMs are used for **data visualization, clustering, dimensionality reduction, feature extraction, and semantic mapping**.

![Figure 9.1 — Two self-organized feature maps](images/fig-9-1.png)

### 2. Two basic feature-mapping models

#### (a) Self-organizing feature map (Willshaw & von der Malsburg, 1976)

This model consists of a **2D lattice of neurons with lateral connections** — **excitatory short-range** and **inhibitory long-range** connections. Input patterns activate a **"bubble" of activity** that moves across the lattice. The final activity pattern represents the feature map.

#### (b) Kohonen's self-organizing map (1982)

Kohonen simplified the Willshaw–von der Malsburg model in three ways:

1. It uses a **neighborhood function** $h_{j,i}$ instead of explicit lateral connections.
2. It updates the weights of the **winning neuron and its neighbors directly**.
3. It uses **two-phase learning**: an **ordering phase** with a large neighborhood, followed by a **convergence phase** with a small neighborhood.

![Figure 9.2 — Two-dimensional lattice of neurons](images/fig-9-2.png)

### 3. Kohonen's SOM algorithm: competition, cooperation, adaptation

For each input $\mathbf{x}(n)$, the algorithm performs three operations:

1. **Competition.** The winning (best-matching) neuron $i(\mathbf{x})$ is found as the neuron with minimum distance:

   $$i(\mathbf{x}) = \arg\min_j \|\mathbf{x} - \mathbf{w}_j\| \tag{9.3}$$

   The weight vectors $\mathbf{w}_j$ have the same dimension $m_0$ as the input vector $\mathbf{x}$ (Fig. 9.2).

2. **Cooperation.** A topological neighborhood function $h_{j,i}$ centered on the winning neuron $i$ determines how strongly each neuron $j$ cooperates. A standard choice is the **Gaussian neighborhood function**:

   $$h_{j,i}(\mathbf{x}) = \exp\left(-\frac{d_{j,i}^2}{2\sigma^2}\right) \tag{9.11}$$

   where $d_{j,i}$ is the **lattice distance** between neurons $j$ and $i$, and $\sigma$ is the width of the neighborhood. Figure 9.3 shows this Gaussian neighborhood function.

   ![Figure 9.3 — Gaussian neighborhood function](images/fig-9-3.png)

3. **Adaptation.** The weights of all neurons are moved toward the input, with the update weighted by the learning rate and the neighborhood function:

   $$\Delta \mathbf{w}_j = \eta h_{j,i(\mathbf{x})}(\mathbf{x} - \mathbf{w}_j) \tag{9.13}$$

   Explicitly, with iteration index $n$,

   $$\mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n)\bigl(\mathbf{x}(n) - \mathbf{w}_j(n)\bigr) \tag{9.13}$$

   Thus the winning neuron and its neighbors move toward $\mathbf{x}(n)$, while distant neurons are affected little or not at all.

### 4. Learning parameters and the two learning phases

Two parameters control the self-organization:

- **Learning rate** $\eta(n)$, which decays exponentially:

  $$\eta(n) = \eta_0 \exp(-n/\tau_\eta) \tag{9.6, 9.14}$$

- **Neighborhood width** $\sigma(n)$, which also decays exponentially:

  $$\sigma(n) = \sigma_0 \exp(-n/\tau_\sigma) \tag{9.14}$$

The training therefore has two phases:

- **Ordering phase** (approximately the first 1000 iterations): **large $\sigma$ and high $\eta$**, which establishes the **global ordering** of the map.
- **Convergence phase**: **small $\sigma$ and low $\eta$**, which performs **fine-tuning** of the map.

**Conclusion.** An SOM is an unsupervised, competitive, topology-preserving network that maps high-dimensional inputs onto a low-dimensional lattice. The Willshaw–von der Malsburg model uses lateral excitation and inhibition to form an activity bubble, whereas Kohonen's model replaces these lateral connections by a neighborhood function and trains in an ordering phase followed by a convergence phase. Each input is processed through competition, cooperation, and adaptation, using Eqs. (9.3), (9.11), and (9.13).

---

### Q2. Write the detailed self-organizing map algorithm and its batch variant. Explain the role of the lattice, and describe the computer experiments on lattice dynamics with uniform and Gaussian inputs. [10 marks]

**Answer.**

### 1. The lattice and the feature map

The neurons of an SOM are arranged on a discrete lattice $\mathcal{L}$, which is typically **1D or 2D**. Each neuron $j$ has a synaptic weight vector $\mathbf{w}_j$ of the same dimension $m_0$ as the input $\mathbf{x}$. The input space is mapped onto the lattice by assigning each input $\mathbf{x}$ to its winning neuron $i(\mathbf{x})$ (Eq. 9.3); the lattice position of the winning neuron and its weight vector $\mathbf{w}_i$ are related through the feature map (Fig. 9.4).

![Figure 9.4 — Relationship between feature map and weight vector of winning neuron](images/fig-9-4.png)

### 2. Detailed SOM algorithm

1. **Initialization.** Initialize the weight vectors $\mathbf{w}_j(0)$ randomly with small values.
2. **Epoch loop.** For each epoch, iterate through the training samples:
   - Present the input $\mathbf{x}(n)$.
   - Find the winning neuron:

     $$i(\mathbf{x}) = \arg\min_j \|\mathbf{x}(n) - \mathbf{w}_j(n)\| \tag{9.3}$$

   - Update all neurons:

     $$\mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n)\bigl(\mathbf{x}(n) - \mathbf{w}_j(n)\bigr) \tag{9.13}$$

   - Decay $\eta(n)$ and $\sigma(n)$ according to their schedules:

     $$\eta(n) = \eta_0 \exp(-n/\tau_\eta), \qquad \sigma(n) = \sigma_0 \exp(-n/\tau_\sigma) \tag{9.6, 9.14}$$
3. **Stopping.** Stop after a fixed number of iterations or when convergence is reached.

The ordering phase uses a large neighborhood and high learning rate to organize the lattice globally; the convergence phase uses a small neighborhood and low learning rate to fine-tune the weight vectors.

### 3. Batch SOM variant

In the online algorithm, weights are changed after each input. In the **batch SOM**, updates are accumulated over the entire epoch instead of being applied pattern by pattern:

$$\mathbf{w}_j^{\text{new}} = \frac{\sum_{n=1}^{N} h_{j,i(\mathbf{x}(n))}\mathbf{x}(n)}{\sum_{n=1}^{N} h_{j,i(\mathbf{x}(n))}} \tag{9.23}$$

The batch variant has two advantages: it converges faster and it requires **no learning-rate schedule**. It is equivalent to **Lloyd's algorithm** for vector quantization with neighborhood smoothing. In words, each neuron's new weight vector is the weighted average of the input samples, where the weights are its neighborhood-function values relative to each sample's winning neuron.

### 4. Computer experiments on lattice dynamics

The notes describe computer experiments on a **2D lattice of $24\times 24$ neurons** with **2D input data** to disentangle lattice dynamics.

#### Experiment 1: Uniform input distribution

- The input is uniformly distributed in $[0,1]^2$.
- The initial weights are random.
- The lattice evolves from a random state to an **ordered state whose density matches the uniform input density**.
- The **ordering phase** (large $\sigma$) organizes the global topology, while the **convergence phase** (small $\sigma$) fine-tunes it.

Figure 9.8 illustrates the 2D lattice evolution: (a) the input data distribution, (b) the initial lattice, (c) the lattice after the ordering phase, and (d) the lattice after the convergence phase.

![Figure 9.8 — 2D lattice evolution: (a) input data, (b) initial, (c) ordering phase end, (d) convergence phase end](images/fig-9-8.png)

#### Experiment 2: Non-uniform (Gaussian) input

- The input follows a **Gaussian distribution**.
- The lattice **contracts toward the high-density region at the center**.
- The density-matching behavior is observed as the magnification factor $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/3}$ (Eqs. 9.27–9.29).

Figure 9.9 shows the corresponding 1D lattice evolution: (a) the distribution of the 2D input data, (b) the initial 1D lattice, (c) the end of the ordering phase, and (d) the end of the convergence phase.

![Figure 9.9 — 1D lattice evolution](images/fig-9-9.png)

Figure 9.15 also displays the evolution of a $24\times24$ lattice over time for a uniform input distribution, with kernel weights on the left and kernel widths on the right.

![Figure 9.15 — Evolution of 24×24 lattice over time](images/fig-9-15.png)

**Conclusion.** The SOM algorithm repeatedly finds the winning neuron, updates all neurons in proportion to the neighborhood function, and anneals the learning rate and neighborhood width. Its batch form replaces the online update by a weighted average (Eq. 9.23) and resembles Lloyd's algorithm with neighborhood smoothing. The computer experiments show that the lattice starts randomly, becomes globally ordered in the ordering phase, and matches the input density in the convergence phase, contracting toward high-density regions for a Gaussian input.

---

### Q3. Discuss the four fundamental properties of the self-organizing feature map. Derive the density-matching property through the noisy encoder–decoder model, establish the correspondence in Table 9.1, and explain the magnification factor. [10 marks]

**Answer.**

### 1. Four fundamental properties of the feature map

According to Kohonen (1982) and Ritter and Schulten (1986), the self-organizing feature map has four fundamental properties:

1. **Approximation of the input space (density matching).**
2. **Topology preservation (topological ordering).**
3. **Feature selection.**
4. **Distortion minimization.**

Figure 9.5 illustrates the relationship between the feature map and the weight vector of the winning neuron used in the encoder–decoder interpretation of Property 1.

![Figure 9.5 — Encoder–decoder model for Property 1](images/fig-9-5.png)

### 2. Property 1: Approximation of the input space (density matching)

The feature map $\mathcal{L}$ approximates the input probability density $p_{\mathbf{X}}(\mathbf{x})$:

- The neurons distribute themselves so as to **match the input density**.
- Regions with **high $p_{\mathbf{X}}(\mathbf{x})$ receive more neurons** than regions with low density.
- In the **encoder–decoder view** (Fig. 9.5), the SOM acts as an **encoder** $\mathbf{x} \to i(\mathbf{x})$, which maps the input to the winning neuron index, followed by a **decoder** $i \to \mathbf{w}_i$, which reconstructs the input by the winning weight vector.

### 3. Property 2: Topology preservation (topological ordering)

The mapping $\mathbf{x} \to i(\mathbf{x})$ is **continuous**:

- Similar inputs map to **nearby neurons** on the lattice.
- The topology of the input space is preserved by the lattice ordering.
- A **topological defect** occurs if the mapping folds, in which case the topology is violated.

### 4. Property 3: Feature selection

The SOM selects the **most significant features** for mapping. This is similar to PCA in that the map responds to directions of high variance in the input space, but the SOM performs a **nonlinear** version of feature selection. The map is sensitive to directions of high variance in the input space.

### 5. Property 4: Distortion minimization

The SOM minimizes the average **quantization error**, or **distortion**:

$$\mathcal{D} = \int p_{\mathbf{X}}(\mathbf{x}) \min_j \|\mathbf{x} - \mathbf{w}_j\|^2\, d\mathbf{x} \tag{9.16}$$

For a discrete lattice, this is exactly **vector quantization**: the winning neuron is the nearest codebook vector and the distortion is the average squared distance to the nearest weight vector.

### 6. Noisy encoder–decoder model for Property 1

To derive density matching, the SOM is interpreted through a **noisy encoder–decoder model** (Fig. 9.6). An additive noise model is used:

$$\mathbf{y} = \mathbf{x} + \boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$$

The model has two parts:

- **Encoder:** $\mathbf{x} \to i(\mathbf{x})$, which is a quantization of the input into an index.
- **Decoder:** $i \to \mathbf{c}(i) = \mathbf{w}_i$, which reconstructs the input from the codebook vector.

The **average distortion** of this noisy encoder–decoder model is

$$\mathcal{D}_1 = \mathbb{E}\left[\left\|\mathbf{x} - \mathbf{c}\bigl(i(\mathbf{x} + \boldsymbol{\varepsilon})\bigr)\right\|^2\right] \tag{9.19}$$

Minimizing $\mathcal{D}_1$ yields the SOM update rule (Eq. 9.13); the SOM learning rule is therefore **stochastic gradient descent on $\mathcal{D}_1$**.

![Figure 9.6 — Noisy encoder–decoder model](images/fig-9-6.png)

Figure 9.7 illustrates the two-dimensional distributions produced by (a) a linear input–output mapping and (b) a nonlinear input–output mapping; the SOM is a nonlinear mapping of this kind.

![Figure 9.7 — (a) Linear mapping distribution; (b) Nonlinear mapping distribution](images/fig-9-7.png)

### 7. Table 9.1 — Correspondence between the SOM and the noisy encoder–decoder

| SOM element | Encoder–decoder counterpart |
|---|---|
| Input $\mathbf{x}$ | Source signal |
| Winning neuron $i(\mathbf{x})$ | Encoder output (quantized index) |
| Weight $\mathbf{w}_i$ | Decoder codebook vector $\mathbf{c}(i)$ |
| Neighborhood $h_{j,i}$ | Noise-induced cooperation |
| Update $\Delta \mathbf{w}_j$ | Gradient descent on distortion |

Thus the competitive winner selection corresponds to encoding, the winning weight vector to decoding, and the neighborhood cooperation to the smoothing induced by noise in the encoder–decoder model.

### 8. Density matching and the magnification factor

For a **1D lattice** and a scalar input, the number of neurons per unit input space — the magnification factor $m(x)$ — satisfies

$$m(x) \propto p_X(x)^{1/3} \tag{9.27, 9.28, 9.29}$$

For a **$d$-dimensional lattice**, this generalizes to

$$m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$$

Hence high-density regions receive proportionally more neurons, but the exponent is less than one, so the neuron density does not grow as fast as the input density itself.

**Conclusion.** The SOM has four basic properties: approximation of the input distribution, topology preservation, feature selection, and distortion minimization. In the noisy encoder–decoder interpretation, the encoder maps the input to a winning index and the decoder reconstructs it through the corresponding weight vector; the average distortion of Eq. (9.19) is minimized by the SOM update, with the correspondence summarized in Table 9.1. The resulting density matching gives the magnification law $m(x) \propto p_X(x)^{1/3}$ for a 1D lattice, or $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$ for a $d$-dimensional lattice.

---

### Q4. Explain contextual maps. How is temporal context incorporated into the SOM, and how is the map applied to build a semantic map? Discuss the animal-attribute experiment and the three semantic regions. [10 marks]

**Answer.**

### 1. Concept of contextual maps

**Contextual maps** use **temporal context** — information from past inputs — to influence the formation of the current map. In the ordinary SOM, each input $\mathbf{x}(n)$ is presented independently of the inputs that preceded it. In a contextual map, the input is augmented with a **context vector** that represents the recent history of the input sequence.

### 2. Architecture of a contextual map

At time step $n$, the map receives two quantities:

- the current input $\mathbf{x}(n)$, and
- the context vector $\mathbf{c}(n)$.

The context vector is computed by a **leaky integrator**:

$$\mathbf{c}(n) = \alpha \mathbf{c}(n-1) + (1-\alpha)\mathbf{x}(n-1)$$

Thus the context is a weighted blend of the previous context $\mathbf{c}(n-1)$ and the previous input $\mathbf{x}(n-1)$. The SOM is then trained on the **augmented input**

$$\begin{bmatrix}\mathbf{x}(n)\\ \mathbf{c}(n)\end{bmatrix}$$

The SOM's competition, cooperation, and adaptation steps are applied to this augmented vector, so both the current input and its temporal history influence the winning neuron and the weight updates. Two inputs that are identical at the current step but occur in different temporal contexts are therefore presented as different augmented inputs, and the map can organize them differently.

### 3. Application to semantic maps

Contextual maps are applied to build a **semantic map**. The network is trained on **animal names together with attributes** (Table 9.2 of the notes). The input representation combines the name and attribute information in the augmented context formulation, so that animals with similar attributes are represented by similar input vectors.

The unit notes summarize Table 9.2 as a table of **animal names and attributes**; for example, the first entries list an animal together with attributes such as **size** and **speed** — Eagle (small, fast) and Lion (large, fast) — and the complete table contains the remaining animals and attributes.

Figure 9.10 shows the resulting feature map with **labeled neurons** having the strongest responses to their respective inputs.

![Figure 9.10 — Feature map with labeled neurons](images/fig-9-10.png)

### 4. The semantic map and its three regions

Training produces a **semantic map** in which **similar animals cluster together**. Figure 9.11 shows the semantic map obtained through **simulated electrode penetration mapping**. It has three labeled regions:

- **Birds** — shown in white.
- **Peaceful** animals — shown in grey.
- **Hunters** — shown in red.

![Figure 9.11 — Semantic map (birds=white, peaceful=grey, hunters=red)](images/fig-9-11.png)

The clustering in the semantic map demonstrates that the contextual SOM groups animals according to their attributes rather than according to their names alone: animals that share similar attribute patterns fall in the same or adjacent regions of the lattice. This is the topology-preservation and feature-selection behavior of the SOM operating on context-augmented inputs.

**Conclusion.** Contextual maps enrich the SOM with temporal information by augmenting the current input $\mathbf{x}(n)$ with a leaky-integrator context vector $\mathbf{c}(n)=\alpha\mathbf{c}(n-1)+(1-\alpha)\mathbf{x}(n-1)$. Trained on the augmented vector $[\mathbf{x}(n);\mathbf{c}(n)]$, the map can exploit both present and past inputs. Applied to animal names and attributes, the contextual SOM produces a semantic map in which birds (white), peaceful animals (grey), and hunters (red) form distinct but topologically organized regions, with similar animals clustering together.

---

### Q5. Explain hierarchical vector quantization. Why is it needed, and how does two-stage VQ with encoder–decoder work? Derive its codebook structure and compare its complexity with single-stage VQ. [10 marks]

**Answer.**

### 1. Motivation for hierarchical vector quantization

**Vector quantization (VQ)** represents an input vector by the index of the nearest codevector in a codebook. A **single-stage VQ** — which is the quantization interpretation of the SOM — requires **many codebook vectors** when the input data are high-dimensional. The size of a single codebook therefore grows rapidly, and the required number of codevectors becomes impractical.

**Hierarchical vector quantization** solves this problem by **splitting the quantization into multiple stages**, so that the total quantization task is decomposed into simpler stages. This reduces the complexity of the quantizer.

### 2. Single-stage vector quantization

In a single-stage VQ, one vector quantizer maps the input $\mathbf{x}$ directly to an index, and the decoder reconstructs the input from the corresponding codevector. Figure 9.12a shows a single-stage vector quantizer with a four-dimensional input.

![Figure 9.12 — (a) Single-stage VQ; (b) Two-stage hierarchical VQ](images/fig-9-12.png)

### 3. Two-stage vector quantization (Luttrell, 1989)

The **two-stage hierarchical VQ** uses two vector quantizers in cascade:

1. **First stage:** the vector quantizer $Q_1$ maps the input $\mathbf{x}$ to an index $i$:

   $$\mathbf{x} \longrightarrow i$$

2. **Second stage:** the vector quantizer $Q_2$ maps the **residual** $\mathbf{x} - \mathbf{w}_i$ to an index $j$:

   $$\mathbf{x} - \mathbf{w}_i \longrightarrow j$$

3. **Codebook:** the overall codevector is the sum of the two stage codevectors:

   $$\mathbf{w}_i + \mathbf{v}_j$$

Figure 9.12b shows the two-stage hierarchical VQ using two-input vector quantizers.

### 4. Two-stage encoding and decoding

The two-stage system has a simple encoder–decoder structure:

- **Encoder:** maps the input to a pair of indices,

  $$\mathbf{x} \longrightarrow (i, j)$$

- **Decoder:** reconstructs the input from the pair of indices,

  $$(i, j) \longrightarrow \mathbf{w}_i + \mathbf{v}_j$$

Thus the coarse reconstruction $\mathbf{w}_i$ from the first stage is refined by the second-stage vector $\mathbf{v}_j$. The two-stage encoding therefore reduces the **codebook size from $K$ to $K_1 + K_2$ for the same distortion**, where $K_1$ and $K_2$ are the numbers of codevectors in the two stages. Instead of needing a single codebook whose size grows combinatorially, the complexity is **additive, $K_1 + K_2$**, rather than the **product $K_1 \times K_2$** that would be required to represent all combinations of two independent stages.

Figure 9.13 shows two-stage encoding–decoding results using the binary tree from Fig. 9.12, for compression of correlated Gaussian noise with $\rho = 0.85$.

![Figure 9.13 — Two-stage encoding–decoding results](images/fig-9-13.png)

### 5. Comparison of single-stage and two-stage VQ

| Point | Single-stage VQ | Two-stage hierarchical VQ |
|---|---|---|
| Quantizer structure | One vector quantizer $Q_1$ | Cascade of $Q_1$ and $Q_2$ |
| Stage 1 | Maps $\mathbf{x} \to i$ | Maps $\mathbf{x} \to i$ with codevector $\mathbf{w}_i$ |
| Stage 2 | — | Maps residual $\mathbf{x} - \mathbf{w}_i \to j$ with codevector $\mathbf{v}_j$ |
| Overall codevector | Single codebook entry | Sum $\mathbf{w}_i + \mathbf{v}_j$ |
| Encoder output | Index $i$ | Index pair $(i, j)$ |
| Decoder | Codebook lookup | Lookup and addition, $(i,j) \to \mathbf{w}_i + \mathbf{v}_j$ |
| Codebook size / complexity | Large codebook $K$ | Reduced to $K_1 + K_2$ for the same distortion; $K_1 + K_2$ instead of $K_1 \times K_2$ |
| Example | Fig. 9.12a (four-dimensional input) | Fig. 9.12b, binary tree, correlated Gaussian noise $\rho = 0.85$ (Fig. 9.13) |

**Conclusion.** Hierarchical VQ is needed because a single-stage VQ requires a very large codebook for high-dimensional data. In the two-stage scheme of Luttrell, the first quantizer encodes the input as $\mathbf{w}_i$ and the second quantizer encodes the residual $\mathbf{x}-\mathbf{w}_i$ as $\mathbf{v}_j$, giving the composite codevector $\mathbf{w}_i+\mathbf{v}_j$. The encoder sends the index pair $(i,j)$ and the decoder reconstructs $\mathbf{w}_i+\mathbf{v}_j$, reducing the codebook requirement for the same distortion from a product-type complexity $K_1\times K_2$ to the additive complexity $K_1+K_2$.

---

### Q6. Explain the kernel self-organizing map. Define the kernel-induced distance, derive the Gaussian kernel and the competition rule, write the weight and width adaptation equations, and explain the information-theoretic objective. [10 marks]

**Answer.**

### 1. Motivation

The standard SOM uses the **Euclidean distance** $\|\mathbf{x} - \mathbf{w}_j\|$ to find the winning neuron. The **kernel SOM** replaces this distance by a **kernel-induced distance** in a feature space $\mathcal{F}$. This allows a nonlinear distance measure without explicitly working in the high-dimensional feature space.

### 2. Kernel-induced distance

Let $\boldsymbol{\varphi}(\mathbf{x})$ denote the mapping of the input into the feature space $\mathcal{F}$, and let $k(\cdot,\cdot)$ be a positive definite kernel function. The squared kernel-induced distance is

$$d^2(\mathbf{x}, \mathbf{w}_j) = \|\boldsymbol{\varphi}(\mathbf{x}) - \boldsymbol{\varphi}(\mathbf{w}_j)\|^2 = k(\mathbf{x}, \mathbf{x}) + k(\mathbf{w}_j, \mathbf{w}_j) - 2k(\mathbf{x}, \mathbf{w}_j)$$

where $k(\cdot,\cdot)$ is a positive definite kernel, for example a Gaussian kernel. The distance is computed entirely through kernel evaluations, so the feature mapping need not be constructed explicitly.

### 3. Gaussian kernel

The Gaussian kernel used in the unit notes is

$$k(\mathbf{x}, \mathbf{w}_i) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.44}$$

Here $\sigma_i$ is the kernel width associated with neuron $i$. Unlike the fixed neighborhood width of the standard SOM, each neuron in the kernel SOM has its **own adaptive kernel width $\sigma_i$**.

### 4. Kernel SOM algorithm

1. **Competition.** The winning neuron is the one that **maximizes the kernel output**:

   $$i(\mathbf{x}) = \arg\max_j y_j(\mathbf{x}), \qquad y_j = k(\mathbf{x}, \mathbf{w}_j, \sigma_j) \tag{9.61}$$

   This replaces the minimum-Euclidean-distance rule of Eq. (9.3) by a maximum-kernel-response rule, which gives a **soft competition** among neurons via the kernel outputs.

2. **Weight update.** The weights are updated by gradient ascent on mutual information:

   $$\Delta \mathbf{w}_j = \eta h_{j,i} \frac{\partial y_i}{\partial \mathbf{w}_i} \tag{9.55, 9.56}$$

   The neighborhood function $h_{j,i}$ still provides cooperation, while the derivative of the winning kernel output determines the direction and magnitude of the weight change.

3. **Kernel width update.** The width of the winning kernel is adapted by

   $$\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \tag{9.58, 9.59}$$

   where $H(Y_i)$ is the differential entropy of the output $Y_i$.

### 5. Information-theoretic objective

The kernel SOM is motivated by **maximizing mutual information**. The output entropy $H(Y_i)$ is maximized when the outputs are **uniformly distributed**. The relevant quantities are:

- Differential entropy of the output:

  $$H(Y_i) = -\int p_{Y_i}(y_i)\log p_{Y_i}(y_i)\,dy_i \tag{9.34}$$

- Kernel density estimate of the output density:

  $$p_{Y_i}(y) = \frac{1}{N}\sum k(y, y_j) \tag{9.46}$$

Maximizing the output entropy (equivalently, mutual information) therefore spreads the kernel outputs so that they cover the input distribution uniformly, while the weights move to represent that distribution.

### 6. Kernel width adaptation

For the kernel width, the entropy gradient leads to the approximation

$$\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \approx \eta \frac{1}{\sigma_i}\left[\frac{\mathbb{E}\left[\|\mathbf{x} - \mathbf{w}_i\|^2\right]}{m\sigma_i^2} - 1\right] \tag{9.57, 9.58}$$

The bracket compares the mean squared distance of inputs from the winner with the expected scale $m\sigma_i^2$, where $m$ is the input dimension. Consequently:

- $\sigma_i$ **increases** if the output is **too concentrated**.
- $\sigma_i$ **decreases** if the output is **too spread**.

Figure 9.14 shows plots versus distance $r$ for unit variance and increasing dimensionality $m = 1, 2, 3, \dots$. Figure 9.15 shows the evolution of a $24\times 24$ kernel SOM lattice over time for a uniform input distribution: the left panel shows the kernel weights and the right panel shows the kernel widths, with time measured by the iteration number.

![Figure 9.14 — Plots vs distance r for unit variance, increasing m](images/fig-9-14.png)

![Figure 9.15 — Evolution of 24×24 kernel SOM lattice](images/fig-9-15.png)

### 7. Advantages of the kernel SOM

The kernel SOM has four main advantages:

- **Nonlinear distance** through the kernel trick.
- **Adaptive kernel widths** $\sigma_i$ per neuron.
- **Information-theoretic objective:** maximize output entropy / mutual information.
- **Soft competition** through kernel outputs.

**Conclusion.** The kernel SOM replaces Euclidean competition by a kernel-induced distance in a feature space $\mathcal{F}$, using the Gaussian kernel of Eq. (9.44). The winner maximizes the kernel output (Eq. 9.61), the weights follow the mutual-information gradient ascent of Eqs. (9.55, 9.56), and each kernel width adapts through the output-entropy gradient of Eqs. (9.58, 9.59), approximately by Eq. (9.57, 9.58). The objective is to maximize mutual information and thereby spread the outputs uniformly over the input distribution.

---

### Q7. Establish the relationship between the kernel self-organizing map and Kullback–Leibler divergence minimization. Write the KL objective, the Parzen-window density estimate, and the gradient-descent updates for weights and widths; compare the two frameworks. [10 marks]

**Answer.**

### 1. KL divergence as an objective

The kernel SOM can be interpreted as minimizing the **Kullback–Leibler (KL) divergence** between the true input density $p_X(\mathbf{x})$ and an estimated density $\hat{p}_X(\mathbf{x})$:

$$D_{KL}(p_X \,\|\, \hat{p}_X) = \int p_X(\mathbf{x}) \log \frac{p_X(\mathbf{x})}{\hat{p}_X(\mathbf{x})}\, d\mathbf{x} \tag{9.65}$$

The KL divergence is a measure of the information lost when the estimated density is used in place of the true density. Minimizing it drives the estimate $\hat{p}_X$ toward the true input density $p_X$. Unlike the entropy objective, which is maximized with respect to the map outputs, here the map parameters are adjusted to minimize the divergence of the estimated input density from the true input density.

### 2. Estimated density by Parzen windows

The estimated density is formed by a **Parzen-window** sum over the $l$ neurons of the map, each contributing a Gaussian kernel centered at its weight vector $\mathbf{w}_i$ with width $\sigma_i$:

$$\hat{p}_X(\mathbf{x}; \mathbf{w}_i, \sigma_i) = \frac{1}{l}\sum_{i=1}^{l}\exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.66}$$

Each neuron therefore acts as a local Gaussian bump in input space; the sum of all bumps is the map's estimate of the input distribution. The locations $\mathbf{w}_i$ and widths $\sigma_i$ of these bumps are the parameters to be optimized.

### 3. Gradient descent on the KL divergence

Minimizing $D_{KL}$ by gradient descent gives the following updates for the weight vector and the kernel width of neuron $i$:

- **Weight update:**

  $$\Delta \mathbf{w}_i = \eta \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} \mid \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \frac{\mathbf{x} - \mathbf{w}_i}{\sigma_i^2}\, d\mathbf{x} \tag{9.69}$$

- **Width update:**

  $$\Delta \sigma_i = \eta \frac{1}{\sigma_i^3} \int p_X(\mathbf{x}) \frac{\hat{p}_X(\mathbf{x} \mid \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})} \left(\|\mathbf{x} - \mathbf{w}_i\|^2 - m\sigma_i^2\right) d\mathbf{x} \tag{9.70}$$

In both equations, the factor

$$\frac{\hat{p}_X(\mathbf{x} \mid \mathbf{w}_i, \sigma_i)}{\hat{p}_X(\mathbf{x})}$$

acts as a **responsibility**: it measures how much of the estimated density at $\mathbf{x}$ is attributed to neuron $i$. The weight update moves neuron $i$ toward inputs for which it is responsible, scaled by the inverse squared width. The width update compares the squared distance of those inputs from $\mathbf{w}_i$ with $m\sigma_i^2$: it increases or decreases $\sigma_i$ so that the neuron's kernel scale matches the spread of the data it represents.

### 4. Connection to the kernel SOM

The kernel SOM updates (Eqs. 9.55, 9.56, 9.58, 9.59) **approximate the KL-divergence gradient** when two conditions hold:

- The neighborhood function $h_{j,i}$ is **broad**.
- The kernel outputs $y_i$ approximate **posterior probabilities**.

Under these conditions, the kernel-SOM competition, weight update, and width update correspond to the responsibility-weighted gradient updates of KL minimization.

### 5. Correspondence between kernel SOM and KL minimization

| Kernel SOM | KL divergence minimization |
|---|---|
| Winner-take-all | Responsibility $\dfrac{\hat{p}_X(\mathbf{x} \mid \mathbf{w}_i)}{\hat{p}_X(\mathbf{x})}$ |
| Weight update | Gradient with respect to $\mathbf{w}_i$ |
| Width update | Gradient with respect to $\sigma_i$ |

The table extends the encoder–decoder correspondence of Table 9.1 to the kernel setting: the hard winner-take-all selection of the standard SOM is replaced by the soft responsibility factor, and the two adaptation rules are the gradients of the KL objective with respect to the weight and width parameters.

### 6. Comparison of the two frameworks

| Point | Kernel SOM | KL divergence minimization |
|---|---|---|
| Basic element | Kernel function $k(\mathbf{x}, \mathbf{w}_i, \sigma_i)$ per neuron | Parzen-window density estimate $\hat{p}_X(\mathbf{x})$ |
| Objective | Maximize mutual information / output entropy $H(Y_i)$ | Minimize $D_{KL}(p_X \| \hat{p}_X)$ |
| Winner selection | $i(\mathbf{x}) = \arg\max_j y_j(\mathbf{x})$ (Eq. 9.61) | Responsibility-weighted contribution of neuron $i$ |
| Weight adaptation | $\Delta\mathbf{w}_j = \eta h_{j,i}\,\partial y_i/\partial\mathbf{w}_i$ (Eqs. 9.55, 9.56) | $\Delta\mathbf{w}_i$ by Eq. (9.69) |
| Width adaptation | $\Delta\sigma_i = \eta\,\partial H(Y_i)/\partial\sigma_i$ (Eqs. 9.58, 9.59) | $\Delta\sigma_i$ by Eq. (9.70) |
| Relation | Approximates the KL gradient when $h_{j,i}$ is broad and $y_i$ approximate posterior probabilities | Exact gradient of the KL objective |
| Nature of competition | Soft competition through kernel outputs | Soft responsibility through density ratio |

**Conclusion.** KL-divergence minimization provides a theoretical foundation for the kernel SOM. The KL objective of Eq. (9.65), with the Parzen-window density estimate of Eq. (9.66), leads to the responsibility-weighted gradient updates of Eqs. (9.69) and (9.70) for the weights and widths. When the neighborhood function is broad and the kernel outputs approximate posterior probabilities, the kernel-SOM updates of Eqs. (9.55, 9.56, 9.58, 9.59) approximate these KL gradients, with winner-take-all replaced by the responsibility factor.

---

### Q8. Summarize the properties of the SOM, the advantages of the kernel SOM, practical guidelines for parameter selection, the comparison of SOM with K-means, PCA, and MLP, and the open issues. [10 marks]

**Answer.**

### 1. Summary of SOM properties

| Property | Description |
|---|---|
| **Vector quantization** | Minimizes distortion $\mathcal{D} = \int p_X(\mathbf{x})\min_j \|\mathbf{x} - \mathbf{w}_j\|^2\,d\mathbf{x}$ (Eq. 9.16) |
| **Topology preservation** | Continuous mapping $\mathbf{x} \to i(\mathbf{x})$; similar inputs map to nearby neurons |
| **Density matching** | Magnification factor $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$ (Eqs. 9.27–9.29 for 1D: $m(x)\propto p_X(x)^{1/3}$) |
| **Feature selection** | Picks the most significant input features; responds to directions of high variance |
| **Unsupervised** | No labeled data needed |

The SOM combines **competitive learning, cooperation, and adaptation**. Its algorithm proceeds as winner-take-all selection, neighborhood cooperation, and weight update toward the input, with an **ordering phase** (large $\sigma$, high $\eta$) followed by a **convergence phase** (small $\sigma$, low $\eta$).

### 2. Advantages of the kernel SOM

- **Nonlinear distance** through the kernel trick.
- **Adaptive kernel widths** $\sigma_i$ for each neuron.
- **Information-theoretic objective:** maximize output entropy / mutual information, or minimize KL divergence.
- **Soft competition** through the kernel outputs.

### 3. Practical guidelines for parameter selection

| Parameter | Recommendation |
|---|---|
| Lattice size | $5\times5$ to $50\times50$; 1D for simple problems, 2D for visualization |
| Neighborhood $\sigma_0$ | Start with $\sigma_0 \approx \max(\text{lattice dimension})/2$ |
| Learning rate $\eta_0$ | $0.1$–$0.5$; decay to $0.01$ |
| Iterations | $100\times$ neurons for ordering, $500\times$ neurons for convergence |
| Kernel type | Gaussian (most common) |
| Kernel width initialization | $\sigma_i \approx$ average neighbor distance |

These guidelines reflect the role of the scheduling parameters: a large initial neighborhood and learning rate establish global order, while their decay allows fine convergence without destroying the ordering. For the kernel SOM, the kernel width is initialized near the average distance between neighboring neurons and then adapted by the entropy-gradient rule.

### 4. Comparison of SOM with other methods

| Aspect | SOM | K-means | PCA | MLP |
|---|---|---|---|---|
| Topology | Yes | No | No | No |
| Nonlinear | Yes | No | Linear | Yes |
| Supervision | Unsupervised | Unsupervised | Unsupervised | Supervised |
| Visualization | Excellent | Poor | Good | Poor |
| Scaling | $O(N)$ | $O(N)$ | $O(N)$ | $O(N^2)$ |

The SOM is distinguished by its **topology preservation** and **visualization** capability, and it is both **nonlinear** and **unsupervised**. K-means also performs unsupervised clustering and has similar $O(N)$ scaling, but it does not preserve a topological ordering and is not nonlinear in the SOM sense; PCA is a linear unsupervised method with good visualization but no topology; the MLP is a supervised nonlinear network with poorer visualization and quadratic scaling.

### 5. Open issues

Several issues remain unresolved in the theory and practice of SOMs:

- **Convergence proof:** a convergence proof exists only for the **1D lattice** (Cottrell & Fort, 1987).
- **Metastable states:** the map can become trapped in a **non-optimal topology**.
- **Parameter sensitivity:** the schedules for $\eta$ and $\sigma$ are critical to successful training.
- **High-dimensional data:** the **curse of dimensionality** affects the map; the **kernel SOM** helps to address this issue.

**Conclusion.** The SOM is an unsupervised, nonlinear, topology-preserving vector quantizer with excellent visualization properties, density matching $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$, feature selection, and distortion minimization. The kernel SOM adds nonlinear kernel distances, per-neuron adaptive widths, an information-theoretic objective, and soft competition. Practical training requires careful choice of lattice size, initial neighborhood, learning rate, iteration counts, and kernel width. Compared with K-means, PCA, and MLP, the SOM is unique in preserving topology and offering excellent visualization. Open issues include convergence proofs beyond the 1D case, metastable states, parameter sensitivity, and the curse of dimensionality.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Define a self-organizing map. List its key properties and applications. [5 marks]

**Answer.**

A **self-organizing map (SOM)**, also called a **Kohonen map**, is a class of **unsupervised neural networks** that performs **vector quantization** and **topology preservation**. It maps high-dimensional input data onto a low-dimensional (typically 1D or 2D) lattice of neurons while preserving the topological structure of the input space.

**Key properties:**

- **Unsupervised learning:** no target outputs are provided.
- **Competitive learning:** neurons compete to respond to the input.
- **Cooperation:** the winning neuron excites its neighbors via the neighborhood function.
- **Adaptation:** the winning neuron and its neighbors update their weights toward the input.
- **Topology preservation:** similar inputs map to nearby neurons on the lattice.

**Applications:** data visualization, clustering, dimensionality reduction, feature extraction, and semantic mapping.

**Conclusion.** An SOM is an unsupervised competitive network that maps high-dimensional inputs onto a topology-preserving low-dimensional lattice for visualization, clustering, dimensionality reduction, feature extraction, and semantic mapping.

---

### Short Q2. Compare the two basic feature-mapping models of self-organization. [5 marks]

**Answer.**

The two basic feature-mapping models are the **self-organizing feature map of Willshaw and von der Malsburg (1976)** and **Kohonen's self-organizing map (1982)**.

The Willshaw–von der Malsburg model is a **2D lattice of neurons with lateral connections**: **excitatory short-range** connections and **inhibitory long-range** connections. Input patterns activate a **"bubble" of activity** that moves across the lattice, and the final activity pattern represents the feature map.

Kohonen's model simplifies this scheme by replacing explicit lateral connections with a **neighborhood function** $h_{j,i}$, directly updating the weights of the winning neuron and its neighbors, and using **two-phase learning**: an **ordering phase** with a large neighborhood followed by a **convergence phase** with a small neighborhood.

| Point | Willshaw–von der Malsburg (1976) | Kohonen (1982) |
|---|---|---|
| Structure | 2D lattice with lateral connections (short-range excitation, long-range inhibition) | Lattice with neighborhood function $h_{j,i}$ |
| Mechanism | A "bubble" of activity moves across the lattice; the final activity pattern is the feature map | Winning neuron and neighbors update weights directly |
| Learning | Lateral interactions | Two phases: ordering (large neighborhood) → convergence (small neighborhood) |
| Simplification | Baseline model | Replaces explicit lateral connections by $h_{j,i}$ |

![Figure 9.1 — Two self-organized feature maps](images/fig-9-1.png)

**Conclusion.** The Willshaw–von der Malsburg model relies on lateral excitation and inhibition to form a moving activity bubble, while Kohonen's model replaces these connections by a neighborhood function and trains in an ordering phase followed by a convergence phase.

---

### Short Q3. Write Kohonen's SOM algorithm (competition, cooperation, adaptation) and state the annealing schedules for the learning rate and neighborhood width. [5 marks]

**Answer.**

For each input $\mathbf{x}(n)$, Kohonen's SOM performs three steps:

1. **Competition.** Find the winning neuron with minimum distance:

   $$i(\mathbf{x}) = \arg\min_j \|\mathbf{x} - \mathbf{w}_j\| \tag{9.3}$$

2. **Cooperation.** Compute the neighborhood function, usually a Gaussian centered on the winner:

   $$h_{j,i}(\mathbf{x}) = \exp\left(-\frac{d_{j,i}^2}{2\sigma^2}\right) \tag{9.11}$$

   where $d_{j,i}$ is the lattice distance between neurons $j$ and $i$.

3. **Adaptation.** Update the weights of all neurons:

   $$\mathbf{w}_j(n+1) = \mathbf{w}_j(n) + \eta(n) h_{j,i(\mathbf{x})}(n)\bigl(\mathbf{x}(n) - \mathbf{w}_j(n)\bigr) \tag{9.13}$$

**Annealing schedules.** The learning rate and neighborhood width decay exponentially:

$$\eta(n) = \eta_0 \exp(-n/\tau_\eta) \tag{9.6, 9.14}$$

$$\sigma(n) = \sigma_0 \exp(-n/\tau_\sigma) \tag{9.14}$$

The first phase is the **ordering phase** with large $\sigma$ and high $\eta$ for global ordering; the second is the **convergence phase** with small $\sigma$ and low $\eta$ for fine-tuning.

![Figure 9.3 — Gaussian neighborhood function](images/fig-9-3.png)

**Conclusion.** Competition selects the nearest neuron, cooperation determines a Gaussian neighborhood around it, and adaptation moves all weights toward the input in proportion to $\eta h_{j,i}$, with both $\eta$ and $\sigma$ decaying exponentially over iterations.

---

### Short Q4. Explain the batch SOM algorithm and how it relates to Lloyd's algorithm and online SOM. [5 marks]

**Answer.**

In the **batch SOM**, the weight updates are not applied after each individual input. Instead, the updates are accumulated over an epoch and the new weight vector of each neuron is computed as a neighborhood-weighted average of the input samples:

$$\mathbf{w}_j^{\text{new}} = \frac{\sum_{n=1}^{N} h_{j,i(\mathbf{x}(n))}\mathbf{x}(n)}{\sum_{n=1}^{N} h_{j,i(\mathbf{x}(n))}} \tag{9.23}$$

The batch variant converges faster than online SOM and requires **no learning-rate schedule**. It is equivalent to **Lloyd's algorithm** for vector quantization with neighborhood smoothing.

| Point | Online SOM | Batch SOM |
|---|---|---|
| Update timing | After each input $\mathbf{x}(n)$ | Accumulated over the epoch |
| Update rule | $\mathbf{w}_j(n+1)=\mathbf{w}_j(n)+\eta(n)h_{j,i}(\mathbf{x}(n)-\mathbf{w}_j(n))$ | Weighted average in Eq. (9.23) |
| Learning rate | Required and decays with time | Not needed |
| Speed | Slower convergence | Faster convergence |
| Relation to VQ | Stochastic online update | Lloyd's algorithm with neighborhood smoothing |

**Conclusion.** The batch SOM computes each new weight vector as the $h_{j,i}$-weighted average of all inputs (Eq. 9.23). It avoids a learning-rate schedule, converges faster, and corresponds to Lloyd's algorithm with neighborhood smoothing.

---

### Short Q5. State the four properties of the feature map and explain topology preservation and feature selection. [5 marks]

**Answer.**

According to Kohonen (1982) and Ritter and Schulten (1986), the feature map has four fundamental properties:

1. **Approximation of the input space (density matching):** the map approximates the input density $p_{\mathbf{X}}(\mathbf{x})$; high-density regions receive more neurons.
2. **Topology preservation (topological ordering):** the mapping $\mathbf{x} \to i(\mathbf{x})$ is continuous, so similar inputs map to nearby neurons on the lattice. A **topological defect** occurs if the mapping folds, violating the topology.
3. **Feature selection:** the SOM selects the most significant features of the input for mapping. This is similar to PCA but **nonlinear**; the map is sensitive to directions of high variance in the input space.
4. **Distortion minimization:** the SOM minimizes the average quantization error

   $$\mathcal{D} = \int p_{\mathbf{X}}(\mathbf{x})\min_j \|\mathbf{x} - \mathbf{w}_j\|^2\,d\mathbf{x} \tag{9.16}$$

**Conclusion.** The four properties are density matching, topology preservation, feature selection, and distortion minimization. Topology preservation makes the mapping continuous and free of folds unless a topological defect occurs; feature selection makes the SOM respond preferentially to significant, high-variance directions of the input space while remaining nonlinear.

---

### Short Q6. Explain the noisy encoder–decoder model of the SOM and the correspondence in Table 9.1. [5 marks]

**Answer.**

The SOM can be interpreted as a **noisy encoder–decoder** model. Additive noise is added to the input:

$$\mathbf{y} = \mathbf{x} + \boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$$

The model consists of an **encoder** $\mathbf{x} \to i(\mathbf{x})$, which quantizes the input into a winning-neuron index, and a **decoder** $i \to \mathbf{c}(i) = \mathbf{w}_i$, which reconstructs the input using the corresponding weight vector. The average distortion is

$$\mathcal{D}_1 = \mathbb{E}\left[\left\|\mathbf{x} - \mathbf{c}\bigl(i(\mathbf{x} + \boldsymbol{\varepsilon})\bigr)\right\|^2\right] \tag{9.19}$$

Minimizing $\mathcal{D}_1$ yields the SOM update rule (Eq. 9.13), so the SOM learning rule is **stochastic gradient descent on $\mathcal{D}_1$**.

![Figure 9.6 — Noisy encoder–decoder model](images/fig-9-6.png)

**Table 9.1 — Correspondence between the SOM and the noisy encoder–decoder:**

| SOM element | Encoder–decoder counterpart |
|---|---|
| Input $\mathbf{x}$ | Source signal |
| Winning neuron $i(\mathbf{x})$ | Encoder output (quantized index) |
| Weight $\mathbf{w}_i$ | Decoder codebook vector $\mathbf{c}(i)$ |
| Neighborhood $h_{j,i}$ | Noise-induced cooperation |
| Update $\Delta \mathbf{w}_j$ | Gradient descent on distortion |

**Conclusion.** In the noisy encoder–decoder view, competition performs encoding, the winning weight performs decoding, and neighborhood cooperation corresponds to noise-induced cooperation; minimizing the average reconstruction distortion $\mathcal{D}_1$ produces the SOM update Eq. (9.13).

---

### Short Q7. Explain density matching in the SOM and state the magnification factor. [5 marks]

**Answer.**

**Density matching** is the property that the feature map $\mathcal{L}$ approximates the input probability density $p_{\mathbf{X}}(\mathbf{x})$: neurons distribute themselves so as to match the input density, and regions with high $p_{\mathbf{X}}(\mathbf{x})$ receive more neurons than regions with low density.

The local density of neurons is measured by the **magnification factor** $m(x)$, the number of neurons per unit input space. For a **1D lattice** with scalar input,

$$m(x) \propto p_X(x)^{1/3} \tag{9.27, 9.28, 9.29}$$

For a **$d$-dimensional lattice**, the corresponding result is

$$m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$$

Thus the neuron density increases with the input density, but with an exponent smaller than one. In the computer experiment with a **Gaussian input** on a 1D lattice, the lattice contracts toward the high-density region at the center, and the observed behavior is consistent with the magnification factor $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/3}$.

**Conclusion.** Density matching means that the SOM places more neurons in high-density regions of the input space. For a 1D lattice the magnification factor satisfies $m(x) \propto p_X(x)^{1/3}$, and in $d$ dimensions it generalizes to $m(\mathbf{x}) \propto p_X(\mathbf{x})^{1/(d+2)}$.

---

### Short Q8. Explain contextual maps and how they are used to form a semantic map. [5 marks]

**Answer.**

**Contextual maps** use **temporal context** — past inputs — to influence the formation of the current map. The input is augmented with a **context vector** representing the recent history of the input sequence.

At time $n$, the input consists of the current input $\mathbf{x}(n)$ and the context $\mathbf{c}(n)$. The context is updated by a **leaky integrator**:

$$\mathbf{c}(n) = \alpha \mathbf{c}(n-1) + (1-\alpha)\mathbf{x}(n-1)$$

The SOM is then trained on the augmented input

$$\begin{bmatrix}\mathbf{x}(n)\\ \mathbf{c}(n)\end{bmatrix}$$

so that both the present input and its temporal context determine the winning neuron and the weight updates.

**Semantic map.** The contextual SOM is trained on **animal names and attributes** (Table 9.2) to produce a **semantic map** in which similar animals cluster together. Figure 9.11 shows the semantic map obtained through simulated electrode penetration mapping:

- **Birds** — white.
- **Peaceful** animals — grey.
- **Hunters** — red.

![Figure 9.11 — Semantic map](images/fig-9-11.png)

**Conclusion.** A contextual map augments the current input with the leaky-integrator context $\mathbf{c}(n)=\alpha\mathbf{c}(n-1)+(1-\alpha)\mathbf{x}(n-1)$ and trains the SOM on $[\mathbf{x}(n);\mathbf{c}(n)]$. Applied to animal names and attributes, it produces a semantic map with separate, topologically organized regions for birds, peaceful animals, and hunters.

---

### Short Q9. Explain two-stage hierarchical vector quantization and its complexity advantage. [5 marks]

**Answer.**

A **single-stage vector quantizer** requires a very large codebook for high-dimensional data. **Hierarchical vector quantization** splits the quantization into multiple stages to reduce complexity.

**Two-stage VQ (Luttrell, 1989):**

1. The first-stage quantizer $Q_1$ maps the input to an index:

   $$\mathbf{x} \longrightarrow i$$

   with codevector $\mathbf{w}_i$.

2. The second-stage quantizer $Q_2$ maps the residual to an index:

   $$\mathbf{x} - \mathbf{w}_i \longrightarrow j$$

   with codevector $\mathbf{v}_j$.

3. The overall codevector is the sum

   $$\mathbf{w}_i + \mathbf{v}_j$$

**Encoding–decoding.**

- **Encoder:** $\mathbf{x} \to (i, j)$.
- **Decoder:** $(i, j) \to \mathbf{w}_i + \mathbf{v}_j$.

![Figure 9.12 — (a) Single-stage VQ; (b) Two-stage hierarchical VQ](images/fig-9-12.png)

For the same distortion, the two-stage scheme reduces the codebook size from $K$ to $K_1 + K_2$. Its complexity is therefore additive, **$K_1 + K_2$**, rather than the product **$K_1 \times K_2$**.

**Conclusion.** Two-stage hierarchical VQ encodes the input by a first index for the coarse codevector $\mathbf{w}_i$ and a second index for the residual codevector $\mathbf{v}_j$, and decodes by adding the two. It reduces the codebook requirement for the same distortion from $K$ to $K_1+K_2$, i.e., from a product-type complexity $K_1\times K_2$ to an additive one.

---

### Short Q10. Define the kernel self-organizing map, its kernel-induced distance, the Gaussian kernel, and its competition rule. [5 marks]

**Answer.**

The **kernel self-organizing map** replaces the Euclidean distance of the standard SOM by a **kernel-induced distance** in a feature space $\mathcal{F}$:

$$d^2(\mathbf{x}, \mathbf{w}_j) = \|\boldsymbol{\varphi}(\mathbf{x}) - \boldsymbol{\varphi}(\mathbf{w}_j)\|^2 = k(\mathbf{x}, \mathbf{x}) + k(\mathbf{w}_j, \mathbf{w}_j) - 2k(\mathbf{x}, \mathbf{w}_j)$$

where $k(\cdot,\cdot)$ is a positive definite kernel. A common choice is the **Gaussian kernel**:

$$k(\mathbf{x}, \mathbf{w}_i) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.44}$$

Here $\sigma_i$ is the kernel width of neuron $i$, which is adapted during learning.

**Competition rule.** The winning neuron is the one that **maximizes the kernel output**:

$$i(\mathbf{x}) = \arg\max_j y_j(\mathbf{x}), \qquad y_j = k(\mathbf{x}, \mathbf{w}_j, \sigma_j) \tag{9.61}$$

This replaces the Euclidean nearest-neighbor rule of the standard SOM and produces a **soft competition** through kernel outputs.

![Figure 9.14 — Kernel SOM: plots vs distance r for unit variance, increasing m](images/fig-9-14.png)

**Conclusion.** The kernel SOM uses the kernel-induced distance in a feature space, typically with a Gaussian kernel of width $\sigma_i$. Competition selects the neuron with the largest kernel output $y_j$, giving soft competition instead of hard winner-take-all selection.

---

### Short Q11. Write the kernel SOM weight and width update equations and explain how the kernel width adapts. [5 marks]

**Answer.**

In the kernel SOM, the winning neuron maximizes the kernel output $y_j = k(\mathbf{x}, \mathbf{w}_j, \sigma_j)$ (Eq. 9.61). The weights and widths are adapted by gradient ascent on mutual information:

- **Weight update:**

  $$\Delta \mathbf{w}_j = \eta h_{j,i}\frac{\partial y_i}{\partial \mathbf{w}_i} \tag{9.55, 9.56}$$

- **Kernel width update:**

  $$\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \tag{9.58, 9.59}$$

  where $H(Y_i)$ is the differential entropy of output $Y_i$.

The width update can be approximated as

$$\Delta \sigma_i = \eta \frac{\partial H(Y_i)}{\partial \sigma_i} \approx \eta \frac{1}{\sigma_i}\left[\frac{\mathbb{E}\left[\|\mathbf{x} - \mathbf{w}_i\|^2\right]}{m\sigma_i^2} - 1\right] \tag{9.57, 9.58}$$

**Interpretation.** The kernel width $\sigma_i$ **increases** if the output is **too concentrated**, and **decreases** if the output is **too spread**. The adaptation therefore tends to match the width of each kernel to the local spread of the data assigned to that neuron.

**Conclusion.** The weights of the kernel SOM follow the neighborhood-weighted gradient of the winning kernel output (Eqs. 9.55, 9.56), while each kernel width adapts through the entropy gradient (Eqs. 9.58, 9.59; approximate form 9.57, 9.58), increasing when the output is too concentrated and decreasing when it is too spread.

---

### Short Q12. Explain the relationship between the kernel SOM and Kullback–Leibler divergence minimization. [5 marks]

**Answer.**

The kernel SOM can be viewed as minimizing the **Kullback–Leibler divergence** between the true input density $p_X(\mathbf{x})$ and an estimated density $\hat{p}_X(\mathbf{x})$:

$$D_{KL}(p_X \,\|\, \hat{p}_X) = \int p_X(\mathbf{x})\log\frac{p_X(\mathbf{x})}{\hat{p}_X(\mathbf{x})}\,d\mathbf{x} \tag{9.65}$$

The estimated density is a **Parzen-window** sum of Gaussian kernels, one per neuron:

$$\hat{p}_X(\mathbf{x}; \mathbf{w}_i, \sigma_i) = \frac{1}{l}\sum_{i=1}^{l}\exp\left(-\frac{\|\mathbf{x} - \mathbf{w}_i\|^2}{2\sigma_i^2}\right) \tag{9.66}$$

Gradient descent on $D_{KL}$ gives the weight and width updates:

$$\Delta \mathbf{w}_i = \eta \int p_X(\mathbf{x})\frac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i,\sigma_i)}{\hat{p}_X(\mathbf{x})}\frac{\mathbf{x} - \mathbf{w}_i}{\sigma_i^2}\,d\mathbf{x} \tag{9.69}$$

$$\Delta \sigma_i = \eta \frac{1}{\sigma_i^3}\int p_X(\mathbf{x})\frac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i,\sigma_i)}{\hat{p}_X(\mathbf{x})}\left(\|\mathbf{x} - \mathbf{w}_i\|^2 - m\sigma_i^2\right)d\mathbf{x} \tag{9.70}$$

The kernel-SOM updates (Eqs. 9.55, 9.56, 9.58, 9.59) approximate these KL gradients when the neighborhood function $h_{j,i}$ is **broad** and the kernel outputs $y_i$ approximate **posterior probabilities**.

| Kernel SOM | KL divergence minimization |
|---|---|
| Winner-take-all | Responsibility $\dfrac{\hat{p}_X(\mathbf{x}\mid\mathbf{w}_i)}{\hat{p}_X(\mathbf{x})}$ |
| Weight update | Gradient with respect to $\mathbf{w}_i$ |
| Width update | Gradient with respect to $\sigma_i$ |

**Conclusion.** KL-divergence minimization supplies the theoretical foundation for the kernel SOM: the hard winner-take-all response corresponds to the responsibility factor, and the weight and width updates approximate the gradients of $D_{KL}$ with respect to $\mathbf{w}_i$ and $\sigma_i$ when the neighborhood is broad and kernel outputs approximate posterior probabilities.
