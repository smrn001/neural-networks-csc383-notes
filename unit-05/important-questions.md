# Unit 5 — Multilayer Perceptron

## Important Exam Questions & Exam-Ready Answers

### Quick priority map

| Syllabus topic | Long question | Short question |
|---|---|---|
| Introduction; architecture and preliminaries | Q1 | Short Q1 |
| Batch and on-line learning | Q2 | Short Q2 |
| The back-propagation algorithm | Q3 | Short Q3, Short Q4 |
| The XOR problem | Q4 | Short Q6 |
| Heuristics for making back-propagation perform better | Q4 | Short Q5 |
| Back propagation and differentiation | Q5 | Short Q8 |
| The Hessian and its role in on-line learning | Q5 | Short Q9 |
| Optimal annealing and adaptive control of the learning rate | Q5 | Short Q9 |
| Generalization | Q6 | Short Q10 |
| Approximations of functions | Q6 | Short Q10 |
| Cross-validation | Q6 | Short Q11 |
| Complexity regularization and network pruning | Q6 | Short Q12 |
| Virtues and limitations of back-propagation learning | Q7 | — |
| Supervised learning viewed as an optimization problem | Q7 | — |
| Small-scale versus large-scale learning problems | Q7 | — |
| Convolutional networks | Q8 | — |
| Nonlinear filtering | Q8 | — |
| Pattern-classification experiment (Section 4.7) | Q2 | Short Q7 |

---

# Section A — 10-mark long-answer questions

### Q1. Explain why the single-layer perceptron is limited in computing power and how the multilayer perceptron removes that limitation. With reference to the architectural graph of a multilayer perceptron with two hidden layers, describe function signals and error signals, the role of hidden neurons as feature detectors, the credit-assignment problem, and the two phases of back-propagation training. [10 marks]

**Answer.**

### 1. Limitation of the single-layer network

Rosenblatt's perceptron is a **single-layer network**, and the perceptron convergence theorem guarantees a solution only for **linearly separable** patterns. The LMS algorithm of Chapter 3 is likewise built around a single linear neuron with adjustable weights. Both structures are therefore limited in computing power: a single linear decision surface cannot represent a nonlinearly separable mapping.

### 2. Definition and distinguishing features of the multilayer perceptron

The **multilayer perceptron (MLP)** removes this limitation. It is a neural network with one or more **hidden layers** between the input and output layers. Three features distinguish it:

1. every neuron includes a **differentiable nonlinear activation function**;
2. the network contains one or more layers that are **hidden** from both the input and output nodes;
3. the network exhibits a **high degree of connectivity**, whose extent is set by the synaptic weights.

These same features make the MLP difficult to analyse. The distributed nonlinearity and high connectivity defeat simple theoretical treatment, and the presence of hidden neurons makes learning hard to visualize: the learning process itself must decide which features of the input pattern the hidden neurons should represent. The search therefore takes place in a much larger space of possible functions, and a choice must be made among alternative internal representations of the input.

Figure 4.1 shows the architectural graph of a multilayer perceptron with two hidden layers and an output layer. The network is **fully connected**: a neuron in any layer is connected to every neuron in the previous layer, and signal flow is forward from left to right, layer by layer.

![Figure 4.1 — Architectural graph of a multilayer perceptron with two hidden layers](images/fig-4-1.png)

### 3. Function signals and error signals

Two kinds of signals are identified in the network (Fig. 4.2):

1. **Function signals.** A function signal enters at the input, propagates forward neuron by neuron, and emerges at the output. It is a function signal for two reasons: it performs a useful function at the output, and at every neuron it is computed as a function of the inputs and weights of that neuron. It is also called the input signal.
2. **Error signals.** An error signal originates at an output neuron and propagates backward, layer by layer. Its computation at every neuron involves an error-dependent function.

![Figure 4.2 — Forward propagation of function signals and back propagation of error signals](images/fig-4-2.png)

The output neurons form the **output layer**; the remaining neurons form the **hidden layers**. Hidden units are neither the input nor the output of the network, hence their name. The first hidden layer is fed by the input layer of sensory units (source nodes); its outputs feed the next hidden layer, and so on.

Every hidden or output neuron performs two computations:

1. the **function signal** at its output, a continuous nonlinear function of its input signal and synaptic weights;
2. an estimate of the **gradient vector** of the error surface with respect to the weights connected to its inputs, needed for the backward pass.

### 4. Hidden neurons as feature detectors

The hidden neurons act as **feature detectors**. As learning progresses they gradually "discover" the salient features that characterize the training data, by performing a nonlinear transformation of the input data into a new **feature space**. In this space, classes that were not separable in the original input space may become separable. The formation of this feature space through supervised learning is what distinguishes the MLP from Rosenblatt's perceptron.

### 5. The credit-assignment problem

The **credit-assignment problem** is the problem of assigning credit or blame for the overall outcome to each internal decision made by the hidden computational units of a distributed learning system. In an MLP using error-correlation learning, the difficulty is that every hidden and output neuron contributes to the network's overall action.

For an output neuron the problem is easy: the neuron is visible to the outside world, so a desired response can be supplied and its weights adjusted by the error-correction rule. For a hidden neuron there is no specified desired response. The back-propagation algorithm solves this problem elegantly by propagating the output error backward and expressing each hidden neuron's local gradient in terms of the local gradients of the neurons it feeds.

### 6. Two phases of back-propagation training

The standard training method is the **back-propagation algorithm**, which includes the LMS algorithm as a special case. Training proceeds in two phases:

1. **Forward phase.** The synaptic weights are fixed. The input signal is propagated layer by layer until it reaches the output. Only the activation potentials and outputs of the neurons change.
2. **Backward phase.** The network output is compared with the desired response, producing an error signal. This error is propagated backward through the network, layer by layer, and the synaptic weights are adjusted. The output-layer adjustment is straightforward; the hidden-layer adjustment is the difficult part, and it is the one solved by the recursive propagation of the local gradient.

The term "back propagation" became established after 1985, largely through Rumelhart and McClelland's *Parallel Distributed Processing* (1986). The algorithm was a landmark because it supplied a computationally efficient way to train multilayer perceptrons, removing the pessimism about multilayer learning that had followed Minsky and Papert (1969).

**Conclusion.** A single-layer perceptron is restricted to linearly separable patterns. The multilayer perceptron overcomes this limitation by adding hidden layers with differentiable nonlinear activations and high connectivity. Function signals flow forward and error signals flow backward; hidden neurons learn a new feature space; back-propagation solves the credit-assignment problem by propagating error signals backward, and its forward and backward phases together adjust all synaptic weights.

---

### Q2. Define the training sample, error signal, instantaneous error energy, total instantaneous error energy, and average error energy. Contrast batch learning with on-line (stochastic) learning, and explain the MLP pattern-classification experiment for the double-moon problem at vertical separations $d=-4$ and $d=-5$. [10 marks]

**Answer.**

### 1. Training sample and error energy

Consider an MLP with an input layer of source nodes, one or more hidden layers, and an output layer of one or more neurons. Let

$$\mathcal{T}=\{(\mathbf{x}(n),\mathbf{d}(n))\}_{n=1}^{N} \tag{4.1}$$

denote the **training sample** used to train the network in a supervised manner. Let $y_j(n)$ be the function signal produced at the output of neuron $j$ in the output layer by the stimulus $\mathbf{x}(n)$. The **error signal** at that neuron is

$$e_j(n)=d_j(n)-y_j(n) \tag{4.2}$$

where $d_j(n)$ is the $j$th element of the desired-response vector $\mathbf{d}(n)$. Following the terminology of the LMS algorithm, the **instantaneous error energy** of neuron $j$ is

$$\mathcal{E}_j(n)=\tfrac{1}{2}e_j^2(n) \tag{4.3}$$

Summing over all output neurons gives the **total instantaneous error energy** of the network:

$$\mathcal{E}(n)=\sum_{j\in C}\mathcal{E}_j(n)=\tfrac{1}{2}\sum_{j\in C}e_j^2(n) \tag{4.4}$$

where the set $C$ contains all output neurons. Over a training sample of $N$ examples, the **average error energy**, or **empirical risk**, is

$$\mathcal{E}_{\text{av}}(N)=\frac{1}{N}\sum_{n=1}^{N}\mathcal{E}(n)=\frac{1}{2N}\sum_{n=1}^{N}\sum_{j\in C}e_j^2(n) \tag{4.5}$$

Both $\mathcal{E}(n)$ and $\mathcal{E}_{\text{av}}(N)$ are functions of all the adjustable weights of the MLP; this dependence is suppressed in the notation above.

### 2. Batch learning

In **batch learning**, the weights are adjusted only after all $N$ examples of the training sample — one **epoch** — have been presented. The cost function is the average error energy $\mathcal{E}_{\text{av}}$, and updates are made epoch by epoch. A learning curve is obtained by plotting $\mathcal{E}_{\text{av}}$ against the number of epochs; the examples are shuffled randomly for each epoch, and the curve is averaged over many realizations with different random initial conditions.

With gradient descent, batch learning has two advantages:

- it gives an **accurate estimate of the gradient vector** (the derivative of $\mathcal{E}_{\text{av}}$ with respect to the weight vector $\mathbf{w}$), which guarantees convergence to a local minimum under simple conditions;
- the learning process can be **parallelized**.

Its practical drawback is its **storage requirement**. Statistically, batch learning is a form of statistical inference and is well suited to nonlinear regression.

### 3. On-line learning

In **on-line learning**, the weights are adjusted **example by example**. The cost function is the total instantaneous error energy $\mathcal{E}(n)$. For an epoch ordered as $\{(\mathbf{x}(1),\mathbf{d}(1)),\ldots,(\mathbf{x}(N),\mathbf{d}(N))\}$, the first example is presented, the weights are adjusted by gradient descent, then the second example is presented, and so on until the last example. This sequential procedure works against parallelization.

A single realization of the on-line learning curve is obtained by plotting the final value $\mathcal{E}(N)$ against the number of epochs, with the training examples shuffled after each epoch. As with batch learning, the curve is averaged over many random initial conditions.

Because the examples are presented in random order, the search in weight space is **stochastic**; on-line learning is therefore sometimes called a stochastic method. This stochasticity makes it less likely that learning will be trapped in a local minimum, which is an advantage over batch learning. On-line learning also requires much less storage, can exploit redundant training data because examples arrive one at a time, and can track small changes in the training data when the environment is nonstationary.

Despite its disadvantages, on-line learning is highly popular for pattern classification for two practical reasons: it is simple to implement, and it gives effective solutions to large-scale, difficult problems.

### 4. Comparison of batch and on-line learning

| Point | Batch learning | On-line (stochastic) learning |
|---|---|---|
| Update timing | After all $N$ examples (one epoch) | After each individual example |
| Cost function | Average error energy $\mathcal{E}_{\text{av}}$ (Eq. 4.5) | Total instantaneous error energy $\mathcal{E}(n)$ (Eq. 4.4) |
| Gradient estimate | Accurate gradient over the epoch | Stochastic, instantaneous gradient estimate |
| Convergence | Guaranteed to a local minimum under simple conditions; may terminate in shallow minima | Less likely to be trapped in a local minimum; fluctuates around the minimum |
| Parallelization | Can be parallelized | Sequential; works against parallelization |
| Storage | High storage requirement | Much less storage |
| Typical strengths | Nonlinear regression; statistical inference | Large-scale, difficult pattern-classification problems; tracking nonstationary environments; redundant data |
| Practical use | Accurate but costly per update | Simple, popular, widely preferred for large-scale problems |

### 5. MLP pattern-classification experiment (Section 4.7)

This experiment continues the pattern-classification sequence begun with Rosenblatt's perceptron and continued with least squares. Both earlier experiments used the **double-moon** structure, with a linearly separable case and a nonlinearly separable case. The perceptron worked perfectly for the linearly separable setting with $d=1$, and least squares required a larger separation between the moons for perfect classification. Both failed the nonlinearly separable setting with $d=-4$.

The experiment has two objectives:

1. demonstrate that an MLP trained with back-propagation can classify **nonlinearly separable** test data;
2. find a more difficult nonlinearly separable case in which the MLP fails the double-moon test.

The MLP specifications are:

| Parameter | Value |
|---|---|
| Input-layer size | $m_0=2$ |
| Hidden-layer size | $m_1=20$ |
| Output-layer size | $m_2=1$ |
| Activation function | hyperbolic tangent, $\varphi(v)=\dfrac{1-\exp(-2v)}{1+\exp(-2v)}$ |
| Threshold setting | zero |
| Learning rate | $\eta$ annealed linearly from $10^{-1}$ down to $10^{-5}$ |

**(a) Vertical separation $d=-4$.** Figure 4.12a is the learning curve; convergence is effectively reached in about 15 epochs. Figure 4.12b is the optimal nonlinear decision boundary computed by the MLP. The two patterns are classified perfectly, with no errors. The perfect performance is attributed to the hidden layer.

![Figure 4.12 — Results for the MLP with distance d = -4](images/fig-4-12.png)

**(b) Vertical separation $d=-5$.** To make the task harder, the vertical separation between the moons is reduced to $d=-5$. Figure 4.13a shows a slower rate of convergence, roughly three times that of the easier case. Figure 4.13b shows three classification errors in a test set of 2,000 points, an error rate of 0.15 percent.

![Figure 4.13 — Results for the MLP with distance d = -5](images/fig-4-13.png)

The decision boundary is computed by finding the input coordinates $x_1,x_2$ for which the output neuron responds with zero, on the premise that the two classes are equally likely. A threshold of zero therefore decides in favour of one class; otherwise the decision favours the other.

**Conclusion.** The learning problem is defined by the training sample and by the error energies of Eqs. (4.1)–(4.5). Batch learning updates once per epoch using an accurate gradient and is parallelizable but storage-intensive; on-line learning updates example by example using a stochastic gradient, needs little storage, escapes shallow minima and tracks nonstationary environments. The MLP experiment shows that hidden neurons allow perfect classification of the nonlinearly separable double-moon problem at $d=-4$, and only 0.15 percent test error at the harder separation $d=-5$.

---

### Q3. Derive the back-propagation algorithm from the neuron signal-flow model. Apply the chain rule to obtain the delta rule, distinguish output and hidden local gradients, derive the logistic and hyperbolic-tangent forms, explain momentum and stopping criteria, and summarize the complete algorithm. [10 marks]

**Answer.**

### 1. Neuron model and the chain rule

Figure 4.3 shows neuron $j$ being fed by a layer of neurons to its left. The **induced local field** at the input of the activation function is

$$v_j(n)=\sum_{i=0}^{m}w_{ji}(n)y_i(n) \tag{4.6}$$

where $m$ is the total number of inputs (excluding the bias) applied to neuron $j$. The weight $w_{j0}(n)$, corresponding to the fixed input $y_0=+1$, equals the bias $b_j$ applied to neuron $j$. The **function signal** at the output of neuron $j$ is

$$y_j(n)=\varphi_j(v_j(n)) \tag{4.7}$$

![Figure 4.3 — Signal-flow graph highlighting the details of output neuron j](images/fig-4-3.png)

Like the LMS algorithm, back-propagation applies a correction $\Delta w_{ji}(n)$ to the weight $w_{ji}(n)$ proportional to the partial derivative $\partial\mathcal{E}(n)/\partial w_{ji}(n)$. By the **chain rule** of calculus,

$$\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}=\frac{\partial\mathcal{E}(n)}{\partial e_j(n)}\frac{\partial e_j(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}\frac{\partial v_j(n)}{\partial w_{ji}(n)} \tag{4.8}$$

The partial derivative $\partial\mathcal{E}(n)/\partial w_{ji}(n)$ is the **sensitivity factor** that determines the direction of search in weight space for $w_{ji}$.

### 2. Evaluating the individual derivatives

Differentiating Eq. (4.4) with respect to $e_j(n)$ gives

$$\frac{\partial\mathcal{E}(n)}{\partial e_j(n)}=e_j(n) \tag{4.9}$$

differentiating Eq. (4.2) with respect to $y_j(n)$ gives

$$\frac{\partial e_j(n)}{\partial y_j(n)}=-1 \tag{4.10}$$

differentiating Eq. (4.7) with respect to $v_j(n)$ gives

$$\frac{\partial y_j(n)}{\partial v_j(n)}=\varphi_j'(v_j(n)) \tag{4.11}$$

where the prime denotes differentiation with respect to the argument, and differentiating Eq. (4.6) with respect to $w_{ji}(n)$ gives

$$\frac{\partial v_j(n)}{\partial w_{ji}(n)}=y_i(n) \tag{4.12}$$

Substituting Eqs. (4.9)–(4.12) into Eq. (4.8) yields

$$\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}=-e_j(n)\varphi_j'(v_j(n))y_i(n) \tag{4.13}$$

### 3. Delta rule and local gradient

The correction applied to $w_{ji}(n)$ is defined by the **delta rule**:

$$\Delta w_{ji}(n)=-\eta\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)} \tag{4.14}$$

where $\eta$ is the learning-rate parameter. The minus sign implements **gradient descent**: the weight change seeks a direction that reduces $\mathcal{E}(n)$. Using Eq. (4.13) in Eq. (4.14),

$$\Delta w_{ji}(n)=\eta\delta_j(n)y_i(n) \tag{4.15}$$

where the **local gradient** is

$$\delta_j(n)=-\frac{\partial\mathcal{E}(n)}{\partial v_j(n)}=\frac{\partial\mathcal{E}(n)}{\partial e_j(n)}\frac{\partial e_j(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}=e_j(n)\varphi_j'(v_j(n)) \tag{4.16}$$

Thus the local gradient of an output neuron is the product of its error signal and the derivative of its activation function.

### 4. Case 1: output neuron

An output neuron is supplied with its own desired response, so $e_j(n)$ follows directly from Eq. (4.2), and $\delta_j(n)$ follows from Eq. (4.16). This case is straightforward.

### 5. Case 2: hidden neuron and the back-propagation formula

A hidden neuron has no specified desired response. Its error signal must be determined recursively, backward, from the error signals of all neurons to which it is directly connected. This is where the algorithm becomes complicated. Figure 4.4 shows hidden neuron $j$ feeding output neuron $k$.

For a hidden neuron, Eq. (4.16) is rewritten as

$$\delta_j(n)=-\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}=-\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}\varphi_j'(v_j(n)) \tag{4.17}$$

![Figure 4.4 — Signal-flow graph highlighting output neuron k connected to hidden neuron j](images/fig-4-4.png)

From Fig. 4.4, the total instantaneous error energy can be written with index $k$ in place of $j$:

$$\mathcal{E}(n)=\tfrac{1}{2}\sum_{k\in C}e_k^2(n),\qquad\text{neuron }k\text{ is an output node} \tag{4.18}$$

Differentiating with respect to the function signal $y_j(n)$,

$$\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}=\sum_{k}e_k(n)\frac{\partial e_k(n)}{\partial y_j(n)} \tag{4.19}$$

Using the chain rule on $\partial e_k(n)/\partial y_j(n)$,

$$\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}=\sum_{k}e_k(n)\frac{\partial e_k(n)}{\partial v_k(n)}\frac{\partial v_k(n)}{\partial y_j(n)} \tag{4.20}$$

For output neuron $k$,

$$e_k(n)=d_k(n)-y_k(n)=d_k(n)-\varphi_k(v_k(n)) \tag{4.21}$$

so

$$\frac{\partial e_k(n)}{\partial v_k(n)}=-\varphi_k'(v_k(n)) \tag{4.22}$$

The induced local field of neuron $k$ is

$$v_k(n)=\sum_{j=0}^{m}w_{kj}(n)y_j(n) \tag{4.23}$$

and therefore

$$\frac{\partial v_k(n)}{\partial y_j(n)}=w_{kj}(n) \tag{4.24}$$

Using Eqs. (4.22) and (4.24) in Eq. (4.20),

$$\begin{aligned}
\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}&=-\sum_{k}e_k(n)\varphi_k'(v_k(n))w_{kj}(n)\\
&=-\sum_{k}\delta_k(n)w_{kj}(n)
\end{aligned} \tag{4.25}$$

where the second line uses the definition of the local gradient in Eq. (4.16), with $k$ substituted for $j$. Finally, using Eq. (4.25) in Eq. (4.17) gives the **back-propagation formula** for the local gradient of a hidden neuron:

$$\delta_j(n)=\varphi_j'(v_j(n))\sum_{k}\delta_k(n)w_{kj}(n),\qquad\text{neuron }j\text{ is hidden} \tag{4.26}$$

Figure 4.5 is the signal-flow graph of Eq. (4.26), assuming the output layer has $m_L$ neurons. The factor $\varphi_j'(v_j(n))$ depends only on the activation function of hidden neuron $j$. The summation depends on two sets of terms: the $\delta_k(n)$, which require knowledge of the error signals $e_k(n)$ for all neurons immediately to the right of neuron $j$, and the weights $w_{kj}(n)$ on the connections between those neurons and neuron $j$.

![Figure 4.5 — Signal-flow graph of part of the adjoint system for back-propagation of error signals](images/fig-4-5.png)

The results are summarized by the **weight correction** formula

$$\Delta w_{ji}(n)=\eta\times\delta_j(n)\times y_i(n) \tag{4.27}$$

which is the delta rule written as the product of the learning-rate parameter, the local gradient, and the input signal of neuron $j$. The local gradient depends on the neuron's position:

1. **Output node:** $\delta_j(n)$ is the product of the derivative $\varphi_j'(v_j(n))$ and the error signal $e_j(n)$; see Eq. (4.16).
2. **Hidden node:** $\delta_j(n)$ is the product of $\varphi_j'(v_j(n))$ and the weighted sum of the $\delta$s of the neurons in the next layer that are connected to neuron $j$; see Eq. (4.26).

### 6. The two passes of computation

**Forward pass.** The synaptic weights are unchanged. The function signals are computed neuron by neuron:

$$y_j(n)=\varphi(v_j(n)) \tag{4.28}$$

where the induced local field is

$$v_j(n)=\sum_{i=0}^{m}w_{ji}(n)y_i(n) \tag{4.29}$$

Here $m$ is the number of inputs (excluding the bias) to neuron $j$; $w_{ji}(n)$ connects neuron $i$ to neuron $j$; and $y_i(n)$ is either an input signal to neuron $j$ or the output of neuron $i$. If $j$ is in the first hidden layer, $m=m_0$ and $i$ indexes the input terminals:

$$y_i(n)=x_i(n) \tag{4.30}$$

If $j$ is in the output layer, $m=m_L$ and

$$y_j(n)=o_j(n) \tag{4.31}$$

where $o_j(n)$ is the $j$th element of the MLP output vector. This output is compared with $d_j(n)$ to produce $e_j(n)$. The forward phase therefore begins at the first hidden layer with the input vector and ends at the output layer with the error signal of each output neuron.

**Backward pass.** Starting at the output layer, the error signals are passed leftward, layer by layer, and the local gradients are computed recursively. For an output neuron, $\delta$ is the error signal multiplied by the derivative of its nonlinearity, and Eq. (4.27) gives the weight changes feeding the output layer. Given these $\delta$s, Eq. (4.26) gives the $\delta$s of the penultimate layer, hence the weight changes feeding it. The recursion continues through all layers. For each training example the input pattern is fixed — "clamped" — throughout the round trip of forward pass followed by backward pass.

### 7. Activation functions

Computing $\delta$ requires the derivative of the activation function, so $\varphi(\cdot)$ must be continuous and, in practice, **differentiable**. The common choice is a **sigmoidal nonlinearity**, in one of two forms.

**1. Logistic function.**

$$\varphi_j(v_j(n))=\frac{1}{1+\exp(-av_j(n))},\qquad a>0 \tag{4.32}$$

where $v_j(n)$ is the induced local field and $a$ is an adjustable positive parameter. The output lies in $0\le y_j\le 1$. Differentiating,

$$\varphi_j'(v_j(n))=\frac{a\exp(-av_j(n))}{[1+\exp(-av_j(n))]^2} \tag{4.33}$$

Since $y_j(n)=\varphi_j(v_j(n))$, the exponential can be eliminated:

$$\varphi_j'(v_j(n))=ay_j(n)[1-y_j(n)] \tag{4.34}$$

For an output neuron $y_j(n)=o_j(n)$, so

$$\begin{aligned}
\delta_j(n)&=e_j(n)\varphi_j'(v_j(n))\\
&=a[d_j(n)-o_j(n)]o_j(n)[1-o_j(n)]
\end{aligned},\qquad\text{neuron }j\text{ is an output node} \tag{4.35}$$

For a hidden neuron, Eq. (4.26) becomes

$$\begin{aligned}
\delta_j(n)&=\varphi_j'(v_j(n))\sum_{k}\delta_k(n)w_{kj}(n)\\
&=ay_j(n)[1-y_j(n)]\sum_{k}\delta_k(n)w_{kj}(n)
\end{aligned},\qquad\text{neuron }j\text{ is hidden} \tag{4.36}$$

Equation (4.34) shows that the derivative is maximum at $y_j=0.5$ and zero at $y_j=0$ or $1$. Because the weight change is proportional to $\varphi_j'$, the weights change most for neurons whose function signals are in midrange. This contributes to the stability of back-propagation learning.

**2. Hyperbolic tangent function.**

$$\varphi_j(v_j(n))=a\tanh(bv_j(n)) \tag{4.37}$$

where $a$ and $b$ are positive constants. This is just the logistic function rescaled and biased. Its derivative is

$$\begin{aligned}
\varphi_j'(v_j(n))&=ab\,\text{sech}^2(bv_j(n))\\
&=ab\left(1-\tanh^2(bv_j(n))\right)\\
&=\frac{b}{a}\left[a-y_j(n)\right]\left[a+y_j(n)\right]
\end{aligned} \tag{4.38}$$

For an output neuron,

$$\begin{aligned}
\delta_j(n)&=e_j(n)\varphi_j'(v_j(n))\\
&=\frac{b}{a}\left[d_j(n)-o_j(n)\right]\left[a-o_j(n)\right]\left[a+o_j(n)\right]
\end{aligned} \tag{4.39}$$

For a hidden neuron,

$$\begin{aligned}
\delta_j(n)&=\varphi_j'(v_j(n))\sum_{k}\delta_k(n)w_{kj}(n)\\
&=\frac{b}{a}\left[a-y_j(n)\right]\left[a+y_j(n)\right]\sum_{k}\delta_k(n)w_{kj}(n)
\end{aligned},\qquad\text{neuron }j\text{ is hidden} \tag{4.40}$$

Equations (4.35), (4.36), (4.39), and (4.40) allow $\delta_j$ to be computed without explicit knowledge of the activation function, once its output and the constants $a,b$ are known.

### 8. Rate of learning and momentum

Back-propagation provides an approximation to the trajectory of steepest descent in weight space. A small $\eta$ makes the weight changes small from one iteration to the next and the trajectory smooth, but learning is slow. A large $\eta$ speeds learning but can produce large weight changes and make the network unstable or oscillatory.

A simple way to increase the learning rate while avoiding instability is to add a **momentum term** to the delta rule:

$$\Delta w_{ji}(n)=\alpha\Delta w_{ji}(n-1)+\eta\delta_j(n)y_i(n) \tag{4.41}$$

where $\alpha$ is the **momentum constant**, usually positive. It controls the feedback loop around $\Delta w_{ji}(n)$ shown in Fig. 4.6, where $z^{-1}$ is the unit-delay operator. Equation (4.41) is the **generalized delta rule**; it reduces to Eq. (4.15) when $\alpha=0$.

![Figure 4.6 — Signal-flow graph illustrating the effect of the momentum constant](images/fig-4-6.png)

To see the effect of $\alpha$, rewrite Eq. (4.41) as a time series with index $t$ running from the initial time $0$ to the current time $n$:

$$\Delta w_{ji}(n)=\eta\sum_{t=0}^{n}\alpha^{n-t}\delta_j(t)y_i(t) \tag{4.42}$$

Since $\delta_j(n)y_i(n)=-\partial\mathcal{E}(n)/\partial w_{ji}(n)$,

$$\Delta w_{ji}(n)=-\eta\sum_{t=0}^{n}\alpha^{n-t}\frac{\partial\mathcal{E}(t)}{\partial w_{ji}(t)} \tag{4.43}$$

Three observations follow:

1. $\Delta w_{ji}(n)$ is an **exponentially weighted sum** of past corrections. For convergence, the momentum constant must satisfy $0\le|\alpha|<1$. When $\alpha=0$, the algorithm operates without momentum.
2. When $\partial\mathcal{E}(t)/\partial w_{ji}(t)$ has the **same sign** on consecutive iterations, the weighted sum grows and the weight is adjusted by a large amount. Momentum therefore **accelerates descent** in steady downhill directions.
3. When the derivative has **opposite signs** on consecutive iterations, the sum shrinks and the weight is adjusted by a small amount. Momentum therefore has a **stabilizing effect** in directions that oscillate in sign.

Momentum is a minor modification of the weight update, but it can improve learning and can help prevent the process from terminating in a shallow local minimum. The derivation assumed a constant $\eta$, but in reality the learning rate should be **connection dependent**, $\eta_{ji}$, and may differ across the network. Any subset of weights may also be held fixed: the error signals are still back-propagated normally, but the fixed weights are left unchanged, which is equivalent to setting $\eta_{ji}=0$ for those weights.

### 9. Stopping criteria

Back-propagation cannot be shown to converge in general, and there is no universally well-defined stopping criterion. Reasonable criteria include:

- **Gradient threshold.** A necessary condition for a local or global minimum $\mathbf{w}^*$ is that the gradient vector $\mathbf{g}(\mathbf{w})$ vanish at $\mathbf{w}^*$. Learning is stopped when the Euclidean norm of the gradient reaches a sufficiently small threshold. The drawback is that successful trials may take a long time, and the gradient must be computed.
- **Small rate of change of average squared error.** At a minimum the cost $\mathcal{E}_{\text{av}}(\mathbf{w})$ is stationary, so learning may be stopped when the absolute rate of change of the average squared error per epoch is sufficiently small — typically 0.1 to 1 percent per epoch, sometimes 0.01 percent. This can terminate learning prematurely.
- **Generalization performance.** After each iteration the network is tested; learning stops when generalization is adequate or has clearly peaked.

### 10. Summary of the back-propagation algorithm

Figure 4.7 is the signal-flow graph for a network with $L=2$ and $m_0=m_1=m_2=3$. Its top part is the forward pass; its lower part is the **sensitivity graph** used to compute the local gradients in the backward pass. For on-line operation the algorithm cycles through the training sample:

1. **Initialization.** With no prior information, choose the weights and thresholds from a uniform distribution whose mean is zero and whose variance is chosen so that the standard deviation of the induced local fields lies at the transition between the linear and saturated parts of the sigmoid.
2. **Presentation of training examples.** Present one epoch of examples. For each example, in some order, perform the forward and backward computations.
3. **Forward computation.** For the training example $(\mathbf{x}(n),\mathbf{d}(n))$, apply $\mathbf{x}(n)$ to the input layer and present $\mathbf{d}(n)$ at the output. For neuron $j$ in layer $l$,

$$v_j^{(l)}(n)=\sum_{i}w_{ji}^{(l)}(n)y_i^{(l-1)}(n) \tag{4.44}$$

where $y_i^{(l-1)}(n)$ is the output of neuron $i$ in layer $l-1$, and $w_{ji}^{(l)}(n)$ is the weight of neuron $j$ in layer $l$ fed from neuron $i$ in layer $l-1$. For $i=0$, $y_0^{(l-1)}(n)=+1$ and $w_{j0}^{(l)}(n)=b_j^{(l)}(n)$ is the bias of neuron $j$ in layer $l$. With a sigmoid, the output is $y_j^{(l)}=\varphi_j(v_j(n))$. For the first hidden layer ($l=1$), set $y_j^{(0)}(n)=x_j(n)$; for the output layer ($l=L$), set $y_j^{(L)}=o_j(n)$. Compute the error signal

$$e_j(n)=d_j(n)-o_j(n) \tag{4.45}$$

4. **Backward computation.** Compute the local gradients:

$$\delta_j^{(l)}(n)=
\begin{cases}
e_j^{(L)}(n)\varphi_j'\left(v_j^{(L)}(n)\right), & \text{neuron }j\text{ in output layer }L\\[4pt]
\varphi_j'\left(v_j^{(l)}(n)\right)\displaystyle\sum_{k}\delta_k^{(l+1)}(n)w_{kj}^{(l+1)}(n), & \text{neuron }j\text{ in hidden layer }l
\end{cases} \tag{4.46}$$

Adjust the weights in layer $l$ by the generalized delta rule:

$$w_{ji}^{(l)}(n+1)=w_{ji}^{(l)}(n)+\alpha\left[\Delta w_{ji}^{(l)}(n-1)\right]+\eta\delta_j^{(l)}(n)y_i^{(l-1)}(n) \tag{4.47}$$

5. **Iteration.** Repeat the forward and backward computations for new epochs until the chosen stopping criterion is met.

![Figure 4.7 — Signal-flow graphical summary of back-propagation learning](images/fig-4-7.png)

Two practical notes: the order of presentation should be **randomized from epoch to epoch**, and the momentum and learning-rate parameters are usually adjusted, generally decreased, as training proceeds.

**Conclusion.** Back-propagation applies the chain rule to the error energy, giving the delta rule $\Delta w_{ji}=\eta\delta_j y_i$. An output neuron has $\delta_j=e_j\varphi_j'(v_j)$; a hidden neuron has $\delta_j=\varphi_j'(v_j)\sum_k\delta_k w_{kj}$, which is the back-propagation formula that solves the credit-assignment problem. Sigmoid derivatives are obtained from the outputs alone, momentum stabilizes and accelerates the generalized delta rule, and the forward and backward passes together give an $O(W)$ algorithm for the gradient of the error surface.

---

### Q4. Explain the XOR problem and why a single-layer perceptron cannot solve it. Show how a single hidden layer with two neurons solves it, giving the weights, biases, and decision boundaries. Then state and explain the heuristics for making back-propagation perform better. [10 marks]

**Answer.**

### 1. The XOR problem and the limitation of a single layer

Rosenblatt's single-layer perceptron has no hidden neurons, so it cannot classify patterns that are not linearly separable. The **exclusive-OR (XOR)** problem is the standard example. It can be viewed as a special case of classifying the points of the **unit hypercube**; in the XOR case only the four corners of a **unit square** are used, corresponding to the input patterns $(0,0)$, $(0,1)$, $(1,1)$, and $(1,0)$, where a single bit changes as we move from one corner to the next.

The first and third patterns are in class 0:

$$0\oplus 0=0$$

and

$$1\oplus 1=0$$

where $\oplus$ denotes the exclusive-OR Boolean operator. The patterns $(0,0)$ and $(1,1)$ are at opposite corners of the square but produce the same output 0. The patterns $(0,1)$ and $(1,0)$ are also at opposite corners, but they are in class 1:

$$0\oplus 1=1$$

and

$$1\oplus 0=1$$

A single neuron with two inputs produces a **straight line** as its decision boundary: on one side the neuron outputs 1, on the other side 0. The position and orientation of the line are set by the weights and bias. Because $(0,0)$ and $(1,1)$ must lie in one decision region and $(0,1)$ and $(1,0)$ in the other, no single straight line can separate them. The single-layer perceptron therefore cannot solve XOR.

### 2. Solving XOR with one hidden layer of two neurons

The problem can be solved with a **single hidden layer of two neurons**, as in Fig. 4.8a; the signal-flow graph is Fig. 4.8b. The assumptions are:

- each neuron is a McCulloch–Pitts model with a threshold activation function;
- bits 0 and 1 are represented by levels 0 and $+1$.

![Figure 4.8 — Network for solving the XOR problem](images/fig-4-8.png)

The top hidden neuron ("Neuron 1") has

$$w_{11}=w_{12}=+1,\qquad b_1=-\frac{3}{2}$$

Its decision boundary has slope $-1$ and is positioned as in Fig. 4.9a. The bottom hidden neuron ("Neuron 2") has

$$w_{21}=w_{22}=+1,\qquad b_2=-\frac{1}{2}$$

and its boundary is positioned as in Fig. 4.9b.

The output neuron ("Neuron 3") has

$$w_{31}=-2,\qquad w_{32}=+1,\qquad b_3=-\frac{1}{2}$$

It forms a linear combination of the two hidden decision boundaries; the result is Fig. 4.9c. The bottom hidden neuron has an excitatory (positive) connection to the output, while the top hidden neuron has an inhibitory (negative) connection. When both hidden neurons are off — input $(0,0)$ — the output remains off. When both are on — input $(1,1)$ — the output is switched off because the larger negative weight from the top neuron overpowers the positive weight from the bottom neuron. When the top neuron is off and the bottom neuron is on — input $(0,1)$ or $(1,0)$ — the output is switched on by the bottom neuron's positive weight. The network therefore solves XOR.

![Figure 4.9 — Decision boundaries constructed by the XOR network](images/fig-4-9.png)

### 3. Heuristics for making back-propagation perform better

Designing an MLP with back-propagation is often described as more an art than a science, because many design choices depend on experience. Nevertheless, eight methods significantly improve performance.

**(1) Stochastic versus batch update.** The stochastic (sequential) mode, with pattern-by-pattern updating, is computationally faster than batch mode, especially when the training sample is large and highly redundant. Highly redundant data make the estimation of the Jacobian required by the batch update expensive.

**(2) Maximizing information content.** Each training example should carry the largest possible information content for the task. Two ways to realize this are:

- use the example that produces the **largest training error**;
- use an example that is **radically different** from all those used previously.

Both heuristics aim to search more of the weight space. In pattern classification, a simple and common technique is to **shuffle** the examples from epoch to epoch, ideally so that successive examples rarely belong to the same class.

**(3) Activation function.** For speed of learning, the sigmoid should be an **odd function** of its argument:

$$\varphi(-v)=-\varphi(v)$$

This is satisfied by the hyperbolic tangent

$$\varphi(v)=a\tanh(bv)$$

but not by the logistic function. Suitable values are $a=1.7159$ and $b=\frac{2}{3}$. The hyperbolic tangent then has three useful properties:

- $\varphi(1)=1$ and $\varphi(-1)=-1$;
- at the origin the slope (effective gain) is close to unity: $\varphi(0)=ab=1.7159\left(\frac{2}{3}\right)=1.1424$;
- the second derivative attains its maximum at $v=1$.

![Figure 4.10 — Graph of the hyperbolic tangent function](images/fig-4-10.png)

**(4) Target values.** The desired responses should lie **inside** the range of the sigmoid, not at its limiting values. Otherwise back-propagation drives the free parameters to infinity and slows learning by saturating the hidden neurons. For the hyperbolic tangent with limiting value $+a$, set

$$d_j=a-\varepsilon$$

and for limiting value $-a$, set

$$d_j=-a+\varepsilon$$

where $\varepsilon$ is a positive constant. With $a=1.7159$, one may choose $\varepsilon=0.7159$, so that the target is conveniently $\pm 1$, as in Fig. 4.10.

**(5) Normalizing the inputs.** Each input variable should be preprocessed so that its mean over the training sample is close to zero, or at least small compared with its standard deviation. If the inputs are consistently positive, the weights of a first-hidden-layer neuron can only increase or decrease together; changing the weight-vector direction then requires zigzagging through the error surface, which is slow. Two further measures accelerate learning:

- the input variables should be **uncorrelated**, which can be done by principal-components analysis;
- the decorrelated variables should be scaled so that their **covariances are approximately equal**, so that different weights learn at approximately the same speed.

Figure 4.11 illustrates the three steps — mean removal, decorrelation, and covariance equalization — applied in that order. When the inputs are transformed in this way and used with the hyperbolic tangent of Fig. 4.10, the variance of the individual neural outputs is close to unity, because the effective gain of the sigmoid over its useful range is roughly unity.

![Figure 4.11 — Mean removal, decorrelation, and covariance equalization](images/fig-4-11.png)

**(6) Initialization.** Large initial weights are likely to saturate the neurons, making the local gradients small and learning slow. Small initial weights make the algorithm operate on a very flat area around the origin of the error surface; for sigmoids such as the hyperbolic tangent, the origin is a **saddle point**, with negative curvature across the saddle and positive curvature along it. Both extremes should be avoided.

For a hyperbolic-tangent MLP with zero biases and inputs with zero mean, unit variance and no correlation, the induced local field of neuron $j$ is

$$v_j=\sum_{i=1}^{m}w_{ji}y_i$$

Assume also that the weights are drawn from a uniform distribution with zero mean, $\mu_w=\mathbb{E}[w_{ji}]=0$, and variance $\sigma_w^2=\mathbb{E}[w_{ji}^2]$. Then the induced local field has mean $\mu_v=0$ and variance

$$\begin{aligned}
\sigma_v^2&=\mathbb{E}[(v_j-\mu_v)^2]=\mathbb{E}[v_j^2]\\
&=\mathbb{E}\left[\sum_{i=1}^{m}\sum_{k=1}^{m}w_{ji}w_{jk}y_iy_k\right]\\
&=\sum_{i=1}^{m}\sum_{k=1}^{m}\mathbb{E}[w_{ji}w_{jk}]\mathbb{E}[y_iy_k]\\
&=\sum_{i=1}^{m}\mathbb{E}[w_{ji}^2]=m\sigma_w^2
\end{aligned}$$

where $m$ is the number of synaptic connections of the neuron. To place the standard deviation of the induced local field in the transition region between the linear and saturated parts of the sigmoid, set $\sigma_v=1$. Then

$$\sigma_w=m^{-1/2} \tag{4.48}$$

Thus the uniform distribution from which the weights are selected should have mean zero and variance equal to the reciprocal of the number of synaptic connections of the neuron.

**(7) Learning from hints.** Learning from examples infers an unknown input–output mapping $f(\cdot)$ from samples. **Learning from hints** allows prior information about $f(\cdot)$ — invariances, symmetries, or other knowledge — to enter the learning process. This can accelerate the search and improve the final estimate. The use of Eq. (4.48) is itself an example.

**(8) Learning rates.** All neurons should ideally learn at the same rate. Because the last layers usually have larger local gradients than the front layers, the learning rate should be **smaller** in the last layers than in the front layers. Neurons with many inputs should have a smaller learning rate than neurons with few inputs, so that all neurons have a similar learning time. For a given neuron, the learning rate should be inversely proportional to the square root of the number of synaptic connections to that neuron.

**Conclusion.** XOR is not linearly separable, so a single-layer perceptron cannot represent it. Adding one hidden layer of two threshold neurons creates two intermediate decision boundaries whose combination separates the opposite corners of the square, and a single output neuron with weights $(-2,+1)$ and bias $-\frac12$ implements the XOR decision. The eight heuristics — stochastic update, informative examples, odd-symmetric tanh, targets inside the sigmoid range, normalized inputs, variance-scaled initialization $\sigma_w=m^{-1/2}$, learning from hints, and layer-dependent learning rates — make back-propagation converge faster and more reliably.

---

### Q5. Explain back-propagation and differentiation. Define the sensitivity and Jacobian and discuss rank deficiency. Define the Hessian and its role in on-line learning. Derive optimal annealing of the learning rate and describe Murata's adaptive control of the learning rate. [10 marks]

**Answer.**

### 1. Back-propagation as differentiation

Back-propagation is a computationally efficient technique for evaluating the partial derivatives of the network's approximating function $F(\mathbf{w},\mathbf{x})$ with respect to every element of the weight vector $\mathbf{w}$, for a given input $\mathbf{x}$. Once these derivatives are available, a gradient-descent step can be formed for every weight at a cost that remains linear in the number of weights.

Consider the multilayer perceptron with two hidden layers and one output neuron in Fig. 4.14. Order the weights layer by layer, neuron by neuron, and synapse by synapse. The function realized by the network is a nested composition,

$$F(\mathbf{w},\mathbf{x})=\varphi\bigl(\mathcal{A}_1^{(3)}\bigr), \tag{4.50}$$

where $\mathcal{A}_1^{(3)}$ denotes the architectural expression for the output neuron. Writing the nested induced local fields explicitly and applying the chain rule gives derivatives such as

$$\frac{\partial F}{\partial w_{1k}^{(3)}}
=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,\varphi\bigl(\mathcal{A}_k^{(2)}\bigr), \tag{4.51}$$

$$\frac{\partial F}{\partial w_{kj}^{(2)}}
=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,
\varphi'\bigl(\mathcal{A}_k^{(2)}\bigr)\,
\varphi\bigl(\mathcal{A}_j^{(1)}\bigr)\,w_{1k}^{(3)}, \tag{4.52}$$

and

$$\frac{\partial F}{\partial w_{ji}^{(1)}}
=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,
\varphi'\bigl(\mathcal{A}_j^{(1)}\bigr)\,x_i
\left[\sum_k w_{1k}^{(3)}\,
\varphi'\bigl(\mathcal{A}_k^{(2)}\bigr)\,w_{kj}^{(2)}\right]. \tag{4.53}$$

![Figure 4.14 — Multilayer perceptron with two hidden layers and one output neuron](images/fig-4-14.png)

The pattern is the essence of back-propagation: a derivative deep in the network is the product of the local derivatives $\varphi'$ along the forward path, multiplied by the signal that the weight transmits. After the forward pass has stored the induced local fields and outputs, the backward pass reuses these local derivatives, so no derivative is recomputed unnecessarily.

### 2. Sensitivity and the Jacobian

For an element $\omega$ of $\mathbf{w}$, the **sensitivity** of the mapping $F$ is the dimensionless relative derivative

$$S_\omega^F=\frac{\partial F/F}{\partial\omega/\omega}.$$

It measures the fractional change in the output caused by a fractional change in one parameter. This is why the lower part of Fig. 4.7 is called a sensitivity graph.

Let $W$ be the total number of free parameters and $N$ the number of training examples. Computing the gradient of $F$ for each example $n=1,\dots,N$ gives an $N$-by-$W$ matrix of partial derivatives called the **Jacobian** of the multilayer perceptron. Each row corresponds to one training example. The Jacobian is particularly important in second-order methods because $\mathbf{J}^T\mathbf{J}$ approximates the Hessian of a sum-of-squares cost.

Experimental evidence shows that many neural-network training problems are intrinsically **ill conditioned**, with a Jacobian that is almost rank deficient. The rank of a matrix is the number of linearly independent rows or columns; the Jacobian is **rank deficient** if its rank is less than $\min(N,W)$. Any rank deficiency means that back-propagation obtains only partial information about the possible search directions, and it is a cause of long training times.

### 3. The Hessian

The **Hessian** of the average cost $\mathcal{E}_{\mathrm{av}}(\mathbf{w})$ is its second derivative with respect to the weight vector:

$$\mathbf{H}=\frac{\partial^2\mathcal{E}_{\mathrm{av}}(\mathbf{w})}{\partial\mathbf{w}^2}. \tag{4.54}$$

In back-propagation the Hessian has three roles:

1. its eigenvalues govern the dynamics of on-line learning;
2. its inverse provides the basis for network pruning (Section 4.14);
3. it underlies second-order optimization methods (Section 4.16).

The Hessian of an MLP error surface typically has a few small eigenvalues, many medium eigenvalues, and a few large eigenvalues, so its eigenvalues are widely spread. Three groups of factors create this spread:

- nonzero-mean input signals or nonzero-mean neural outputs;
- correlation between the elements of the input vector and between induced neural outputs;
- wide variation in the second-order derivatives from one layer to the next, with derivatives often smaller in lower layers.

### 4. Avoiding nonzero-mean inputs and the spectral trade-off

For nonzero-mean inputs, the condition number $\lambda_{\max}/\lambda_{\min}$ is larger than for zero-mean inputs, and a large ratio slows learning. Input means can be removed before the network. For hidden layers, the **logistic function** restricts outputs to $[0,1]$, creating a systematic bias in later layers; the **hyperbolic tangent** is odd symmetric, has outputs in $[-1,1]$, and permits zero-mean signals. Hence odd-symmetric activation functions often converge faster for large networks.

Near a local or global minimum, the asymptotic behavior of on-line learning shows:

- **Learning curve:** a minimal loss fixed by the optimal parameter $\mathbf{w}^*$, an additional loss caused by fluctuations of $\hat{\mathbf{w}}(n)$ around its mean, and a time-dependent term from the decreasing convergence speed.
- **Stability:** $\eta$ must satisfy $\eta<1/\lambda_{\max}$, where $\lambda_{\max}$ is the largest Hessian eigenvalue.
- **Speed:** convergence is dominated by the smallest eigenvalue $\lambda_{\min}$.

Thus a Hessian with large eigenvalue spread forces a small learning rate for stability and produces slow learning: the **spectral trade-off**.

### 5. Optimal annealing of the learning rate

In on-line learning the weights are updated example by example. Define the instantaneous error and mean-square error (expected risk):

$$\mathcal{E}(\mathbf{x}(n),\mathbf{d}(n);\mathbf{w})
=\frac{1}{2}\bigl\|\mathbf{d}(n)-\mathbf{F}(\mathbf{x}(n);\mathbf{w})\bigr\|^2, \tag{4.55}$$

$$J(\mathbf{w})=\mathbb{E}_{\mathbf{x},\mathbf{d}}[\mathcal{E}(\mathbf{x},\mathbf{d};\mathbf{w})], \tag{4.56}$$

$$\mathbf{w}^*=\arg\min_{\mathbf{w}}J(\mathbf{w}). \tag{4.57}$$

The instantaneous gradient is

$$\mathbf{g}(\mathbf{x}(n),\mathbf{d}(n);\mathbf{w})
=\frac{\partial}{\partial\mathbf{w}}\mathcal{E}
=-\bigl(\mathbf{d}(n)-\mathbf{F}(\mathbf{x}(n);\mathbf{w})\bigr)
\mathbf{F}'(\mathbf{x}(n);\mathbf{w}), \tag{4.58}$$

where $\mathbf{F}'(\mathbf{x};\mathbf{w})=\partial\mathbf{F}(\mathbf{x};\mathbf{w})/\partial\mathbf{w}$. The on-line update is

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\eta(n)\,
\mathbf{g}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)). \tag{4.60}$$

Near the optimum, the ensemble-averaged dynamics are approximated by

$$\frac{d}{dt}\hat{\mathbf{w}}(t)=-\eta(t)\mathbf{K}^*\bigl(\mathbf{w}^*-\hat{\mathbf{w}}(t)\bigr), \tag{4.65}$$

where $\mathbf{K}^*=\mathbb{E}[\partial^2\mathcal{E}/\partial\mathbf{w}^2]$ is a positive-definite ensemble-averaged Hessian; in an ergodic environment the time-averaged Hessian $\mathbf{H}$ may replace it. Let $\mathbf{q}$ be an eigenvector of $\mathbf{K}^*$ with eigenvalue $\lambda$, and define

$$\xi(t)=\mathbb{E}\bigl[\mathbf{q}^T\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}}(t))\bigr]. \tag{4.67}$$

Then

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t),
\qquad
\xi(t)=c\exp\left(-\lambda\int\eta(t)\,dt\right). \tag{4.69, 4.70}$$

For the Darken–Moody annealing schedule

$$\eta(t)=\frac{\tau}{t+\tau}\eta_0, \tag{4.71}$$

the solution is

$$\xi(t)=c(t+\tau)^{-\lambda\tau\eta_0}. \tag{4.72}$$

For $\xi(t)\to0$ as $t\to\infty$, the exponent must be large, which is ensured by choosing

$$\eta_0=\frac{\alpha}{\lambda}, \qquad \alpha>0.$$

The convergence is dominated by the smallest eigenvalue $\lambda_{\min}$, so the optimally annealed on-line algorithm is summarized in discrete time by

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)
+\eta(n)\bigl[\mathbf{d}(n+1)-\mathbf{F}(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))\bigr]
\mathbf{F}'(\mathbf{x}(n+1);\hat{\mathbf{w}}(n)), \tag{4.76a}$$

$$\eta(n)=\frac{n_{\mathrm{switch}}}{n+n_{\mathrm{switch}}}\eta_0, \tag{4.76b}$$

$$\eta_0=\frac{\alpha}{\lambda_{\min}}. \tag{4.76c}$$

The schedule satisfies the stochastic-approximation conditions

$$\sum_t\eta(t)\to\infty,\qquad \sum_t\eta^2(t)<\infty. \tag{4.75}$$

For $n\gg n_{\mathrm{switch}}$ the learning rate behaves as $c/n$ with $c=n_{\mathrm{switch}}\eta_0$. After enough iterations the ensemble-averaged trajectory runs almost parallel to the eigenvector associated with $\lambda_{\min}$, as shown in Fig. 4.15. With a fixed learning rate, stability requires $\eta_0<1/\lambda_{\max}$; with optimal annealing, the choice is instead $\eta_0<1/\lambda_{\min}$. Because the annealing schedule requires $n_{\mathrm{switch}}$ to be known in advance, it is less suitable when the environment changes.

![Figure 4.15 — The evolution of the estimator over time t](images/fig-4-15.png)

### 6. Adaptive control of the learning rate

In a **nonstationary** environment, a prescribed time constant $n_{\mathrm{switch}}$ may not be realistic. Murata's adaptive control modifies the algorithm so that the learning rate itself is adjusted from the data.

The ensemble-averaged flow dynamics are written as

$$\frac{d}{dt}\hat{\mathbf{w}}(t)=-\eta(t)\,
\mathbb{E}_{\mathbf{x},\mathbf{d}}[\mathbf{f}(\mathbf{x}(t),\mathbf{d}(t);\hat{\mathbf{w}}(t))], \tag{4.77}$$

where $\mathbf{f}$ is a flow satisfying

$$\mathbb{E}_{\mathbf{x},\mathbf{d}}[\mathbf{f}(\mathbf{x},\mathbf{d};\mathbf{w}^*)]=\mathbf{0} \tag{4.78}$$

and having a positive-definite gradient for stability. Let $\xi(t)$ be the associated scalar mode. The learning rate evolves according to

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t), \tag{4.79}$$

$$\frac{d}{dt}\eta(t)=\alpha\eta(t)\bigl(\beta\xi(t)-\eta(t)\bigr), \qquad \alpha,\beta>0. \tag{4.80}$$

For $\alpha>\lambda$ the asymptotic solution is

$$\xi(t)=\frac{1}{\beta}\left(\frac{1}{\lambda}-\frac{1}{\alpha}\right)\frac{1}{t}, \tag{4.81}$$

$$\eta(t)=\frac{c}{t}, \qquad c=\frac{1}{\lambda}. \tag{4.82}$$

In discrete time the **Murata adaptive algorithm** is

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\eta(n)\,
\mathbf{f}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)), \tag{4.83}$$

$$\mathbf{r}(n+1)=\mathbf{r}(n)+\delta\,
\mathbf{f}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)),\qquad 0<\delta<1, \tag{4.84}$$

$$\eta(n+1)=\eta(n)+\alpha\eta(n)\bigl(\beta\|\mathbf{r}(n+1)\|-\eta(n)\bigr). \tag{4.85}$$

Here $\mathbf{r}(n)$ is an auxiliary running average of the flow, and $\delta$ is its leakage factor. The auxiliary vector links the learning rate to the observed flow without requiring a prescribed cost function. Unlike the continuous-time system, the discrete learning rate does not converge to zero; consequently

$$\lim_{n\to\infty}\hat{\mathbf{w}}(n)\neq\mathbf{w}^*. \tag{4.86}$$

The method is therefore **suboptimal in annealing**, but its virtue is that it can track a slowly moving optimum, or adapt after a sudden change, in a nonstationary environment where a $1/n$ rule would have made the learning rate too small to respond.

**Conclusion.** Back-propagation computes all derivatives of the nested network function by the chain rule; sensitivity and the Jacobian describe its first-order geometry, and rank deficiency means only partial search information. The Hessian's eigenvalues set stability ($\eta<1/\lambda_{\max}$) and speed ($\lambda_{\min}$), so a large spread slows learning; removing input means and using odd-symmetric activation functions helps. Optimal annealing uses $\eta(n)=[n_{\mathrm{switch}}/(n+n_{\mathrm{switch}})]\eta_0$ with $\eta_0=\alpha/\lambda_{\min}$, while Murata's adaptive control adjusts the learning rate from a running average of the flow to track nonstationary optima at the cost of a nonzero limiting error.

---

### Q6. Define generalization and the sample-size rule. State the universal approximation theorem, Barron's error bound, and the curse of dimensionality. Explain cross-validation and early stopping, then describe complexity regularization, weight decay, and optimal brain surgeon pruning. [10 marks]

**Answer.**

### 1. Generalization and Occam's razor

**Generalization** is the ability of a trained network to compute a mapping close to the unknown target function at **new points** drawn from the same environment but not present in the training sample.

Haykin frames generalization with **Occam's razor**: absent prior knowledge to the contrary, choose the simplest function consistent with the error criterion. In function approximation, the simplest function is the **smoothest** one, because smoothness demands the fewest computational resources and is natural in many physical applications. A smoother nonlinear mapping also helps with **ill-posed** input–output relationships, so that the network classifies novel patterns consistently with the training patterns.

![Figure 4.16 — (a) Properly fitted nonlinear mapping with good generalization. (b) Overfitted nonlinear mapping with poor generalization](images/fig-4-16.png)

Figure 4.16 contrasts proper fitting with **overfitting**: an overly flexible mapping fits the training data closely but oscillates between them and generalizes poorly.

### 2. Sufficient training-sample size

Generalization depends on three factors:

1. the size and representativeness of the training sample;
2. the architecture of the network;
3. the physical complexity of the problem.

The last is beyond our control. For a fixed architecture, a practical rule for the required sample size $N$ is

$$N=O\left(\frac{W}{\varepsilon}\right), \tag{4.87}$$

where $W$ is the total number of free parameters (weights and biases) and $\varepsilon$ is the fraction of test classification errors permitted. For a 10 percent error rate, $N$ should be about **10 times** the number of free parameters. This agrees with Widrow's rule of thumb for LMS: settling time is approximately the memory span divided by the misadjustment, with $\varepsilon$ playing a role analogous to misadjustment.

### 3. Universal approximation theorem

A multilayer perceptron maps an $m_0$-dimensional input to an $M$-dimensional output. The fundamental approximation question is: how many hidden layers are needed to approximate any continuous mapping?

> **Universal approximation theorem.** Let $\varphi(\cdot)$ be a nonconstant, bounded, and monotone-increasing continuous function. Let $I_{m_0}=[0,1]^{m_0}$ be the unit hypercube and $C(I_{m_0})$ the space of continuous functions on it. Given any $f\in C(I_{m_0})$ and any $\varepsilon>0$, there exist an integer $m_1$ and real constants $\alpha_i,b_i,w_{ij}$ ($i=1,\dots,m_1$; $j=1,\dots,m_0$) such that
> $$F(x_1,\dots,x_{m_0})
> =\sum_{i=1}^{m_1}\alpha_i\,
> \varphi\left(\sum_{j=1}^{m_0}w_{ij}x_j+b_i\right) \tag{4.88}$$
> satisfies
> $$\bigl|F(x_1,\dots,x_{m_0})-f(x_1,\dots,x_{m_0})\bigr|<\varepsilon$$
> for all points in the input space.

The theorem applies directly to an MLP with **one hidden layer**: the hidden neurons compute $\varphi(\sum_j w_{ij}x_j+b_i)$, and the output is a linear combination with weights $\alpha_i$. The hyperbolic tangent satisfies the conditions on $\varphi$.

Two cautions are essential:

- The theorem is an **existence theorem**. It says a single hidden layer is **sufficient** to approximate any continuous function uniformly; it does not tell how to find the weights, and it does not say one hidden layer is **optimal** in learning time, ease of implementation, or generalization.
- The theorem assumes a hidden layer of **unlimited size**, so it does not address the finite-resource case. With one hidden layer, neurons interact globally and improving one region may worsen another. With **two hidden layers**, the first can extract local features and the second can combine them into global features, making practical approximation more manageable.

### 4. Barron's error bound and the curse of dimensionality

Barron obtained approximation rates for a network with one layer of sigmoid hidden neurons and a linear output. Express a smooth target $f(\mathbf{x})$ by its multidimensional Fourier representation

$$f(\mathbf{x})=\int_{\mathbb{R}^{m_0}}\tilde{f}(\boldsymbol{\omega})
\exp(j\boldsymbol{\omega}^T\mathbf{x})\,d\boldsymbol{\omega}, \tag{4.89}$$

and define the first absolute moment

$$C_f=\int_{\mathbb{R}^{m_0}}\left|\tilde{f}(\boldsymbol{\omega})\right|
\,\|\boldsymbol{\omega}\|^{1/2}\,d\boldsymbol{\omega}. \tag{4.90}$$

$C_f$ quantifies the smoothness of $f$. For a network with $m_1$ hidden neurons, Barron's result gives an empirical squared-error bound

$$\mathcal{E}_{\mathrm{av}}(N)
=\frac{1}{N}\sum_{i=1}^{N}\bigl(f(\mathbf{x}_i)-F(\mathbf{x}_i)\bigr)^2
\le\frac{C_f'}{m_1}, \qquad C_f'=(2rC_f)^2, \tag{4.91}$$

and the total risk is bounded by

$$\mathcal{E}_{\mathrm{av}}(N)
\le O\left(\frac{C_f^2}{m_1}\right)
+O\left(\frac{m_0m_1}{N}\log N\right). \tag{4.92}$$

The two terms create a **tradeoff** in choosing the hidden-layer size $m_1$:

- the first term requires $m_1$ to be **large** for accurate approximation;
- the second term requires $m_0m_1/N$ to be **small** for accurate empirical fit, i.e. $m_1$ should be small for a fixed sample $N$.

Equating the two tendencies yields $m_1\approx C_f(N/(m_0\log N))^{1/2}$ and a risk of order $O(C_f\sqrt{m_0}(\log N/N))$, i.e. a rate close to $(1/N)^{1/2}$ (with a logarithmic factor). For traditional smooth functions with $s$ derivatives, the minimax rate is $(1/N)^{2s/(2s+m_0)}$; its performance deteriorates rapidly as input dimension $m_0$ grows. This is the **curse of dimensionality**. The MLP escapes it only under the smoothness condition that $C_f$ remain finite. If the target is very complex in high dimensions, dense sampling would be needed, yet sampling density is proportional to $N^{1/m_0}$ and high-dimensional spaces are difficult to cover. The remedies are to incorporate prior knowledge and to design the network so that smoothness increases with input dimensionality.

### 5. Cross-validation

Supervised learning is a **choice of network parameterization** among candidate models. **Cross-validation** is the standard statistical tool for model selection. The data set is randomly partitioned into a **training sample** and a separate **test set**; the training sample is further split into:

- an **estimation subset**, used to estimate parameters (train the model);
- a **validation subset**, used to select or validate the model.

The final **test set** is different from the validation set, so the selected model is not judged on the same data used to choose it.

**Holdout model selection.** Consider a nested sequence of model classes

$$\mathcal{F}_1\subset\mathcal{F}_2\subset\cdots\subset\mathcal{F}_n, \tag{4.93}$$

where $\mathcal{F}_k$ contains networks with weight spaces of increasing size. The class is selected by the validation error

$$\mathcal{F}_{cv}=\min_{k=1,\dots,v}\left\{e_{\mathcal{T}''}(\mathcal{F}_k)\right\}, \tag{4.94}$$

where $\mathcal{T}''$ is the validation subset. If an $r$ fraction of the training sample is held out for validation, experiments and analysis suggest that a fixed $r\approx 0.2$ is a sensible default: about 80 percent of the sample estimates parameters and 20 percent validates the model.

**Early stopping.** Training by back-propagation learns in stages, from simple to complex mappings. The training error falls rapidly and then slowly. If training continues too long, the network begins to fit noise and **overfits**. Cross-validation detects this:

1. Train on the estimation subset.
2. Every few epochs, stop and run the network in forward mode on the validation subset.
3. Record the validation error, then resume training.
4. Stop at the minimum of the validation curve.

The estimation error usually decreases monotonically, but the validation error decreases to a minimum and then increases. Beyond the minimum, the network is learning noise, so the minimum is the stopping point (Fig. 4.17). In practice the validation curve is not smooth and may have several local minima, so the stopping criterion must be chosen systematically; stopping later ("slower" criterion) tends to give a small improvement in generalization at a substantial increase in training time.

![Figure 4.17 — Illustration of the early-stopping rule based on cross-validation](images/fig-4-17.png)

**Multifold cross-validation.** When labeled data are scarce, divide the $N$ examples into $K$ subsets ($K>1$, $K$ divides $N$). For each trial, train on all subsets except one and validate on the held-out subset; repeat $K$ times with a different held-out subset and average the validation errors (Fig. 4.18). The cost is that the model must be trained $K$ times.

![Figure 4.18 — Illustration of the multifold method of cross-validation. For a given trial, the subset of data shaded in red is used to validate the model trained on the remaining data](images/fig-4-18.png)

The extreme case is **leave-one-out**: train on $N-1$ examples and validate on the single left-out example, repeated $N$ times. It is used when $N$ is severely limited.

### 6. Complexity regularization

Network design is a statistical tradeoff between reliability of the training data and goodness of the model—the bias–variance dilemma. In supervised learning it is implemented by minimizing the **total risk**

$$R(\mathbf{w})=\mathcal{E}_{\mathrm{av}}(\mathbf{w})
+\lambda\mathcal{E}_c(\mathbf{w}), \tag{4.95}$$

where:

- $\mathcal{E}_{\mathrm{av}}(\mathbf{w})$ is the standard performance metric (for back-propagation, mean-square error on the training sample);
- $\mathcal{E}_c(\mathbf{w})$ is a **complexity penalty** depending only on the weights;
- $\lambda$ is the **regularization parameter** controlling their relative importance.

When $\lambda=0$, learning is unconstrained and the network is determined entirely by the data. When $\lambda\to\infty$, the penalty dominates and the data are effectively judged unreliable. Useful designs lie between these extremes.

### 7. Weight decay

In the **weight-decay procedure**, the complexity penalty is the squared Euclidean norm of the weight vector:

$$\mathcal{E}_c(\mathbf{w})=\|\mathbf{w}\|^2
=\sum_{i\in\mathcal{C}_{\mathrm{total}}}w_i^2, \tag{4.96}$$

where $\mathcal{C}_{\mathrm{total}}$ is the set of all synaptic weights. Weight decay drives weights toward zero and separates them into two groups:

1. weights with a significant influence on performance;
2. **excess weights** with little or no influence.

Without regularization, excess weights may take arbitrary values or overfit the data for a slight reduction in training error. The penalty suppresses them and thus improves generalization.

### 8. Optimal brain surgeon pruning

The **optimal brain surgeon (OBS)** uses second-order derivatives to decide which weights can be deleted with the smallest increase in error. Expand the average cost about the operating point:

$$\mathcal{E}_{\mathrm{av}}(\mathbf{w}+\Delta\mathbf{w})
=\mathcal{E}_{\mathrm{av}}(\mathbf{w})
+\mathbf{g}^T(\mathbf{w})\Delta\mathbf{w}
+\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}
+O\bigl(\|\Delta\mathbf{w}\|^3\bigr). \tag{4.97}$$

OBS makes two approximations:

1. **Extremal approximation:** pruning is done after training has converged, so the gradient at the minimum is zero and the linear term is ignored.
2. **Quadratic approximation:** the surface near the minimum is nearly quadratic, so higher-order terms are neglected.

Then

$$\Delta\mathcal{E}_{\mathrm{av}}
=\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}. \tag{4.98}$$

To delete weight $w_i$, impose

$$\mathbf{1}_i^T\Delta\mathbf{w}+w_i=0, \tag{4.99}$$

where $\mathbf{1}_i$ is the unit vector with a one in the $i$th position. Minimize $\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}$ subject to this constraint. Forming the Lagrangian and solving gives the optimal change in the remaining weights:

$$\Delta\mathbf{w}
=-\frac{w_i}{[\mathbf{H}^{-1}]_{i,i}}\mathbf{H}^{-1}\mathbf{1}_i, \tag{4.101}$$

and the corresponding increase in error:

$$S_i=\frac{w_i^2}{2[\mathbf{H}^{-1}]_{i,i}}. \tag{4.102}$$

$S_i$ is the **saliency** of weight $w_i$: the increase in mean-square error caused by deleting it. It is proportional to $w_i^2$ and inversely proportional to the $ii$th diagonal entry of $\mathbf{H}^{-1}$. Thus a small weight can still have large saliency if its curvature is small. OBS deletes the weight with the **smallest saliency**, then updates the remaining weights by Eq. (4.101). It minimizes over the surviving weights (first level) and then over the choice of which weight to delete (second level).

To avoid forming $\mathbf{H}^{-1}$ directly when $W$ is large, one can compute it recursively. For a single-output network with cost

$$\mathcal{E}_{\mathrm{av}}(\mathbf{w})
=\frac{1}{2N}\sum_{n=1}^{N}\left(d(n)-o(n)\right)^2,$$

the Hessian at a minimum is approximated by

$$\mathbf{H}(N)\approx\frac1N\sum_{n=1}^{N}
\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)
\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)^T. \tag{4.105}$$

Define

$$\boldsymbol{\xi}(n)=\frac{1}{\sqrt{N}}\,
\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}. \tag{4.106}$$

Then

$$\mathbf{H}(n)=\sum_{k=1}^{n}\boldsymbol{\xi}(k)\boldsymbol{\xi}^T(k)
=\mathbf{H}(n-1)+\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n). \tag{4.107}$$

Applying the matrix-inversion lemma gives the recursive inverse Hessian

$$\mathbf{H}^{-1}(n)=\mathbf{H}^{-1}(n-1)
-\frac{\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)}
{1+\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)}. \tag{4.108}$$

Initialization uses $\mathbf{H}^{-1}(0)=\delta^{-1}\mathbf{I}$ with small $\delta>0$ to keep the matrix positive definite; its effect shrinks as examples accumulate. On benchmark problems OBS produced smaller networks than weight decay. Applied to the NETtalk network with well over 18,000 weights, it pruned the network to a mere **1,560 weights**.

**Conclusion.** Generalization is the ability to map unseen points correctly; Occam's razor favors the smoothest adequate mapping, and the sample-size rule $N=O(W/\varepsilon)$ gives about $10W$ examples for a 10 percent error rate. The universal approximation theorem guarantees that one hidden layer can approximate any continuous function, but it is nonconstructive and does not establish optimality; Barron's bounds show the approximation–estimation tradeoff, and the curse of dimensionality limits high-dimensional learning. Cross-validation and early stopping guard against overfitting, while complexity regularization adds $\lambda\mathcal{E}_c$, realized by weight decay and by OBS pruning using the saliency $S_i=w_i^2/(2[\mathbf{H}^{-1}]_{ii})$.

---

### Q7. Discuss the virtues and limitations of back-propagation learning. View supervised learning as an optimization problem and describe the main second-order methods. Distinguish small-scale from large-scale learning problems and compare optimization algorithms by their convergence rates. [10 marks]

**Answer.**

### 1. What back-propagation is

Back-propagation is not a design algorithm that produces the optimum multilayer perceptron. It is a **computationally efficient method for computing the gradients**—the first-order partial derivatives—of the cost function $\mathcal{E}(\mathbf{w})$ with respect to all adjustable parameters. Its power comes from two properties:

1. the computation is **local**, and
2. in the on-line mode it performs **stochastic gradient descent** in weight space.

### 2. Virtues

**Connectionism and local computation.** Back-propagation respects the **locality constraint**: each neuron's computation depends only on neurons directly connected to it. Local computation is advocated because it provides a metaphor for biological neural networks, permits **graceful degradation** and fault tolerance when hardware fails, and is well suited to **parallel** implementation.

**Hidden feature detectors and replicator mapping.** Hidden neurons act as feature detectors. A striking demonstration is the **replicator** or **identity map**: a network with a single hidden layer whose output layer has the same size as the input layer, with a smaller hidden layer ($M<m$), is trained to reproduce the input at the output. Because the target equals the input, training is unsupervised. The bottleneck forces the hidden layer to produce an **encoded** representation $\mathbf{s}$ of the input, and the same network can act as a **decoder**. The smaller $M$ is relative to $m$, the more effective the network is as a data-compression system.

![Figure 4.19 — (a) Replicator network (identity map) with a single hidden layer used as an encoder. (b) Block diagram for the supervised training of the replicator network. (c) Part of the replicator network used as a decoder](images/fig-4-19.png)

**Function approximation.** An MLP trained by back-propagation is a nested sigmoidal structure,

$$F(\mathbf{x},\mathbf{w})=
\varphi\left(\sum_k w_{ok}\,
\varphi\left(\sum_j w_{kj}\,
\varphi\left(\cdots\varphi\left(\sum_i w_{li}x_i\right)\right)\right)\right), \tag{4.109}$$

which is a **universal approximator**.

**Computational efficiency.** For a network with $W$ weights and biases, both the forward pass and the backward pass are linear in $W$. The computational complexity of back-propagation is therefore **$O(W)$**, which is as efficient as possible for updating all weights.

**Sensitivity analysis.** The relative sensitivity

$$S_\omega^F=\frac{\partial F/F}{\partial\omega/\omega} \tag{4.110}$$

can be obtained for every weight from the same backward pass. Thus a designer can rank the influence of parameters at little extra cost.

**Robustness.** For a linear observation model, LMS is an $H^\infty$-optimal filter; for a nonlinear model, back-propagation is a **locally $H^\infty$-optimal filter**, provided the initial weights are close enough to a good minimum that training is not trapped in a poor local minimum. In this sense LMS and back-propagation belong to the same class of minimax-optimal algorithms.

### 3. Limitations

**Slow convergence.** Back-propagation uses an instantaneous gradient estimate and therefore zigzags; it is a stochastic approximation and can converge slowly. Two causes are:

1. **Ill-conditioning of the error surface:** if the surface is flat along a weight direction, the derivative and the adjustment are small, so many iterations are needed; if it is highly curved, a large derivative may cause **overshoot**.
2. **Wrong direction:** the negative gradient may point away from the minimum, so weight adjustments move learning in an unhelpful direction.

Annealing the learning rate is one remedy.

**Local minima.** The error surface generally has many local minima in addition to global minima. Because back-propagation is a hill-climbing (descent) method, it can be trapped in a local minimum where every small change in weights increases the error, even though a much lower cost exists elsewhere.

**Scaling problem.** Although MLPs are universal approximators in principle, learning time can grow badly with task complexity. For the **parity function**, the predicate order equals the number of inputs, and experiments show that training time grows **exponentially** with the number of inputs, i.e. with predicate order. Hence a fully connected MLP is not a practical general-purpose learning machine for large, complex tasks. The remedy is to encode prior knowledge about the problem into the **architecture** and into constraints on the weights; this is precisely what convolutional networks do.

### 4. Supervised learning as numerical optimization

Average the cost over the training sample and expand about the current weight vector:

$$\mathcal{E}_{\mathrm{av}}(\mathbf{w}(n)+\Delta\mathbf{w}(n))
=\mathcal{E}_{\mathrm{av}}(\mathbf{w}(n))
+\mathbf{g}^T(n)\Delta\mathbf{w}(n)
+\frac12\Delta\mathbf{w}^T(n)\mathbf{H}(n)\Delta\mathbf{w}(n)
+\text{higher-order terms}, \tag{4.111}$$

where

$$\mathbf{g}(n)=\left.\frac{\partial\mathcal{E}_{\mathrm{av}}(\mathbf{w})}{\partial\mathbf{w}}\right|_{\mathbf{w}(n)}, \tag{4.112}$$

$$\mathbf{H}(n)=\left.\frac{\partial^2\mathcal{E}_{\mathrm{av}}(\mathbf{w})}{\partial\mathbf{w}^2}\right|_{\mathbf{w}(n)}. \tag{4.113}$$

**Steepest descent (back-propagation).** Using only the linear term,

$$\Delta\mathbf{w}(n)=-\eta\mathbf{g}(n). \tag{4.114}$$

It is simple but converges slowly, sometimes excruciatingly for large-scale problems; the momentum term is only a crude second-order correction.

**Newton's method.** Using the quadratic term, the optimal adjustment solves $\mathbf{H}\Delta\mathbf{w}=-\mathbf{g}$, so

$$\Delta\mathbf{w}^*(n)=-\mathbf{H}^{-1}(n)\mathbf{g}(n). \tag{4.115}$$

For a quadratic cost, Newton's method reaches the minimum in one iteration. For an MLP it is handicapped because:

1. computing $\mathbf{H}^{-1}$ can be expensive;
2. $\mathbf{H}$ must be nonsingular and ideally positive definite, but an MLP Hessian may be rank deficient;
3. for a nonquadratic cost, Newton's method may diverge.

**Quasi-Newton methods.** These maintain a positive-definite approximation $\mathbf{S}(n)$ to the inverse Hessian, so that

$$\mathbf{s}(n)=-\mathbf{S}(n)\mathbf{g}(n),$$

and extract curvature information from successive gradients:

$$\mathbf{q}(n)=\mathbf{g}(n+1)-\mathbf{g}(n),\qquad
\Delta\mathbf{w}(n)=\mathbf{w}(n+1)-\mathbf{w}(n). \tag{4.134, 4.135}$$

The BFGS method is the best-known member; DFP is another. Quasi-Newton methods converge faster than steepest descent near a minimum and are less sensitive to line-search accuracy, but they store an approximation matrix and cost $O(W^2)$, so they are practical only for small networks.

**Conjugate-gradient method.** The conjugate-gradient method is intermediate between steepest descent and Newton's method. It minimizes a quadratic function

$$f(\mathbf{x})=\frac12\mathbf{x}^T\mathbf{A}\mathbf{x}-\mathbf{b}^T\mathbf{x}+c \tag{4.116}$$

using directions that are **$\mathbf{A}$-conjugate**:

$$\mathbf{s}^T(n)\mathbf{A}\mathbf{s}(j)=0,\qquad n\ne j. \tag{4.118}$$

If $\mathbf{A}=\mathbf{I}$, conjugacy reduces to ordinary orthogonality. Geometrically, transforming the ellipse $f(\mathbf{x})=\text{const}$ into a circle via $\mathbf{v}=\mathbf{A}^{1/2}\mathbf{x}$ turns $\mathbf{A}$-conjugate directions into orthogonal directions (Fig. 4.20).

![Figure 4.20 — Interpretation of A-conjugate vectors](images/fig-4-20.png)

The conjugate-direction update is

$$\mathbf{x}(n+1)=\mathbf{x}(n)+\eta(n)\mathbf{s}(n), \tag{4.119}$$

with $\eta(n)$ chosen by a line search minimizing $f(\mathbf{x}(n)+\eta\mathbf{s}(n))$. Since the conjugate directions are linearly independent, they span the space and the quadratic minimum is reached in at most $W$ iterations. In the **scaled conjugate-gradient method**, directions are generated sequentially as

$$\mathbf{s}(n)=\mathbf{r}(n)+\beta(n)\mathbf{s}(n-1), \tag{4.126}$$

where $\mathbf{r}(n)=\mathbf{b}-\mathbf{A}\mathbf{x}(n)$ is the residual. The **Polak–Ribière** formula is

$$\beta(n)=\frac{\mathbf{r}^T(n)\bigl(\mathbf{r}(n)-\mathbf{r}(n-1)\bigr)}
{\mathbf{r}^T(n-1)\mathbf{r}(n-1)}, \tag{4.128}$$

and the **Fletcher–Reeves** formula is

$$\beta(n)=\frac{\mathbf{r}^T(n)\mathbf{r}(n)}
{\mathbf{r}^T(n-1)\mathbf{r}(n-1)}. \tag{4.129}$$

For an MLP, the quadratic approximation is obtained by identifying $\mathbf{A}$ with the Hessian $\mathbf{H}$ near a local minimum. Only gradients are needed, never the Hessian itself. The Polak–Ribière form is typically superior and is made globally convergent by clamping

$$\beta(n)=\max\{\beta_{\mathrm{PR}}(n),0\}, \tag{4.130}$$

which restarts the algorithm in the steepest-descent direction whenever $\beta_{\mathrm{PR}}<0$. The step $\eta(n)$ is found by a **line search**: bracket a unimodal minimum and then refine it by inverse parabolic interpolation (Brent's method).

**Levenberg–Marquardt method.** This method interpolates between Newton's method and gradient descent. The adjustment is

$$\Delta\mathbf{w}=-\bigl[\mathbf{H}+\lambda\mathbf{I}\bigr]^{-1}\mathbf{g}, \tag{4.142}$$

where $\lambda$ is a regularizing or loading parameter. When $\lambda=0$ it is Newton's method; when $\lambda$ is large it is effectively gradient descent. For an MLP with a single output and cost

$$\mathcal{E}_{\mathrm{av}}(\mathbf{w})=\frac{1}{2N}\sum_{i=1}^{N}
\bigl[d(i)-F(\mathbf{x}(i);\mathbf{w})\bigr]^2, \tag{4.143}$$

the Hessian can be approximated by the **outer-product approximation**

$$\mathbf{H}(\mathbf{w})\approx\frac1N\sum_{i=1}^{N}
\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]
\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]^T, \tag{4.146}$$

which is justified near a minimum. The Marquardt recipe adjusts $\lambda$: if a trial step increases the cost, multiply $\lambda$ by 10 and retry; if it decreases the cost, divide $\lambda$ by 10 and accept the step. The method is a batch first-order optimization technique for nonlinear least-squares problems.

**Second-order on-line learning.** For on-line learning, a simple second-order stochastic gradient method replaces $\eta(n)$ by an annealed inverse Hessian:

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)
-\frac1n\mathbf{H}^{-1}\mathbf{g}\bigl(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)\bigr). \tag{4.147}$$

Its price is that each iteration costs $O(W^2)$ instead of $O(W)$, and a full inverse Hessian may not be sparse. Three approximations reduce the cost:

- **diagonal approximation:** keep only the diagonal of $\mathbf{H}^{-1}$, giving $O(W)$ complexity;
- **low-rank approximation:** use the SVD to retain only the largest singular values, giving complexity between $O(W)$ and $O(W^2)$;
- **stochastic BFGS:** limited-memory quasi-Newton updates adapted to stochastic gradients.

### 5. Small-scale versus large-scale learning

Let the unknown regression function be $f(\mathbf{x})$, and define the expected risk of an approximating network $F(\mathbf{x};\mathbf{w})$:

$$J_{\mathrm{actual}}(f)=\mathbb{E}_{\mathbf{x},d}\left[\frac12(d-f(\mathbf{x}))^2\right]. \tag{4.159}$$

The conditional mean $\hat{f}^*=\mathbb{E}[d\mid\mathbf{x}]$ minimizes this risk, and $J_{\mathrm{actual}}(\hat{f}^*)$ is the absolute optimum. Since the joint distribution is unknown, one first restricts $f$ to the parametric family $F(\mathbf{x};\mathbf{w})$, with cost $J(\mathbf{w})$, and then replaces expected risk by empirical risk

$$\mathcal{E}_{\mathrm{av}}(N;\mathbf{w})
=\frac{1}{2N}\sum_{n=1}^{N}\bigl(d(n)-F(\mathbf{x}(n);\mathbf{w})\bigr)^2. \tag{4.165}$$

This yields three errors.

1. **Approximation error:**
   $$J(\hat{\mathbf{w}}^*)-J_{\mathrm{actual}}(\hat{f}^*), \tag{4.167)}$$
   caused by limiting the model to the chosen family $F$. It decreases as the network becomes larger and more flexible.
2. **Estimation error:**
   $$J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^*),$$
   caused by estimating the parameters from a finite sample of size $N$. It increases if the network becomes too complex for the available data.
3. **Optimization error:** the additional cost caused by stopping short of the exact minimizer because of limited computing time.

The first two form the excess error:

$$\underbrace{J(\hat{\mathbf{w}}_N)-J_{\mathrm{actual}}(\hat{f}^*)}_{\text{excess error}}
=\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^*)}_{\text{estimation error}}
+\underbrace{J(\hat{\mathbf{w}}^*)-J_{\mathrm{actual}}(\hat{f}^*)}_{\text{approximation error}}. \tag{4.168}$$

**Structural risk minimization (SRM).** Consider nested model classes

$$\mathcal{F}_1\subset\mathcal{F}_2\subset\cdots\subset\mathcal{F}_K \tag{4.169}$$

with increasing VC dimension $h$. As the size $K$ grows, the approximation error decreases but the estimation error increases. Figure 4.29 shows this tradeoff; the optimal capacity is near the point where the two errors are equal. Before that point the problem is **overdetermined** (capacity too small for the sample's detail); beyond it the problem is **underdetermined** (capacity too large for the sample). When the optimizer is exact ($\rho=0$), SRM fully addresses the small-scale problem.

![Figure 4.29 — Variations of the approximation and estimation errors with the size K](images/fig-4-29.png)

**Computational error.** In practice an on-line algorithm may stop before convergence, so the returned vector is $\tilde{\mathbf{w}}_N$, satisfying

$$\mathcal{E}_{\mathrm{av}}(N;\tilde{\mathbf{w}}_N)
\le\mathcal{E}_{\mathrm{av}}(N;\hat{\mathbf{w}}_N)+\rho, \tag{4.170}$$

where $\rho$ is the computational accuracy.

**Definition of small and large scale.** A supervised-learning problem is:

- **small-scale** when the number of training examples is the **active budget constraint**;
- **large-scale** when the **computing time** is the active budget constraint.

For a small-scale problem, the sample size is the binding resource. The designer should make $N$ as large as the budget allows, drive $\rho\to0$, and then choose the network capacity by SRM. For a large-scale problem, computing time is binding, and the excess error gains a third term:

$$\underbrace{J(\tilde{\mathbf{w}}_N)-J_{\mathrm{actual}}(\hat{f}^*)}_{\text{total excess error}}
=\underbrace{J(\tilde{\mathbf{w}}_N)-J(\hat{\mathbf{w}}_N)}_{\text{optimization error}}
+\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^*)}_{\text{estimation error}}
+\underbrace{J(\hat{\mathbf{w}}^*) - J_{\mathrm{actual}}(\hat{f}^*)}_{\text{approximation error}}. \tag{4.171}$$

Because computing time $T$ depends on $N$, $K$, and $\rho$, these terms are coupled; reducing the optimization error requires more compute, larger $N$, or both, which affects the other errors.

### 6. Convergence-rate comparison

For large-scale learning, the choice of optimization algorithm matters critically. Figure 4.30 plots $\log\rho$ against $\log T$ for three classes:

- **bad algorithm:** $\rho$ decreases like $1/T$;
- **mediocre algorithm:** $\rho$ decreases like $\exp(-T)$;
- **good algorithm:** $\rho$ decreases faster than $\exp(-T)$, i.e. superlinearly.

**Stochastic gradient descent (on-line)** is the bad case: it is cheapest per iteration, $O(m)$, but requires $O(1/\rho)$ time to reach accuracy $\rho$. **Batch gradient descent** is the mediocre case: $O(Nm)$ per iteration but $O(\log(1/\rho))$ time. **Second-order on-line gradient descent** is the good case: its iteration is expensive, $O(m(m+N))$, but it needs only $O(\log\log(1/\rho))$ time, so it wins when high accuracy is demanded.

![Figure 4.30 — Variations of the computational error versus computation time for three classes of optimization algorithm](images/fig-4-30.png)

| Algorithm | Cost per iteration | Time to reach accuracy $\rho$ |
|---|---|---|
| Stochastic gradient descent (on-line) | $O(m)$ | $O(1/\rho)$ |
| Gradient descent (batch) | $O(Nm)$ | $O(\log(1/\rho))$ |
| Second-order gradient descent (on-line) | $O(m(m+N))$ | $O(\log\log(1/\rho))$ |

Here $m$ is the input dimension and $N$ the number of training examples. Examples illustrate the distinction: adaptive equalization is small-scale and often uses LMS (stochastic first-order); reading a bank check—segmentation, character recognition, and interpretation of an image—is large-scale and has been solved in industry by convolutional networks trained with stochastic gradient methods over long periods.

**Conclusion.** Back-propagation is a local, $O(W)$ gradient engine with desirable properties—connectionism, replicator/encoder behaviour, universal approximation, cheap sensitivity analysis, and local $H^\infty$ robustness. Its limitations are slow convergence, local minima, and a scaling problem exemplified by the exponential training time for parity. Supervised learning can be accelerated by second-order methods: conjugate gradients, quasi-Newton/BFGS, Levenberg–Marquardt, and approximate second-order on-line algorithms. Small-scale problems are sample-limited and handled by structural risk minimization; large-scale problems are time-limited and involve approximation, estimation, and optimization errors. Their convergence rates—$O(1/\rho)$, $O(\log(1/\rho))$, and $O(\log\log(1/\rho))$—show why the preferred optimizer depends on the required accuracy and the available computing time.

---

### Q8. Explain the motivation and three structural constraints of convolutional networks, and describe a convolutional architecture for image recognition. Explain nonlinear filtering, short-term memory structures, the universal myopic mapping theorem, and NETtalk. [10 marks]

**Answer.**

### 1. Motivation for convolutional networks

Ordinary multilayer perceptrons are fully connected. For image recognition this is wasteful: a small pattern may occur anywhere in the image, yet a fully connected network must learn its identity separately at every location, and the number of free parameters becomes enormous.

A **convolutional network** is a multilayer perceptron designed specifically to recognize two-dimensional shapes with a high degree of **invariance to translation, scaling, skewing, and other distortions**. It imposes structural constraints that encode prior knowledge about images, and all weights are learned by supervised training, typically with back-propagation.

### 2. The three structural constraints

1. **Feature extraction by local receptive fields.** Each neuron takes synaptic inputs from a local **receptive field** in the previous layer. It is therefore forced to extract local features. Once a local feature has been detected, its exact location is less important, provided its position relative to other features is approximately preserved.
2. **Feature mapping and weight sharing.** Each computational layer consists of multiple **feature maps**, each a plane in which all individual neurons are constrained to share the same set of synaptic weights. Weight sharing has two benefits:
   - **shift invariance**, forced by convolving a small kernel with the input and then applying a sigmoid nonlinearity;
   - a large **reduction in the number of free parameters**.
3. **Subsampling.** Each convolutional layer is followed by a layer that performs local averaging and subsampling. This reduces the spatial resolution of the feature map and therefore reduces sensitivity to shifts and other distortions.

These three constraints—local receptive fields, weight sharing, and subsampling—dramatically reduce the capacity of the learning machine and thereby improve generalization.

### 3. Architecture for image processing

Figure 4.23 shows a convolutional network for image processing such as handwriting recognition. The input layer has $28\times28$ sensory nodes and receives approximately centered, normalized character images. The hidden layers alternate between convolution and subsampling.

1. **First hidden layer — convolution.** Four feature maps, each $24\times24$ neurons, each neuron having a $5\times5$ receptive field.
2. **Second hidden layer — subsampling.** Four feature maps, each $12\times12$ neurons. Each neuron has a $2\times2$ receptive field, a trainable coefficient, a trainable bias, and a sigmoid activation.
3. **Third hidden layer — second convolution.** Twelve feature maps of $8\times8$ neurons. A neuron may receive connections from several feature maps of the previous hidden layer.
4. **Fourth hidden layer — second subsampling.** Twelve feature maps, each $4\times4$ neurons, with the same subsampling principle.
5. **Output layer — final convolution.** Twenty-six neurons, one for each possible character, each with a $4\times4$ receptive field.

![Figure 4.23 — Convolutional network for image processing such as handwriting recognition](images/fig-4-23.png)

Alternating convolution and subsampling produces a **"bipyramidal" effect**: the number of feature maps increases while the spatial resolution decreases at each stage. This design is inspired by Hubel and Wiesel's simple and complex cells in the visual cortex.

Because of weight sharing, the network has approximately **100,000 synaptic connections but only about 2,600 free parameters**. Reducing the number of free parameters improves generalization and also allows parallel implementation. Repeatedly cycling the simple back-propagation algorithm through the training sample adjusts all shared weights and biases.

**Conclusion of this part.** A manageable MLP can learn a high-dimensional nonlinear mapping if prior knowledge constrains its architecture. In convolutional networks, local receptive fields, weight sharing, and subsampling provide shift invariance, parameter reduction, and distortion tolerance, enabling accurate image recognition with far fewer free parameters than a fully connected network.

### 4. Nonlinear filtering: static networks with memory

A static network such as the MLP is naturally suited to structural pattern recognition, where the input is a fixed pattern. In **temporal pattern recognition**, or **nonlinear filtering**, the response at a given instant depends not only on the present input sample but also on past samples. Time is an ordered quantity, and the network must possess **short-term memory**.

A general nonlinear filter can be built as a cascade of two subsystems:

1. a **short-term memory** that stores and exposes delayed versions of the input; and
2. a **static nonlinear network** (for example, an MLP) that maps the memory's outputs to the filter output.

![Figure 4.24 — Nonlinear filter built on a static neural network](images/fig-4-24.png)

The separation of roles is clean: the linear memory accounts for time, and the static neural network accounts for nonlinearity.

Time can be represented in two ways:

- **implicitly**, as in a tapped-delay line or gamma memory, where time enters through the delayed inputs to a static network; or
- **explicitly**, as in a biological delay-line system, where time has its own internal representation.

This section deals with the implicit representation.

### 5. Short-term memory structures

A discrete-time memory consists of $p$ identical sections in cascade, each with impulse response $h(n)$. The number $p$ is the **order of the memory**. It provides $p+1$ taps (counting the direct connection), so the static network has $m=p+1$ inputs. Each section is causal and normalized, and $h(n)$ is the **generating kernel**.

Two attributes characterize a memory:

- **Memory depth** $D$: the first time moment of the overall impulse response,
  $$D=\sum_{n=0}^{\infty}n\,h_{\mathrm{overall}}(n). \tag{4.153}$$
  A high-depth memory stores information farther into the past.
- **Memory resolution** $R$: the number of taps per unit time. A high-resolution memory preserves fine temporal detail.

For fixed order $p$, the product $DR$ is constant and equal to $p$. Thus depth and resolution trade against each other.

**Tapped-delay-line memory.** The generating kernel is the unit impulse

$$h(n)=\delta(n)=\begin{cases}1,&n=0\\0,&n\ne0.\end{cases} \tag{4.154}$$

Its overall impulse response is

$$h_{\mathrm{overall}}(n)=\delta(n-p), \tag{4.155}$$

so $D=p$ and $R=1$. It has one tap per time unit and maximum resolution.

**Gamma memory.** The generating kernel is

$$h(n)=\mu(1-\mu)^{n-1},\qquad n\ge1, \tag{4.156}$$

where $0<\mu<2$ for stability. The overall impulse response is

$$h_{\mathrm{overall}}(n)
=\binom{n-1}{p-1}\mu^{p}(1-\mu)^{n-p},\qquad n\ge p. \tag{4.157}$$

Its depth is $D=p/\mu$ and its resolution is $R=\mu$, so $DR=p$. Choosing $\mu<1$ increases depth at the expense of resolution; when $\mu=1$, the gamma memory reduces to an ordinary tapped-delay line.

![Figure 4.25 — Generalized tapped-delay-line memory of order p](images/fig-4-25.png)

![Figure 4.26 — Family of impulse responses of the gamma memory for order p = 1, 2, 3, 4 and μ = 0.7](images/fig-4-26.png)

### 6. Universal myopic mapping theorem

A **myopic** map has uniformly fading memory: the influence of past inputs decays with time. The universal myopic mapping theorem states that any shift-invariant myopic dynamic map can be uniformly approximated arbitrarily well by a structure consisting of a bank of linear filters followed by a static nonlinear network.

![Figure 4.27 — Generic structure for universal myopic mapping theorem](images/fig-4-27.png)

The theorem provides a theoretical foundation for nonlinear filters built as "linear memory + static nonlinearity." It has several practical implications:

1. **Justification for NETtalk:** a feedforward network with a finite window of letters can approximate the text-to-phoneme mapping.
2. **A design framework for nonlinear system models:** the linear filters can be FIR or IIR; if the linear filters are stable, the overall structure is stable, and the memory and nonlinearity are handled by separate blocks.
3. **Prediction of stationary time series:** for a series $x(1),x(2),\dots$, set the desired output to the future sample $x(n+1)$; the network then builds a nonlinear predictor of the underlying law. The output neuron should be linear so that the predictor's dynamic range is not limited.

### 7. NETtalk

NETtalk is a multilayer perceptron that converts English text to phonemes. It has **203 source nodes**, **80 hidden neurons**, and **26 output neurons**, all using logistic sigmoids, with **18,629 synaptic weights** including a variable threshold for each neuron.

![Figure 4.28 — Schematic diagram of the NETtalk network architecture](images/fig-4-28.png)

Its input layer is organized into seven groups of nodes, one per letter of a **seven-letter window**. At each step the network is trained to produce the phoneme associated with the center letter, while the other six letters supply context. The text is stepped through the window letter by letter, and weights are adjusted after each word according to how closely the computed pronunciation matches the correct one.

NETtalk's behavior resembles human learning in several respects:

- training follows a **power law**;
- the more words it learns, the better it generalizes to new words;
- performance degrades very slowly when synapses are deliberately damaged;
- relearning after damage is much faster than the original learning.

**Conclusion.** Convolutional networks impose local receptive fields, weight sharing, and subsampling to achieve shift invariance and reduce free parameters (from about 100,000 connections to about 2,600 parameters in the example), making image recognition practical. Nonlinear filtering supplies the missing dimension of time by placing a short-term memory—tapped-delay line or gamma memory—in front of a static MLP. The universal myopic mapping theorem guarantees that this linear-memory-plus-static-nonlinearity structure can approximate any shift-invariant fading-memory map, and NETtalk is a classic demonstration of a memory-window MLP applied to text-to-phoneme conversion.

---

# Section B — 5-mark short-answer questions

> **Answer pattern:** definition → explanation/working → equation or diagram → conclusion. These answers are shorter than Section A but complete enough for a 5-mark question.

### Short Q1. Explain the limitation of the single-layer perceptron and the architecture and basic signals of the multilayer perceptron. [5 marks]

**Answer.**

**Limitation of the single-layer perceptron.** Rosenblatt's perceptron has no hidden neurons and can classify only **linearly separable** patterns. Its decision boundary is a single hyperplane, so it cannot represent a nonlinearly separable mapping such as XOR. The LMS algorithm is likewise built around a single linear neuron and has the same limitation.

**Multilayer perceptron.** The MLP removes this restriction with one or more **hidden layers** between the input and output layers. Three features distinguish it:

1. each neuron has a **differentiable nonlinear activation function**;
2. there is at least one layer **hidden** from both input and output;
3. the network has a **high degree of connectivity**, determined by the weights.

**Two signal types.** In an MLP with two hidden layers (Fig. 4.1), signal flow is forward from left to right:

- **Function signals** enter at the input, propagate forward neuron by neuron, and emerge at the output. At each neuron the function signal is computed as a nonlinear function of the inputs and weights.
- **Error signals** originate at output neurons and propagate backward through the network. They drive the backward adjustment of the weights.

![Figure 4.1 — Architectural graph of a multilayer perceptron with two hidden layers](images/fig-4-1.png)

**Learning problem.** Hidden neurons act as **feature detectors**: they transform the input into a new feature space in which originally nonseparable classes may become separable. The difficulty is the **credit-assignment problem**: a hidden neuron has no specified desired response, so it is not obvious how to assign credit or blame for the output. Back-propagation solves this by propagating output errors backward and expressing each hidden neuron's local gradient in terms of the local gradients of the neurons it feeds.

**Training phases.** Back-propagation training has two phases:

1. **Forward phase:** weights are fixed; the input propagates forward and produces the output.
2. **Backward phase:** the output is compared with the desired response, producing error signals that propagate backward and adjust the weights.

**Conclusion.** The single-layer perceptron cannot solve nonlinearly separable problems. An MLP adds hidden nonlinear layers, uses function signals forward and error signals backward, lets hidden neurons act as feature detectors, and solves the credit-assignment problem through back-propagation.

---

### Short Q2. Define the training sample, error signal, instantaneous error energy, total instantaneous error energy, and average error energy. Compare batch learning with on-line learning. [5 marks]

**Answer.**

**Training sample.** The training sample is

$$\mathcal{T}=\{(\mathbf{x}(n),\mathbf{d}(n))\}_{n=1}^{N}, \tag{4.1}$$

where $\mathbf{x}(n)$ is the input pattern and $\mathbf{d}(n)$ the desired-response vector at iteration $n$.

**Error definitions.** For output neuron $j$, the **error signal** is

$$e_j(n)=d_j(n)-y_j(n), \tag{4.2}$$

where $y_j(n)$ is the network output. The **instantaneous error energy** of neuron $j$ is

$$\mathcal{E}_j(n)=\frac12 e_j^2(n). \tag{4.3}$$

The **total instantaneous error energy** of the network is

$$\mathcal{E}(n)=\frac12\sum_{j\in C}e_j^2(n), \tag{4.4}$$

where $C$ is the set of output neurons. The **average error energy** (empirical risk) over the sample is

$$\mathcal{E}_{\mathrm{av}}(N)
=\frac1N\sum_{n=1}^{N}\mathcal{E}(n)
=\frac1{2N}\sum_{n=1}^{N}\sum_{j\in C}e_j^2(n). \tag{4.5}$$

**Batch learning.** Weights are adjusted only after all $N$ examples of an epoch have been presented. The cost function is $\mathcal{E}_{\mathrm{av}}$, and updates are made epoch by epoch. Batch learning uses an accurate gradient estimate, can be parallelized, and is statistically well suited to nonlinear regression, but it requires large storage and is not naturally suited to tracking nonstationary environments.

**On-line learning.** Weights are adjusted example by example, using the instantaneous cost $\mathcal{E}(n)$. Because examples arrive in random order, the search is **stochastic**; this helps escape shallow local minima. It needs little storage, can exploit redundant data, and can track slow changes in a nonstationary environment. It is simple to implement and is the preferred mode for large-scale pattern-classification problems.

| Feature | Batch learning | On-line learning |
|---|---|---|
| Update timing | Once per epoch | After each example |
| Cost | $\mathcal{E}_{\mathrm{av}}$ | $\mathcal{E}(n)$ |
| Gradient estimate | Accurate | Noisy (stochastic) |
| Storage | High | Low |
| Parallelization | Good | Limited by sequential order |
| Local minima | More easily trapped | Stochasticity helps escape |
| Nonstationary data | Not suited | Can track changes |
| Typical use | Small/medium batch optimization | Large-scale pattern classification |

**Conclusion.** Error energies are built from $e_j=d_j-y_j$, with the average error energy summing over the whole sample. Batch learning uses the full sample gradient and is accurate but storage-heavy; on-line learning uses one example at a time, is stochastic and storage-light, and is preferred for large-scale and nonstationary problems.

---

### Short Q3. Derive the back-propagation delta rule and state the local gradient for output and hidden neurons. [5 marks]

**Answer.**

**Neuron model.** For neuron $j$, the induced local field is

$$v_j(n)=\sum_{i=0}^{m}w_{ji}(n)y_i(n), \tag{4.6}$$

with bias $w_{j0}=b_j$ corresponding to fixed input $y_0=+1$. The function signal is

$$y_j(n)=\varphi_j(v_j(n)). \tag{4.7}$$

**Chain rule.** The cost depends on weight $w_{ji}$ through $e_j\to y_j\to v_j\to w_{ji}$, so

$$\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}
=\frac{\partial\mathcal{E}}{\partial e_j}
\frac{\partial e_j}{\partial y_j}
\frac{\partial y_j}{\partial v_j}
\frac{\partial v_j}{\partial w_{ji}}. \tag{4.8}$$

For the relevant derivatives:

$$\frac{\partial\mathcal{E}}{\partial e_j}=e_j,\qquad
\frac{\partial e_j}{\partial y_j}=-1,\qquad
\frac{\partial y_j}{\partial v_j}=\varphi_j'(v_j),\qquad
\frac{\partial v_j}{\partial w_{ji}}=y_i.$$

Therefore

$$\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}
=-e_j(n)\varphi_j'(v_j(n))y_i(n). \tag{4.13}$$

**Delta rule.** Gradient descent gives

$$\Delta w_{ji}(n)=-\eta\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}
=\eta\,\delta_j(n)\,y_i(n), \tag{4.14, 4.15}$$

where the **local gradient** is

$$\delta_j(n)=-\frac{\partial\mathcal{E}(n)}{\partial v_j(n)}
=e_j(n)\varphi_j'(v_j(n)). \tag{4.16}$$

**Output neuron.** An output neuron has its own desired response, so $e_j=d_j-y_j=\delta_j$ is directly available through

$$\delta_j(n)=e_j(n)\varphi_j'(v_j(n)). \tag{4.16}$$

**Hidden neuron.** A hidden neuron has no desired response. Its error is determined recursively from all neurons $k$ to which it sends connections. Applying the chain rule,

$$\delta_j(n)=\varphi_j'(v_j(n))\sum_k\delta_k(n)w_{kj}(n), \tag{4.26}$$

where the sum runs over all neurons in the next layer that receive the output of neuron $j$.

**Summary.**

| Neuron position | Local gradient |
|---|---|
| Output | $\delta_j(n)=e_j(n)\varphi_j'(v_j(n))$ |
| Hidden | $\delta_j(n)=\varphi_j'(v_j(n))\sum_k\delta_k(n)w_{kj}(n)$ |
| Weight update | $\Delta w_{ji}(n)=\eta\delta_j(n)y_i(n)$ |

**Conclusion.** The chain rule yields the delta rule $\Delta w_{ji}=\eta\delta_jy_i$. The local gradient of an output neuron is its error times the activation derivative; that of a hidden neuron is its activation derivative times the weighted sum of the local gradients of the neurons it feeds. This recursive backward propagation solves the credit-assignment problem.

---

### Short Q4. Compare the logistic and hyperbolic-tangent activation functions, derive the momentum rule, and mention stopping criteria for back-propagation. [5 marks]

**Answer.**

**Logistic function.** The logistic sigmoid is

$$\varphi_j(v_j)=\frac{1}{1+\exp(-av_j)},\qquad a>0, \tag{4.32}$$

with output in $[0,1]$. Its derivative is

$$\varphi_j'(v_j)=a\,y_j(1-y_j). \tag{4.34}$$

For an output neuron,

$$\delta_j=a\,[d_j-o_j]\,o_j(1-o_j), \tag{4.35}$$

and for a hidden neuron,

$$\delta_j=a\,y_j(1-y_j)\sum_k\delta_kw_{kj}. \tag{4.36}$$

The derivative is maximum at $y_j=0.5$ and zero at $y_j=0$ or $1$, so weights change most when function signals lie in the midrange and not at saturation.

**Hyperbolic tangent.** The tanh sigmoid is

$$\varphi_j(v_j)=a\tanh(bv_j), \tag{4.37}$$

with output in $[-a,a]$. It is odd symmetric and, when $a=1.7159$ and $b=2/3$, its output ranges over $[-1,1]$, has unit values at $\pm1$, and has effective gain near unity at the origin. Its derivative is

$$\varphi_j'(v_j)=\frac{b}{a}\left[a-y_j\right]\left[a+y_j\right]. \tag{4.38}$$

For an output neuron,

$$\delta_j=\frac{b}{a}\left[d_j-o_j\right]\left[a-o_j\right]\left[a+o_j\right], \tag{4.39}$$

and for a hidden neuron,

$$\delta_j=\frac{b}{a}\left[a-y_j\right]\left[a+y_j\right]\sum_k\delta_kw_{kj}. \tag{4.40}$$

The odd symmetry of tanh permits zero-mean signals in hidden layers, reducing the eigenvalue spread of the Hessian and usually speeding learning. Recommended target values are $\pm1$, inside the sigmoid's limiting range, to avoid saturation and infinite weights.

**Momentum term.** A small learning rate makes learning slow; a large one may cause instability. The **generalized delta rule** adds a momentum term:

$$\Delta w_{ji}(n)=\alpha\Delta w_{ji}(n-1)
+\eta\delta_j(n)y_i(n), \tag{4.41}$$

where $\alpha$ is the momentum constant. Expanding recursively,

$$\Delta w_{ji}(n)
=\eta\sum_{t=0}^{n}\alpha^{n-t}\delta_j(t)y_i(t)
=-\eta\sum_{t=0}^{n}\alpha^{n-t}
\frac{\partial\mathcal{E}(t)}{\partial w_{ji}(t)}. \tag{4.42, 4.43}$$

For convergence, $0\le|\alpha|<1$. If consecutive derivatives have the same sign, the exponentially weighted sum grows and momentum accelerates descent in a steady downhill direction. If signs oscillate, the sum shrinks and momentum stabilizes the update. Momentum can also help avoid shallow local minima.

**Stopping criteria.** No universally valid stopping rule exists for back-propagation because convergence cannot be guaranteed in general. Common choices are:

- **Gradient threshold:** stop when $\|\mathbf{g}(\mathbf{w})\|$ is sufficiently small; this is necessary for a local minimum but can take long and requires computing the gradient.
- **Small change in average squared error:** stop when the rate of change of epoch error falls below a threshold (for example 0.1–1 percent); this may stop too early.
- **Generalization performance:** test the network and stop when generalization is adequate or has peaked, as in cross-validation and early stopping.

**Conclusion.** Logistic output is in $[0,1]$ and derivative $ay(1-y)$; tanh is odd symmetric with output in $[-a,a]$, derivative $(b/a)(a-y)(a+y)$, and is usually preferred for hidden layers. Momentum adds $\alpha\Delta w_{ji}(n-1)$, accelerating consistent directions and damping oscillatory ones. Stopping can be based on gradient norm, small error change, or validation performance.

---

### Short Q5. List and explain the heuristics for making back-propagation perform better. [5 marks]

**Answer.**

The eight heuristics of Section 4.6 are:

1. **Stochastic rather than batch update.** Pattern-by-pattern (on-line) updating is usually faster than batch updating, especially for large, highly redundant training samples, because the batch Jacobian is expensive to estimate and stochasticity helps escape shallow local minima.
2. **Maximize information content.** Present examples with large training error or examples radically different from earlier ones. A simple practical method is to **shuffle** examples from epoch to epoch, ideally so that successive examples rarely belong to the same class.
3. **Use an odd-symmetric activation function.** For fast learning, $\varphi(-v)=-\varphi(v)$, as satisfied by the hyperbolic tangent $\varphi(v)=a\tanh(bv)$, but not by the logistic function. Recommended constants are $a=1.7159$, $b=2/3$.
4. **Keep targets inside the sigmoid range.** Desired responses should not lie at the limiting values of the sigmoid, which would drive weights toward infinity and saturate hidden neurons. For tanh with limits $\pm a$, use $d_j=\pm(a-\varepsilon)$; with $a=1.7159$ and $\varepsilon=0.7159$, targets are $\pm1$.
5. **Normalize the inputs.** Make input means close to zero, remove correlations (for example by principal-components analysis), and equalize the decorrelated covariances. This gives each input comparable variance, avoids zigzagging, and makes weights learn at similar speeds.
6. **Choose proper initial weights.** Large initial weights saturate neurons and give small gradients; small weights operate near the flat origin (a saddle point for tanh). For zero-mean, unit-variance, uncorrelated inputs, choose weights with
   $$\sigma_w=m^{-1/2}, \tag{4.48}$$
   where $m$ is the number of inputs to the neuron, so the induced local field has standard deviation near unity and lies in the sigmoid's transition region.
7. **Learn from hints.** Incorporate prior knowledge such as invariances, symmetries, or other properties of the unknown mapping into the network design or learning process. This can accelerate the search and improve the final estimate.
8. **Layer-dependent learning rates.** All neurons should ideally learn at the same rate. Since later layers usually have larger local gradients, use **smaller** learning rates there; neurons with many inputs should have smaller rates than those with few inputs. A practical rule is that the learning rate for a neuron is inversely proportional to the square root of its number of synaptic connections.

**Conclusion.** These heuristics address the data order, activation function, target range, input conditioning, weight initialization, prior knowledge, and learning-rate distribution. Used together, they speed convergence and make back-propagation more reliable.

---

### Short Q6. Explain the XOR problem and show how a single hidden layer with two neurons solves it. [5 marks]

**Answer.**

**Why a single-layer perceptron fails.** XOR is not linearly separable. Its four input patterns are

$$(0,0)\to0,\qquad (0,1)\to1,\qquad (1,1)\to0,\qquad (1,0)\to1.$$

The patterns $(0,0)$ and $(1,1)$ belong to class 0, while $(0,1)$ and $(1,0)$ belong to class 1. A single neuron with two inputs draws one straight-line decision boundary. The two class-0 corners and two class-1 corners alternate around the square, so no single straight line can place the two class-0 points on one side and the two class-1 points on the other. Hence the single-layer perceptron cannot solve XOR.

**Solution with a hidden layer.** Use one hidden layer of two McCulloch–Pitts neurons and one output neuron (Fig. 4.8), with bits represented by levels 0 and $+1$:

- **Top hidden neuron (Neuron 1):**
  $$w_{11}=w_{12}=+1,\qquad b_1=-\frac32.$$
- **Bottom hidden neuron (Neuron 2):**
  $$w_{21}=w_{22}=+1,\qquad b_2=-\frac12.$$
- **Output neuron (Neuron 3):**
  $$w_{31}=-2,\qquad w_{32}=+1,\qquad b_3=-\frac12.$$

![Figure 4.8 — Network for solving the XOR problem](images/fig-4-8.png)

**How it works.**

- Neuron 1 is active roughly when $x_1+x_2>3/2$, so it separates the $(1,1)$ corner from the others. Its boundary has slope $-1$.
- Neuron 2 is active when $x_1+x_2>1/2$, separating $(0,0)$ from the three other corners; its boundary is parallel to that of Neuron 1 but shifted toward the origin.
- The output neuron combines the two hidden responses: the bottom hidden neuron excites the output with weight $+1$, while the top hidden neuron inhibits it with weight $-2$.

For input $(0,0)$ both hidden neurons are off, so the output is 0. For $(1,1)$ both hidden neurons are on, but the larger negative weight from the top neuron overpowers the positive weight from the bottom neuron, so the output is off. For $(0,1)$ or $(1,0)$ the top neuron is off and the bottom neuron is on, so the output is switched on. Thus the network implements XOR.

![Figure 4.9 — Decision boundaries constructed by the XOR network](images/fig-4-9.png)

The two hidden boundaries are linear, but their combination produces a nonlinearly separable decision region. This is the essential role of the hidden layer: it maps the input to a new feature space in which XOR becomes linearly separable.

**Conclusion.** XOR cannot be solved by a single straight-line boundary. A single hidden layer of two threshold neurons forms two intermediate boundaries, and an output neuron with weights $(-2,+1)$ and bias $-1/2$ combines them to produce the XOR function.

---

### Short Q7. Describe the computer experiment on pattern classification with a multilayer perceptron trained by back-propagation. [5 marks]

**Answer.**

**Data and objectives.** The experiment continues the double-moon pattern-classification sequence used earlier with the perceptron and least squares. It has two objectives:

1. show that an MLP trained by back-propagation can classify **nonlinearly separable** test data;
2. find a more difficult nonlinearly separable case in which the MLP fails.

**Network specifications.**

| Parameter | Value |
|---|---|
| Input layer | $m_0=2$ |
| Hidden layer | $m_1=20$ |
| Output layer | $m_2=1$ |
| Activation | hyperbolic tangent, $\varphi(v)=\dfrac{1-\exp(-2v)}{1+\exp(-2v)}$ |
| Thresholds | zero |
| Learning rate | annealed linearly from $10^{-1}$ down to $10^{-5}$ |

**Case $d=-4$.** The two moons have vertical separation $-4$ and overlap so that they are not linearly separable. Figure 4.12a shows the learning curve; convergence is effectively reached in about **15 epochs**. Figure 4.12b shows the optimal nonlinear decision boundary. The MLP classifies the test data perfectly, with **no errors**. The perfect performance is attributed to the hidden layer, which forms nonlinear feature boundaries.

![Figure 4.12 — Results for the MLP with distance d = -4](images/fig-4-12.png)

**Case $d=-5$.** The vertical separation is reduced to $-5$, making the task harder. The learning curve in Fig. 4.13a converges roughly **three times slower** than for $d=-4$. Figure 4.13b shows three classification errors in a test set of 2,000 points, an error rate of **0.15 percent**.

![Figure 4.13 — Results for the MLP with distance d = -5](images/fig-4-13.png)

**Decision boundary.** The boundary is found by locating the input coordinates $(x_1,x_2)$ for which the output neuron responds with zero, under the assumption that the classes are equally likely. A threshold of zero decides one class; otherwise the other class is chosen.

**Conclusion.** The MLP with 20 tanh hidden neurons solves the nonlinearly separable $d=-4$ double-moon problem perfectly and converges in about 15 epochs. For the harder $d=-5$ case it converges about three times more slowly and makes only 3 errors in 2,000 test points (0.15 percent), demonstrating the nonlinear classification power of the hidden layer.

---

### Short Q8. Explain back-propagation and differentiation: network function, sensitivity, Jacobian, and rank deficiency. [5 marks]

**Answer.**

**Network as a nested function.** For an MLP with two hidden layers and one output neuron, the network realizes a nested nonlinear function

$$F(\mathbf{w},\mathbf{x})=\varphi\bigl(\mathcal{A}_1^{(3)}\bigr), \tag{4.50}$$

where $\mathcal{A}_1^{(3)}$ denotes the nested expression involving the input $\mathbf{x}$ and all weights. For example, a network with one hidden layer and a linear output has

$$F(\mathbf{w},\mathbf{x})=\sum_{j=0}^{m_1}w_{oj}\,
\varphi\left(\sum_{i=0}^{m_0}w_{ji}x_i\right). \tag{4.49}$$

**Chain-rule differentiation.** Back-propagation evaluates $\partial F/\partial w$ for every weight by differentiating this composition. For the output weights, for example,

$$\frac{\partial F}{\partial w_{1k}^{(3)}}
=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)
\,\varphi\bigl(\mathcal{A}_k^{(2)}\bigr), \tag{4.51}$$

and for first-layer weights,

$$\frac{\partial F}{\partial w_{ji}^{(1)}}
=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)
\varphi'\bigl(\mathcal{A}_j^{(1)}\bigr)x_i
\left[\sum_k w_{1k}^{(3)}
\varphi'\bigl(\mathcal{A}_k^{(2)}\bigr)w_{kj}^{(2)}\right]. \tag{4.53}$$

The derivative along a path is the product of local derivatives $\varphi'$ along that path and the signals transmitted; when several forward paths exist, their contributions are summed.

**Sensitivity.** For a parameter $\omega$, the dimensionless relative sensitivity is

$$S_\omega^F=\frac{\partial F/F}{\partial\omega/\omega}.$$

It measures the fractional change in output for a fractional change in the parameter. This is why the backward part of the signal-flow graph is called a **sensitivity graph**.

**Jacobian.** Let $W$ be the total number of free parameters and $N$ the number of training examples. For each example $\mathbf{x}(n)$, back-propagation computes the $W$ partial derivatives of $F(\mathbf{w},\mathbf{x}(n))$ with respect to $\mathbf{w}$. Stacking these for $n=1,\dots,N$ gives the $N\times W$ **Jacobian** matrix, with each row corresponding to an example. The Jacobian is the basic first-order object for Gauss–Newton and Levenberg–Marquardt training.

**Rank deficiency.** A matrix is rank deficient if its rank is less than $\min(N,W)$. Many neural-network training problems are intrinsically ill conditioned, with an almost rank-deficient Jacobian. Then back-propagation obtains only partial information about possible search directions, and training takes a long time. This is one reason first-order training can be slow and why second-order methods must be regularized.

**Conclusion.** Back-propagation differentiates the nested network function by the chain rule, producing every partial derivative in $O(W)$ time. Sensitivity $S_\omega^F$ is the dimensionless form of these derivatives, the $N\times W$ Jacobian collects them over the training sample, and rank deficiency of the Jacobian signals ill-conditioning and slow training.

---

### Short Q9. Explain the Hessian's role in on-line learning, optimal annealing, and adaptive control of the learning rate. [5 marks]

**Answer.**

**Hessian.** The Hessian of the average cost is

$$\mathbf{H}=\frac{\partial^2\mathcal{E}_{\mathrm{av}}(\mathbf{w})}{\partial\mathbf{w}^2}. \tag{4.54}$$

Its eigenvalues govern on-line learning dynamics. Typically the Hessian of an MLP has a few small, many medium, and a few large eigenvalues, so they are widely spread. A large spread is caused by nonzero-mean inputs or outputs, correlations among inputs or induced local fields, and differing second derivatives across layers. Logistic outputs lie in $[0,1]$ and create nonzero-mean bias; the odd-symmetric tanh lies in $[-1,1]$ and helps avoid it.

**Asymptotic on-line learning.** Near a local minimum, the learning curve has a minimal loss, an additional fluctuation loss, and a time-dependent term. Stability requires

$$\eta<\frac{1}{\lambda_{\max}},$$

while the speed of convergence is dominated by the smallest eigenvalue $\lambda_{\min}$. Thus a large Hessian eigenvalue spread forces small $\eta$ and slow convergence.

**Optimal annealing.** For a quadratic approximation near the optimum, the mode amplitude obeys

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t),$$

with solution $\xi(t)=c\exp(-\lambda\int\eta(t)\,dt)$. Using the Darken–Moody schedule

$$\eta(t)=\frac{\tau}{t+\tau}\eta_0, \tag{4.71}$$

gives

$$\xi(t)=c(t+\tau)^{-\lambda\tau\eta_0}. \tag{4.72}$$

To make $\xi(t)\to0$, choose $\eta_0=\alpha/\lambda$, and because convergence is dominated by the smallest eigenvalue, use $\lambda=\lambda_{\min}$:

$$\eta(n)=\frac{n_{\mathrm{switch}}}{n+n_{\mathrm{switch}}}\eta_0,\qquad
\eta_0=\frac{\alpha}{\lambda_{\min}}.$$

The schedule satisfies $\sum\eta(t)\to\infty$ and $\sum\eta^2(t)<\infty$. For $n\ll n_{\mathrm{switch}}$ it behaves like a fixed $\eta_0$; for $n\gg n_{\mathrm{switch}}$ it behaves like $c/n$ with $c=n_{\mathrm{switch}}\eta_0$.

**Adaptive control.** Optimal annealing assumes $n_{\mathrm{switch}}$ is known in advance, which is unrealistic in a nonstationary environment. Murata's adaptive algorithm maintains a running average $\mathbf{r}(n)$ of the flow and updates the learning rate by

$$\mathbf{r}(n+1)=\mathbf{r}(n)+\delta\mathbf{f}(\cdot), \tag{4.84}$$

$$\eta(n+1)=\eta(n)+\alpha\eta(n)\bigl(\beta\|\mathbf{r}(n+1)\|-\eta(n)\bigr). \tag{4.85}$$

In continuous time, the learning rate asymptotically behaves as $\eta(t)=c/t$ with $c=1/\lambda$, so optimal annealing emerges. In the discrete implementation, the learning rate does not vanish, so the weight estimate does not converge exactly to $\mathbf{w}^*$; the method is suboptimal in annealing but can track a slowly moving optimum or adapt after sudden changes.

**Conclusion.** The Hessian controls stability ($\eta<1/\lambda_{\max}$) and speed ($\lambda_{\min}$); large eigenvalue spread slows learning. Optimal annealing uses $\eta(n)=[n_{\mathrm{switch}}/(n+n_{\mathrm{switch}})]\eta_0$ with $\eta_0=\alpha/\lambda_{\min}$, while Murata's adaptive control adjusts the rate from a running average of the learning flow to handle nonstationary environments.

---

### Short Q10. Define generalization and explain the universal approximation theorem, Barron's bound, and the curse of dimensionality. [5 marks]

**Answer.**

**Generalization.** Generalization is the ability of a trained network to approximate the unknown target function correctly at new points drawn from the same environment as the training data. Overfitting occurs when the network fits the training data too closely and captures noise; the training error falls but the test error rises.

**Occam's razor and sample size.** All else equal, choose the simplest (smoothest) function consistent with the error criterion. A practical rule for the number of training examples is

$$N=O\left(\frac{W}{\varepsilon}\right), \tag{4.87}$$

where $W$ is the number of free parameters and $\varepsilon$ the permitted test error rate. For a 10 percent error rate, $N\approx 10W$.

**Universal approximation theorem.** Let $\varphi(\cdot)$ be a nonconstant, bounded, monotone-increasing continuous function, and let $f$ be any continuous function on the $m_0$-dimensional unit hypercube. For every $\varepsilon>0$, there exist $m_1$ and constants $\alpha_i,b_i,w_{ij}$ such that

$$F(x_1,\dots,x_{m_0})
=\sum_{i=1}^{m_1}\alpha_i\,
\varphi\left(\sum_{j=1}^{m_0}w_{ij}x_j+b_i\right) \tag{4.88}$$

approximates $f$ uniformly within $\varepsilon$. Thus a network with a **single hidden layer** is sufficient to approximate any continuous function. The theorem is an existence result: it does not say how to find the weights, assumes unlimited hidden-layer size, and does not claim one hidden layer is optimal for learning time or generalization. In practice two hidden layers can help, with the first extracting local features and the second global features.

**Barron's bound.** For a network with one sigmoid hidden layer and a linear output, define the smoothness quantity

$$C_f=\int_{\mathbb{R}^{m_0}}\left|\tilde{f}(\boldsymbol{\omega})\right|
\|\boldsymbol{\omega}\|^{1/2}\,d\boldsymbol{\omega}, \tag{4.90}$$

the first absolute moment of the Fourier magnitude distribution. Barron showed that the empirical risk satisfies

$$\mathcal{E}_{\mathrm{av}}(N)
\le O\left(\frac{C_f^2}{m_1}\right)
+O\left(\frac{m_0m_1}{N}\log N\right). \tag{4.92}$$

The first term is approximation error, which decreases as the hidden layer $m_1$ grows. The second is estimation error, which grows with $m_1/N$. This creates the approximation–estimation tradeoff; choosing $m_1$ to balance the terms gives a convergence rate close to $(1/N)^{1/2}$ (up to logarithmic factors).

**Curse of dimensionality.** For traditional smooth functions with $s$ derivatives, the minimax risk decreases as $(1/N)^{2s/(2s+m_0)}$, which deteriorates quickly as input dimension $m_0$ grows. The MLP's favorable rate requires $C_f$ to remain finite (sufficient smoothness). In high dimensions, samples become sparse because density scales as $N^{1/m_0}$; complex functions would require exponentially many examples. Remedies are to incorporate prior knowledge and to design the network to enforce increasing smoothness as dimensionality grows.

**Conclusion.** Generalization concerns performance on unseen data, with $N=O(W/\varepsilon)$ examples needed for a given error. The universal approximation theorem guarantees that one hidden layer can approximate any continuous function, but it is nonconstructive and not an optimality statement. Barron's bound shows the approximation–estimation tradeoff, and the curse of dimensionality limits traditional smooth-function learning unless smoothness or prior knowledge is available.

---

### Short Q11. Explain cross-validation, early stopping, multifold cross-validation, and leave-one-out. [5 marks]

**Answer.**

**Purpose.** Supervised learning selects a network parameterization from candidate models. Cross-validation estimates generalization performance on data not used for training and is the standard tool for model selection.

**Holdout method.** Partition the data into a training sample and a separate test set. The training sample is further split into:

- an **estimation subset**, used to train/estimate parameters;
- a **validation subset**, used to select or validate the model.

The test set is kept separate from both. Given a nested family of model classes $\mathcal{F}_1\subset\cdots\subset\mathcal{F}_n$, choose the class with minimum validation error:

$$\mathcal{F}_{cv}=\min_{k=1,\dots,v}\{e_{\mathcal{T}''}(\mathcal{F}_k)\}. \tag{4.94}$$

A fixed validation fraction of about $r=0.2$ (80 percent estimation, 20 percent validation) often works nearly optimally across a range of problem complexities.

**Early stopping.** Back-propagation learns from simple to complex mappings over the epochs. The estimation error usually decreases monotonically, but the validation error typically decreases to a minimum and then **increases** as the network starts fitting noise. Periodically stop training, evaluate the network on the validation subset, and stop at the minimum of the validation curve (Fig. 4.17). Beyond that point, the network is overfitting. Because real validation curves are noisy and may have several local minima, the criterion must be chosen carefully; slower stopping can slightly improve generalization at the cost of longer training.

![Figure 4.17 — Illustration of the early-stopping rule based on cross-validation](images/fig-4-17.png)

**Multifold cross-validation.** When data are scarce, divide the $N$ examples into $K$ subsets ($K$ divides $N$). For each of $K$ trials, train on all subsets except one and validate on the held-out subset. Repeat so that each subset is used once for validation, and average the squared validation errors over trials (Fig. 4.18). The cost is training the model $K$ times.

![Figure 4.18 — Illustration of the multifold method of cross-validation. For a given trial, the subset of data shaded in red is used to validate the model trained on the remaining data](images/fig-4-18.png)

**Leave-one-out.** This is the extreme case $K=N$: train on $N-1$ examples and validate on the single left-out example, repeated $N$ times, averaging the validation errors. It is used when the sample size is severely limited, but it is computationally expensive.

**Conclusion.** Cross-validation partitions data into estimation, validation, and test sets to avoid evaluating a model on the data used to choose it. Early stopping uses the validation minimum to prevent overfitting; multifold and leave-one-out cross-validation repeat the split to make efficient use of scarce data.

---

### Short Q12. Explain complexity regularization, weight decay, and optimal brain surgeon pruning. [5 marks]

**Answer.**

**Complexity regularization.** To trade training fit against model complexity, minimize the **total risk**

$$R(\mathbf{w})=\mathcal{E}_{\mathrm{av}}(\mathbf{w})
+\lambda\mathcal{E}_c(\mathbf{w}), \tag{4.95}$$

where $\mathcal{E}_{\mathrm{av}}$ is the training performance metric, $\mathcal{E}_c$ is a complexity penalty depending on the weights, and $\lambda$ controls their relative importance. When $\lambda=0$, learning is unconstrained by the penalty; when $\lambda\to\infty$, the penalty dominates and the data are effectively ignored. Useful values lie between.

**Weight decay.** Choose the squared norm of the weights as the penalty:

$$\mathcal{E}_c(\mathbf{w})=\|\mathbf{w}\|^2
=\sum_i w_i^2. \tag{4.96}$$

Weight decay drives weights toward zero. It separates weights into those with significant influence on performance and **excess weights** with little or no influence. Excess weights can take arbitrary values and cause overfitting; suppressing them improves generalization.

**Optimal brain surgeon (OBS).** OBS prunes weights using second-order information. Expand the average cost about the trained weights:

$$\mathcal{E}_{\mathrm{av}}(\mathbf{w}+\Delta\mathbf{w})
=\mathcal{E}_{\mathrm{av}}(\mathbf{w})
+\mathbf{g}^T\Delta\mathbf{w}
+\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}
+O(\|\Delta\mathbf{w}\|^3). \tag{4.97}$$

At a converged minimum, $\mathbf{g}\approx\mathbf{0}$, and near the minimum the surface is approximately quadratic. Hence

$$\Delta\mathcal{E}_{\mathrm{av}}
=\frac12\Delta\mathbf{w}^T\mathbf{H}\Delta\mathbf{w}. \tag{4.98}$$

To delete weight $w_i$, enforce

$$\mathbf{1}_i^T\Delta\mathbf{w}+w_i=0. \tag{4.99}$$

Minimizing the quadratic increase subject to this constraint yields

$$\Delta\mathbf{w}
=-\frac{w_i}{[\mathbf{H}^{-1}]_{i,i}}\mathbf{H}^{-1}\mathbf{1}_i, \tag{4.101}$$

and the resulting increase in mean-square error is the **saliency**

$$S_i=\frac{w_i^2}{2[\mathbf{H}^{-1}]_{i,i}}. \tag{4.102}$$

OBS deletes the weight with the **smallest saliency** and updates the remaining weights using Eq. (4.101). Saliency is proportional to $w_i^2$ and inversely proportional to the diagonal entry of the inverse Hessian, so a small weight with small curvature can still be important.

**Recursive inverse Hessian.** To avoid computing $\mathbf{H}^{-1}$ from scratch, let

$$\boldsymbol{\xi}(n)=\frac{1}{\sqrt{N}}
\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}. \tag{4.106}$$

Then the Hessian is built recursively from

$$\mathbf{H}(n)=\mathbf{H}(n-1)+\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n), \tag{4.107}$$

and the inverse Hessian obeys

$$\mathbf{H}^{-1}(n)
=\mathbf{H}^{-1}(n-1)
-\frac{\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)}
{1+\boldsymbol{\xi}^T(n)\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)}. \tag{4.108}$$

Initialization uses $\mathbf{H}^{-1}(0)=\delta^{-1}\mathbf{I}$ with small $\delta>0$. On NETtalk, OBS reduced a network with over 18,000 weights to only **1,560 weights**.

**Conclusion.** Complexity regularization adds a penalty $\lambda\mathcal{E}_c$ to the training error. Weight decay uses $\mathcal{E}_c=\|\mathbf{w}\|^2$ to suppress excess weights. OBS prunes the weight with smallest saliency $S_i=w_i^2/(2[\mathbf{H}^{-1}]_{ii})$ and adjusts the remaining weights optimally, producing smaller networks than weight decay.

