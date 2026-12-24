# Unit 5 — Multilayer Perceptron

**Course:** CSC383 Neural Networks (Elective II) · **Credit hours:** 8
**Source:** Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Chapter 4, pp. 122–229
**Numbering:** section, equation, figure, and table numbers below are the book's own (Chapter 4).

> [!info] Syllabus topics for this unit
> Introduction · Batch and On-line Learning · The Back-Propagation Algorithm · The XOR Problem · Heuristics for Making the Back-Propagation Algorithm Perform Better · Back Propagation and Differentiation · The Hessian and Its Role in On-line Learning · Optimal Annealing and Adaptive Control of the Learning Rate · Generalization · Approximations of Functions · Cross-Validation · Complexity Regularization and Network Pruning · Virtues and Limitations of Back-Propagation Learning · Supervised Learning Viewed as an Optimization Problem · Convolutional Networks · Nonlinear Filtering · Small-Scale Versus Large-Scale Learning Problems.
>
> The syllabus does not list Sections 4.2, 4.7, and 4.20 separately, but they are included here because they carry the architecture, the pattern-classification experiment, and the chapter summary that the listed topics depend on.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $\mathbf{x}(n)$ | input vector (pattern) at iteration $n$ |
| $\mathbf{d}(n)$ | desired-response vector at iteration $n$ |
| $\mathcal{T}$ | training sample, $\mathcal{T}=\{(\mathbf{x}(n),\mathbf{d}(n))\}_{n=1}^{N}$ |
| $N$ | number of examples in the training sample (one epoch) |
| $L$ | depth of the network (number of layers of adjustable weights) |
| $m_l$ | number of neurons in layer $l$; $m_0$ is the input-layer size |
| $w_{ji}(n)$ | synaptic weight from neuron $i$ to neuron $j$ at iteration $n$ |
| $b_j(n)=w_{j0}(n)$ | bias applied to neuron $j$; the corresponding input is $y_0=+1$ |
| $v_j(n)$ | induced local field (activation potential) of neuron $j$ |
| $\varphi_j(\cdot)$ | activation function of neuron $j$; $\varphi_j'(\cdot)$ is its derivative |
| $y_j(n)$ | function signal at the output of neuron $j$ |
| $o_j(n)$ | output of neuron $j$ when it lies in the output layer |
| $d_j(n)$ | desired response for output neuron $j$ |
| $e_j(n)$ | error signal, $e_j(n)=d_j(n)-y_j(n)$ |
| $\mathcal{E}(n)$ | total instantaneous error energy of the network |
| $\mathcal{E}_{\text{av}}$ | average error energy over one epoch (empirical risk) |
| $\delta_j(n)$ | local gradient of neuron $j$ |
| $\eta$ | learning-rate parameter |
| $\alpha$ | momentum constant |
| $\mathbf{g}(\mathbf{w})$ | gradient vector of the error surface |
| $\mathbf{H}$ | Hessian matrix of the error surface |
| $a,b$ | positive parameters of the logistic and hyperbolic-tangent activation functions |

---

## 4.1 Introduction

Rosenblatt's perceptron is a single-layer network, and Chapter 1 showed that it can classify only **linearly separable** patterns. The LMS algorithm of Chapter 3 is also built around a single linear neuron with adjustable weights. Both structures are therefore limited in computing power: a single linear decision surface cannot represent a nonlinearly separable mapping.

The **multilayer perceptron (MLP)** removes this limitation. It is a neural network with one or more **hidden layers** between the input and output layers. Three features distinguish it:

- every neuron includes a **differentiable nonlinear activation function**;
- the network contains one or more layers that are **hidden** from both the input and output nodes;
- the network exhibits a **high degree of connectivity**, whose extent is set by the synaptic weights.

These same features make the MLP difficult to analyse. The distributed nonlinearity and high connectivity defeat simple theoretical treatment, and the presence of hidden neurons makes learning hard to visualize: the learning process itself must decide which features of the input pattern the hidden neurons should represent. The search therefore takes place in a much larger space of possible functions, and a choice must be made among alternative internal representations of the input.

The standard training method is the **back-propagation algorithm**, which includes the LMS algorithm as a special case. Training proceeds in two phases:

1. **Forward phase.** The synaptic weights are fixed. The input signal is propagated layer by layer until it reaches the output. Only the activation potentials and outputs of the neurons change.
2. **Backward phase.** The network output is compared with the desired response, producing an error signal. This error is propagated backward through the network, layer by layer, and the synaptic weights are adjusted. The output-layer adjustment is straightforward; the hidden-layer adjustment is the difficult part.

The term "back propagation" became established after 1985, largely through Rumelhart and McClelland's *Parallel Distributed Processing* (1986). The algorithm was a landmark because it supplied a computationally efficient way to train multilayer perceptrons, removing the pessimism about multilayer learning that had followed Minsky and Papert (1969).

*(Haykin, pp. 122–124)*

## 4.2 Some Preliminaries

Figure 4.1 shows the architectural graph of a multilayer perceptron with two hidden layers and an output layer. The network is **fully connected**: a neuron in any layer is connected to every neuron in the previous layer. Signal flow is forward, from left to right, layer by layer.

![Figure 4.1 — Architectural graph of a multilayer perceptron with two hidden layers](images/fig-4-1.png)

*Figure 4.1 — Architectural graph of a multilayer perceptron with two hidden layers.*

Two kinds of signals are identified in the network:

1. **Function signals.** A function signal enters at the input, propagates forward neuron by neuron, and emerges at the output. It is a function signal for two reasons: it performs a useful function at the output, and at every neuron it is computed as a function of the inputs and weights of that neuron. It is also called the input signal.
2. **Error signals.** An error signal originates at an output neuron and propagates backward, layer by layer. Its computation at every neuron involves an error-dependent function.

The output neurons form the **output layer**; the remaining neurons form the **hidden layers**. Hidden units are neither the input nor the output of the network, hence their name. The first hidden layer is fed by the input layer of sensory units (source nodes); its outputs feed the next hidden layer, and so on.

![Figure 4.2 — Forward propagation of function signals and back propagation of error signals](images/fig-4-2.png)

*Figure 4.2 — The two basic signal flows in a multilayer perceptron: forward propagation of function signals and back propagation of error signals.*

Every hidden or output neuron performs two computations:

1. the **function signal** at its output, a continuous nonlinear function of its input signal and synaptic weights;
2. an estimate of the **gradient vector** of the error surface with respect to the weights connected to its inputs, needed for the backward pass.

### Function of the hidden neurons

The hidden neurons act as **feature detectors**. As learning progresses they gradually "discover" the salient features that characterize the training data, by performing a nonlinear transformation of the input data into a new **feature space**. In this space, classes that were not separable in the original input space may become separable. The formation of this feature space through supervised learning is what distinguishes the MLP from Rosenblatt's perceptron.

### The credit-assignment problem

The **credit-assignment problem** is the problem of assigning credit or blame for the overall outcome to each internal decision made by the hidden computational units of a distributed learning system. In an MLP using error-correlation learning, the difficulty is that every hidden and output neuron contributes to the network's overall action.

For an output neuron the problem is easy: the neuron is visible to the outside world, so a desired response can be supplied and its weights adjusted by the error-correction rule. For a hidden neuron there is no specified desired response. The back-propagation algorithm solves this problem elegantly by propagating the output error backward and expressing each hidden neuron's local gradient in terms of the local gradients of the neurons it feeds.

*(Haykin, pp. 124–126)*

## 4.3 Batch and On-line Learning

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

### Batch learning

In **batch learning**, the weights are adjusted only after all $N$ examples of the training sample—one **epoch**—have been presented. The cost function is the average error energy $\mathcal{E}_{\text{av}}$, and updates are made epoch by epoch. A learning curve is obtained by plotting $\mathcal{E}_{\text{av}}$ against the number of epochs; the examples are shuffled randomly for each epoch, and the curve is averaged over many realizations with different random initial conditions.

With gradient descent, batch learning has two advantages:

- it gives an **accurate estimate of the gradient vector** (the derivative of $\mathcal{E}_{\text{av}}$ with respect to the weight vector $\mathbf{w}$), which guarantees convergence to a local minimum under simple conditions;
- the learning process can be **parallelized**.

Its practical drawback is its **storage requirement**. Statistically, batch learning is a form of statistical inference and is well suited to nonlinear regression.

### On-line learning

In **on-line learning**, the weights are adjusted **example by example**. The cost function is the total instantaneous error energy $\mathcal{E}(n)$. For an epoch ordered as $\{(\mathbf{x}(1),\mathbf{d}(1)),\ldots,(\mathbf{x}(N),\mathbf{d}(N))\}$, the first example is presented, the weights are adjusted by gradient descent, then the second example is presented, and so on until the last example. This sequential procedure works against parallelization.

A single realization of the on-line learning curve is obtained by plotting the final value $\mathcal{E}(N)$ against the number of epochs, with the training examples shuffled after each epoch. As with batch learning, the curve is averaged over many random initial conditions.

Because the examples are presented in random order, the search in weight space is **stochastic**; on-line learning is therefore sometimes called a stochastic method. This stochasticity makes it less likely that learning will be trapped in a local minimum, which is an advantage over batch learning. On-line learning also requires much less storage, can exploit redundant training data because examples arrive one at a time, and can track small changes in the training data when the environment is nonstationary.

Despite its disadvantages, on-line learning is highly popular for pattern classification for two practical reasons: it is simple to implement, and it gives effective solutions to large-scale, difficult problems. Most of Chapter 4 is therefore devoted to on-line learning.

*(Haykin, pp. 126–129)*

## 4.4 The Back-Propagation Algorithm

Figure 4.3 shows neuron $j$ being fed by a layer of neurons to its left. The **induced local field** at the input of the activation function is

$$v_j(n)=\sum_{i=0}^{m}w_{ji}(n)y_i(n) \tag{4.6}$$

where $m$ is the total number of inputs (excluding the bias) applied to neuron $j$. The weight $w_{j0}(n)$, corresponding to the fixed input $y_0=+1$, equals the bias $b_j$ applied to neuron $j$. The **function signal** at the output of neuron $j$ is

$$y_j(n)=\varphi_j(v_j(n)) \tag{4.7}$$

![Figure 4.3 — Signal-flow graph highlighting the details of output neuron j](images/fig-4-3.png)

*Figure 4.3 — Signal-flow graph highlighting the details of output neuron $j$.*

Like the LMS algorithm, back-propagation applies a correction $\Delta w_{ji}(n)$ to the weight $w_{ji}(n)$ proportional to the partial derivative $\partial\mathcal{E}(n)/\partial w_{ji}(n)$. By the **chain rule** of calculus,

$$\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)}=\frac{\partial\mathcal{E}(n)}{\partial e_j(n)}\frac{\partial e_j(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}\frac{\partial v_j(n)}{\partial w_{ji}(n)} \tag{4.8}$$

The partial derivative $\partial\mathcal{E}(n)/\partial w_{ji}(n)$ is the **sensitivity factor** that determines the direction of search in weight space for $w_{ji}$.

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

The correction applied to $w_{ji}(n)$ is defined by the **delta rule**:

$$\Delta w_{ji}(n)=-\eta\frac{\partial\mathcal{E}(n)}{\partial w_{ji}(n)} \tag{4.14}$$

where $\eta$ is the learning-rate parameter. The minus sign implements **gradient descent**: the weight change seeks a direction that reduces $\mathcal{E}(n)$. Using Eq. (4.13) in Eq. (4.14),

$$\Delta w_{ji}(n)=\eta\delta_j(n)y_i(n) \tag{4.15}$$

where the **local gradient** is

$$\delta_j(n)=-\frac{\partial\mathcal{E}(n)}{\partial v_j(n)}=\frac{\partial\mathcal{E}(n)}{\partial e_j(n)}\frac{\partial e_j(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}=e_j(n)\varphi_j'(v_j(n)) \tag{4.16}$$

Thus the local gradient of an output neuron is the product of its error signal and the derivative of its activation function.

### Case 1: neuron $j$ is an output node

An output neuron is supplied with its own desired response, so $e_j(n)$ follows directly from Eq. (4.2), and $\delta_j(n)$ follows from Eq. (4.16).

### Case 2: neuron $j$ is a hidden node

A hidden neuron has no specified desired response. Its error signal must be determined recursively, backward, from the error signals of all neurons to which it is directly connected. This is where the algorithm becomes complicated. Figure 4.4 shows hidden neuron $j$ feeding output neuron $k$.

For a hidden neuron, Eq. (4.16) is rewritten as

$$\delta_j(n)=-\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}\frac{\partial y_j(n)}{\partial v_j(n)}=-\frac{\partial\mathcal{E}(n)}{\partial y_j(n)}\varphi_j'(v_j(n)) \tag{4.17}$$

![Figure 4.4 — Signal-flow graph highlighting output neuron k connected to hidden neuron j](images/fig-4-4.png)

*Figure 4.4 — Signal-flow graph highlighting the details of output neuron $k$ connected to hidden neuron $j$.*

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

*Figure 4.5 — Signal-flow graph of a part of the adjoint system pertaining to back-propagation of error signals.*

The results are summarized by the **weight correction** formula

$$\Delta w_{ji}(n)=\eta\times\delta_j(n)\times y_i(n) \tag{4.27}$$

which is the delta rule written as the product of the learning-rate parameter, the local gradient, and the input signal of neuron $j$. The local gradient depends on the neuron's position:

1. **Output node:** $\delta_j(n)$ is the product of the derivative $\varphi_j'(v_j(n))$ and the error signal $e_j(n)$; see Eq. (4.16).
2. **Hidden node:** $\delta_j(n)$ is the product of $\varphi_j'(v_j(n))$ and the weighted sum of the $\delta$s of the neurons in the next layer that are connected to neuron $j$; see Eq. (4.26).

### The two passes of computation

**Forward pass.** The synaptic weights are unchanged. The function signals are computed neuron by neuron:

$$y_j(n)=\varphi(v_j(n)) \tag{4.28}$$

where the induced local field is

$$v_j(n)=\sum_{i=0}^{m}w_{ji}(n)y_i(n) \tag{4.29}$$

Here $m$ is the number of inputs (excluding the bias) to neuron $j$; $w_{ji}(n)$ connects neuron $i$ to neuron $j$; and $y_i(n)$ is either an input signal to neuron $j$ or the output of neuron $i$. If $j$ is in the first hidden layer, $m=m_0$ and $i$ indexes the input terminals:

$$y_i(n)=x_i(n) \tag{4.30}$$

If $j$ is in the output layer, $m=m_L$ and

$$y_j(n)=o_j(n) \tag{4.31}$$

where $o_j(n)$ is the $j$th element of the MLP output vector. This output is compared with $d_j(n)$ to produce $e_j(n)$. The forward phase therefore begins at the first hidden layer with the input vector and ends at the output layer with the error signal of each output neuron.

**Backward pass.** Starting at the output layer, the error signals are passed leftward, layer by layer, and the local gradients are computed recursively. For an output neuron, $\delta$ is the error signal multiplied by the derivative of its nonlinearity, and Eq. (4.27) gives the weight changes feeding the output layer. Given these $\delta$s, Eq. (4.26) gives the $\delta$s of the penultimate layer, hence the weight changes feeding it. The recursion continues through all layers.

For each training example the input pattern is fixed—"clamped"—throughout the round trip of forward pass followed by backward pass.

### Activation function

Computing $\delta$ requires the derivative of the activation function, so $\varphi(\cdot)$ must be continuous and, in practice, **differentiable**. The common choice is a **sigmoidal nonlinearity**, in one of two forms.

**1. Logistic function.** In general form,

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

Equation (4.34) shows that the derivative is maximum at $y_j=0.5$ and zero at $y_j=0$ or $1$. Because the weight change is proportional to $\varphi_j'$, the weights change most for neurons whose function signals are in midrange. According to Rumelhart et al. (1986a), this feature contributes to the stability of back-propagation learning.

**2. Hyperbolic tangent function.** Another sigmoidal form is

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

### Rate of learning

Back-propagation provides an approximation to the trajectory of steepest descent in weight space. A small $\eta$ makes the weight changes small from one iteration to the next and the trajectory smooth, but learning is slow. A large $\eta$ speeds learning but can produce large weight changes and make the network unstable or oscillatory.

A simple way to increase the learning rate while avoiding instability is to add a **momentum term** to the delta rule:

$$\Delta w_{ji}(n)=\alpha\Delta w_{ji}(n-1)+\eta\delta_j(n)y_i(n) \tag{4.41}$$

where $\alpha$ is the **momentum constant**, usually positive. It controls the feedback loop around $\Delta w_{ji}(n)$ shown in Fig. 4.6, where $z^{-1}$ is the unit-delay operator. Equation (4.41) is the **generalized delta rule**; it reduces to Eq. (4.15) when $\alpha=0$.

![Figure 4.6 — Signal-flow graph illustrating the effect of the momentum constant](images/fig-4-6.png)

*Figure 4.6 — Signal-flow graph illustrating the effect of momentum constant $\alpha$, which lies inside the feedback loop.*

To see the effect of $\alpha$, rewrite Eq. (4.41) as a time series with index $t$ running from the initial time $0$ to the current time $n$:

$$\Delta w_{ji}(n)=\eta\sum_{t=0}^{n}\alpha^{n-t}\delta_j(t)y_i(t) \tag{4.42}$$

This is a time series of length $n+1$. Since $\delta_j(n)y_i(n)=-\partial\mathcal{E}(n)/\partial w_{ji}(n)$,

$$\Delta w_{ji}(n)=-\eta\sum_{t=0}^{n}\alpha^{n-t}\frac{\partial\mathcal{E}(t)}{\partial w_{ji}(t)} \tag{4.43}$$

Three observations follow:

1. $\Delta w_{ji}(n)$ is an **exponentially weighted sum** of past corrections. For convergence, the momentum constant must satisfy $0\le|\alpha|<1$. When $\alpha=0$, the algorithm operates without momentum. Negative $\alpha$ is possible but unlikely in practice.
2. When $\partial\mathcal{E}(t)/\partial w_{ji}(t)$ has the **same sign** on consecutive iterations, the weighted sum grows and the weight is adjusted by a large amount. Momentum therefore **accelerates descent** in steady downhill directions.
3. When the derivative has **opposite signs** on consecutive iterations, the sum shrinks and the weight is adjusted by a small amount. Momentum therefore has a **stabilizing effect** in directions that oscillate in sign.

Momentum is a minor modification of the weight update, but it can improve learning and can help prevent the process from terminating in a shallow local minimum.

The derivation assumed a constant $\eta$, but in reality the learning rate should be **connection dependent**, $\eta_{ji}$. It can differ across parts of the network. Any subset of weights may also be held fixed: the error signals are still back-propagated normally, but the fixed weights are left unchanged, which is equivalent to setting $\eta_{ji}=0$ for those weights.

### Stopping criteria

Back-propagation cannot be shown to converge in general, and there is no universally well-defined stopping criterion. Reasonable criteria include:

- **Gradient threshold.** A necessary condition for a local or global minimum $\mathbf{w}^*$ is that the gradient vector $\mathbf{g}(\mathbf{w})$ vanish at $\mathbf{w}^*$. Learning is stopped when the Euclidean norm of the gradient reaches a sufficiently small threshold (Kramer and Sangiovanni-Vincentelli, 1989). The drawback is that successful trials may take a long time, and the gradient must be computed.
- **Small rate of change of average squared error.** At a minimum the cost $\mathcal{E}_{\text{av}}(\mathbf{w})$ is stationary, so learning may be stopped when the absolute rate of change of the average squared error per epoch is sufficiently small—typically 0.1 to 1 percent per epoch, sometimes 0.01 percent. This can terminate learning prematurely.
- **Generalization performance.** After each iteration the network is tested; learning stops when generalization is adequate or has clearly peaked (see Section 4.13).

### Summary of the back-propagation algorithm

Figure 4.7 is the signal-flow graph for a network with $L=2$ and $m_0=m_1=m_2=3$. Its top part is the forward pass; its lower part is the **sensitivity graph** used to compute the local gradients in the backward pass (Narendra and Parthasarathy, 1990).

![Figure 4.7 — Signal-flow graphical summary of back-propagation learning](images/fig-4-7.png)

*Figure 4.7 — Signal-flow graphical summary of back-propagation learning. Top: forward pass. Bottom: backward pass.*

For on-line operation the algorithm cycles through the training sample $\{(\mathbf{x}(n),\mathbf{d}(n))\}_{n=1}^{N}$ as follows.

1. **Initialization.** With no prior information, choose the weights and thresholds from a uniform distribution whose mean is zero and whose variance is chosen so that the standard deviation of the induced local fields lies at the transition between the linear and saturated parts of the sigmoid.
2. **Presentation of training examples.** Present one epoch of examples. For each example, in some order, perform the forward and backward computations of steps 3 and 4.
3. **Forward computation.** For the training example $(\mathbf{x}(n),\mathbf{d}(n))$, apply $\mathbf{x}(n)$ to the input layer and present $\mathbf{d}(n)$ at the output. Compute the induced local fields and function signals layer by layer. For neuron $j$ in layer $l$,

$$v_j^{(l)}(n)=\sum_{i}w_{ji}^{(l)}(n)y_i^{(l-1)}(n) \tag{4.44}$$

where $y_i^{(l-1)}(n)$ is the output of neuron $i$ in layer $l-1$, and $w_{ji}^{(l)}(n)$ is the weight of neuron $j$ in layer $l$ fed from neuron $i$ in layer $l-1$. For $i=0$, $y_0^{(l-1)}(n)=+1$ and $w_{j0}^{(l)}(n)=b_j^{(l)}(n)$ is the bias of neuron $j$ in layer $l$. With a sigmoid, the output is $y_j^{(l)}=\varphi_j(v_j(n))$. For the first hidden layer ($l=1$), set $y_j^{(0)}(n)=x_j(n)$; for the output layer ($l=L$), set $y_j^{(L)}=o_j(n)$.

Compute the error signal

$$e_j(n)=d_j(n)-o_j(n) \tag{4.45}$$

where $d_j(n)$ is the $j$th element of $\mathbf{d}(n)$.

4. **Backward computation.** Compute the local gradients:

$$\delta_j^{(l)}(n)=
\begin{cases}
e_j^{(L)}(n)\varphi_j'\left(v_j^{(L)}(n)\right), & \text{neuron }j\text{ in output layer }L\\[4pt]
\varphi_j'\left(v_j^{(l)}(n)\right)\displaystyle\sum_{k}\delta_k^{(l+1)}(n)w_{kj}^{(l+1)}(n), & \text{neuron }j\text{ in hidden layer }l
\end{cases} \tag{4.46}$$

where the prime denotes differentiation with respect to the argument. Adjust the weights in layer $l$ by the generalized delta rule:

$$w_{ji}^{(l)}(n+1)=w_{ji}^{(l)}(n)+\alpha\left[\Delta w_{ji}^{(l)}(n-1)\right]+\eta\delta_j^{(l)}(n)y_i^{(l-1)}(n) \tag{4.47}$$

where $\eta$ is the learning-rate parameter and $\alpha$ is the momentum constant.

5. **Iteration.** Repeat the forward and backward computations for new epochs until the chosen stopping criterion is met.

Two practical notes: the order of presentation should be **randomized from epoch to epoch**, and the momentum and learning-rate parameters are usually adjusted, generally decreased, as training proceeds.

*(Haykin, pp. 129–141)*

## 4.5 The XOR Problem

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

The problem can be solved with a **single hidden layer of two neurons**, as in Fig. 4.8a (Touretzky and Pomerleau, 1989); the signal-flow graph is Fig. 4.8b. The assumptions are:

- each neuron is a McCulloch–Pitts model with a threshold activation function;
- bits 0 and 1 are represented by levels 0 and $+1$.

![Figure 4.8 — Network for solving the XOR problem](images/fig-4-8.png)

*Figure 4.8 — (a) Architectural graph of a network for solving the XOR problem. (b) Signal-flow graph of the network.*

The top hidden neuron ("Neuron 1") has

$$w_{11}=w_{12}=+1,\qquad b_1=-\frac{3}{2}$$

Its decision boundary has slope $-1$ and is positioned as in Fig. 4.9a. The bottom hidden neuron ("Neuron 2") has

$$w_{21}=w_{22}=+1,\qquad b_2=-\frac{1}{2}$$

and its boundary is positioned as in Fig. 4.9b.

The output neuron ("Neuron 3") has

$$w_{31}=-2,\qquad w_{32}=+1,\qquad b_3=-\frac{1}{2}$$

It forms a linear combination of the two hidden decision boundaries; the result is Fig. 4.9c. The bottom hidden neuron has an excitatory (positive) connection to the output, while the top hidden neuron has an inhibitory (negative) connection. When both hidden neurons are off—input $(0,0)$—the output remains off. When both are on—input $(1,1)$—the output is switched off because the larger negative weight from the top neuron overpowers the positive weight from the bottom neuron. When the top neuron is off and the bottom neuron is on—input $(0,1)$ or $(1,0)$—the output is switched on by the bottom neuron's positive weight. The network therefore solves XOR.

![Figure 4.9 — Decision boundaries constructed by the XOR network](images/fig-4-9.png)

*Figure 4.9 — (a) Decision boundary of hidden neuron 1. (b) Decision boundary of hidden neuron 2. (c) Decision boundaries of the complete network.*

*(Haykin, pp. 141–144)*

## 4.6 Heuristics for Making the Back-Propagation Algorithm Perform Better

Designing an MLP with back-propagation is often described as more an art than a science, because many design choices depend on experience. Nevertheless, several methods significantly improve performance.

**1. Stochastic versus batch update.** The stochastic (sequential) mode, with pattern-by-pattern updating, is computationally faster than batch mode, especially when the training sample is large and highly redundant. Highly redundant data make the estimation of the Jacobian required by the batch update expensive.

**2. Maximizing information content.** Each training example should carry the largest possible information content for the task (LeCun, 1993). Two ways to realize this are:

- use the example that produces the **largest training error**;
- use an example that is **radically different** from all those used previously.

Both heuristics aim to search more of the weight space. In pattern classification, a simple and common technique is to **shuffle** the examples from epoch to epoch, ideally so that successive examples rarely belong to the same class.

**3. Activation function.** For speed of learning, the sigmoid should be an **odd function** of its argument:

$$\varphi(-v)=-\varphi(v)$$

This is satisfied by the hyperbolic tangent

$$\varphi(v)=a\tanh(bv)$$

shown in Fig. 4.10, but not by the logistic function. Suitable values (LeCun, 1993) are

$$a=1.7159,\qquad b=\frac{2}{3}$$

The hyperbolic tangent then has three useful properties:

- $\varphi(1)=1$ and $\varphi(-1)=-1$;
- at the origin the slope (effective gain) is close to unity:

$$\varphi(0)=ab=1.7159\left(\frac{2}{3}\right)=1.1424$$

- the second derivative attains its maximum at $v=1$.

![Figure 4.10 — Graph of the hyperbolic tangent function](images/fig-4-10.png)

*Figure 4.10 — Graph of $\varphi(v)=a\tanh(bv)$ for $a=1.7159$ and $b=2/3$. The recommended target values are $+1$ and $-1$.*

**4. Target values.** The desired responses should lie **inside** the range of the sigmoid, not at its limiting values. Otherwise back-propagation drives the free parameters to infinity and slows learning by saturating the hidden neurons. For the hyperbolic tangent with limiting value $+a$, set

$$d_j=a-\varepsilon$$

and for limiting value $-a$, set

$$d_j=-a+\varepsilon$$

where $\varepsilon$ is a positive constant. With $a=1.7159$, one may choose $\varepsilon=0.7159$, so that the target is conveniently $\pm 1$, as in Fig. 4.10.

**5. Normalizing the inputs.** Each input variable should be preprocessed so that its mean over the training sample is close to zero, or at least small compared with its standard deviation (LeCun, 1993). If the inputs are consistently positive, the weights of a first-hidden-layer neuron can only increase or decrease together; changing the weight-vector direction then requires zigzagging through the error surface, which is slow.

Two further measures accelerate learning:

- the input variables should be **uncorrelated**, which can be done by principal-components analysis (Chapter 8);
- the decorrelated variables should be scaled so that their **covariances are approximately equal**, so that different weights learn at approximately the same speed.

Figure 4.11 illustrates the three steps—mean removal, decorrelation, and covariance equalization—applied in that order.

![Figure 4.11 — Mean removal, decorrelation, and covariance equalization](images/fig-4-11.png)

*Figure 4.11 — Operation of mean removal, decorrelation, and covariance equalization for a two-dimensional input space.*

When the inputs are transformed in this way and used with the hyperbolic tangent of Fig. 4.10, the variance of the individual neural outputs is close to unity (Orr and Müller, 1998), because the effective gain of the sigmoid over its useful range is roughly unity.

**6. Initialization.** The initial weights and thresholds strongly affect success. Large initial weights are likely to saturate the neurons, making the local gradients small and learning slow. Small initial weights make the algorithm operate on a very flat area around the origin of the error surface; for sigmoids such as the hyperbolic tangent, the origin is a **saddle point**, with negative curvature across the saddle and positive curvature along it. Both extremes should be avoided; the proper choice lies between them.

For a hyperbolic-tangent MLP with zero biases, the induced local field of neuron $j$ is

$$v_j=\sum_{i=1}^{m}w_{ji}y_i$$

Assume the inputs have zero mean and unit variance,

$$\mu_y=\mathbb{E}[y_i]=0\quad\text{for all }i,\qquad \sigma_y^2=\mathbb{E}[(y_i-\mu_i)^2]=\mathbb{E}[y_i^2]=1\quad\text{for all }i$$

and are uncorrelated,

$$\mathbb{E}[y_iy_k]=\begin{cases}1,&k=i\\0,&k\ne i\end{cases}$$

Assume also that the weights are drawn from a uniform distribution with zero mean,

$$\mu_w=\mathbb{E}[w_{ji}]=0\quad\text{for all }(j,i)$$

and variance

$$\sigma_w^2=\mathbb{E}[(w_{ji}-\mu_w)^2]=\mathbb{E}[w_{ji}^2]\quad\text{for all }(j,i)$$

Then the induced local field has mean

$$\mu_v=\mathbb{E}[v_j]=\mathbb{E}\left[\sum_{i=1}^{m}w_{ji}y_i\right]=\sum_{i=1}^{m}\mathbb{E}[w_{ji}]\mathbb{E}[y_i]=0$$

and variance

$$\begin{aligned}
\sigma_v^2&=\mathbb{E}[(v_j-\mu_v)^2]=\mathbb{E}[v_j^2]\\
&=\mathbb{E}\left[\sum_{i=1}^{m}\sum_{k=1}^{m}w_{ji}w_{jk}y_iy_k\right]\\
&=\sum_{i=1}^{m}\sum_{k=1}^{m}\mathbb{E}[w_{ji}w_{jk}]\mathbb{E}[y_iy_k]\\
&=\sum_{i=1}^{m}\mathbb{E}[w_{ji}^2]\\
&=m\sigma_w^2
\end{aligned}$$

where $m$ is the number of synaptic connections of the neuron. To place the standard deviation of the induced local field in the transition region between the linear and saturated parts of the sigmoid, set $\sigma_v=1$. Then (LeCun, 1993)

$$\sigma_w=m^{-1/2} \tag{4.48}$$

Thus the uniform distribution from which the weights are selected should have mean zero and variance equal to the reciprocal of the number of synaptic connections of the neuron.

**7. Learning from hints.** Learning from examples infers an unknown input–output mapping $f(\cdot)$ from samples. **Learning from hints** allows prior information about $f(\cdot)$—invariances, symmetries, or other knowledge—to enter the learning process (Abu-Mostafa, 1995). This can accelerate the search and improve the final estimate. The use of Eq. (4.48) is itself an example.

**8. Learning rates.** All neurons should ideally learn at the same rate. Because the last layers usually have larger local gradients than the front layers, the learning rate should be **smaller** in the last layers than in the front layers. Neurons with many inputs should have a smaller learning rate than neurons with few inputs, so that all neurons have a similar learning time. LeCun (1993) suggests that, for a given neuron, the learning rate should be inversely proportional to the square root of the number of synaptic connections to that neuron.

*(Haykin, pp. 144–150)*

## 4.7 Computer Experiment: Pattern Classification

This experiment continues the pattern-classification sequence begun in Chapter 1 with Rosenblatt's perceptron and continued in Chapter 2 with least squares. Both earlier experiments used training and test data from the **double-moon** structure of Fig. 1.8, with a linearly separable case and a nonlinearly separable case. The perceptron worked perfectly for the linearly separable setting with $d=1$, and least squares required a larger separation between the moons for perfect classification. Both failed the nonlinearly separable setting with $d=-4$.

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

The experiment is run for vertical separations $d=-4$ and $d=-5$.

**(a) Vertical separation $d=-4$.** Figure 4.12a is the learning curve; convergence is effectively reached in about 15 epochs. Figure 4.12b is the optimal nonlinear decision boundary computed by the MLP. The two patterns are classified perfectly, with no errors. The perfect performance is attributed to the hidden layer.

![Figure 4.12 — Results for the MLP with distance d = -4](images/fig-4-12.png)

*Figure 4.12 — Results of the computer experiment on the back-propagation algorithm applied to the MLP with distance $d=-4$. MSE stands for mean-square error.*

**(b) Vertical separation $d=-5$.** To make the task harder, the vertical separation between the moons is reduced to $d=-5$. Figure 4.13a shows a slower rate of convergence, roughly three times that of the easier case. Figure 4.13b shows three classification errors in a test set of 2,000 points, an error rate of 0.15 percent.

![Figure 4.13 — Results for the MLP with distance d = -5](images/fig-4-13.png)

*Figure 4.13 — Results of the computer experiment on the back-propagation algorithm applied to the MLP with distance $d=-5$.*

The decision boundary is computed by finding the input coordinates $x_1,x_2$ for which the output neuron responds with zero, on the premise that the two classes are equally likely. A threshold of zero therefore decides in favour of one class; otherwise the decision favours the other. This procedure is used for all double-moon experiments in the book.

*(Haykin, pp. 150–153)*

## 4.8 Back Propagation and Differentiation

Back propagation is a specific technique for implementing gradient descent in weight space for a multilayer perceptron. Its basic idea is to compute efficiently the partial derivatives of an approximating function $F(\mathbf{w},\mathbf{x})$, realized by the network, with respect to all the elements of the adjustable weight vector $\mathbf{w}$ for a given input $\mathbf{x}$. Therein lies its computational power: once the derivatives are available, a gradient-descent step can be formed for every weight at a cost that remains linear in the number of weights.

Consider the multilayer perceptron of Fig. 4.14, with an input layer of $m_0$ nodes, two hidden layers, and a single output neuron. The elements of $\mathbf{w}$ are ordered by layer, starting from the first hidden layer, then by neurons within a layer, and then by synapse within a neuron. Let $w_{ji}^{(l)}$ denote the synaptic weight from neuron $i$ to neuron $j$ in layer $l=1,2,\dots$. For $l=1$, corresponding to the first hidden layer, the index $i$ refers to a source node rather than a neuron. For $l=3$, corresponding to the output layer, $j=1$.

![Figure 4.14 — Multilayer perceptron with two hidden layers and one output neuron](images/fig-4-14.png)

*Figure 4.14 — Multilayer perceptron with two hidden layers and one output neuron.*

We wish to evaluate the derivatives of $F(\mathbf{w},\mathbf{x})$ with respect to all the elements of $\mathbf{w}$ for a specified input vector $\mathbf{x}=[x_1,x_2,\dots,x_{m_0}]^T$. The weight vector $\mathbf{w}$ is included as an argument of $F$ in order to focus attention on it. For example, for $l=2$ — that is, a single hidden layer and a linear output layer — we have

$$F(\mathbf{w},\mathbf{x})=\sum_{j=0}^{m_1}w_{oj}\,\varphi\!\left(\sum_{i=0}^{m_0}w_{ji}x_i\right) \tag{4.49}$$

where $\mathbf{w}$ is the ordered weight vector and $\mathbf{x}$ is the input vector. The sums start at $0$ to include bias weights ($w_{j0}$ and $w_{o0}$) fed from a fixed input of $+1$; the output neuron is linear in this single-hidden-layer case, so no final activation is applied.

The multilayer perceptron of Fig. 4.14 is parameterized by an *architecture* $\mathcal{A}$, a discrete parameter, and a weight vector $\mathbf{w}$, made up of continuous elements. Let $\mathcal{A}_j^{(l)}$ denote that part of the architecture extending from the input layer ($l=0$) to node $j$ in layer $l=1,2,3$. Accordingly, we may write

$$F(\mathbf{w},\mathbf{x})=\varphi\bigl(\mathcal{A}_1^{(3)}\bigr) \tag{4.50}$$

where $\varphi$ is the activation function. However, $\mathcal{A}_1^{(3)}$ is to be interpreted merely as an architectural symbol rather than as a variable.

To differentiate $F$, expose the nested structure inside the architectural symbols. Using the induced-local-field notation $v_j^{(l)}$ of Eq. (4.44), a first-hidden-layer neuron has $v_j^{(1)}=\sum_i w_{ji}^{(1)}x_i$ and output $y_j^{(1)}=\varphi(v_j^{(1)})$. A second-hidden-layer neuron receives these outputs, so $v_k^{(2)}=\sum_j w_{kj}^{(2)}y_j^{(1)}$. The output neuron receives the second hidden layer, giving $v_1^{(3)}=\sum_k w_{1k}^{(3)}y_k^{(2)}$ and $F=\varphi(v_1^{(3)})$, where $y_k^{(2)}=\varphi(v_k^{(2)})$. The symbols $\mathcal{A}_j^{(l)}$ in Eqs. (4.51)–(4.53) denote these nested expressions. Adapting Eqs. (4.2), (4.4), (4.13), and (4.25), the chain rule gives

$$\frac{\partial F(\mathbf{w},\mathbf{x})}{\partial w_{1k}^{(3)}}=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,\varphi\bigl(\mathcal{A}_k^{(2)}\bigr) \tag{4.51}$$

$$\frac{\partial F(\mathbf{w},\mathbf{x})}{\partial w_{kj}^{(2)}}=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,\varphi'\bigl(\mathcal{A}_k^{(2)}\bigr)\,\varphi\bigl(\mathcal{A}_j^{(1)}\bigr)\,w_{1k}^{(3)} \tag{4.52}$$

$$\frac{\partial F(\mathbf{w},\mathbf{x})}{\partial w_{ji}^{(1)}}=\varphi'\bigl(\mathcal{A}_1^{(3)}\bigr)\,\varphi'\bigl(\mathcal{A}_j^{(1)}\bigr)\,x_i\left[\sum_k w_{1k}^{(3)}\,\varphi'\bigl(\mathcal{A}_k^{(2)}\bigr)\,w_{kj}^{(2)}\right] \tag{4.53}$$

where $\varphi'$ is the partial derivative of $\varphi$ with respect to its argument and $x_i$ is the $i$th element of $\mathbf{x}$. The pattern is the essence of back propagation: a derivative deep in the network is the product of the local derivatives $\varphi'$ along the forward path, multiplied by the signal the weight transmits. For the first-layer weight $w_{ji}^{(1)}$ there are many forward paths to the output, one through each second-layer neuron $k$; Eq. (4.53) sums their contributions. These formulas provide the basis for calculating the sensitivity of $F(\mathbf{w},\mathbf{x})$ to variations in the elements of $\mathbf{w}$.

Let $\omega$ denote an element of the weight vector $\mathbf{w}$. The *sensitivity* of $F(\mathbf{w},\mathbf{x})$ with respect to $\omega$ is formally defined by

$$S_\omega^F=\frac{\partial F/F}{\partial\omega/\omega}$$

This is a relative, dimensionless sensitivity: it measures the fractional change in the network output produced by a fractional change in one weight. It is for this reason that the lower part of the signal-flow graph in Fig. 4.7 is referred to as a "sensitivity graph."

### The Jacobian

Let $W$ denote the total number of free parameters — synaptic weights and biases — of a multilayer perceptron, ordered in the manner described above to form the weight vector $\mathbf{w}$. Let $N$ denote the total number of examples used to train the network. Using back propagation, we may compute a set of $W$ partial derivatives of the approximating function $F[\mathbf{w},\mathbf{x}(n)]$ with respect to the elements of $\mathbf{w}$ for a specific example $\mathbf{x}(n)$ in the training sample. Repeating these computations for $n=1,2,\dots,N$, we end up with an $N$-by-$W$ matrix of partial derivatives. This matrix is called the *Jacobian* $\mathbf{J}$ of the multilayer perceptron evaluated at $\mathbf{x}(n)$; each row corresponds to a particular example in the training sample.

There is experimental evidence that many neural-network training problems are intrinsically ill conditioned, leading to a Jacobian $\mathbf{J}$ that is almost rank deficient. The *rank* of a matrix is the number of linearly independent columns or rows, whichever is smallest. The Jacobian is said to be *rank deficient* if its rank is less than $\min(N,W)$. Any rank deficiency in the Jacobian means that the back-propagation algorithm obtains only partial information about the possible search directions. Rank deficiency also causes training times to be long. *(Haykin, pp. 153–155)*

---

## 4.9 The Hessian and Its Role in On-line Learning

The *Hessian matrix*, or simply the *Hessian*, of the cost function $\mathcal{E}_{\mathrm{av}}(\mathbf{w})$, denoted by $\mathbf{H}$, is defined as the second derivative of $\mathcal{E}_{\mathrm{av}}(\mathbf{w})$ with respect to the weight vector $\mathbf{w}$:

$$\mathbf{H}=\frac{\partial^2\mathcal{E}_{\mathrm{av}}(\mathbf{w})}{\partial\mathbf{w}^2} \tag{4.54}$$

The Hessian plays an important role in the study of neural networks for three reasons. First, its eigenvalues have a profound influence on the dynamics of back-propagation learning. Second, its inverse provides a basis for pruning, that is, deleting insignificant synaptic weights from a multilayer perceptron; this is taken up in Section 4.14. Third, the Hessian is basic to the formulation of second-order optimization methods as an alternative to back-propagation learning, discussed in Section 4.16. In this section attention is confined to the first point.

In Chapter 3 the eigenstructure of the Hessian was shown to have a profound influence on the convergence of the LMS algorithm. The same is true of back propagation, but in a much more complicated way. Typically, the Hessian of the error surface of a multilayer perceptron trained with back propagation has a small number of small eigenvalues, a large number of medium-sized eigenvalues, and a small number of large eigenvalues. There is therefore a wide spread in the eigenvalues.

Three groups of factors affect this composition: nonzero-mean input signals or nonzero-mean induced neural output signals; correlation between the elements of the input vector and between induced neural output signals; and wide variation in the second-order derivatives of the cost function from one layer to the next. These derivatives are often smaller in the lower layers, so weights in the first hidden layer learn slowly while those in the last layers learn quickly.

### Avoidance of Nonzero-mean Inputs

From Chapter 3, the learning time of the LMS algorithm is sensitive to the condition number $\lambda_{\max}/\lambda_{\min}$, where $\lambda_{\max}$ is the largest eigenvalue of the Hessian and $\lambda_{\min}$ its smallest nonzero eigenvalue. Experiments show that a similar situation holds for back propagation. For inputs with nonzero mean, the ratio $\lambda_{\max}/\lambda_{\min}$ is larger than for zero-mean inputs: the larger the input mean, the larger the ratio. This has a serious implication for the dynamics of learning.

For the learning time to be minimized, nonzero-mean inputs should be avoided. The mean of the signal vector $\mathbf{x}$ applied to the input layer is easy to remove before application to the network. The signals applied to neurons in the remaining hidden and output layers are a different matter, and the answer lies in the activation function. With the logistic function, each neuron's output is restricted to $[0,1]$, which acts as a source of systematic bias for neurons beyond the first hidden layer. To overcome this, the hyperbolic tangent function, which is odd symmetric, permits outputs in $[-1,1]$ and a mean likely to be zero. If the network connectivity is large, learning with odd-symmetric activation functions can converge faster than with nonsymmetric ones. This justifies heuristic 3 of Section 4.6.

### Asymptotic Behavior of On-line Learning

To understand on-line learning, we need to know how the ensemble-averaged learning curve evolves across time. Unlike the LMS case, this calculation is much too difficult. The error-performance surface may have exponentially many local minima and multiple global minima because of network symmetry. Surprisingly, this can be useful: with early stopping (Section 4.13) or regularization (Section 4.14), we may nearly always find ourselves "close" to a local minimum.

Because of this complexity, statistical analysis is confined to asymptotic behavior near a local minimum. Assuming a fixed learning-rate parameter, three aspects are important (Murata, 1998).

(i) The learning curve consists of three terms: a *minimal loss*, determined by the optimal parameter $\mathbf{w}^*$, which pertains to a local or global minimum; an *additional loss*, caused by fluctuations in the evolution of the weight-vector estimator $\hat{\mathbf{w}}(n)$ around its mean

$$\lim_{n\to\infty}\mathbb{E}[\hat{\mathbf{w}}(n)]=\mathbf{w}^*$$

and a *time-dependent term*, describing the effect of the decreasing speed of error convergence on algorithmic performance.

(ii) To ensure stability of the on-line learning algorithm, the learning-rate parameter $\eta$ must be assigned a value smaller than the reciprocal of the largest eigenvalue of the Hessian, $1/\lambda_{\max}$. On the other hand, the speed of convergence is dominated by the smallest eigenvalue, $\lambda_{\min}$.

(iii) Roughly speaking, if $\eta$ is assigned a large value, the speed of convergence is fast, but there will be large fluctuations around the local or global minimum, even as the number of iterations $n$ approaches infinity. Conversely, if $\eta$ is small, the extent of the fluctuations is small, but the speed of convergence is slow.

> [!important] Spectral trade-off
> Stability requires $\eta<1/\lambda_{\max}$, while the speed of convergence is governed by $\lambda_{\min}$. A Hessian with a large eigenvalue spread therefore forces a small learning rate for stability and produces slow learning. *(Haykin, p. 157)*

---

## 4.10 Optimal Annealing and Adaptive Control of the Learning Rate

Section 4.2 emphasized two reasons for the popularity of on-line learning. First, it is simple: implementation requires minimal memory, used merely to store the old weight estimate from one iteration to the next. Second, with each example $\{\mathbf{x},\mathbf{d}\}$ used only once at every time step, the learning rate plays a more important role than in batch learning, because the on-line algorithm can *track* statistical variations in the environment generating the training set. Amari (1967) and, more recently, Opper (1996) showed that optimally annealed on-line learning can operate as fast as batch learning in an asymptotic sense.

### Optimal Annealing of the Learning Rate

Let $\mathbf{w}$ denote the vector of synaptic weights, stacked in some orderly fashion. With $\hat{\mathbf{w}}(n)$ the old estimate at time step $n$, let $\hat{\mathbf{w}}(n+1)$ be the updated estimate on receipt of the example $\{\mathbf{x}(n+1),\mathbf{d}(n+1)\}$. Let $\mathbf{F}(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))$ denote the vector-valued network output in response to $\mathbf{x}(n+1)$; its dimension must match that of the desired response vector $\mathbf{d}(n)$. Following Eq. (4.3), the instantaneous energy is the squared Euclidean norm of the estimation error:

$$\mathcal{E}(\mathbf{x}(n),\mathbf{d}(n);\mathbf{w})=\frac{1}{2}\bigl\|\mathbf{d}(n)-\mathbf{F}(\mathbf{x}(n);\mathbf{w})\bigr\|^2 \tag{4.55}$$

The *mean-square error*, or *expected risk*, of the on-line learning problem is defined by

$$J(\mathbf{w})=\mathbb{E}_{\mathbf{x},\mathbf{d}}[\mathcal{E}(\mathbf{x},\mathbf{d};\mathbf{w})] \tag{4.56}$$

where $\mathbb{E}_{\mathbf{x},\mathbf{d}}$ is the expectation operator performed with respect to the example $\{\mathbf{x},\mathbf{d}\}$. The solution

$$\mathbf{w}^*=\arg\min_{\mathbf{w}}[J(\mathbf{w})] \tag{4.57}$$

defines the *optimal parameter vector*.

The instantaneous *gradient vector* of the learning process is defined by

$$
\begin{aligned}
\mathbf{g}(\mathbf{x}(n),\mathbf{d}(n);\mathbf{w})&=\frac{\partial}{\partial\mathbf{w}}\mathcal{E}(\mathbf{x}(n),\mathbf{d}(n);\mathbf{w})\\
&=-\bigl(\mathbf{d}(n)-\mathbf{F}(\mathbf{x}(n);\mathbf{w})\bigr)\mathbf{F}'(\mathbf{x}(n);\mathbf{w})
\end{aligned} \tag{4.58}
$$

where

$$\mathbf{F}'(\mathbf{x};\mathbf{w})=\frac{\partial}{\partial\mathbf{w}}\mathbf{F}(\mathbf{x};\mathbf{w}) \tag{4.59}$$

The printed line for Eq. (4.58) omits the parenthesis that closes the error difference after $\mathbf{F}(\mathbf{x}(n);\mathbf{w})$, before $\mathbf{F}'$; the form above restores it so that the error vector multiplies the derivative. With the gradient defined, the on-line learning algorithm is

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\eta(n)\,\mathbf{g}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)) \tag{4.60}$$

or, equivalently,

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)+\eta(n)\bigl[\mathbf{d}(n+1)-\mathbf{F}(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))\bigr]\mathbf{F}'(\mathbf{x}(n+1);\hat{\mathbf{w}}(n)) \tag{4.61}$$

Equation (4.61) is the familiar steepest-descent update: the old estimate is corrected along the negative gradient, with $\eta(n)$ fixing the step length.

The *ensemble-averaged dynamics* of the weight vector near $\mathbf{w}^*$ may then be described by the continuous differential equation

$$\frac{d}{dt}\hat{\mathbf{w}}(t)=-\eta(t)\,\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{g}(\mathbf{x}(t),\mathbf{d}(t);\hat{\mathbf{w}}(t))\bigr] \tag{4.62}$$

where $t$ denotes continuous time. Following Murata (1998), the expected value of the gradient vector is approximated by

$$\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}}(t))\bigr]\approx-\mathbf{K}^*\bigl(\mathbf{w}^*-\hat{\mathbf{w}}(t)\bigr) \tag{4.63}$$

where the ensemble-averaged matrix $\mathbf{K}^*$ is itself defined by

$$
\begin{aligned}
\mathbf{K}^*&=\mathbb{E}_{\mathbf{x},\mathbf{d}}\left[\frac{\partial}{\partial\mathbf{w}}\mathbf{g}(\mathbf{x},\mathbf{d};\mathbf{w})\right]\\
&=\mathbb{E}_{\mathbf{x},\mathbf{d}}\left[\frac{\partial^2}{\partial\mathbf{w}^2}\mathcal{E}(\mathbf{x},\mathbf{d};\mathbf{w})\right]
\end{aligned} \tag{4.64}
$$

The new Hessian $\mathbf{K}^*$ is positive definite and is defined differently from the Hessian $\mathbf{H}$ of Eq. (4.54). If the environment generating $\{\mathbf{x},\mathbf{d}\}$ is *ergodic*, however, the time-averaged Hessian $\mathbf{H}$ may replace the ensemble-averaged $\mathbf{K}^*$. Using Eq. (4.63) in Eq. (4.62), the evolution of the estimator becomes

$$\frac{d}{dt}\hat{\mathbf{w}}(t)\approx-\eta(t)\mathbf{K}^*\bigl(\mathbf{w}^*-\hat{\mathbf{w}}(t)\bigr) \tag{4.65}$$

Let the vector $\mathbf{q}$ denote an eigenvector of $\mathbf{K}^*$, as shown by

$$\mathbf{K}^*\mathbf{q}=\lambda\mathbf{q} \tag{4.66}$$

where $\lambda$ is the eigenvalue associated with $\mathbf{q}$. Introduce the new function

$$\xi(t)=\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{q}^T\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}}(t))\bigr] \tag{4.67}$$

which, in light of Eq. (4.63), may itself be approximated as

$$
\begin{aligned}
\xi(t)&\approx-\mathbf{q}^T\mathbf{K}^*\bigl(\mathbf{w}^*-\hat{\mathbf{w}}(t)\bigr)\\
&=-\lambda\mathbf{q}^T\bigl(\mathbf{w}^*-\hat{\mathbf{w}}(t)\bigr)
\end{aligned} \tag{4.68}
$$

At each instant $t$, the scalar $\xi(t)$ approximates the Euclidean distance between the projections of $\mathbf{w}^*$ and $\hat{\mathbf{w}}(t)$ onto $\mathbf{q}$. It is therefore reduced to zero if, and when, the estimator converges to $\mathbf{w}^*$.

From Eqs. (4.65), (4.66), and (4.68), the function $\xi(t)$ is related to the time-varying learning-rate parameter $\eta(t)$ by

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t) \tag{4.69}$$

This differential equation may be solved to yield

$$\xi(t)=c\exp\left(-\lambda\int\eta(t)\,dt\right) \tag{4.70}$$

where $c$ is a positive integration constant.

Following the annealing schedule due to Darken and Moody (1991), discussed in Chapter 3 in connection with the LMS algorithm, let

$$\eta(t)=\frac{\tau}{t+\tau}\eta_0 \tag{4.71}$$

where $\tau$ and $\eta_0$ are positive tuning parameters. Substituting this formula into Eq. (4.70) gives

$$\xi(t)=c(t+\tau)^{-\lambda\tau\eta_0} \tag{4.72}$$

For $\xi(t)$ to vanish as $t\to\infty$, the exponent $\lambda\tau\eta_0$ must be large compared with unity, which may be satisfied by $\eta_0=\alpha/\lambda$ for positive $\alpha$.

It remains to choose $\mathbf{q}$. The convergence speed is dominated by the smallest eigenvalue $\lambda_{\min}$ of $\mathbf{H}$. With $\mathbf{H}$ and $\mathbf{K}^*$ behaving similarly, we hypothesize that for a sufficiently large number of iterations, $\hat{\mathbf{w}}(t)$ evolves as a one-dimensional process running "almost parallel" to the eigenvector of $\mathbf{K}^*$ associated with $\lambda_{\min}$, as in Fig. 4.15. We may thus set

$$\mathbf{q}=\frac{\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}})\bigr]}{\bigl\|\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}})\bigr]\bigr\|} \tag{4.73}$$

where the normalization makes $\mathbf{q}$ assume unit Euclidean length. Using this formula in Eq. (4.67) yields

$$\xi(t)=\bigl\|\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{g}(\mathbf{x},\mathbf{d};\hat{\mathbf{w}}(t))\bigr]\bigr\| \tag{4.74}$$

![Figure 4.15 — The evolution of the estimator over time t](images/fig-4-15.png)

*Figure 4.15 — The evolution of the estimator over time t. The ellipses are contours of the expected risk.*

The estimate first approaches the elongated valley of the risk surface and then runs almost parallel to its long axis, the direction of the eigenvector associated with $\lambda_{\min}$. The risk changes slowly along that direction, so it controls the convergence time. *(Haykin, pp. 158–160)*

The results may now be summarized.

1. The annealing schedule of Eq. (4.71) satisfies the two conditions

$$\sum_t\eta(t)\to\infty\quad\text{and}\quad\sum_t\eta^2(t)<\infty,\quad\text{as }t\to\infty \tag{4.75}$$

This is the requirement of stochastic approximation theory (Robbins and Monro, 1951). The printed page shows "$>$" in the second condition; since the sum of squared rates must be finite, the inequality is corrected here to "$<$".

2. As $t\to\infty$, $\xi(t)\to0$ asymptotically. By Eq. (4.68), $\hat{\mathbf{w}}(t)$ therefore approaches the optimal estimator $\mathbf{w}^*$.

3. After enough iterations, the ensemble-averaged trajectory of $\hat{\mathbf{w}}(t)$ is almost parallel to the eigenvector of $\mathbf{K}^*$ associated with $\lambda_{\min}$.

4. The optimally annealed on-line learning algorithm for a network characterized by $\mathbf{w}$ is collectively described by the three equations

$$
\left.
\begin{aligned}
\hat{\mathbf{w}}(n+1)&=\hat{\mathbf{w}}(n)+\eta(n)\bigl(\mathbf{d}(n+1)-\mathbf{F}(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))\bigr)\mathbf{F}'(\mathbf{x}(n+1);\hat{\mathbf{w}}(n))\\[2pt]
\eta(n)&=\frac{n_{\mathrm{switch}}}{n+n_{\mathrm{switch}}}\,\eta_0\\[2pt]
\eta_0&=\frac{\alpha}{\lambda_{\min}},\qquad \alpha=\text{positive constant}
\end{aligned}
\right\} \tag{4.76}
$$

Here the environment is assumed ergodic, so that the ensemble-averaged Hessian $\mathbf{K}^*$ equals the time-averaged Hessian $\mathbf{H}$. The first line is printed with $\mathbf{x}(n)+1$ in the argument of $\mathbf{F}$; this is a typographical error for $\mathbf{x}(n+1)$, as required by Eq. (4.61).

5. With a *fixed* $\eta_0$, stability of stochastic gradient descent requires $\eta_0<1/\lambda_{\max}$, where $\lambda_{\max}$ is the largest eigenvalue of $\mathbf{H}$. With optimal annealing, according to the third line of Eq. (4.76), the choice is $\eta_0<1/\lambda_{\min}$.

6. The *time constant* $n_{\mathrm{switch}}$, a positive integer, marks the transition from fixed $\eta_0$ to the annealing regime, where $\eta(n)$ assumes the form $c/n$ in accordance with stochastic approximation theory. For $n\gg n_{\mathrm{switch}}$, the second line behaves as $n_{\mathrm{switch}}\eta_0/n$.

### Adaptive Control of the Learning Rate

The annealing schedule in the second line of Eq. (4.76) improves the utilization of on-line learning, but it requires $n_{\mathrm{switch}}$ to be known a priori. In a nonstationary environment, where the statistics of the training sequence change from one example to the next, a prescribed time constant may not be realistic. The algorithm then needs a built-in mechanism for adaptive control of the learning rate, first described by Murata (1998), who modified the so-called *learning of the learning algorithm* (Sompolinsky et al., 1995).

Murata's algorithm has two objectives: automatic adjustment of the learning rate to account for statistical variations in the environment, and generalization of on-line learning by avoiding the need for a prescribed cost function.

To be specific, the ensemble-averaged dynamics of $\mathbf{w}$ in Eq. (4.62) is rewritten as

$$\frac{d}{dt}\hat{\mathbf{w}}(t)=-\eta(t)\,\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{f}(\mathbf{x}(t),\mathbf{d}(t);\hat{\mathbf{w}}(t))\bigr] \tag{4.77}$$

where the vector-valued function $\mathbf{f}(\cdot,\cdot;\cdot)$ is a *flow* determining the change applied to $\hat{\mathbf{w}}(t)$ by the incoming example $\{\mathbf{x}(t),\mathbf{d}(t)\}$. The flow must satisfy

$$\mathbb{E}_{\mathbf{x},\mathbf{d}}\bigl[\mathbf{f}(\mathbf{x},\mathbf{d};\mathbf{w}^*)\bigr]=\mathbf{0} \tag{4.78}$$

so that it asymptotically converges to $\mathbf{w}^*$. For stability, the gradient of $\mathbf{f}$ must be a positive-definite matrix. The flow includes the gradient $\mathbf{g}$ of Eq. (4.62) as a special case.

Equations (4.63) through (4.69) apply equally well to Murata's algorithm. Thereafter, $\eta(t)$ is assumed to evolve according to

$$\frac{d}{dt}\xi(t)=-\lambda\eta(t)\xi(t) \tag{4.79}$$

and

$$\frac{d}{dt}\eta(t)=\alpha\eta(t)\bigl(\beta\xi(t)-\eta(t)\bigr) \tag{4.80}$$

where $\xi(t)$ is always positive and $\alpha,\beta$ are positive constants. The first equation repeats Eq. (4.69); the second is motivated by Sompolinsky et al. (1995). As before, $\lambda$ is the eigenvalue associated with $\mathbf{q}$, chosen for $\lambda_{\min}$, and the flow converges to $\mathbf{w}^*$ as depicted in Fig. 4.15. Its asymptotic behavior is given by

$$\xi(t)=\frac{1}{\beta}\left(\frac{1}{\lambda}-\frac{1}{\alpha}\right)\frac{1}{t},\qquad \alpha>\lambda \tag{4.81}$$

and

$$\eta(t)=\frac{c}{t},\qquad c=\lambda^{-1} \tag{4.82}$$

The important point is that the new dynamic system exhibits the desired annealing of the learning rate — namely $c/t$ for large $t$ — which is optimal for any estimator converging to $\mathbf{w}^*$.

In light of these considerations, the *Murata adaptive algorithm* for on-line learning in discrete time may be described as follows (Murata, 1998; Müller et al., 1998):

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\eta(n)\,\mathbf{f}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)) \tag{4.83}$$

$$\mathbf{r}(n+1)=\mathbf{r}(n)+\delta\mathbf{f}(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)),\qquad 0<\delta<1 \tag{4.84}$$

$$\eta(n+1)=\eta(n)+\alpha\eta(n)\bigl(\beta\|\mathbf{r}(n+1)\|-\eta(n)\bigr) \tag{4.85}$$

Equation (4.83) is the discrete-time version of Eq. (4.77). Equation (4.84) introduces an auxiliary vector $\mathbf{r}(n)$ to account for $\xi(t)$; its *leakage factor* $\delta$ controls the running average of the flow. Equation (4.85) is a discrete-time version of Eq. (4.80), and $\mathbf{r}(n+1)$ links it to Eq. (4.84), preserving the linkage between $\xi(t)$ and $\eta(t)$.

Unlike the continuous-time system of Eqs. (4.79) and (4.80), the learning rate in Eq. (4.85) does not converge to zero as $n\to\infty$, violating the requirement for optimal annealing. Near $\mathbf{w}^*$, therefore,

$$\lim_{n\to\infty}\hat{\mathbf{w}}(n)\neq\mathbf{w}^* \tag{4.86}$$

The deviation is attributed to the running average of the flow in Eq. (4.77), included because the algorithm has no prescribed cost function. The learning of the learning rule is useful when the optimal $\hat{\mathbf{w}}^*$ varies slowly with time $n$ — a nonstationary environment — or changes suddenly. The $1/n$ rule is poor there, because $\eta_n$ becomes very small for large $n$ and loses its learning capability. The difference between Eq. (4.76) and Eqs. (4.83)–(4.85) is that the latter has built-in adaptive control, and hence the ability to track $\hat{\mathbf{w}}^*$. Although the Murata algorithm is suboptimal in annealing, its virtue is the broadened applicability of on-line learning in a practically implementable manner. *(Haykin, pp. 157–164)*

---

## 4.11 Generalization

**Generalization** is the ability of a trained network to compute a mapping close to the unknown target function at *new* points, drawn from the same environment but absent from the training sample. Haykin frames the issue with **Occam's razor**: absent prior knowledge to the contrary, choose the simplest function — in function approximation, the **smoothest** function consistent with the error criterion, since smoothness demands the fewest computational resources and is natural in many physical applications. Seeking a smooth nonlinear mapping matters especially for **ill-posed** input–output relationships, so that the network classifies novel patterns correctly with respect to the training patterns (Wieland and Leighton, 1987).

![Figure 4.16 — (a) Properly fitted nonlinear mapping with good generalization. (b) Overfitted nonlinear mapping with poor generalization](images/fig-4-16.png)

*Figure 4.16 — (a) Properly fitted nonlinear mapping with good generalization. (b) Overfitted nonlinear mapping with poor generalization.*

### Sufficient Training-Sample Size for a Valid Generalization

Generalization is influenced by three factors: (1) the size of the training sample and how representative it is of the environment, (2) the architecture of the network, and (3) the physical complexity of the problem. We have no control over the third. For the other two, the issue may be viewed from two perspectives:

- the architecture is **fixed** (presumably in accordance with the physical complexity of the problem), and we must determine the **training-sample size** needed;
- the sample size is **fixed**, and we must determine the **best architecture**.

In practice it seems that all we really need is for the sample size $N$ to satisfy

$$N = O\left(\frac{W}{\varepsilon}\right) \tag{4.87}$$

where $W$ is the total number of free parameters (synaptic weights and biases) in the network, $\varepsilon$ is the fraction of classification errors permitted on test data, and $O(\cdot)$ denotes "order of." With a 10 percent error, the number of training examples should be about **10 times** the number of free parameters.

Equation (4.87) agrees with **Widrow's rule of thumb** for the LMS algorithm: the settling time for adaptation in linear adaptive temporal filtering is approximately the memory span of an adaptive tapped-delay-line filter divided by the misadjustment (Widrow and Stearns, 1985; Haykin, 2002). Misadjustment plays a role analogous to $\varepsilon$.

*(Haykin, pp. 165–166)*

---

## 4.12 Approximations of Functions

A multilayer perceptron trained with back-propagation is a practical vehicle for a **nonlinear input–output mapping** of a general nature. Let $m_0$ be the number of input (source) nodes and $M=m_L$ the number of neurons in the output layer; the network then defines a mapping from an $m_0$-dimensional Euclidean input space to an $M$-dimensional Euclidean output space, which is infinitely continuously differentiable when the activation function is likewise. This raises the fundamental question:

> What is the minimum number of hidden layers in a multilayer perceptron with an input–output mapping that provides an approximate realization of any continuous mapping?

### Universal Approximation Theorem

> [!note] Universal approximation theorem
> Let $\varphi(\cdot)$ be a nonconstant, bounded, and monotone-increasing continuous function. Let $I_{m_0}$ denote the $m_0$-dimensional unit hypercube $[0,1]^{m_0}$, and let $C(I_{m_0})$ denote the space of continuous functions on it. Then, given any function $f\in C(I_{m_0})$ and $\varepsilon>0$, there exist an integer $m_1$ and sets of real constants $\alpha_i$, $b_i$, and $w_{ij}$, where $i=1,\dots,m_1$ and $j=1,\dots,m_0$, such that
> $$F(x_1,\dots,x_{m_0}) = \sum_{i=1}^{m_1}\alpha_i\,\varphi\left(\sum_{j=1}^{m_0} w_{ij}x_j + b_i\right) \tag{4.88}$$
> is an approximate realization of $f(\cdot)$; that is, $\left|F(x_1,\dots,x_{m_0}) - f(x_1,\dots,x_{m_0})\right| < \varepsilon$ for all $x_1,x_2,\dots,x_{m_0}$ in the input space.

The theorem applies directly to multilayer perceptrons. The hyperbolic tangent used as the nonlinearity is indeed nonconstant, bounded, and monotone increasing, so it satisfies the conditions on $\varphi(\cdot)$. And Eq. (4.88) is the output of a network with:

1. $m_0$ input nodes and a **single hidden layer** of $m_1$ neurons, with inputs $x_1,\dots,x_{m_0}$;
2. hidden neuron $i$ having synaptic weights $w_{i1},\dots,w_{im_0}$ and bias $b_i$;
3. an output that is a **linear combination** of the hidden outputs, with $\alpha_1,\dots,\alpha_{m_1}$ as output-layer weights.

The theorem is an **existence theorem**: it justifies *approximation* (not exact representation) of an arbitrary continuous function. Equation (4.88) merely generalizes approximation by finite Fourier series. In effect, a single hidden layer is **sufficient** to compute a uniform $\varepsilon$ approximation to a training set of inputs and desired outputs — but the theorem does **not** say a single hidden layer is *optimum* in learning time, ease of implementation, or (more importantly) generalization.

*(Haykin, pp. 166–168)*

### Bounds on Approximation Errors

Barron (1993) established approximation properties for a network with one layer of sigmoid hidden neurons and a linear output neuron, trained by back-propagation and then tested on new data. The network learns specific points of the target $f$ and thereby produces the approximating function $F$ of Eq. (4.88); on unseen test data, $F$ acts as an "estimator" of new points of $f$, that is, $F=\hat{f}$.

A smoothness property of $f$ is expressed through its Fourier representation. Let $\tilde{f}(\boldsymbol{\omega})$ be the multidimensional Fourier transform of $f(\mathbf{x})$, $\mathbf{x}\in\mathbb{R}^{m_0}$, where the $m_0$-by-1 vector $\boldsymbol{\omega}$ is the **frequency vector**. Then

$$f(\mathbf{x}) = \int_{\mathbb{R}^{m_0}} \tilde{f}(\boldsymbol{\omega})\exp(j\boldsymbol{\omega}^{T}\mathbf{x})\,d\boldsymbol{\omega} \tag{4.89}$$

with $j=\sqrt{-1}$. For complex-valued $\tilde{f}(\boldsymbol{\omega})$ with $\boldsymbol{\omega}\tilde{f}(\boldsymbol{\omega})$ integrable, the **first absolute moment** of the Fourier magnitude distribution is

$$C_f = \int_{\mathbb{R}^{m_0}} \left|\tilde{f}(\boldsymbol{\omega})\right| \times \|\boldsymbol{\omega}\|^{1/2}\,d\boldsymbol{\omega} \tag{4.90}$$

where $\|\boldsymbol{\omega}\|$ is the Euclidean norm and $|\tilde{f}(\boldsymbol{\omega})|$ the absolute value. The first absolute moment $C_f$ **quantifies the smoothness** of $f$.

The approximation error is measured by the **integrated squared error** with respect to an arbitrary probability measure $\mu$ on the ball $B_r=\{\mathbf{x}:\|\mathbf{x}\|\le r\}$, $r>0$. Barron's proposition states that for every continuous $f(\mathbf{x})$ with finite $C_f$ and every $m_1\ge1$ there exists a sigmoid-based $F(\mathbf{x})$ of the form (4.88) such that, observed at inputs $\{\mathbf{x}_i\}_{i=1}^{N}$ inside the ball of radius $r$, the **empirical risk** satisfies

$$\mathcal{E}_{\text{av}}(N) = \frac{1}{N}\sum_{i=1}^{N}\left(f(\mathbf{x}_i) - F(\mathbf{x}_i)\right)^{2} \le \frac{C_f'}{m_1} \tag{4.91}$$

where $C_f'=(2rC_f)^{2}$. Consequently the risk of a network with $m_0$ inputs and $m_1$ hidden neurons is bounded by

$$\mathcal{E}_{\text{av}}(N) \le O\left(\frac{C_f^{2}}{m_1}\right) + O\left(\frac{m_0 m_1}{N}\log N\right) \tag{4.92}$$

The two terms express a **tradeoff between conflicting requirements** on the hidden-layer size:

1. **Accuracy of best approximation** requires $m_1$ to be *large*, in accordance with the universal approximation theorem.
2. **Accuracy of empirical fit** requires a *small* ratio $m_1/N$; for fixed $N$, $m_1$ must be small — conflicting with the first requirement.

Equation (4.92) also shows that an exponentially large sample size, large in the input dimensionality $m_0$, is **not** needed for an accurate estimate of the target, provided $C_f$ stays finite — which makes multilayer perceptrons practically important as universal approximators. Treating the mismatch between empirical fit and best approximation as an **estimation error** with mean-square value $\varepsilon_0$, and ignoring $\log N$, the required sample size is about $m_0m_1/\varepsilon_0$. Since $m_0m_1$ is the total number of free parameters $W$, this has the same structure as Eq. (4.87): $N$ should exceed the ratio of the number of free parameters to the mean-square value of the estimation error.

*(Haykin, pp. 168–169)*

### Curse of Dimensionality

Optimizing the hidden layer by minimizing $\mathcal{E}_{\text{av}}(N)$ with respect to $N$ amounts to setting

$$m_1 \approx C_f\left(\frac{N}{m_0\log N}\right)^{1/2}$$

in which case $\mathcal{E}_{\text{av}}(N)$ is bounded by $O\!\left(C_f\sqrt{m_0}\,(\log N/N)\right)$. The first-order rate of convergence in $N$ is thus $(1/N)^{1/2}$ (times a logarithmic factor). For **traditional smooth functions** (polynomials, trigonometric functions) the behavior differs: with $s$ the number of continuous derivatives, the minimax rate of the total risk is $(1/N)^{2s/(2s+m_0)}$. Its dependence on $m_0$ is the **curse of dimensionality**.

The multilayer perceptron thus appears to hold an advantage — but only under the smoothness constraint that $C_f$ remain finite. Bellman (1961) introduced the notion in the study of adaptive control processes. Geometrically, for $\mathbf{x}\in\mathbb{R}^{m_0}$ and training sample $\{(\mathbf{x}_i,d_i)\}$, $i=1,\dots,N$, the **sampling density** is proportional to $N^{1/m_0}$. If $f(\mathbf{x})$ is arbitrarily complex and largely unknown, dense samples are needed, yet dense samples are hard to find in "high dimensions": complexity grows *exponentially* with dimensionality, and the space-filling properties of uniformly random points deteriorate. As Friedman (1995) puts it, a function in high-dimensional space is likely much more complex than one in lower-dimensional space, and those complications are harder to discern.

There are only two ways to mitigate the problem:

1. **Incorporate prior knowledge** about the unknown function, over and above the training data (in classification, for example, knowledge about the pertinent classes).
2. **Design the network** so as to provide increasing smoothness of the unknown function with increasing input dimensionality.

*(Haykin, pp. 169–170)*

### Practical Considerations

The theorem is important theoretically: without it we could be searching for a solution that cannot exist. But it is **not constructive** — it does not say how to find a network with those properties — and it assumes the function is given and that a hidden layer of **unlimited size** is available; both assumptions fail in practice.

With a **single** hidden layer, neurons interact **globally**, so improving the approximation at one point tends to worsen it elsewhere. With **two** hidden layers the curve-fitting process becomes manageable (Funahashi, 1989; Chester, 1990): the first hidden layer extracts **local features** (some neurons partition the input space into regions, others learn the local features of those regions), while the second extracts **global features** (a neuron there combines first-layer outputs over a region and outputs zero elsewhere). Sontag (1992) gives further justification in the context of inverse problems.

*(Haykin, pp. 170–171)*

---

## 4.13 Cross-Validation

Back-propagation encodes an input–output mapping, given by labeled examples, into the weights and thresholds of a multilayer perceptron, in the hope that the network learns enough about the past to generalize to the future. Learning is thus a **choice of network parameterization**, i.e., choosing the "best" structure among candidate models according to some criterion. **Cross-validation** is the standard statistical tool for this (Stone, 1974, 1978). The data set is randomly partitioned into a **training sample** and a **test set**, and the training sample is further split into two disjoint subsets:

- an **estimation subset**, used to select the model;
- a **validation subset**, used to test or validate it.

The motivation is to validate the model on data different from that used for parameter estimation. There is, however, a real possibility that the best-performing model so selected **overfits** the validation subset, so the generalization performance of the selected model is finally measured on the **test set**, which differs from the validation subset.

### Model Selection

Consider a **nested structure** of Boolean function classes:

$$\mathcal{F}_1 \subset \mathcal{F}_2 \subset \cdots \subset \mathcal{F}_n \tag{4.93}$$

$$\mathcal{F}_k = \{F_k\} = \{F(\mathbf{x},\mathbf{w});\ \mathbf{w}\in\mathcal{W}_k\}, \qquad k=1,2,\dots,n$$

The $k$th class $\mathcal{F}_k$ is a family of multilayer perceptrons with similar architecture and weight vectors $\mathbf{w}$ from a weight space $\mathcal{W}_k$. A member, or **hypothesis**, $F_k=F(\mathbf{x},\mathbf{w})$ with $\mathbf{w}\in\mathcal{W}_k$, maps $\mathbf{x}$ into $\{0,1\}$, where $\mathbf{x}$ is drawn from an input space $\mathcal{X}$ with unknown probability $P$. Each network is trained by back-propagation. Model selection is essentially choosing the network with the best value of $W$, the number of free parameters. Given a scalar desired response $d\in\{0,1\}$, the **generalization error** is the probability

$$\varepsilon_g(F) = P(F(\mathbf{x}) \neq d) \qquad \text{for } \mathbf{x}\in\mathcal{X}$$

and we are given the training sample $\mathcal{T}=\{(\mathbf{x}_i,d_i)\}_{i=1}^{N}$. The objective is to select the hypothesis minimizing $\varepsilon_g(F)$ on test inputs.

Assume the structure of Eq. (4.93) has the property that for any $N$ we can find a network with enough free parameters $W_{\max}(N)$ to fit $\mathcal{T}$ adequately — a restatement of the universal approximation theorem. $W_{\max}(N)$ is the **fitting number**; a reasonable procedure chooses a hypothesis requiring $W\le W_{\max}(N)$, otherwise network complexity is needlessly increased.

Let $r\in(0,1)$ set the split. Of the $N$ examples, $(1-r)N$ go to the estimation subset $\mathcal{T}'$ and $rN$ to the validation subset. $\mathcal{T}'$ trains a nested sequence of networks of increasing complexity, with $W\le W_{\max}\big((1-r)N\big)$. Cross-validation then yields

$$\mathcal{F}_{cv} = \min_{k=1,2,\dots,v}\left\{e_{\mathcal{T}''}(\mathcal{F}_k)\right\} \tag{4.94}$$

where $v$ corresponds to $W_v\le W_{\max}\big((1-r)N\big)$, and $e_{\mathcal{T}''}(\mathcal{F}_k)$ is the classification error of hypothesis $\mathcal{F}_k$ on the validation subset $\mathcal{T}''$ of $rN$ examples.

*(Haykin, pp. 171–173)*

How should $r$ be chosen? Kearns (1996), combining analysis with simulation, identifies three qualitative properties:

- when the target function is **simple** relative to $N$, performance is relatively **insensitive** to $r$;
- as the target function becomes **more complex** relative to $N$, the choice matters more, and the optimum $r$ decreases;
- a **single fixed** $r$ works *nearly* optimally over a wide range of complexity.

A fixed $r=0.2$ is therefore sensible: 80 percent of $\mathcal{T}$ for estimation, 20 percent for validation.

### Early-Stopping Method of Training

A network trained by back-propagation learns **in stages**, from simple to more complex mappings: the mean-square error starts large, falls rapidly, then falls slowly toward a local minimum. Judged from the training curve alone, it is very hard to know when to stop, and — as Section 4.11 indicates — the network may **overfit** if training is not stopped at the right point.

Cross-validation reveals the onset of overfitting. Training uses the estimation subset, with one modification: the session is stopped periodically (every five epochs, say) and the network is run in its **forward mode** on the validation subset, measuring the validation error for every validation example; then estimation resumes for another period, and the process repeats. This is the **early-stopping method of training** — simple to understand and therefore widely used.

Figure 4.17 shows conceptualized learning curves for the two subsets. Typically the model does worse on the validation subset than on the estimation subset on which its design was based. The **estimation** curve decreases monotonically. The **validation** curve decreases to a minimum and then *increases*. Beyond that minimum the network is learning essentially **noise** in the training data, so the minimum of the validation curve is a sensible stopping criterion.

![Figure 4.17 — Illustration of the early-stopping rule based on cross-validation](images/fig-4-17.png)

*Figure 4.17 — Illustration of the early-stopping rule based on cross-validation.*

A caution: in reality the validation error does not evolve as smoothly as in Fig. 4.17 and may show several local minima before rising, so the criterion must be chosen systematically. Prechelt (1998), from 1,296 training sessions on 12 problems and 24 architectures, found a tradeoff between training time and generalization: with two or more local minima, a **"slower"** stopping criterion (stopping later) gives a small improvement in generalization (about 4 percent on average) at roughly four times the training time.

*(Haykin, pp. 173–174)*

### Variants of Cross-Validation

The procedure above is the **holdout method**. When labeled examples are scarce, **multifold cross-validation** divides the $N$ examples into $K$ subsets ($K>1$, with $K$ dividing $N$). The model is trained on all subsets but one and validated on the subset left out; the procedure is repeated for $K$ trials, each time holding out a different subset, as in Fig. 4.18 for $K=4$. Performance is assessed by averaging the squared validation error over all trials. The disadvantage is computational: the model must be trained $K$ times, where $1<K\le N$.

![Figure 4.18 — Illustration of the multifold method of cross-validation. For a given trial, the subset of data shaded in red is used to validate the model trained on the remaining data](images/fig-4-18.png)

*Figure 4.18 — Illustration of the multifold method of cross-validation. For a given trial, the subset of data shaded in red is used to validate the model trained on the remaining data.*

When $N$ is severely limited, the extreme form is the **leave-one-out method**: $N-1$ examples train the model and the single left-out example validates it, repeated $N$ times with the squared validation error averaged over the trials.

*(Haykin, p. 175)*

---

## 4.14 Complexity Regularization and Network Pruning

Designing a multilayer perceptron builds a **nonlinear model** of the physical phenomenon that generated the training examples. Since the design is statistical, we need a tradeoff between **reliability of the training data** and **goodness of the model** — a solution to the bias–variance dilemma of Chapter 2. In back-propagation learning, or any supervised procedure, this tradeoff is realized by minimizing the **total risk**, as a function of $\mathbf{w}$:

$$R(\mathbf{w}) = \mathcal{E}_{\text{av}}(\mathbf{w}) + \lambda\mathcal{E}_{c}(\mathbf{w}) \tag{4.95}$$

The first term, $\mathcal{E}_{\text{av}}(\mathbf{w})$, is the standard **performance metric**, depending on both model and data; in back-propagation it is the mean-square error over the output neurons, evaluated for all training examples epoch by epoch (Eq. (4.5)). The second term, $\mathcal{E}_{c}(\mathbf{w})$, is the **complexity penalty**, measuring complexity in terms of the weights alone; it imposes prior knowledge about the models considered. The **regularization parameter** $\lambda$ sets the relative importance of the penalty:

- $\lambda=0$: learning is **unconstrained**, the network being determined entirely by the training examples;
- $\lambda\to\infty$: the penalty alone specifies the network, which is another way of saying the training examples are **unreliable**.

In practice $\lambda$ lies between these limits. (Regularization theory is developed in Chapter 7.)

### Weight-Decay Procedure

In the **weight-decay procedure** (Hinton, 1989), the penalty is the squared norm of the weight vector:

$$\mathcal{E}_{c}(\mathbf{w}) = \|\mathbf{w}\|^{2} = \sum_{i\in\mathcal{C}_{\text{total}}} w_i^{2} \tag{4.96}$$

where $\mathcal{C}_{\text{total}}$ is the set of all synaptic weights in the network. The procedure forces some weights close to zero while letting others stay large, so weights fall roughly into two categories:

- **(i)** those with a significant influence on performance;
- **(ii)** those with little or no influence — the **excess weights**.

Without regularization, excess weights cause poor generalization, since they are likely to take arbitrary values or to overfit the data for a slight reduction in training error (Hush and Horne, 1993). Regularization drives them toward zero.

### Hessian-Based Network Pruning: Optimal Brain Surgeon

The analytic approach to pruning uses **second-order derivatives** of the error surface to trade network complexity against training-error performance: a local model of the surface predicts the effect of weight perturbations. The starting point is the **Taylor series** about the operating point,

$$\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w}) = \mathcal{E}_{\text{av}}(\mathbf{w}) + \mathbf{g}^{T}(\mathbf{w})\Delta\mathbf{w} + \frac{1}{2}\Delta\mathbf{w}^{T}\mathbf{H}\Delta\mathbf{w} + O\!\left(\|\Delta\mathbf{w}\|^{3}\right) \tag{4.97}$$

where $\Delta\mathbf{w}$ is a perturbation, $\mathbf{g}(\mathbf{w})$ the gradient at $\mathbf{w}$, and $\mathbf{H}$ the Hessian at $\mathbf{w}$ (properly $\mathbf{H}(\mathbf{w})$, simplified here). We seek the set of parameters whose deletion increases $\mathcal{E}_{\text{av}}$ least, using two approximations:

> [!important] Approximations underlying optimal brain surgeon
> **1. Extremal approximation.** Weights are deleted only after training has converged, so the parameters sit at a minimum and the gradient $\mathbf{g}$ may be set to zero; the term $\mathbf{g}^{T}\Delta\mathbf{w}$ is then ignored (otherwise the saliency measures below are invalid).
> **2. Quadratic approximation.** The error surface near the minimum is "nearly quadratic," so higher-order terms are neglected.

Under these assumptions Eq. (4.97) simplifies to

$$\Delta\mathcal{E}_{\text{av}} = \mathcal{E}(\mathbf{w}+\Delta\mathbf{w}) - \mathcal{E}(\mathbf{w}) = \frac{1}{2}\Delta\mathbf{w}^{T}\mathbf{H}\Delta\mathbf{w} \tag{4.98}$$

which is the basis of **optimal brain surgeon (OBS)** (Hassibi and Stork, 1993). OBS sets one weight to zero so as to minimize the incremental increase in Eq. (4.98). For the weight $w_i$, elimination is the condition

$$\mathbf{1}_i^{T}\Delta\mathbf{w} + w_i = 0 \tag{4.99}$$

where $\mathbf{1}_i$ is the **unit vector** that is zero except for a unity in the $i$th position. The goal of OBS is thus: *minimize $\tfrac{1}{2}\Delta\mathbf{w}^{T}\mathbf{H}\Delta\mathbf{w}$ over $\Delta\mathbf{w}$ subject to $\mathbf{1}_i^{T}\Delta\mathbf{w}+w_i=0$, then minimize over the index $i$.* There are **two levels of minimization**: over the surviving weights, and over which weight to prune.

*(Haykin, pp. 175–178)*

Constructing the **Lagrangian** with multiplier $\lambda$,

$$S = \frac{1}{2}\Delta\mathbf{w}^{T}\mathbf{H}\Delta\mathbf{w} - \lambda\left(\mathbf{1}_i^{T}\Delta\mathbf{w} + w_i\right) \tag{4.100}$$

differentiating with respect to $\Delta\mathbf{w}$, applying the constraint of Eq. (4.99), and using matrix inversion gives the optimum weight change

$$\Delta\mathbf{w} = -\frac{w_i}{\left[\mathbf{H}^{-1}\right]_{i,i}}\,\mathbf{H}^{-1}\mathbf{1}_i \tag{4.101}$$

and the corresponding optimum value of $S$ for element $w_i$,

$$S_i = \frac{w_i^{2}}{2\left[\mathbf{H}^{-1}\right]_{i,i}} \tag{4.102}$$

where $\mathbf{H}^{-1}$ is the inverse Hessian and $[\mathbf{H}^{-1}]_{i,i}$ its $ii$-th element. The quantity $S_i$ is called the **saliency** of $w_i$: it represents the **increase in mean-square error** caused by deleting $w_i$. Note that $S_i$ is **proportional to $w_i^{2}$**, so small weights matter little; but it is also **inversely proportional** to the diagonal of the inverse Hessian, so if $[\mathbf{H}^{-1}]_{i,i}$ is small, even a small weight may matter a great deal.

OBS deletes the weight with the **smallest saliency**, and Eq. (4.101) updates the remaining weights along the direction of the $i$th column of the inverse Hessian. On benchmark problems OBS produced **smaller networks** than weight decay; applied to the NETtalk network (one hidden layer, well over 18,000 weights), it pruned the network to a mere **1,560 weights** (NETtalk, due to Sejnowski and Rosenberg (1987), is described in Section 4.18).

*(Haykin, p. 178)*

### Computing the Inverse Hessian

When $W$ is large, computing $\mathbf{H}^{-1}$ may be intractable, but a recursive procedure exists once the network is fully trained (Hassibi and Stork, 1993). Take a network with a **single output neuron** and redefine the cost function as

$$\mathcal{E}_{\text{av}}(\mathbf{w}) = \frac{1}{2N}\sum_{n=1}^{N}\left(d(n)-o(n)\right)^{2}$$

where $o(n)$ is the actual output, $d(n)$ the desired response, and $N$ the number of examples, with $o(n)=F(\mathbf{w},\mathbf{x})$ for the mapping $F$. The first derivative is

$$\frac{\partial\mathcal{E}_{\text{av}}}{\partial\mathbf{w}} = -\frac{1}{N}\sum_{n=1}^{N}\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\left(d(n)-o(n)\right) \tag{4.103}$$

and the second derivative, the **Hessian**, is

$$\begin{aligned}
\mathbf{H}(N) &= \frac{\partial^{2}\mathcal{E}_{\text{av}}}{\partial\mathbf{w}^{2}}\\
&= \frac{1}{N}\sum_{n=1}^{N}\left\{\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)^{T} - \frac{\partial^{2}F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}^{2}}\left(d(n)-o(n)\right)\right\}
\end{aligned} \tag{4.104}$$

At a local minimum $o(n)$ is close to $d(n)$, so the second term may be ignored:

$$\mathbf{H}(N) \approx \frac{1}{N}\sum_{n=1}^{N}\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)\left(\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}\right)^{T} \tag{4.105}$$

Defining the $W$-by-1 vector

$$\boldsymbol{\xi}(n) = \frac{1}{\sqrt{N}}\,\frac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}} \tag{4.106}$$

(computable by the procedure of Section 4.8), Eq. (4.105) becomes a recursion:

$$\mathbf{H}(n) = \sum_{k=1}^{n}\boldsymbol{\xi}(k)\boldsymbol{\xi}^{T}(k) = \mathbf{H}(n-1) + \boldsymbol{\xi}(n)\boldsymbol{\xi}^{T}(n), \qquad n=1,2,\dots,N \tag{4.107}$$

*(Haykin, pp. 178–179)*

This is the right form for the **matrix inversion lemma** (Woodbury's equality). For positive-definite $\mathbf{A}$ and $\mathbf{B}$ related by

$$\mathbf{A} = \mathbf{B}^{-1} + \mathbf{C}\mathbf{D}\mathbf{C}^{T}$$

with matrices $\mathbf{C}$ and $\mathbf{D}$, the inverse of $\mathbf{A}$ is

$$\mathbf{A}^{-1} = \mathbf{B} - \mathbf{B}\mathbf{C}\left(\mathbf{D} + \mathbf{C}^{T}\mathbf{B}\mathbf{C}\right)^{-1}\mathbf{C}^{T}\mathbf{B}$$

Identifying $\mathbf{A}=\mathbf{H}(n)$, $\mathbf{B}^{-1}=\mathbf{H}(n-1)$, $\mathbf{C}=\boldsymbol{\xi}(n)$, and $\mathbf{D}=1$ yields the recursive inverse Hessian:

$$\mathbf{H}^{-1}(n) = \mathbf{H}^{-1}(n-1) - \frac{\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)\boldsymbol{\xi}^{T}(n)\mathbf{H}^{-1}(n-1)}{1 + \boldsymbol{\xi}^{T}(n)\mathbf{H}^{-1}(n-1)\boldsymbol{\xi}(n)} \tag{4.108}$$

The denominator is a **scalar**, so its reciprocal is easy to compute: given $\mathbf{H}^{-1}(n-1)$ we obtain $\mathbf{H}^{-1}(n)$ on presentation of the $n$th example, continuing until all $N$ examples are used. Since $\mathbf{H}^{-1}(0)$ is constantly reduced, it must start **large**:

$$\mathbf{H}^{-1}(0) = \delta^{-1}\mathbf{I}$$

with $\delta$ a small positive number and $\mathbf{I}$ the identity matrix. This keeps $\mathbf{H}^{-1}(n)$ **positive definite**, and the effect of $\delta$ shrinks as examples accumulate. The algorithm is summarized in Table 4.1.

**Table 4.1 — Summary of the Optimal-Brain-Surgeon Algorithm** *(Haykin, p. 181)*

| Step | Action |
|---|---|
| 1 | Train the given multilayer perceptron to minimum mean-square error. |
| 2 | Use the procedure described in Section 4.8 to compute the vector $\boldsymbol{\xi}(n)=\dfrac{1}{\sqrt{N}}\dfrac{\partial F(\mathbf{w},\mathbf{x}(n))}{\partial\mathbf{w}}$, where $F(\mathbf{w},\mathbf{x}(n))$ is the input–output mapping realized by the multilayer perceptron with overall weight vector $\mathbf{w}$, and $\mathbf{x}(n)$ is the input vector. |
| 3 | Use the recursion in Eq. (4.108) to compute the inverse Hessian $\mathbf{H}^{-1}$. |
| 4 | Find the $i$ corresponding to the smallest saliency $S_i=\dfrac{w_i^{2}}{2[\mathbf{H}^{-1}]_{i,i}}$, where $[\mathbf{H}^{-1}]_{i,i}$ is the $(i,i)$th element of $\mathbf{H}^{-1}$. If $S_i$ is much smaller than the mean-square error $\mathcal{E}_{\text{av}}$, delete $w_i$ and go to step 5. Otherwise go to step 6. |
| 5 | Update all synaptic weights by $\Delta\mathbf{w}=-\dfrac{w_i}{[\mathbf{H}^{-1}]_{i,i}}\mathbf{H}^{-1}\mathbf{1}_i$. Go to step 2. |
| 6 | Stop when no more weights can be deleted without a large increase in the mean-square error. (It may be desirable to retrain the network at this point.) |

---

## 4.15 Virtues and Limitations of Back-Propagation Learning

Back-propagation is often spoken of as though it were a design algorithm for multilayer perceptrons. Haykin opens this section by correcting that impression: it is **not** an algorithm intended for the optimum design of a multilayer perceptron. The accurate description is narrower and, in practice, more useful:

> [!important] What back-propagation really is
> The back-propagation algorithm is a computationally efficient technique for computing the gradients (i.e., first-order derivatives) of the cost function $\mathcal{E}(\mathbf{w})$, expressed as a function of the adjustable parameters (synaptic weights and bias terms) that characterize the multilayer perceptron.

Everything else — the descent through weight space, the convergence, the quality of the resulting network — follows from pairing this gradient engine with a descent rule. The computational power of the algorithm rests on two distinct properties:

1. It is **simple to compute locally**.
2. It performs **stochastic gradient descent** in weight space when the algorithm is implemented in its on-line (sequential) mode of learning.

The rest of the section separates genuine virtues from genuine limitations, taking the virtues first.

### Connectionism

Back-propagation is an example of a **connectionist paradigm**: it relies on local computations to discover the information-processing capabilities of neural networks. Haykin calls this restriction the **locality constraint** — the computation performed by each neuron is influenced solely by those other neurons that are in physical contact with it. Local computation is advocated for three principal reasons:

1. Networks that perform local computations are often held up as **metaphors for biological neural networks**.
2. Local computations permit **graceful degradation** in performance caused by hardware errors, and therefore provide the basis for a **fault-tolerant** network design.
3. Local computations favor the use of **parallel architectures** as an efficient method of implementation.

### Replicator (Identity) Mapping

The hidden neurons of a back-propagation-trained multilayer perceptron act as **feature detectors**. A striking way to exploit this is to use the network as a **replicator**, or **identity map**. The layout uses a single hidden layer and satisfies three structural requirements: the input and output layers have the same size $m$; the hidden layer has size $M<m$; and the network is fully connected.

A pattern $\mathbf{x}$ is applied simultaneously to the input layer as stimulus and to the output layer as the desired response. The actual output $\hat{\mathbf{x}}$ is an estimate of $\mathbf{x}$, and the error signal is $\mathbf{x}-\hat{\mathbf{x}}$. Training therefore proceeds in an **unsupervised** manner — no teacher is needed — because the target is the input itself.

The bottleneck forces identity mapping through the hidden layer. The hidden-layer output is an **encoded** version $\mathbf{s}$ of the input pattern, so the trained network acts as an **encoder**; applying $\mathbf{s}$ to the hidden layer of the same network acts as a **decoder**. The smaller $M$ is relative to $m$, the more effective the arrangement is as a **data-compression system**.

![Figure 4.19 — (a) Replicator network (identity map) with a single hidden layer used as an encoder. (b) Block diagram for the supervised training of the replicator network. (c) Part of the replicator network used as a decoder](images/fig-4-19.png)

*Figure 4.19 — (a) Replicator network (identity map) with a single hidden layer used as an encoder. (b) Block diagram for the supervised training of the replicator network. (c) Part of the replicator network used as a decoder.*

### Function Approximation

A multilayer perceptron trained by back-propagation is a **nested sigmoidal structure**. For a single output, Haykin writes it compactly as

$$F(\mathbf{x},\mathbf{w})=\varphi\left(\sum_k w_{ok}\,\varphi\left(\sum_j w_{kj}\,\varphi\left(\cdots\varphi\left(\sum_i w_{li}x_i\right)\right)\right)\right) \tag{4.109}$$

where $\varphi(\cdot)$ is a sigmoid activation function, $w_{ok}$ is the weight from neuron $k$ in the last hidden layer to the output neuron $o$, and $x_i$ is the $i$th element of the input vector $\mathbf{x}$. The weight vector $\mathbf{w}$ orders the whole set of weights by layer, then by neuron within a layer, then by synapse within a neuron. This scheme of nested nonlinear functions is unusual in classical approximation theory; it is a **universal approximator**.

### Computational Efficiency

The **computational complexity** of an algorithm is measured by the number of multiplications, additions, and the storage requirement of its implementation. An algorithm is **computationally efficient** when that complexity is *polynomial* in the number of adjustable parameters updated per iteration.

Back-propagation is efficient in the strongest practical sense: for a network with a total of $W$ synaptic weights (biases included), its complexity is **linear** in $W$, that is, $O(W)$. This is verified directly from the forward and backward passes. In the forward pass, the only computations involving synaptic weights are those forming the induced local fields, and these are linear in the weights. In the backward pass, the only computations involving weights are the local gradients of the hidden neurons and the updating of the weights themselves — again linear. No step of either pass grows faster than linearly with $W$.

### Sensitivity Analysis

A further benefit is the cheap **sensitivity analysis** of the input–output mapping. The sensitivity of a mapping $F$ with respect to a parameter $\omega$ is defined by

$$S_\omega^F=\frac{\partial F/F}{\partial\omega/\omega} \tag{4.110}$$

Because the partial derivatives of $F(\mathbf{w})$ with respect to all elements of $\mathbf{w}$ are produced by the same backward pass, each such relative derivative costs $O(W)$ to compute, regardless of where in the chain of computations the weight appears. A designer can therefore rank the influence of individual weights at almost no extra cost.

### Robustness

In Chapter 3 the LMS algorithm was described as robust: disturbances of small energy produce estimation errors of small energy. If the underlying observation model is linear, LMS is an $H^\infty$-optimal filter — it minimizes the *maximum energy gain* from disturbances to estimation errors. For a nonlinear observation model, Hassibi and Kailath (1995) showed that back-propagation is a **locally $H^\infty$-optimal filter**. "Locally" means the initial weight vector is close enough to the optimum $\mathbf{w}^*$ that the algorithm is not trapped in a poor local minimum. Conceptually, LMS and back-propagation thus belong to the same class of $H^\infty$-optimal filters.

### Convergence

Back-propagation uses an **instantaneous estimate** of the gradient of the error surface, so it is stochastic in nature and tends to zigzag about the true direction to a minimum. It is an application of **stochastic approximation**, originally proposed by Robbins and Monro (1951), and consequently it tends to converge slowly. Two fundamental causes can be identified:

1. **Ill-conditioning of the error surface.** If the surface is fairly flat along a weight dimension, the derivative with respect to that weight is small, the adjustment is small, and many iterations are needed for a significant reduction in error. If instead the surface is highly curved along that dimension, the derivative is large, the adjustment is large, and the algorithm may **overshoot** the minimum.
2. **Wrong direction.** The negative gradient may point away from the minimum of the error surface, so the weight adjustments can move the algorithm in the wrong direction.

The remedy discussed in Section 4.10 is the **optimally annealed on-line learning algorithm**, which reduces the learning rate over time instead of holding it fixed.

### Local Minima

The error surface generally contains **local minima** (isolated valleys) in addition to global minima, and their number is difficult to determine in advance. Because back-propagation learning is basically a hill-climbing technique, it runs the risk of being trapped in a local minimum, where every small change in synaptic weights increases the cost function — even though elsewhere in weight space another set of weights gives a smaller cost. Termination at a local minimum located far above the global minimum is clearly undesirable.

### Scaling

In principle, multilayer perceptrons trained with back-propagation have the potential to be universal computing machines. Realizing that potential requires overcoming the **scaling problem**: how well the network behaves — measured, for example, by training time or by the best attainable generalization — as the computational task grows in size and complexity.

The most useful measure of task complexity is the **predicate order** of Minsky and Papert (1969, 1988). A predicate $\psi(X)$ is a statement whose truth depends on the argument $X$; for example,

$$\psi_{\text{circle}}(X)=\begin{cases}1,&\text{if the figure }X\text{ is a circle}\\0,&\text{if the figure }X\text{ is not a circle}\end{cases}$$

The **parity function** is the Boolean predicate

$$\psi_{\text{parity}}(X)=\begin{cases}1,&\text{if }|X|\text{ is an odd number}\\0,&\text{otherwise}\end{cases}$$

whose order equals the number of inputs. The experiments of Tesauro and Janssens (1988) indicate that the time required for a network to learn parity scales **exponentially** with the number of inputs, that is, with the predicate order. Projections that back-propagation can learn arbitrarily complicated functions may therefore be overly optimistic.

It is generally agreed that a multilayer perceptron should **not** be fully connected. The question then becomes how the synaptic connections should be allocated — unimportant for small-scale applications but crucial for large-scale, real-world problems. The effective remedy is to develop insight into the problem (possibly through neurobiological analogy) and to encode that insight in the **architecture and in constraints on the synaptic weights**, so that prior information about the task is built into the network. Section 4.17 illustrates this strategy for optical character recognition.

*(Haykin, pp. 180–186)*

---

## 4.16 Supervised Learning Viewed as an Optimization Problem

This section changes viewpoint: supervised training of a multilayer perceptron is treated as a problem in **numerical optimization**. The error surface is a nonlinear function of the weight vector $\mathbf{w}$, and $\mathcal{E}_{\text{av}}(\mathbf{w})$ denotes the cost function averaged over the training sample. Using a Taylor series, $\mathcal{E}_{\text{av}}(\mathbf{w})$ is expanded about the current operating point as

$$\mathcal{E}_{\text{av}}(\mathbf{w}(n)+\Delta\mathbf{w}(n))=\mathcal{E}_{\text{av}}(\mathbf{w}(n))+\mathbf{g}^T(n)\Delta\mathbf{w}(n)+\frac{1}{2}\Delta\mathbf{w}^T(n)\mathbf{H}(n)\Delta\mathbf{w}(n)+\text{(third- and higher-order terms)} \tag{4.111}$$

where $\mathbf{g}(n)$ is the local **gradient vector**,

$$\mathbf{g}(n)=\left.\frac{\partial\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}}\right|_{\mathbf{w}=\mathbf{w}(n)} \tag{4.112}$$

and $\mathbf{H}(n)$ is the local **Hessian**, representing the curvature of the error-performance surface,

$$\mathbf{H}(n)=\left.\frac{\partial^2\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}^2}\right|_{\mathbf{w}=\mathbf{w}(n)} \tag{4.113}$$

The use of an ensemble-averaged cost presumes a **batch** mode of learning.

In the steepest-descent method, exemplified by back-propagation, the adjustment applied to the weight vector is

$$\Delta\mathbf{w}(n)=-\eta\mathbf{g}(n) \tag{4.114}$$

where $\eta$ is a fixed learning-rate parameter. Steepest descent operates on a *linear* approximation of the cost in the local neighborhood of $\mathbf{w}(n)$ and relies on $\mathbf{g}(n)$ as its only source of first-order information. The benefit is simplicity of implementation; the cost is a slow rate of convergence, sometimes excruciating for large-scale problems. The momentum term is a crude attempt at using second-order information, but it makes training more delicate by adding one more parameter to tune.

To obtain a significant improvement, higher-order information must enter the training process through a *quadratic* approximation of the error surface. The optimum adjustment is then

$$\Delta\mathbf{w}^*(n)=\mathbf{H}^{-1}(n)\mathbf{g}(n) \tag{4.115}$$

where $\mathbf{H}^{-1}(n)$ is the inverse of the Hessian, assuming it exists. Equation (4.115) is the essence of **Newton's method**. For a quadratic cost, Newton's method converges to the optimum in one iteration. Its practical application to multilayer perceptrons is handicapped by three factors:

1. Computing the inverse Hessian $\mathbf{H}^{-1}(n)$ can be computationally expensive.
2. $\mathbf{H}(n)$ must be nonsingular for $\mathbf{H}^{-1}(n)$ to be computable. If $\mathbf{H}(n)$ is positive definite, the error surface around $\mathbf{w}(n)$ is a "convex bowl," but there is no guarantee that the Hessian of a multilayer perceptron will always fit this description; it may even be rank deficient, which results from the intrinsically ill-conditioned nature of supervised-learning problems (Saarinen et al., 1992).
3. When $\mathcal{E}_{\text{av}}(\mathbf{w})$ is nonquadratic, there is no guarantee that Newton's method converges.

**Quasi-Newton methods** overcome some of these difficulties. They require only an estimate of the gradient and maintain a positive-definite estimate of the inverse Hessian directly, without matrix inversion; this ensures descent on the error surface. Their complexity, however, is $O(W^2)$, where $W$ is the size of $\mathbf{w}$, so they are impractical except for very small networks. The **conjugate-gradient method** is another class of second-order methods, intermediate between steepest descent and Newton's method. It is motivated by the desire to accelerate the slow convergence of steepest descent while avoiding the evaluation, storage, and inversion of the Hessian.

### Conjugate-Gradient Method

The conjugate-gradient method belongs to the class of **conjugate-direction methods**. The discussion begins with the minimization of the quadratic function

$$f(\mathbf{x})=\frac{1}{2}\mathbf{x}^T\mathbf{A}\mathbf{x}-\mathbf{b}^T\mathbf{x}+c \tag{4.116}$$

where $\mathbf{x}$ is a $W$-by-1 parameter vector, $\mathbf{A}$ is a $W$-by-$W$ symmetric positive-definite matrix, $\mathbf{b}$ is a $W$-by-1 vector, and $c$ is a scalar. The minimum is attained at the unique value

$$\mathbf{x}^*=\mathbf{A}^{-1}\mathbf{b} \tag{4.117}$$

so minimizing $f(\mathbf{x})$ and solving the linear system $\mathbf{A}\mathbf{x}^*=\mathbf{b}$ are equivalent problems.

Given $\mathbf{A}$, a set of nonzero vectors $\mathbf{s}(0),\mathbf{s}(1),\dots,\mathbf{s}(W-1)$ is said to be **$\mathbf{A}$-conjugate** — noninterfering with each other in the context of $\mathbf{A}$ — if

$$\mathbf{s}^T(n)\mathbf{A}\mathbf{s}(j)=0\qquad\text{for all }n\text{ and }j\text{ such that }n\ne j \tag{4.118}$$

If $\mathbf{A}$ is the identity matrix, conjugacy reduces to ordinary orthogonality.

**Interpretation (Example 1).** In two dimensions, the level set of $f(\mathbf{x})$ is an ellipse. If the parameter vector is transformed by $\mathbf{v}=\mathbf{A}^{1/2}\mathbf{x}$, where $\mathbf{A}^{1/2}$ is the square root of $\mathbf{A}$, the elliptic locus becomes a circular locus, and a pair of $\mathbf{A}$-conjugate directions becomes a pair of orthogonal directions. Conjugacy is therefore orthogonality seen through the metric induced by $\mathbf{A}$ (Fig. 4.20).

![Figure 4.20 — Interpretation of A-conjugate vectors](images/fig-4-20.png)

*Figure 4.20 — Interpretation of A-conjugate vectors. (a) Elliptic locus in two-dimensional weight space. (b) Transformation of the elliptic locus into a circular locus.*

An important property is that $\mathbf{A}$-conjugate vectors are **linearly independent**. Suppose, on the contrary, that $\mathbf{s}(0)$ could be written as a linear combination of the other $W-1$ vectors:

$$\mathbf{s}(0)=\sum_{j=1}^{W-1}\alpha_j\mathbf{s}(j)$$

Multiplying by $\mathbf{A}$ and taking the inner product of $\mathbf{A}\mathbf{s}(0)$ with $\mathbf{s}(0)$ gives

$$\mathbf{s}^T(0)\mathbf{A}\mathbf{s}(0)=\sum_{j=1}^{W-1}\alpha_j\mathbf{s}^T(0)\mathbf{A}\mathbf{s}(j)=0$$

But the quadratic form $\mathbf{s}^T(0)\mathbf{A}\mathbf{s}(0)$ cannot be zero: $\mathbf{A}$ is positive definite by assumption and $\mathbf{s}(0)$ is nonzero by definition. The vectors must therefore be linearly independent.

For a given set of $\mathbf{A}$-conjugate vectors, the **conjugate-direction method** for unconstrained minimization of $f(\mathbf{x})$ is

$$\mathbf{x}(n+1)=\mathbf{x}(n)+\eta(n)\mathbf{s}(n),\qquad n=0,1,\dots,W-1 \tag{4.119}$$

where $\mathbf{x}(0)$ is an arbitrary starting vector and $\eta(n)$ is the scalar defined by

$$f(\mathbf{x}(n)+\eta(n)\mathbf{s}(n))=\min_{\eta}f(\mathbf{x}(n)+\eta\mathbf{s}(n)) \tag{4.120}$$

Choosing $\eta$ to minimize $f(\mathbf{x}(n)+\eta\mathbf{s}(n))$ for fixed $n$ is a **line search**, a one-dimensional minimization problem.

Three observations follow from Eqs. (4.118)–(4.120):

1. Since the $\mathbf{A}$-conjugate vectors are linearly independent, they form a basis that spans the vector space of $\mathbf{w}$.
2. The update equation (4.119) and the line minimization of Eq. (4.120) lead to the same formula for the learning-rate parameter, namely
$$\eta(n)=\frac{\mathbf{s}^T(n)\mathbf{A}\mathbf{e}(n)}{\mathbf{s}^T(n)\mathbf{A}\mathbf{s}(n)},\qquad n=0,1,\dots,W-1 \tag{4.121}$$
where $\mathbf{e}(n)$ is the **error vector**
$$\mathbf{e}(n)=\mathbf{x}(n)-\mathbf{x}^* \tag{4.122}$$
3. Starting from an arbitrary point $\mathbf{x}(0)$, the conjugate-direction method is guaranteed to find the optimum $\mathbf{x}^*$ of the quadratic function in at most $W$ iterations.

The principal property of the method is that, at successive iterations, it minimizes the quadratic function over a **progressively expanding linear vector space** that eventually includes the global minimum. In particular, at iteration $n$ the iterate $\mathbf{x}(n+1)$ minimizes $f(\mathbf{x})$ over a linear vector space $\mathcal{D}_n$ that passes through an arbitrary point $\mathbf{x}(0)$ and is spanned by the $\mathbf{A}$-conjugate vectors $\mathbf{s}(0),\mathbf{s}(1),\dots,\mathbf{s}(n)$:

$$\mathbf{x}(n+1)=\arg\min_{\mathbf{x}\in\mathcal{D}_n}f(\mathbf{x}) \tag{4.123}$$

where

$$\mathcal{D}_n=\left\{\mathbf{x}(n)\,\middle|\,\mathbf{x}(n)=\mathbf{x}(0)+\sum_{j=0}^{n}\eta(j)\mathbf{s}(j)\right\} \tag{4.124}$$

For the method to work, a set of $\mathbf{A}$-conjugate vectors must be available. In the **scaled conjugate-gradient method**, the successive direction vectors are generated as $\mathbf{A}$-conjugate versions of the successive gradient vectors of $f(\mathbf{x})$, so that — except for $n=0$ — the set $\{\mathbf{s}(n)\}$ is not specified beforehand but determined sequentially.

First, define the **residual** as the steepest-descent direction:

$$\mathbf{r}(n)=\mathbf{b}-\mathbf{A}\mathbf{x}(n) \tag{4.125}$$

Then take a linear combination of $\mathbf{r}(n)$ and $\mathbf{s}(n-1)$:

$$\mathbf{s}(n)=\mathbf{r}(n)+\beta(n)\mathbf{s}(n-1),\qquad n=1,2,\dots,W-1 \tag{4.126}$$

where $\beta(n)$ is a scaling factor to be determined. Multiplying Eq. (4.126) by $\mathbf{A}$, taking the inner product of the result with $\mathbf{s}(n-1)$, invoking the $\mathbf{A}$-conjugate property, and solving for $\beta(n)$ gives

$$\beta(n)=-\frac{\mathbf{s}^T(n-1)\mathbf{A}\mathbf{r}(n)}{\mathbf{s}^T(n-1)\mathbf{A}\mathbf{s}(n-1)} \tag{4.127}$$

Using Eqs. (4.126) and (4.127), the vectors so generated are indeed $\mathbf{A}$-conjugate.

The recursion of Eq. (4.126) depends on $\beta(n)$, and Eq. (4.127) requires knowledge of $\mathbf{A}$. For computational reasons it is desirable to evaluate $\beta(n)$ without explicit knowledge of $\mathbf{A}$. Two formulas achieve this (Fletcher, 1987):

1. the **Polak–Ribière formula**,
$$\beta(n)=\frac{\mathbf{r}^T(n)\left(\mathbf{r}(n)-\mathbf{r}(n-1)\right)}{\mathbf{r}^T(n-1)\mathbf{r}(n-1)} \tag{4.128}$$
2. the **Fletcher–Reeves formula**,
$$\beta(n)=\frac{\mathbf{r}^T(n)\mathbf{r}(n)}{\mathbf{r}^T(n-1)\mathbf{r}(n-1)} \tag{4.129}$$

To apply the conjugate-gradient method to the unconstrained minimization of the cost $\mathcal{E}_{\text{av}}(\mathbf{w})$ of a multilayer perceptron, two things are done. First, the cost is approximated by a quadratic function: the third- and higher-order terms in Eq. (4.111) are ignored, which means operating close to a local minimum on the error surface. Comparing Eqs. (4.111) and (4.116) then gives the correspondence of Table 4.2 — parameter vector $\mathbf{x}(n)$ with synaptic weight vector $\mathbf{w}(n)$, gradient $\partial f(\mathbf{x})/\partial\mathbf{x}$ with gradient $\mathbf{g}=\partial\mathcal{E}_{\text{av}}/\partial\mathbf{w}$, and matrix $\mathbf{A}$ with the Hessian $\mathbf{H}$. Second, the coefficients $\beta(n)$ and $\eta(n)$ are computed so that only gradient information is required. This second point is what makes the method practical for multilayer perceptrons, since it avoids the Hessian and its computational difficulties.

In the linear (quadratic) case the Polak–Ribière and Fletcher–Reeves formulas are equivalent; for a nonquadratic cost they are not. The Polak–Ribière form is typically superior. The heuristic explanation (Bertsekas, 1995) is that, because of third- and higher-order terms and possible inaccuracies in the line search, conjugacy of the generated directions is progressively lost. The algorithm may then "jam," with $\mathbf{s}(n)$ nearly orthogonal to $\mathbf{r}(n)$. In that case $\mathbf{r}(n)\simeq\mathbf{r}(n-1)$, so the scalar $\beta(n)$ is nearly zero, $\mathbf{s}(n)$ is close to $\mathbf{r}(n)$, and the jam is broken. With the Fletcher–Reeves formula, the algorithm typically keeps jamming.

In rare cases the Polak–Ribière method can cycle indefinitely without converging. Convergence is guaranteed by choosing

$$\beta=\max\{\beta_{\text{PR}},0\} \tag{4.130}$$

where $\beta_{\text{PR}}$ is the value given by Eq. (4.128) (Shewchuk, 1994). Using Eq. (4.130) is equivalent to restarting the conjugate-gradient algorithm when $\beta_{\text{PR}}<0$; a restart means forgetting the last search direction and starting anew in the direction of steepest descent.

### The Line Search

What remains is the parameter $\eta(n)$. The line minimization based on Eq. (4.120) leads to the same formula for $\eta(n)$ as the update equation (4.119), so the step is computed by a **line search** that minimizes $\mathcal{E}_{\text{av}}(\mathbf{w}+\eta\mathbf{s})$ with respect to $\eta$, for fixed $\mathbf{w}$ and $\mathbf{s}$. As $\eta$ varies, the argument $\mathbf{w}+\eta\mathbf{s}$ traces a line in the $W$-dimensional vector space of $\mathbf{w}$ — hence the name.

![Figure 4.21 — Illustration of the line search](images/fig-4-21.png)

*Figure 4.21 — Illustration of the line search.*

![Figure 4.22 — Inverse parabolic interpolation](images/fig-4-22.png)

*Figure 4.22 — Inverse parabolic interpolation.*

A *line-search algorithm* iteratively generates estimates $\{\eta(n)\}$ for each iteration of the conjugate-gradient algorithm and terminates when a satisfactory solution is found. It has two phases (Fletcher, 1987): a **bracketing phase**, which searches for a *bracket* — a nontrivial interval known to contain a minimum — and a **sectioning phase**, in which the bracket is divided, producing a sequence of brackets of progressively shorter length.

Let $\mathcal{E}_{\text{av}}(\eta)$ denote the cost of the multilayer perceptron expressed as a function of $\eta$. It is assumed strictly **unimodal** (a single minimum in the neighborhood of the current point $\mathbf{w}(n)$) and twice continuously differentiable. The search begins by finding three points $\eta_1,\eta_2,\eta_3$ satisfying the condition illustrated in Fig. 4.21:

$$\mathcal{E}_{\text{av}}(\eta_1)\ge\mathcal{E}_{\text{av}}(\eta_3)\ge\mathcal{E}_{\text{av}}(\eta_2)\qquad\text{for }\eta_1<\eta_2<\eta_3 \tag{4.131}$$

Because $\mathcal{E}_{\text{av}}(\eta)$ is continuous, this condition ensures that the bracket $[\eta_1,\eta_3]$ contains a minimum. Since the function is smooth, it may be regarded as **parabolic** in the immediate neighborhood of that minimum, so **inverse parabolic interpolation** can perform the sectioning (Press et al., 1988): a parabola is fitted through $\eta_1,\eta_2,\eta_3$, and its minimum is denoted $\eta_4$. In the case of Fig. 4.22, $\mathcal{E}_{\text{av}}(\eta_4)<\mathcal{E}_{\text{av}}(\eta_1)$ and $\mathcal{E}_{\text{av}}(\eta_4)<\mathcal{E}_{\text{av}}(\eta_2)$, so $\eta_3$ is replaced by $\eta_4$ and $[\eta_1,\eta_4]$ becomes the new bracket. A new parabola is fitted through $\eta_1,\eta_2,\eta_4$, and the bracketing-followed-by-sectioning cycle repeats until a point close enough to the minimum is found.

**Brent's method** is a highly refined version of this three-point curve-fitting procedure. At any stage it tracks six points on $\mathcal{E}_{\text{av}}(\eta)$, not necessarily all distinct; parabolic interpolation is attempted through three of them, and acceptance requires criteria involving the remaining three. The result is a robust line-search algorithm.

### Summary of the Nonlinear Conjugate-Gradient Algorithm

With the line search in place, the nonlinear (nonquadratic) conjugate-gradient algorithm for supervised training can be stated in full. Table 4.3 gives Haykin's summary.

**Table 4.3 — Summary of the Nonlinear Conjugate-Gradient Algorithm for the Supervised Training of a Multilayer Perceptron** *(Haykin, p. 195)*

| Phase | Operation |
|---|---|
| Initialization | Unless prior knowledge on $\mathbf{w}$ is available, choose $\mathbf{w}(0)$ by a procedure similar to that described for the back-propagation algorithm. |
| 1 | For $\mathbf{w}(0)$, use back propagation to compute the gradient vector $\mathbf{g}(0)$. |
| 2 | Set $\mathbf{s}(0)=\mathbf{r}(0)=-\mathbf{g}(0)$. |
| 3 | At time-step $n$, use a line search to find $\eta(n)$ that minimizes $\mathcal{E}_{\text{av}}(\eta)$ sufficiently, where $\mathcal{E}_{\text{av}}$ is expressed as a function of $\eta$ for fixed $\mathbf{w}$ and $\mathbf{s}$. |
| 4 | Test whether the Euclidean norm of the residual $\mathbf{r}(n)$ has fallen below a specified value, that is, a small fraction of the initial value $\lVert\mathbf{r}(0)\rVert$. |
| 5 | Update the weight vector: $\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\mathbf{s}(n)$. |
| 6 | For $\mathbf{w}(n+1)$, use back propagation to compute the updated gradient vector $\mathbf{g}(n+1)$. |
| 7 | Set $\mathbf{r}(n+1)=-\mathbf{g}(n+1)$. |
| 8 | Use the Polak–Ribière method to calculate $\beta(n+1)=\max\left\{\dfrac{\mathbf{r}^T(n+1)(\mathbf{r}(n+1)-\mathbf{r}(n))}{\mathbf{r}^T(n)\mathbf{r}(n)},\,0\right\}$. |
| 9 | Update the direction vector: $\mathbf{s}(n+1)=\mathbf{r}(n+1)+\beta(n+1)\mathbf{s}(n)$. |
| 10 | Set $n=n+1$, and go back to step 3. |
| Stopping criterion | Terminate the algorithm when $\lVert\mathbf{r}(n)\rVert\le\varepsilon\lVert\mathbf{r}(0)\rVert$, where $\varepsilon$ is a prescribed small number. |

The residual is initialized to the negative gradient, so the first search direction is steepest descent; each later direction adds a scaled copy of the previous direction, which is what makes successive directions conjugate rather than merely orthogonal. Step 8 clamps the Polak–Ribière coefficient at zero, so the algorithm restarts whenever the computed coefficient would be negative. The line search in step 3 is the only place where the cost function itself is evaluated.

### Quasi-Newton Methods

Quasi-Newton methods are gradient methods of the form

$$\mathbf{w}(n+1)=\mathbf{w}(n)+\eta(n)\mathbf{s}(n) \tag{4.132}$$

where the direction vector is defined in terms of the gradient by

$$\mathbf{s}(n)=-\mathbf{S}(n)\mathbf{g}(n) \tag{4.133}$$

The matrix $\mathbf{S}(n)$ is **positive definite** and is adjusted from one iteration to the next so that $\mathbf{s}(n)$ approximates the **Newton direction**, namely $-(\partial^2\mathcal{E}_{\text{av}}/\partial\mathbf{w}^2)^{-1}(\partial\mathcal{E}_{\text{av}}/\partial\mathbf{w})$. Quasi-Newton methods use second-order (curvature) information without ever requiring the Hessian itself. They extract that information from two successive iterates $\mathbf{w}(n)$ and $\mathbf{w}(n+1)$ together with the corresponding gradients $\mathbf{g}(n)$ and $\mathbf{g}(n+1)$. Let

$$\mathbf{q}(n)=\mathbf{g}(n+1)-\mathbf{g}(n) \tag{4.134}$$

and

$$\Delta\mathbf{w}(n)=\mathbf{w}(n+1)-\mathbf{w}(n) \tag{4.135}$$

Curvature information is then obtained from the approximate formula

$$\mathbf{q}(n)\simeq\left(\frac{\partial}{\partial\mathbf{w}}\mathbf{g}(n)\right)\Delta\mathbf{w}(n) \tag{4.136}$$

In particular, given $W$ linearly independent weight increments $\Delta\mathbf{w}(0),\Delta\mathbf{w}(1),\dots,\Delta\mathbf{w}(W-1)$ and the respective gradient increments $\mathbf{q}(0),\mathbf{q}(1),\dots,\mathbf{q}(W-1)$, the Hessian may be approximated as

$$\mathbf{H}\simeq\left[\mathbf{q}(0),\mathbf{q}(1),\dots,\mathbf{q}(W-1)\right]\left[\Delta\mathbf{w}(0),\Delta\mathbf{w}(1),\dots,\Delta\mathbf{w}(W-1)\right]^{-1} \tag{4.137}$$

and the inverse Hessian as

$$\mathbf{H}^{-1}\simeq\left[\Delta\mathbf{w}(0),\Delta\mathbf{w}(1),\dots,\Delta\mathbf{w}(W-1)\right]\left[\mathbf{q}(0),\mathbf{q}(1),\dots,\mathbf{q}(W-1)\right]^{-1} \tag{4.138}$$

When the cost function $\mathcal{E}_{\text{av}}(\mathbf{w})$ is quadratic, Eqs. (4.137) and (4.138) are exact. In the most popular class of quasi-Newton methods, the updated matrix $\mathbf{S}(n+1)$ is obtained from $\mathbf{S}(n)$, $\Delta\mathbf{w}(n)$, and $\mathbf{q}(n)$ by the recursion (Fletcher, 1987; Bertsekas, 1995)

$$\begin{aligned}
\mathbf{S}(n+1)={}&\mathbf{S}(n)+\frac{\Delta\mathbf{w}(n)\Delta\mathbf{w}^T(n)}{\mathbf{q}^T(n)\mathbf{q}(n)}-\frac{\mathbf{S}(n)\mathbf{q}(n)\mathbf{q}^T(n)\mathbf{S}(n)}{\mathbf{q}^T(n)\mathbf{S}(n)\mathbf{q}(n)}\\
&+\xi(n)\left[\mathbf{q}^T(n)\mathbf{S}(n)\mathbf{q}(n)\right]\left[\mathbf{v}(n)\mathbf{v}^T(n)\right]
\end{aligned} \tag{4.139}$$

where

$$\mathbf{v}(n)=\frac{\Delta\mathbf{w}(n)}{\Delta\mathbf{w}^T(n)\Delta\mathbf{w}(n)}-\frac{\mathbf{S}(n)\mathbf{q}(n)}{\mathbf{q}^T(n)\mathbf{S}(n)\mathbf{q}(n)} \tag{4.140}$$

and

$$0\le\xi(n)\le 1\qquad\text{for all }n \tag{4.141}$$

The algorithm is initiated with some arbitrary positive-definite matrix $\mathbf{S}(0)$. The particular member of the quasi-Newton family is fixed by how the scalar $\xi(n)$ is defined:

1. $\xi(n)=0$ for all $n$ gives the **Davidon–Fletcher–Powell (DFP)** algorithm, historically the first quasi-Newton method.
2. $\xi(n)=1$ for all $n$ gives the **Broyden–Fletcher–Goldfarb–Shanno (BFGS)** algorithm, considered the best form of quasi-Newton method currently known.

### Comparison of Quasi-Newton Methods with Conjugate-Gradient Methods

For nonquadratic optimization problems (Bertsekas, 1995):

- Both families avoid the Hessian, but quasi-Newton methods go one step further and generate an **approximation to the inverse Hessian**. When the line search is accurate and the operating point is close to a local minimum with a positive-definite Hessian, a quasi-Newton method tends to approximate Newton's method and therefore converges faster than the conjugate-gradient method.
- Quasi-Newton methods are **less sensitive to the accuracy of the line search** than the conjugate-gradient method.
- Quasi-Newton methods must **store the matrix $\mathbf{S}(n)$** and bear the matrix–vector multiplication overhead of computing $\mathbf{s}(n)$. Their complexity is $O(W^2)$, against $O(W)$ for conjugate gradients.

Because of the last point, quasi-Newton methods are restricted in practice to the design of **small-scale** neural networks.

### Levenberg–Marquardt Method

The Levenberg–Marquardt method (Levenberg, 1994; Marquardt, 1963) is a compromise between two extremes: **Newton's method**, which converges rapidly near a local or global minimum but may diverge, and **gradient descent**, which is assured of convergence with a proper step size but converges slowly.

Consider the optimization of a second-order function $F(\mathbf{w})$, with gradient $\mathbf{g}$ and Hessian $\mathbf{H}$. The optimum adjustment applied to $\mathbf{w}$ is

$$\Delta\mathbf{w}=\left[\mathbf{H}+\lambda\mathbf{I}\right]^{-1}\mathbf{g} \tag{4.142}$$

where $\mathbf{I}$ is the identity matrix of the same dimensions as $\mathbf{H}$, and $\lambda$ is a **regularizing**, or **loading**, parameter that forces the sum matrix $\mathbf{H}+\lambda\mathbf{I}$ to be positive definite and safely well conditioned throughout the computation. Equation (4.142) is a minor modification of Newton's formula, Eq. (4.115).

Now consider a multilayer perceptron with a single output neuron, trained by minimizing

$$\mathcal{E}_{\text{av}}(\mathbf{w})=\frac{1}{2N}\sum_{i=1}^{N}\left[d(i)-F(\mathbf{x}(i);\mathbf{w})\right]^2 \tag{4.143}$$

where $\{\mathbf{x}(i),d(i)\}_{i=1}^{N}$ is the training sample and $F(\mathbf{x}(i);\mathbf{w})$ is the approximating function realized by the network, its weights arranged in some orderly manner into $\mathbf{w}$. The gradient and Hessian of the cost are

$$\begin{aligned}
\mathbf{g}(\mathbf{w})&=\frac{\partial\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}}\\
&=-\frac{1}{N}\sum_{i=1}^{N}\left[d(i)-F(\mathbf{x}(i);\mathbf{w})\right]\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}
\end{aligned} \tag{4.144}$$

and

$$\begin{aligned}
\mathbf{H}(\mathbf{w})&=\frac{\partial^2\mathcal{E}_{\text{av}}(\mathbf{w})}{\partial\mathbf{w}^2}\\
&=\frac{1}{N}\sum_{i=1}^{N}\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]^T\\
&\qquad-\frac{1}{N}\sum_{i=1}^{N}\left[d(i)-F(\mathbf{x}(i);\mathbf{w})\right]\frac{\partial^2 F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}^2}
\end{aligned} \tag{4.145}$$

Substituting Eqs. (4.144) and (4.145) into Eq. (4.142) gives the adjustment for each iteration of the Levenberg–Marquardt algorithm. In practice, however, Eq. (4.145) can be computationally demanding when the weight vector is high-dimensional, because of the complexity of $\mathbf{H}(\mathbf{w})$. The recommended procedure is to **ignore the second term** on the right-hand side of Eq. (4.145), approximating the Hessian by

$$\mathbf{H}(\mathbf{w})\simeq\frac{1}{N}\sum_{i=1}^{N}\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]\left[\frac{\partial F(\mathbf{x}(i);\mathbf{w})}{\partial\mathbf{w}}\right]^T \tag{4.146}$$

This is the **outer-product approximation** of the Hessian: the outer product of the partial derivative with itself, averaged over the training sample. It is justified when the algorithm operates in the neighborhood of a local or global minimum. With Eqs. (4.144) and (4.146), the approximate Levenberg–Marquardt algorithm is a **first-order** method of optimization well suited to nonlinear least-squares problems; because both equations average over the training sample, the algorithm is of **batch** form.

The parameter $\lambda$ controls the character of the algorithm. If $\lambda=0$, Eq. (4.142) reduces to Newton's method. If $\lambda$ is large enough that $\lambda\mathbf{I}$ overpowers $\mathbf{H}$, the algorithm functions effectively as gradient descent. Hence at each iteration $\lambda$ should be just large enough to keep $\mathbf{H}+\lambda\mathbf{I}$ positive definite. The **Marquardt recipe** (Press et al., 1988) is:

1. Compute $\mathcal{E}_{\text{av}}(\mathbf{w})$ at iteration $n-1$.
2. Choose a modest value for $\lambda$, say $\lambda=10^{-3}$.
3. Solve Eq. (4.142) for the adjustment at iteration $n$, and evaluate $\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w})$.
4. If $\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w})\ge\mathcal{E}_{\text{av}}(\mathbf{w})$, increase $\lambda$ by a factor of 10 (or another substantial factor) and go back to step 3.
5. If, on the other hand, $\mathcal{E}_{\text{av}}(\mathbf{w}+\Delta\mathbf{w})<\mathcal{E}_{\text{av}}(\mathbf{w})$, decrease $\lambda$ by a factor of 10, update the trial solution $\mathbf{w}\rightarrow\mathbf{w}+\Delta\mathbf{w}$, and go back to step 3.

A stopping rule is also needed. Press et al. point out that an adjustment of $\mathbf{w}$ that changes $\mathcal{E}_{\text{av}}(\mathbf{w})$ by an incrementally small amount is *never statistically meaningful*, and this observation can serve as the basis of the rule. Finally, the partial derivative $\partial F(\mathbf{x};\mathbf{w})/\partial\mathbf{w}$ required at every iteration is computed by back-propagation in the manner of Section 4.8.

### Second-Order Stochastic Gradient Descent for On-line Learning

The methods above are batch methods. For on-line learning, Haykin turns to second-order stochastic gradient descent. The two families are entirely different in procedure, but they share one purpose:

> [!note] Purpose of second-order on-line learning
> The second-order information contained in the Hessian (curvature) of the cost function is used to improve the performance of supervised-learning algorithms.

A simple way to expand the optimally annealed on-line algorithm of Section 4.10 is to replace the learning-rate parameter $\eta(n)$ in Eq. (4.60) by the scaled inverse of the Hessian:

$$\hat{\mathbf{w}}(n+1)=\hat{\mathbf{w}}(n)-\frac{1}{n}\mathbf{H}^{-1}\mathbf{g}\big(\mathbf{x}(n+1),\mathbf{d}(n+1);\hat{\mathbf{w}}(n)\big) \tag{4.147}$$

Reading Eq. (4.147) left to right: the updated estimate equals the old estimate minus an annealed inverse of the Hessian $\mathbf{H}$, namely $(1/n)\mathbf{H}^{-1}$, multiplied by the gradient vector $\mathbf{g}$. The factor $1/n$ anneals the step so that convergence is accelerated in an optimally annealed fashion. The Hessian is assumed known a priori, so that $\mathbf{H}^{-1}$ can be precomputed.

There is "no such thing as a free lunch" (Bottou, 2007), and the price of the acceleration is threefold:

1. The computation cost per iteration rises from $O(W)$ for the stochastic gradient descent of Eq. (4.60) to $O(W^2)$, where $W$ is the dimension of the weight vector.
2. For each training example $(\mathbf{x},\mathbf{d})$, the algorithm must multiply the $W\times 1$ gradient vector $\mathbf{g}$ by the $W\times W$ inverse matrix $\mathbf{H}^{-1}$ and store the product.
3. In a general context, sparsity in the training sample would naturally be exploited, but the Hessian $\mathbf{H}$ is typically a full matrix and therefore not sparse, which rules out exploiting training-sample sparsity.

To overcome these limitations, three approximation procedures are available.

**(i) Diagonal approximation** (Becker and LeCun, 1989). Only the diagonal elements of the Hessian are retained, so $\mathbf{H}^{-1}$ is likewise diagonal. The product $\mathbf{H}^{-1}\mathbf{g}$ then consists of terms of the form $h_{ii}^{-1}g_i$, where $h_{ii}$ is the $i$th diagonal element of $\mathbf{H}$ and $g_i$ the corresponding element of $\mathbf{g}$, for $i=1,2,\dots,W$. With $\mathbf{g}$ linear in the weights, the complexity of the approximated second-order on-line algorithm is $O(W)$.

**(ii) Low-rank approximation** (LeCun et al., 1998). The rank of a matrix is the number of algebraically independent columns. Given $\mathbf{H}$, the **singular value decomposition (SVD)** provides a low-rank approximation. Let the rank of $\mathbf{H}$ be $p$ and let $\mathbf{H}_r$ denote a rank-$r$ approximation, with $r<p$. The squared error between the Hessian and its approximation is measured by the Frobenius norm:

$$e^2=\operatorname{tr}\left[(\mathbf{H}-\mathbf{H}_r)^T(\mathbf{H}-\mathbf{H}_r)\right] \tag{4.148}$$

where $\operatorname{tr}[\cdot]$ is the trace, that is, the sum of the diagonal components of the square matrix in brackets. Applying the SVD to $\mathbf{H}$ and $\mathbf{H}_r$,

$$\mathbf{H}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{U}^T \tag{4.149}$$

and

$$\mathbf{H}_r=\mathbf{V}\boldsymbol{\Sigma}_r\mathbf{U}^T \tag{4.150}$$

where the orthogonal matrices $\mathbf{U}$ and $\mathbf{V}$ define the common right and left singular vectors, respectively, and the rectangular matrix

$$\boldsymbol{\Sigma}_r=\operatorname{diag}\left[\lambda_1,\lambda_2,\dots,\lambda_r,0,\dots,0\right] \tag{4.151}$$

defines the singular values of the low-rank approximation $\mathbf{H}_r$. The new square matrix

$$\mathbf{H}_r=\mathbf{U}\boldsymbol{\Sigma}_r\mathbf{V}^T \tag{4.152}$$

provides the least-squares, rank-$r$ approximation to the Hessian (Scharf, 1991). Using $\mathbf{H}_r$ in place of $\mathbf{H}$ in the on-line algorithm of Eq. (4.147) reduces the computational complexity to somewhere between $O(W)$ and $O(W^2)$.

**(iii) BFGS approximation** (Schraudolph et al., 2007). As noted earlier, BFGS is considered the best form of quasi-Newton method. Schraudolph et al. modify the full and limited-memory versions of BFGS so that it becomes usable for the stochastic approximation of gradients, yielding a fast, scalable, stochastic quasi-Newton procedure for on-line convex optimization. Yu et al. (2008) extend the BFGS method and its limited-memory variant to non-smooth convex objective functions.

*(Haykin, pp. 186–201)*

---

## 4.17 Convolutional Networks

Up to this point the chapter has been concerned with the *algorithmic* design of multilayer perceptrons. Here the focus shifts to their **structural layout** — specifically to a special class of multilayer perceptrons known collectively as **convolutional networks**, which are well suited to pattern classification. The motivation is neurobiological, going back to Hubel and Wiesel's (1962, 1977) work on locally sensitive and orientation-selective neurons in the visual cortex of a cat.

A convolutional network is a multilayer perceptron designed specifically to recognize two-dimensional shapes with a high degree of **invariance to translation, scaling, skewing, and other forms of distortion**. This difficult task is learned in a supervised manner by a network whose structure imposes three forms of constraint (LeCun and Bengio, 2003):

1. **Feature extraction.** Each neuron takes its synaptic inputs from a local **receptive field** in the previous layer, forcing it to extract local features. Once a feature has been extracted, its exact location becomes less important, provided its position relative to other features is approximately preserved.
2. **Feature mapping.** Each computational layer is composed of multiple **feature maps**, each a plane within which the individual neurons are constrained to share the same set of synaptic weights. This has two beneficial effects: **shift invariance**, forced into the operation of a feature map by convolution with a small kernel followed by a sigmoid function; and a **reduction in the number of free parameters**, achieved through **weight sharing**.
3. **Subsampling.** Each convolutional layer is followed by a computational layer that performs local averaging and subsampling, reducing the resolution of the feature map. This reduces the sensitivity of the feature map's output to shifts and other distortions.

All weights in all layers are learned through training, and the network learns to extract its own features automatically.

![Figure 4.23 — Convolutional network for image processing such as handwriting recognition](images/fig-4-23.png)

*Figure 4.23 — Convolutional network for image processing such as handwriting recognition.*

Figure 4.23 shows the layout: an input layer, four hidden layers, and an output layer, designed for image processing such as recognition of handwritten characters. The input layer has $28\times 28$ sensory nodes and receives images of characters that have been approximately centered and normalized in size. Thereafter the layers alternate between convolution and subsampling:

1. **First hidden layer — convolution.** Four feature maps, each of $24\times 24$ neurons, each neuron with a $5\times 5$ receptive field.
2. **Second hidden layer — subsampling and local averaging.** Four feature maps, each now $12\times 12$ neurons. Each neuron has a $2\times 2$ receptive field, a trainable coefficient, a trainable bias, and a sigmoid activation. Coefficient and bias control the operating point; if the coefficient is small, the neuron operates in a quasilinear mode.
3. **Third hidden layer — second convolution.** Twelve feature maps of $8\times 8$ neurons. A neuron here may take synaptic connections from several feature maps of the previous hidden layer; otherwise it works like the first convolutional layer.
4. **Fourth hidden layer — second subsampling.** Twelve feature maps, each of $4\times 4$ neurons, otherwise like the first subsampling layer.
5. **Output layer — final convolution.** Twenty-six neurons, one for each possible character, each with a $4\times 4$ receptive field.

Alternating convolution and subsampling produces a **"bipyramidal" effect**: at every convolutional or subsampling layer the number of feature maps increases while the spatial resolution decreases, relative to the preceding layer. The pairing of convolution with subsampling is inspired by "simple" cells followed by "complex" cells, first described by Hubel and Wiesel (1962).

The network contains approximately **100,000 synaptic connections but only about 2,600 free parameters**. The dramatic reduction comes from weight sharing. The capacity of the learning machine is thereby reduced, which in turn improves its **generalization** ability — and the adjustments to the free parameters are still made by the stochastic mode of back-propagation learning. Weight sharing also makes the network implementable in **parallel form**, another advantage over a fully connected multilayer perceptron.

The lesson is twofold. First, a multilayer perceptron of manageable size can learn a complex, high-dimensional, nonlinear mapping if its design is constrained by prior knowledge about the task. Second, the synaptic weights and bias levels can be learned by cycling the simple back-propagation algorithm through the training sample.

*(Haykin, pp. 202–203)*

---

## 4.18 Nonlinear Filtering

The prototypical use of a static neural network such as the multilayer perceptron is **structural pattern recognition**, and much of Chapter 4 is devoted to it. In **temporal pattern recognition**, or **nonlinear filtering**, the requirement is different: the network must process patterns that evolve over time, so the response at a particular instant depends not only on the present value of the input signal but also on past values. Time is an ordered quantity, and that ordering is an essential ingredient of the learning problem. *(Haykin, p. 203)*

For a network to be dynamic, it must be given **short-term memory** in one form or another. A simple way to achieve this is through **time delays**, implemented either at the synaptic level inside the network or externally at its input layer. The use of delays is neurobiologically motivated as well: signal delays are omnipresent in the brain and play an important role in neurobiological information processing. Time may therefore be built into a network in two basic ways:

- **Implicit representation.** Time is represented only through its effect on signal processing. In a digital implementation the input signal is uniformly sampled, and the sequence of synaptic weights of each input-layer neuron is convolved with a different sequence of input samples. The temporal structure of the input is thus embedded in the spatial structure of the network.
- **Explicit representation.** Time is given its own representation inside the network. The echolocation system of a bat is the example: it emits a short frequency-modulated signal, and a neuron with a delay line matched to the echo delay responds, thereby providing an estimate of the range to the target.

This section is concerned with the **implicit** representation, in which a static network is given dynamic properties by external means. Figure 4.24 shows the resulting nonlinear filter as a cascade of two subsystems: a short-term memory and a static neural network. The arrangement gives a clean separation of roles — the static network accounts for the nonlinearity, and the memory accounts for time. If the multilayer perceptron has an input layer of size $m$, the memory is a single-input, multiple-output (SIMO) structure that supplies $m$ differently delayed versions of the input signal. *(Haykin, pp. 203–204)*

![Figure 4.24 — Nonlinear filter built on a static neural network](images/fig-4-24.png)

*Figure 4.24 — Nonlinear filter built on a static neural network.*

### Short-Term Memory Structures

Figure 4.25 shows a discrete-time memory made of $p$ identical sections connected in cascade, each characterized by an impulse response $h(n)$. The number $p$ is the **order of the memory**. The memory provides $p+1$ output terminals, or taps, counting the direct connection from input to output, so the input-layer size of the static network is

$$m=p+1$$

Each delay section is **causal**, meaning $h(n)=0$ for $n<0$, and **normalized**, meaning $\sum_{n=0}^{\infty}|h(n)|=1$. For these reasons $h(n)$ is called the **generating kernel** of the memory. *(Haykin, pp. 204–205)*

![Figure 4.25 — Generalized tapped-delay-line memory of order p](images/fig-4-25.png)

*Figure 4.25 — Generalized tapped-delay-line memory of order p.*

Two attributes measure a memory structure. The **memory depth** $D$ is the first time moment of the overall impulse response $h_{\text{overall}}(n)$, obtained by convolving $h(n)$ with itself $p$ times:

$$D=\sum_{n=0}^{\infty}n\,h_{\text{overall}}(n) \tag{4.153}$$

A low-depth memory holds information for a relatively short interval, whereas a high-depth memory holds it much farther into the past. The **memory resolution** $R$ is the number of taps per unit time. A high-resolution memory preserves fine detail of the input sequence; a low-resolution memory preserves only coarse detail. For fixed order $p$, the product $DR$ is a constant equal to $p$. Different generating kernels therefore trade depth against resolution in different ways. *(Haykin, pp. 205–206)*

The **tapped-delay-line memory** uses the unit impulse as its generating kernel:

$$h(n)=\delta(n)=\begin{cases}1, & n=0\\ 0, & n\neq 0\end{cases} \tag{4.154}$$

Its overall impulse response is therefore

$$h_{\text{overall}}(n)=\delta(n-p)=\begin{cases}1, & n=p\\ 0, & n\neq p\end{cases} \tag{4.155}$$

Substituting Eq. (4.155) into Eq. (4.153) gives $D=p$, which is intuitively satisfying. Since there is only one tap per time unit, $R=1$, and the depth–resolution product is again $p$.

The **gamma memory** uses a different generating kernel:

$$h(n)=\mu(1-\mu)^{n-1},\qquad n\ge 1 \tag{4.156}$$

where $\mu$ is an adjustable parameter. For $h(n)$ to be convergent — that is, for the short-term memory to be stable — we require $0<\mu<2$. The overall impulse response is

$$h_{\text{overall}}(n)=\binom{n-1}{p-1}\mu^{p}(1-\mu)^{n-p},\qquad n\ge p \tag{4.157}$$

where $\binom{\cdot}{\cdot}$ is a binomial coefficient. As a function of $p$, this response is a discrete version of the integrand of the gamma function, hence the name. Figure 4.26 plots the normalized response for $p=1,2,3,4$ and $\mu=0.7$; the time axis is scaled by $\mu$, which places the peak at $n=p-1$. The depth of the gamma memory is $D=p/\mu$ and its resolution is $R=\mu$, so the product is once more $p$. Choosing $\mu<1$ therefore improves depth at the expense of resolution. In the special case $\mu=1$, the gamma memory reduces to an ordinary tapped-delay line. *(Haykin, p. 206)*

![Figure 4.26 — Family of impulse responses of the gamma memory for order p = 1, 2, 3, 4 and μ = 0.7](images/fig-4-26.png)

*Figure 4.26 — Family of impulse responses of the gamma memory for order p = 1, 2, 3, 4 and μ = 0.7.*

### Universal Myopic Mapping Theorem

The nonlinear filter of Fig. 4.24 can be generalized to the structure of Fig. 4.27. A bank of linear filters $\{h_j\}_{j=1}^{L}$ performs multiple convolutions in the time domain, and its outputs feed a static, memoryless nonlinear network $\mathcal{N}$ such as a multilayer perceptron. The resulting structure is a **universal dynamic mapper**. Sandberg and Xu showed that any shift-invariant **myopic** map can be uniformly approximated arbitrarily well by such a structure under mild conditions. A map is myopic when it has "uniformly fading memory"; it is assumed causal, so an output is produced at time $n\ge 0$ only when the input is applied at time $n=0$. Shift invariance means that if an input $x(n)$ produces output $y(n)$, then the shifted input $x(n-n_0)$ produces $y(n-n_0)$ for integer $n_0$. For a single-variable, shift-invariant, causal, uniformly fading-memory map, a gamma memory followed by a static neural network can approximate the map uniformly and arbitrarily well. *(Haykin, pp. 206–207)*

![Figure 4.27 — Generic structure for universal myopic mapping theorem](images/fig-4-27.png)

*Figure 4.27 — Generic structure for universal myopic mapping theorem.*

> [!important] Universal myopic mapping theorem
> Any shift-invariant myopic dynamic map can be uniformly approximated arbitrarily well by a structure consisting of two functional blocks: a bank of linear filters feeding a static neural network.

A multilayer perceptron may serve as the static network, and the theorem also holds when the input and output are functions of a finite number of variables, as in image processing. *(Haykin, p. 207)*

### Practical Implications of the Theorem

The theorem has several important consequences. First, it provides the justification for **NETtalk**, the first demonstration of a massively parallel distributed network that converts English text to phonemes. NETtalk is a multilayer perceptron with 203 source nodes, 80 hidden neurons, and 26 output neurons, all using logistic sigmoids, and with 18,629 synaptic weights including a variable threshold for each neuron. Its input layer has seven groups of nodes, one per letter of a seven-letter window. At each step the network is trained to produce the phoneme associated with the center letter, while the other six letters supply context; the text is stepped through the window letter by letter, and the weights are adjusted after each word according to how closely the computed pronunciation matches the correct one. *(Haykin, pp. 207–208)*

![Figure 4.28 — Schematic diagram of the NETtalk network architecture](images/fig-4-28.png)

*Figure 4.28 — Schematic diagram of the NETtalk network architecture.*

NETtalk's performance showed several similarities to human performance: training followed a power law; the more words it learned, the better it generalized to new words; performance degraded very slowly when synapses were purposely damaged; and relearning after damage was much faster than the original learning. Haykin describes it as a brilliant illustration in miniature of many aspects of learning — starting with considerable "innate" knowledge of its input patterns and gradually acquiring competence through practice. *(Haykin, pp. 208–209)*

Second, the theorem supplies a framework for designing more elaborate nonlinear-system models. The multiple convolutions at the front end may be implemented with finite-duration impulse response (FIR) or infinite-duration impulse response (IIR) filters. Most importantly, the structure is inherently stable provided the linear filters are stable, so short-term memory and memoryless nonlinearity are handled by separate blocks with clear roles.

Third, for a stationary time series $x(1),x(2),\dots,x(n)$, the structure can be used to build a predictive model of the underlying nonlinear physical law by setting $y(n)=x(n+1)$, no matter how complex that law is. The future sample $x(n+1)$ plays the role of the desired response. When a multilayer perceptron is the static network, the output neuron should be linear so that no amplitude limitation is placed on the dynamic range of the predictor. *(Haykin, p. 209)*

---

## 4.19 Small-Scale Versus Large-Scale Learning Problems

Earlier parts of the book refer repeatedly to small-scale and large-scale learning problems without defining them rigorously. This section sharpens the statistical and computational issues that distinguish the two. The discussion begins with **structural risk minimization (SRM)**, which is entirely statistical and is adequate for small-scale problems, and then broadens to the computational issues that dominate large-scale problems. *(Haykin, p. 209)*

### Structural Risk Minimization

The feasibility of supervised learning rests on a key question: does a training sample of $N$ independent and identically distributed examples contain enough information to construct a learning machine with good generalization performance? The answer lies in Vapnik's method of structural risk minimization.

Let the natural source or environment that generates the training sample be represented by the nonlinear regression model

$$d=f(\mathbf{x})+\varepsilon \tag{4.158}$$

where $\mathbf{x}$ is the regressor, $d$ is the response, and $\varepsilon$ is the explanational (modeling) error. The function $f$ is unknown, and the objective is to estimate it. The **expected risk**, i.e. the ensemble-averaged cost function, is defined as

$$J_{\text{actual}}(f)=\mathbb{E}_{\mathbf{x},d}\left[\frac{1}{2}\bigl(d-f(\mathbf{x})\bigr)^{2}\right] \tag{4.159}$$

where the expectation is taken jointly with respect to the regressor–response pair $(\mathbf{x},d)$. The **conditional mean estimator**

$$\hat{f}^{*}=\mathbb{E}[d\,|\,\mathbf{x}] \tag{4.160}$$

is the minimizer of $J_{\text{actual}}(f)$. Correspondingly, $J_{\text{actual}}(\hat{f}^{*})$ is the minimum value of the cost function in Eq. (4.159); it is the **absolute optimum** that can be achieved. *(Haykin, p. 210)*

Determining $\hat{f}^{*}$ requires knowledge of the joint probability distribution of $\mathbf{x}$ and $d$, which is usually unavailable. Machine learning circumvents this difficulty by choosing a parameterized approximating function. Let $F(\mathbf{x};\mathbf{w})$ denote the input–output relation of a multilayer perceptron with weight vector $\mathbf{w}$. The **first approximation** is to set

$$f(\mathbf{x})=F(\mathbf{x};\mathbf{w}) \tag{4.161}$$

and the model's cost function becomes

$$J(\mathbf{w})=\mathbb{E}_{\mathbf{x},d}\left[\frac{1}{2}\bigl(d-F(\mathbf{x};\mathbf{w})\bigr)^{2}\right] \tag{4.162}$$

with the expectation again taken jointly over $(\mathbf{x},d)$. Imposing Eq. (4.161) restricts the choice of approximating function. Let

$$\hat{\mathbf{w}}^{*}=\arg\min_{\mathbf{w}}J(\mathbf{w}) \tag{4.163}$$

be the minimizer of $J(\mathbf{w})$. Even if this minimizer can be found, the resulting cost $J(\hat{\mathbf{w}}^{*})$ is likely to be worse than the absolute optimum $J_{\text{actual}}(\hat{f}^{*})$. We cannot do better than the absolute optimum, so

$$J(\hat{\mathbf{w}}^{*})>J_{\text{actual}}(\hat{f}^{*}) \tag{4.164}$$

*(Haykin, p. 210)*

A second approximation is needed because the joint distribution is still unknown. Replace the expected risk by the **empirical risk**, or time-averaged energy function,

$$\mathcal{E}_{\text{av}}(N;\mathbf{w})=\frac{1}{2N}\sum_{n=1}^{N}\bigl(d(n)-F(\mathbf{x}(n);\mathbf{w})\bigr)^{2} \tag{4.165}$$

whose minimizer is

$$\hat{\mathbf{w}}_N=\arg\min_{\mathbf{w}}\mathcal{E}_{\text{av}}(N;\mathbf{w}) \tag{4.166}$$

The minimized empirical cost $J(\hat{\mathbf{w}}_N)$ cannot be smaller than $J(\hat{\mathbf{w}}^{*})$. Indeed, it is highly likely that

$$J(\hat{\mathbf{w}}_N)>J(\hat{\mathbf{w}}^{*})>J_{\text{actual}}(\hat{f}^{*}) \tag{4.167}$$

*(Haykin, p. 211)*

Why, then, should we compute the minimum $\hat{\mathbf{w}}_N$ exactly? To answer, consider what happens when the hidden layer is enlarged. The multilayer perceptron is a universal approximator, so $F(\mathbf{x};\mathbf{w})$ can approximate $f(\mathbf{x})$ arbitrarily well if the hidden layer is large enough; in turn, $J(\hat{\mathbf{w}}^{*})$ moves closer to $J_{\text{actual}}(\hat{f}^{*})$. But enlarging the hidden layer can compromise generalization. In particular, the error $J(\hat{\mathbf{w}}^{*})-J_{\text{actual}}(\hat{f}^{*})$ can increase unless the training-sample size $N$ is increased correspondingly. This is the essence of Vapnik's **structural risk minimization** and its **approximation–estimation trade-off**.

Let the **excess error** be $J(\hat{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})$. It decomposes into two terms:

$$\underbrace{J(\hat{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})}_{\text{excess error}}
=\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^{*})}_{\text{estimation error}}
+\underbrace{J(\hat{\mathbf{w}}^{*})-J_{\text{actual}}(\hat{f}^{*})}_{\text{approximation error}} \tag{4.168}$$

The **estimation error** measures how much performance is lost by using a training sample of prescribed size $N$; because $\hat{\mathbf{w}}_N$ depends on the sample, this error is relevant to the assessment of network training. The **approximation error** measures how much performance is lost by choosing the model $F(\mathbf{x};\mathbf{w})$; because $\hat{f}^{*}$ is a conditional estimator of $d$ given $\mathbf{x}$, this error is relevant to the assessment of network testing. *(Haykin, pp. 211–212)*

In Vapnik's framework the two errors are expressed through the **VC dimension** $h$, a measure of the capacity or expressive power of a family of binary classification functions. For a single-layer multilayer perceptron, $h$ is determined by the size of the hidden layer, and it grows with that size. Consider the family of nested approximating functions

$$\mathcal{F}_k=\{F(\mathbf{x};\mathbf{w})\mid(\mathbf{w}\in\mathcal{W}_k)\},\qquad k=1,2,\dots,K \tag{4.169}$$

such that $\mathcal{F}_1\subset\mathcal{F}_2\subset\cdots\subset\mathcal{F}_K$, where $\subset$ means "is contained in." The VC dimensions then satisfy $h_1<h_2<\cdots<h_K$. The size of $\mathcal{F}_K$ is thus a measure of machine capacity, and Eq. (4.169) is used in place of the VC dimension. Figure 4.29 plots the approximation and estimation errors against the size $K$. For a single-layer multilayer perceptron, the optimum hidden-layer size is where the two errors are equal. Before that point the problem is **overdetermined** — the machine capacity is too small for the detail in the training sample; beyond it the problem is **underdetermined** — the capacity is too large for the sample. *(Haykin, p. 212)*

![Figure 4.29 — Variations of the approximation and estimation errors with the size K](images/fig-4-29.png)

*Figure 4.29 — Variations of the approximation and estimation errors with the size K.*

### Computational Considerations

SRM is entirely statistical, but computing the minimizer $\hat{\mathbf{w}}_N$ can be very costly. In practice many approximations are made while designing a network, and we may settle on a weight vector $\tilde{\mathbf{w}}_N$ that differs from $\hat{\mathbf{w}}_N$. This is the third and final approximation: an on-line algorithm, for example, may be stopped long before convergence because computing time has run out. The result is a suboptimal solution satisfying

$$\mathcal{E}_{\text{av}}(N;\tilde{\mathbf{w}}_N)\le\mathcal{E}_{\text{av}}(N;\hat{\mathbf{w}}_N)+\rho \tag{4.170}$$

where $\rho$ is a new controlled variable that measures **computational accuracy**. *(Haykin, p. 213)*

The design problem is now more complicated than SRM because three variables must be adjusted together: the network model (for instance, the number of hidden neurons), the number of training examples, and the optimization accuracy (for instance, by stopping early and accepting $\tilde{\mathbf{w}}_N$). Two budget constraints limit the design: the maximum number of training examples and the maximum computing time. Which constraint is actually binding — the **active budget constraint** — is precisely what distinguishes the two kinds of learning problem.

> [!note] Definitions (Bottou, 2007)
> **Definition I — Small-scale learning.** A supervised-learning problem is of a small-scale kind when the size of the training sample (the number of examples) is the active budget constraint.
>
> **Definition II — Large-scale learning.** A supervised-learning problem is of a large-scale kind when the computing time is the active budget constraint.

An adaptive equalizer that compensates for channel distortion is a small-scale problem; the LMS algorithm, rooted in stochastic gradient descent, is widely used for this on-line task. A check reader that maps an image of a check to its monetary amount is a large-scale problem, complicated by field segmentation, character segmentation, character recognition, and syntactical interpretation. A convolutional network trained with a stochastic gradient algorithm for a few weeks is widely used for it, and such networks have run in industry since 1996, processing billions of checks. *(Haykin, pp. 213–214)*

### Small-Scale Learning Problems

For a small-scale problem the designer has three variables: the number of training examples $N$, the permissible size $K$ of the family $\mathcal{F}$ of approximating functions, and the computational error $\rho$ of Eq. (4.170). With the sample size as the active constraint, the design options are:

- make $N$ as large as the budget permits, to reduce the estimation error;
- reduce the optimization error by setting the computational error to zero, $\rho\to 0$, which means setting $\tilde{\mathbf{w}}_N=\hat{\mathbf{w}}_N$;
- adjust the size of $\mathcal{F}$ to the extent deemed reasonable.

With $\rho=0$, structural risk minimization and the approximation–estimation trade-off of Fig. 4.29 are adequate for small-scale problems. *(Haykin, pp. 214–215)*

### Large-Scale Learning Problems

In a large-scale problem the computing time is the active constraint, so the analysis must account for $T$ and the trade-offs become more complicated. The excess error is now

$$J(\tilde{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})$$

and it decomposes into three terms:

$$\begin{aligned}
J(\tilde{\mathbf{w}}_N)-J_{\text{actual}}(\hat{f}^{*})
={}&\underbrace{J(\tilde{\mathbf{w}}_N)-J(\hat{\mathbf{w}}_N)}_{\text{optimization error}}
+\underbrace{J(\hat{\mathbf{w}}_N)-J(\hat{\mathbf{w}}^{*})}_{\text{estimation error}}\\
&+\underbrace{J(\hat{\mathbf{w}}^{*})-J_{\text{actual}}(\hat{f}^{*})}_{\text{approximation error}}
\end{aligned} \tag{4.171}$$

The approximation and estimation errors are common to both kinds of problem. The new first term is the **optimization error**, and it is directly related to the computational error $\rho$. *(Haykin, pp. 215–216)*

For small-scale problems, VC theory gives a reasonably well-understood bound on the approximation error, but the constants in that bound are poor when it is applied to large-scale problems. There it is more productive to analyze Eq. (4.171) in terms of **convergence rates** rather than bounds. The aim is to minimize the sum of the three terms by adjusting $N$, $K$, and the nonzero $\rho$. An analytical minimization is extremely difficult because the computing time $T$ depends on all three variables. The coupling is the heart of the matter: reducing $\rho$ to shrink the optimization error requires increasing $N$, increasing the network size, or both, and either move has undesirable effects on the approximation and estimation errors. In some cases the exponents governing these changes can nonetheless be computed, and the resulting trade-offs depend critically on the choice of **optimization algorithm**.

Figure 4.30 shows how a plot of $\log\rho$ against $\log T$ is affected by that choice. Three categories appear: a **bad** algorithm, for which $\rho$ decreases like $1/T$; a **mediocre** algorithm, for which $\rho$ decreases like $\exp(-T)$; and a **good** algorithm, for which $\rho$ decreases faster than $\exp(-T)$, i.e. superlinearly. Stochastic gradient descent (on-line learning) is the bad case, ordinary gradient descent (batch learning) is the mediocre case, and second-order gradient descent — for example the quasi-Newton BFGS algorithm or an extension of it — is the good case. *(Haykin, p. 216)*

![Figure 4.30 — Variations of the computational error versus computation time for three classes of optimization algorithm](images/fig-4-30.png)

*Figure 4.30 — Variations of the computational error versus computation time T for bad, mediocre, and good optimization algorithms.*

The horizontal dashed line in the figure marks the setting chosen for the best attainable $\rho$; the time at which each curve falls to that level compares the algorithms under a common accuracy requirement. Table 4.4 summarizes the statistical characteristics of the three categories. *(Haykin, p. 216)*

**Table 4.4 — Summary of Statistical Characteristics of Three Optimization Algorithms** *(Haykin, p. 216)*

| Algorithm | Cost per iteration | Time to reach $\rho$ |
|---|---|---|
| 1. Stochastic gradient descent (on-line learning) | $O(m)$ | $O\left(\dfrac{1}{\rho}\right)$ |
| 2. Gradient descent (batch learning) | $O(Nm)$ | $O\left(\log\dfrac{1}{\rho}\right)$ |
| 3. Second-order gradient descent (on-line learning) | $O\bigl(m(m+N)\bigr)$ | $O\left(\log\log\dfrac{1}{\rho}\right)$ |

Here $m$ is the dimension of the input vector $\mathbf{x}$, $N$ is the number of examples used in training, and $\rho$ is the computational error. The table is compiled from Bottou (2007).

The trade-off is now explicit. Stochastic gradient descent is cheapest per iteration, $O(m)$, but reaching a small $\rho$ requires a number of iterations proportional to $1/\rho$, which is very slow. Batch gradient descent pays $O(Nm)$ per iteration but needs only $O(\log(1/\rho))$ iterations. Second-order descent is the most expensive per iteration, $O(m(m+N))$, yet needs only $O(\log\log(1/\rho))$ iterations, so its superlinear decay wins when high accuracy is demanded. The preferred algorithm therefore depends on the accuracy required and the computing-time budget, not on iteration cost alone.

---

## 4.20 Summary and Discussion

Back-propagation has established itself as a computationally efficient and useful algorithm for training multilayer perceptrons. Its name comes from the way the partial derivatives of the cost function with respect to the free parameters are computed: the error signals produced by the output neurons are propagated backward through the network, layer by layer, so that every weight and bias receives its share of the credit or blame. In this way the algorithm solves the **credit-assignment problem** elegantly. Its computing power rests on two attributes: the weight update is a **local** operation, and the backward pass computes **all** partial derivatives efficiently. *(Haykin, p. 217)*

### Stochastic and Batch Methods of Training

For a given epoch of training data, back-propagation operates in one of two modes. In **stochastic** mode the weights of all neurons are adjusted sequentially, pattern by pattern, so the gradient estimate used at each step is stochastic in nature — hence the name stochastic back-propagation learning. In **batch** mode the adjustments are made on an epoch-by-epoch basis, using a more accurate estimate of the gradient. Despite its disadvantages, the stochastic form is the one most frequently used for training multilayer perceptrons, particularly for large-scale problems, although it requires careful tuning to achieve the best results.

### Pattern Classification and Nonlinear Filtering

The design details depend on the application, and two cases may be distinguished.

1. **Pattern classification with nonlinearly separable patterns.** All neurons in the network are nonlinear, typically through a logistic or hyperbolic tangent sigmoid. Each neuron produces its own hyperplane in decision space, and supervised learning iteratively adjusts the combination of hyperplanes so that patterns from different classes, including unseen ones, are separated with the fewest errors on average. Stochastic back-propagation is widely used here, especially for large-scale tasks such as optical character recognition.
2. **Nonlinear filtering.** The dynamic range at the output must be large enough to accommodate the process values, so linear output neurons are the most sensible choice. Two observations about learning follow: on-line learning is much slower than batch learning, and, if batch learning is chosen, standard back-propagation is slower than the conjugate-gradient algorithm.

The nonlinear-filtering method discussed in this chapter uses a **static** network, exemplified by the multilayer perceptron, fed through a short-term memory structure such as a tapped delay line or a gamma filter. The memory supplies time, which is the essential dimension of filtering. Chapter 15 revisits nonlinear filters in which feedback is applied to the multilayer perceptron, turning it into a recurrent neural network. *(Haykin, pp. 217–218)*

### Small-Scale Versus Large-Scale Learning Problems

Three kinds of error arise in machine learning:

- **Approximation error** — the error incurred in training a network with a training sample of finite size $N$, reflecting the limitation of the chosen family of approximating functions.
- **Estimation error** — the error incurred when training is complete and performance is tested on data not seen before; it is another name for generalization error.
- **Optimization error** — the error caused by imperfect computation of the minimizer within a prescribed computing time $T$.

In a small-scale problem the active budget constraint is the size of the training sample, which implicitly means that the optimization error is usually zero in practice; Vapnik's structural risk minimization is therefore adequate. In a large-scale problem the active constraint is the available computing time $T$, so the optimization error takes on a critical role. In particular, both computational accuracy and the optimization error are strongly affected by the type of optimization algorithm used.

The section closes with a caution: whereas the study of small-scale learning problems is well developed, the study of large-scale learning problems is still in its early stages. *(Haykin, pp. 217–218)*

---

## Key Takeaways

- **Multilayer perceptrons** overcome the linear-separability limitation of single-layer networks by introducing one or more hidden layers with differentiable nonlinear activation functions.
- **Back-propagation** solves the credit-assignment problem by computing gradients efficiently through a forward pass (function signals) and a backward pass (error signals), yielding the delta rule for weight updates.
- **On-line (stochastic) learning** is preferred for large-scale problems; it avoids storage demands, escapes shallow local minima via stochasticity, and tracks nonstationary environments, but requires careful learning-rate scheduling.
- **Heuristics** (input normalization, odd-symmetric activation functions, weight initialization $\sigma_w=m^{-1/2}$, target values inside the sigmoid range, momentum) dramatically improve convergence in practice.
- **The XOR problem** demonstrates that a single hidden layer with two neurons solves a linearly inseparable problem.
- **Generalization** is governed by the approximation–estimation trade-off; a rule of thumb is $N \approx 10W$ for 10% test error.
- **Cross-validation** (holdout, multifold, leave-one-out) guides model selection and early stopping to prevent overfitting.
- **Complexity regularization** (weight decay, optimal brain surgeon) trades model complexity against training error; OBS uses the inverse Hessian for precise saliency measures.
- **Back-propagation's virtues**: local computation (connectionism, fault tolerance, parallelism), linear computational complexity $O(W)$, cheap sensitivity analysis, local $H^\infty$ robustness, replicator/identity mapping.
- **Limitations**: slow convergence (ill-conditioning, wrong direction), local minima, scaling difficulty (exponential time for parity with predicate order).
- **Second-order methods** (conjugate gradient, quasi-Newton BFGS, Levenberg–Marquardt) accelerate batch training; for on-line learning, second-order stochastic gradient descent with Hessian approximations (diagonal, low-rank, BFGS) trades per-iteration cost for faster convergence.
- **Convolutional networks** impose weight sharing, local receptive fields, and subsampling to achieve shift/scale/distortion invariance for image tasks, reducing free parameters dramatically (100k connections → 2.6k parameters).
- **Nonlinear filtering** builds dynamic models by coupling a static MLP with a short-term memory (tapped-delay-line or gamma memory); the universal myopic mapping theorem guarantees approximation of shift-invariant fading-memory maps.
- **Small-scale vs. large-scale learning** is distinguished by the active budget constraint (sample size vs. computing time); large-scale problems introduce an optimization error term whose rate depends critically on the optimization algorithm choice.

## Syllabus Checklist

| Syllabus topic | Section(s) |
|---|---|
| Introduction | 4.1 |
| Batch and On-line Learning | 4.3 |
| The Back-Propagation Algorithm | 4.4 |
| The XOR Problem | 4.5 |
| Heuristics for Making the Back-Propagation Algorithm Perform Better | 4.6 |
| Back Propagation and Differentiation | 4.8 |
| The Hessian and Its Role in On-line Learning | 4.9 |
| Optimal Annealing and Adaptive Control of the Learning Rate | 4.10 |
| Generalization | 4.11 |
| Approximations of Functions | 4.12 |
| Cross-Validation | 4.13 |
| Complexity Regularization and Network Pruning | 4.14 |
| Virtues and Limitations of Back-Propagation Learning | 4.15 |
| Supervised Learning Viewed as an Optimization Problem | 4.16 |
| Convolutional Networks | 4.17 |
| Nonlinear Filtering | 4.18 |
| Small-Scale Versus Large-Scale Learning Problems | 4.19 |

*Sections 4.2 (preliminaries/credit assignment), 4.7 (pattern-classification experiment), and 4.20 (summary) support the listed topics and are included for completeness.*