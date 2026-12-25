# Unit 1 — Introduction to Neural Networks

> [!info] Syllabus topics for this unit
> Basics of neural networks and the human brain · Models of a neuron · Neural network viewed as a directed graph · Feedback · Network architectures · Knowledge representation · Learning processes · Learning tasks.

## Notation used in this unit

| Symbol | Meaning |
|---|---|
| $x_j$ | signal at the input of synapse $j$ |
| $w_{kj}$ | synaptic weight from input $j$ to neuron $k$ (first subscript = neuron, second = input) |
| $u_k$ | linear combiner output of neuron $k$ |
| $b_k$ | bias of neuron $k$ |
| $v_k$ | induced local field (activation potential) of neuron $k$ |
| $\varphi(\cdot)$ | activation (squashing) function |
| $y_k$ | output signal of neuron $k$ |
| $\mathbf{x}_i$ | $m\times 1$ input/pattern vector |
| $\mathbf{d}_i$ | desired-response vector |
| $\mathbf{A},\mathbf{B}$ | forward-path and feedback-path operators |
| $z^{-1}$ | unit-delay operator |

---

## 1.1 What Is a Neural Network?

### Why the brain motivates neural networks

Work on artificial neural networks began from the observation that the brain computes in a fundamentally different way from a conventional digital computer. The brain is a highly complex, nonlinear, parallel information-processing system. It organizes its structural constituents, the **neurons**, so as to perform computations such as pattern recognition, perception, and motor control.

Two examples from the book show the scale of the difference:

- **Human vision.** Perceptual recognition, such as recognizing a familiar face in an unfamiliar scene, is routinely done by the brain in about **100–200 ms**, while tasks of much lesser complexity take much longer on a powerful computer.
- **Bat sonar.** An echolocating bat extracts target range, relative velocity, target size, target features, azimuth, and elevation from echoes — all within a brain the size of a plum.

At birth the brain already has considerable structure and the ability to build its own rules of behavior through what we usually call **experience**. Much of the hardwiring of the human brain takes place during the first two years, but development continues well beyond that. A developing nervous system is a **plastic** brain: plasticity lets it adapt to its surrounding environment. The same idea carries over to artificial neurons.

### Definition of a neural network

Haykin defines a neural network as an adaptive machine:

> A neural network is a massively parallel distributed processor made up of simple processing units that has a natural propensity for storing experiential knowledge and making it available for use.

It resembles the brain in two respects:

1. **Knowledge is acquired** by the network from its environment through a learning process.
2. **Interneuron connection strengths**, known as synaptic weights, are used to store the acquired knowledge.

The procedure that performs the learning is called a **learning algorithm**. Its function is to modify the synaptic weights of the network in an orderly fashion to attain a desired design objective.

The traditional design method is to modify the synaptic weights. This is close to linear adaptive filter theory. A neural network can also modify its own **topology**, motivated by the fact that neurons in the brain can die and new synaptic connections can grow.

### Benefits of neural networks

A neural network derives its computing power from two capabilities: its massively parallel distributed structure, and its ability to learn and therefore **generalize**. Generalization means producing reasonable outputs for inputs not encountered during training. These capabilities allow neural networks to find good approximate solutions to complex, large-scale problems that are otherwise intractable.

In practice a neural network is not used alone. A complex problem is decomposed into simpler tasks, and neural networks are assigned the subset of tasks that match their capabilities. Haykin stresses that we are still far from building a computer architecture that mimics the human brain.

The book lists nine useful properties:

1. **Nonlinearity.** An artificial neuron can be linear or nonlinear; a network of nonlinear neurons is itself nonlinear. The nonlinearity is distributed throughout the network. This matters when the physical mechanism generating the input signal (for example, speech) is itself nonlinear.
2. **Input–output mapping.** In learning with a teacher (supervised learning), labeled training examples are applied and the weights are modified to minimize the difference between the desired response and the actual response. After many examples the network reaches a steady state and has learned an input–output mapping. This is analogous to nonparametric statistical inference, where no prior probabilistic model is assumed.
3. **Adaptivity.** Synaptic weights can adapt to changes in the environment. A network trained for one environment can be retrained for minor changes, and in a nonstationary environment the weights can be changed in real time. Adaptivity does not automatically give robustness: an adaptive system with short time constants may react to spurious disturbances. The design problem is the **stability–plasticity dilemma** — time constants must be long enough to ignore noise but short enough to track meaningful change.
4. **Evidential response.** In pattern classification a network can report not only which pattern it selects but also its confidence in the decision. Ambiguous patterns can then be rejected.
5. **Contextual information.** Knowledge is represented by the structure and activation state of the network. Every neuron is potentially affected by the global activity of all other neurons, so contextual information is handled naturally.
6. **Fault tolerance.** A hardware network can degrade gracefully. If a neuron or its links are damaged, recall is impaired in quality, but because information is distributed, damage must be extensive before overall performance is seriously degraded. The book notes that this robustness is usually uncontrolled and may require corrective measures in the training algorithm.
7. **VLSI implementability.** The massively parallel nature of a network makes it potentially fast and well suited to very-large-scale-integrated (VLSI) implementation.
8. **Uniformity of analysis and design.** Neurons are a common ingredient in all neural networks, so the same notation, theories, and learning algorithms can be shared across applications, and modular networks can be built by integrating modules.
9. **Neurobiological analogy.** The brain is living proof that fault-tolerant parallel processing can be fast and powerful. Neurobiologists use artificial networks as a research tool, while engineers look to neurobiology for design ideas. The book illustrates this with the vestibulo-ocular reflex (VOR) and the retina; electronic chips that mimic the retina are called **neuromorphic integrated circuits**.

*(Haykin, pp. 1–5)*

---

## 1.2 The Human Brain

### The nervous system as a three-stage system

The human nervous system can be viewed as a three-stage system (Fig. 1):

1. **Receptors** convert stimuli from the body or the external environment into electrical impulses.
2. The **neural (nerve) net** — the brain — receives the information, perceives it, and makes decisions.
3. **Effectors** convert the electrical impulses generated by the neural net into discernible responses.

Arrows from left to right show the forward transmission of information-bearing signals. Arrows from right to left signify **feedback**.

![Figure 1 — Block diagram representation of nervous system.](images/fig-1.png)

### Neurons, synapses, and plasticity

Ramón y Cajal introduced the idea of neurons as the structural constituents of the brain. Neurons are typically **five to six orders of magnitude slower** than silicon logic gates: events in a silicon chip occur in the nanosecond range, whereas neural events occur in the millisecond range. The brain compensates by having a staggering number of neurons and massive interconnection:

- approximately **10 billion neurons** in the human cortex;
- approximately **60 trillion synapses** (connections);
- an energetic efficiency of about **$10^{-16}$ joules per operation per second**, whereas the best computers are orders of magnitude larger.

A **synapse** is an elementary structural and functional unit that mediates the interaction between neurons. The most common kind is the **chemical synapse**:

1. A presynaptic process liberates a transmitter substance.
2. The transmitter diffuses across the synaptic junction.
3. It acts on a postsynaptic process.

Thus a synapse converts a presynaptic electrical signal into a chemical signal and then back into a postsynaptic electrical signal. In electrical terminology it is a **nonreciprocal two-port device**. A synapse can impose excitation or inhibition, but not both, on the receptive neuron.

In an adult brain, **plasticity** is accounted for by two mechanisms:

- the creation of new synaptic connections between neurons;
- the modification of existing synapses.

**Axons** are the transmission lines and **dendrites** are the receptive zones. An axon has a smoother surface, fewer branches, and greater length; a dendrite (named for its resemblance to a tree) has an irregular surface and more branches. The **pyramidal cell** (Fig. 2) is one of the most common cortical neurons. It receives most of its inputs through dendritic spines, can receive **10,000 or more synaptic contacts**, and can project onto thousands of target cells.

![Figure 2 — The pyramidal cell.](images/fig-2.png)

Most neurons encode their outputs as brief voltage pulses called **action potentials** or **spikes**. They originate at or near the cell body and propagate at constant velocity and amplitude. The reason for using spikes is the physics of the axon: a long, thin axon has high electrical resistance and very large capacitance, both distributed along its length. The axon can therefore be modeled as a resistance–capacitance (RC) transmission line, and the "cable equation" describes signal propagation. A voltage applied at one end decays exponentially with distance, so spikes are a way to circumvent this transmission problem.

### Structural levels of organization

The brain has both small-scale and large-scale anatomical organization. Figure 3 shows the hierarchy of interwoven levels:

- **Synapses** — the most fundamental level, depending on molecules and ions.
- **Neural microcircuits** — assemblies of synapses organized into patterns of connectivity that produce a functional operation. Their smallest size is measured in micrometres ($\mu$m) and their fastest operation in milliseconds. A microcircuit may be likened to a silicon chip made of transistors.
- **Dendritic trees** — microcircuits grouped into dendritic subunits within the dendritic trees of individual neurons.
- **Neurons** — about $100\ \mu$m in size, each containing several dendritic subunits.
- **Local circuits** — about 1 mm in size, made of neurons with similar or different properties; they perform operations characteristic of a localized brain region.
- **Interregional circuits** — pathways, columns, and topographic maps involving multiple regions in different parts of the brain.
- **Central nervous system** — at the final level, topographic maps and other interregional circuits mediate specific types of behavior.

![Figure 3 — Structural organization of levels in the brain.](images/fig-3.png)

**Topographic maps** are organized to respond to incoming sensory information. They are often arranged in sheets, as in the superior colliculus, where visual, auditory, and somatosensory maps are stacked in adjacent layers so that stimuli from corresponding points in space lie above or below each other. Figure 4 is Brodmann's cytoarchitectural map of the cerebral cortex: different sensory inputs (motor, somatosensory, visual, auditory, etc.) are mapped onto corresponding cortical areas in an orderly fashion.

![Figure 4 — Cytoarchitectural map of the cerebral cortex. The different areas are identified by the thickness of their layers and types of cells within them. Some of the key sensory areas are: Motor cortex: motor strip, area 4; premotor area, area 6; frontal eye fields, area 8. Somatosensory cortex: areas 3, 1, and 2. Visual cortex: areas 17, 18, and 19. Auditory cortex: areas 41 and 42. (From A. Brodal, 1981; with permission of Oxford University Press.)](images/fig-4.png)

These structural levels are a unique characteristic of the brain. They are nowhere to be found in a digital computer, and we are nowhere close to re-creating them with artificial neural networks. Artificial neurons are primitive compared with biological neurons, and artificial networks are primitive compared with local and interregional circuits.

*(Haykin, pp. 6–9)*

---

## 1.3 Models of a Neuron

A neuron is the information-processing unit of a neural network. The model in Fig. 5 has three basic elements:

1. **Synapses (connecting links).** Each synapse has a weight or strength. The signal $x_j$ at the input of synapse $j$ connected to neuron $k$ is multiplied by the synaptic weight $w_{kj}$. In $w_{kj}$, the **first subscript** refers to the neuron in question and the **second** to the input end of the synapse. Unlike a biological synapse, an artificial synaptic weight may be negative as well as positive.
2. **Adder.** The adder sums the input signals weighted by the synaptic strengths. These operations form a **linear combiner**.
3. **Activation function.** The activation function limits the amplitude of the output of the neuron. It is also called a **squashing function**, because it squashes the permissible amplitude range to a finite value. The normalized output range is usually the closed unit interval $[0,1]$, or alternatively $[-1,1]$.

![Figure 5 — Nonlinear model of a neuron, labeled k.](images/fig-5.png)

The model also includes an externally applied **bias** $b_k$. A positive bias increases the net input of the activation function; a negative bias lowers it.

### Mathematical model

In mathematical terms, neuron $k$ in Fig. 5 is described by

$$u_k = \sum_{j=1}^{m} w_{kj}x_j \tag{1}$$

and

$$y_k = \varphi(u_k + b_k) \tag{2}$$

where $x_1,\dots,x_m$ are the input signals, $w_{k1},\dots,w_{km}$ are the synaptic weights of neuron $k$, $u_k$ is the linear combiner output, $b_k$ is the bias, $\varphi(\cdot)$ is the activation function, and $y_k$ is the output.

The bias applies an **affine transformation** to the linear combiner output:

$$v_k = u_k + b_k \tag{3}$$

The quantity $v_k$ is the **induced local field** or **activation potential** of neuron $k$. Depending on the sign of $b_k$, the graph of $v_k$ versus $u_k$ is shifted up or down, so it no longer passes through the origin (Fig. 6).

![Figure 6 — Affine transformation produced by the presence of a bias; note that $v_k = b_k$ at $u_k = 0$.](images/fig-6.png)

Equivalently, the bias can be absorbed by adding a new input fixed at $+1$ and a new synaptic weight equal to the bias. Combining Eqs. (1)–(3):

$$v_k = \sum_{j=0}^{m} w_{kj}x_j \tag{4}$$

and

$$y_k = \varphi(v_k) \tag{5}$$

with the new input and weight

$$x_0 = +1 \tag{6}$$

$$w_{k0} = b_k \tag{7}$$

The models of Figs. 5 and 7 look different but are mathematically equivalent.

![Figure 7 — Another nonlinear model of a neuron; accounts for the bias $b_k$.](images/fig-7.png)

### Types of activation function

The activation function, denoted $\varphi(v)$, defines the output of a neuron in terms of the induced local field $v$.

**1. Threshold function.** This is the Heaviside function:

$$\varphi(v) = \begin{cases} 1 & \text{if } v \ge 0 \\ 0 & \text{if } v < 0 \end{cases} \tag{8}$$

The output of neuron $k$ using a threshold function is

$$y_k = \begin{cases} 1 & \text{if } v_k \ge 0 \\ 0 & \text{if } v_k < 0 \end{cases} \tag{9}$$

where

$$v_k = \sum_{j=1}^{m} w_{kj}x_j + b_k \tag{10}$$

Such a neuron is the **McCulloch–Pitts model**. Its output is 1 if the induced local field is nonnegative and 0 otherwise — the **all-or-none property**.

**2. Sigmoid function.** The sigmoid is an "S"-shaped, strictly increasing function that balances linear and nonlinear behavior. The **logistic function** is

$$\varphi(v) = \frac{1}{1 + \exp(-av)} \tag{11}$$

where $a$ is the slope parameter. The slope at the origin is $a/4$. As $a \to \infty$, the sigmoid becomes a threshold function. A threshold function takes only 0 or 1, while a sigmoid takes a continuous range from 0 to 1. The sigmoid is differentiable; the threshold function is not.

![Figure 8 — (a) Threshold function. (b) Sigmoid function for varying slope parameter $a$.](images/fig-8.png)

The functions in Eqs. (8) and (11) range from 0 to 1. It is sometimes useful to have a range from $-1$ to $+1$, making the activation function an odd function of the induced local field. The **signum function** is the corresponding threshold function:

$$\varphi(v) = \begin{cases} 1 & \text{if } v > 0 \\ 0 & \text{if } v = 0 \\ -1 & \text{if } v < 0 \end{cases} \tag{12}$$

The corresponding sigmoid is the **hyperbolic tangent**:

$$\varphi(v) = \tanh(v) \tag{13}$$

Allowing a sigmoid-type activation to take negative values, as in Eq. (13), may give practical benefits over the logistic function.

### Stochastic model of a neuron

The model in Fig. 7 is **deterministic**: its input–output behavior is precisely defined for every input. For some applications it is useful to use a **stochastic** model. In the analytically tractable approach, the McCulloch–Pitts activation is given a probabilistic interpretation. The neuron may reside in only one of two states, say $+1$ or $-1$. Let $x$ be the state and $P(v)$ the probability of firing, where $v$ is the induced local field. Then

$$x = \begin{cases} +1 & \text{with probability } P(v) \\ -1 & \text{with probability } 1 - P(v) \end{cases} \tag{14}$$

A standard choice for $P(v)$ is sigmoid-shaped:

$$P(v) = \frac{1}{1 + \exp(-v/T)} \tag{15}$$

where $T$ is a **pseudotemperature** that controls the noise level and therefore the uncertainty in firing. $T$ is not the physical temperature of the network; it is a parameter controlling thermal fluctuations that represent synaptic noise. As $T \to 0$, the stochastic neuron reduces to the noiseless deterministic McCulloch–Pitts model.

*(Haykin, pp. 10–15)*

---

## 1.4 Neural Networks Viewed as Directed Graphs

The block diagrams of Figs. 5 and 7 give a functional description of a neuron. The same functional details can be represented more compactly with **signal-flow graphs**. Signal-flow graphs were developed by Mason for linear networks; nonlinearity limits their scope in neural networks, but they remain a neat way to portray the flow of signals.

A signal-flow graph is a network of directed links (branches) interconnected at points called **nodes**. A typical node $j$ has a node signal $x_j$. A directed link from node $j$ to node $k$ has a **transfer function** or **transmittance** that specifies how the signal $y_k$ at node $k$ depends on the signal $x_j$ at node $j$. Three rules govern the flow:

**Rule 1.** A signal flows along a link only in the direction defined by the arrow.

Two kinds of links are distinguished:

- **Synaptic links**, governed by a linear input–output relation: $x_j$ is multiplied by $w_{kj}$ to produce $y_k$ (Fig. 9a).
- **Activation links**, governed in general by a nonlinear relation: $y_k = \varphi(x_j)$ (Fig. 9b).

![Figure 9 — Illustrating basic rules for the construction of signal-flow graphs.](images/fig-9.png)

**Rule 2.** A node signal equals the algebraic sum of all signals entering that node through incoming links. This covers synaptic convergence, or **fan-in** (Fig. 9c).

**Rule 3.** The signal at a node is transmitted to each outgoing link originating from that node, independently of the transfer functions of those outgoing links. This covers synaptic divergence, or **fan-out** (Fig. 9d).

Applying these rules gives the signal-flow graph of a neuron in Fig. 10, corresponding to the block diagram of Fig. 7. It is simpler in appearance but contains all the functional detail. As before, $x_0 = +1$ and $w_{k0} = b_k$.

![Figure 10 — Signal-flow graph of a neuron.](images/fig-10.png)

### Neural network as a directed graph

Using the signal-flow graph of a neuron, Haykin gives a formal definition:

> A neural network is a directed graph consisting of nodes with interconnecting synaptic and activation links and is characterized by four properties:
> 1. Each neuron is represented by a set of linear synaptic links, an externally applied bias, and a possibly nonlinear activation link. The bias is represented by a synaptic link connected to an input fixed at $+1$.
> 2. The synaptic links of a neuron weight their respective input signals.
> 3. The weighted sum of the input signals defines the induced local field of the neuron in question.
> 4. The activation link squashes the induced local field to produce an output.

Such a graph is **complete**: it describes signal flow from neuron to neuron and also inside each neuron.

### Architectural graph

When attention is restricted to signal flow **from neuron to neuron**, a reduced graph is used by omitting the internal details of each neuron. Such a graph is **partially complete** and has three properties:

1. **Source nodes** supply input signals to the graph.
2. Each neuron is represented by a single **computation node**.
3. The communication links between source and computation nodes carry no weight; they only give directions of signal flow.

This is called an **architectural graph**, describing the layout of the network. Figure 11 shows the architectural graph of a single neuron with $m$ source nodes and a node fixed at $+1$ for the bias. The computation node is shaded and the source node is a small square; the book uses this convention throughout.

![Figure 11 — Architectural graph of a neuron.](images/fig-11.png)

### Three graphical representations

The book distinguishes three ways to represent a neural network:

- **Block diagram** — a functional description of the network.
- **Architectural graph** — the network layout.
- **Signal-flow graph** — a complete description of signal flow in the network.

*(Haykin, pp. 15–18)*

---

## 1.5 Feedback

**Feedback** exists in a dynamic system whenever the output of an element influences in part the input applied to that element, creating one or more closed paths for signal transmission. Feedback occurs in almost every part of the nervous system and plays a major role in **recurrent networks**.

### Single-loop feedback system

Figure 12 shows the signal-flow graph of a single-loop feedback system. The input $x_j(n)$, internal signal $x'_j(n)$, and output $y_k(n)$ are functions of the discrete-time variable $n$. The system is linear and consists of a forward path with operator $\mathbf{A}$ and a feedback path with operator $\mathbf{B}$. The output of the forward channel determines in part its own output through the feedback channel.

![Figure 12 — Signal-flow graph of a single-loop feedback system.](images/fig-12.png)

From Fig. 12:

$$y_k(n) = \mathbf{A}[x'_j(n)] \tag{16}$$

and

$$x'_j(n) = x_j(n) + \mathbf{B}[y_k(n)] \tag{17}$$

The square brackets emphasize that $\mathbf{A}$ and $\mathbf{B}$ act as operators. Eliminating $x'_j(n)$ between Eqs. (16) and (17):

$$y_k(n) = \frac{\mathbf{A}}{1 - \mathbf{AB}}[x_j(n)] \tag{18}$$

The operator $\mathbf{A}/(1-\mathbf{AB})$ is the **closed-loop operator**; $\mathbf{AB}$ is the **open-loop operator**. In general the open-loop operator is **noncommutative**:

$$\mathbf{BA} \ne \mathbf{AB}$$

### Example: first-order IIR filter

Consider the system in Fig. 13a, where $\mathbf{A}$ is a fixed weight $w$ and $\mathbf{B}$ is the unit-delay operator $z^{-1}$, whose output is delayed by one time unit. The closed-loop operator is

$$\frac{\mathbf{A}}{1-\mathbf{AB}} = \frac{w}{1-wz^{-1}} = w(1-wz^{-1})^{-1}$$

Using the binomial expansion,

$$\frac{\mathbf{A}}{1-\mathbf{AB}} = w\sum_{l=0}^{\infty} w^l z^{-l} \tag{19}$$

Substituting Eq. (19) into Eq. (18):

$$y_k(n) = w\sum_{l=0}^{\infty} w^l z^{-l}[x_j(n)] \tag{20}$$

From the definition of $z^{-1}$,

$$z^{-l}[x_j(n)] = x_j(n-l) \tag{21}$$

so the output is an infinite weighted sum of present and past samples:

$$y_k(n) = \sum_{l=0}^{\infty} w^{l+1} x_j(n-l) \tag{22}$$

This is the **first-order, infinite-duration impulse response (IIR)** filter of Fig. 13a. Truncating Eq. (20) gives the feedforward approximation in Fig. 13b.

![Figure 13 — (a) Signal-flow graph of a first-order, infinite-duration impulse response (IIR) filter. (b) Feedforward approximation of part (a) of the figure, obtained by truncating Eq. (20).](images/fig-13.png)

### Stability

The dynamic behavior is controlled by the weight $w$:

- If $|w| < 1$, $y_k(n)$ is **exponentially convergent**; the system is **stable** (Fig. 14a).
- If $|w| \ge 1$, $y_k(n)$ is **divergent**; the system is **unstable** (Fig. 14b,c).
  - $|w| = 1$ gives **linear divergence**.
  - $|w| > 1$ gives **exponential divergence**.

![Figure 14 — Time response of Fig. 13 for three different values of feedforward weight $w$. (a) Stable. (b) Linear divergence. (c) Exponential divergence.](images/fig-14.png)

### Unfolding a feedback system

For $|w| < 1$ the system has **infinite memory**: the output depends on input samples extending into the infinite past. The memory is **fading**, because the influence of a past sample is reduced exponentially with time $n$. If for some power $N$, $w^N$ is negligible for practical purposes, the output can be approximated by the finite sum

$$y_k(n) \approx \sum_{l=0}^{N-1} w^{l+1}x_j(n-l) = wx_j(n) + w^2x_j(n-1) + \cdots + w^N x_j(n-N+1)$$

The feedforward signal-flow graph of Fig. 13b is then an approximation to the feedback graph of Fig. 13a. This is called **"unfolding"** the feedback system. It is of practical value only when the feedback system is stable.

The analysis of feedback in neural networks is complicated by the fact that the processing units are usually nonlinear. The book defers this issue to later chapters.

*(Haykin, pp. 18–21)*

---

## 1.6 Network Architectures

The way neurons are structured is intimately linked with the learning algorithm used to train the network. Learning algorithms used in design are therefore called **structured**. The book identifies three fundamentally different classes of network architecture.

### Single-layer feedforward networks

In a layered network the neurons are organized in layers. In the simplest form there is an **input layer of source nodes** that projects directly onto an **output layer of neurons** (computation nodes), but not vice versa. The network is strictly **feedforward**. Figure 15 shows the case of four nodes in both layers.

Such a network is called **single-layer**. The designation refers to the output layer of computation nodes; the input layer of source nodes is not counted because no computation is performed there.

![Figure 15 — Feedforward network with a single layer of neurons.](images/fig-15.png)

### Multilayer feedforward networks

The second class has one or more **hidden layers**, whose computation nodes are called **hidden neurons** or **hidden units**. "Hidden" means that this part of the network is not seen directly from either the input or the output. Hidden neurons intervene between the external input and the network output in some useful manner.

Adding hidden layers enables the network to extract **higher-order statistics** from its input. In a loose sense, the network acquires a global perspective despite its local connectivity, because of the extra synaptic connections and the extra dimension of neural interactions.

The source nodes in the input layer supply the elements of the **activation pattern** (input vector). The output signals of one layer are used as inputs to the next layer, and so on. Typically, neurons in each layer have as inputs only the output signals of the preceding layer. The output signals of the final layer constitute the overall response of the network.

Figure 16 shows a network with one hidden layer. It is called a **10–4–2 network**: 10 source nodes, 4 hidden neurons, 2 output neurons. In general, a network with $m$ source nodes, $h_1$ neurons in the first hidden layer, $h_2$ in the second, and $q$ in the output layer is called an **$m$–$h_1$–$h_2$–$q$ network**.

A network is **fully connected** if every node in each layer is connected to every node in the adjacent forward layer. If some links are missing, it is **partially connected**.

![Figure 16 — Fully connected feedforward network with one hidden layer and one output layer.](images/fig-16.png)

### Recurrent networks

A **recurrent neural network** differs from a feedforward network in that it has at least one **feedback loop**. For example, a recurrent network may consist of a single layer of neurons, with each neuron feeding its output back to the inputs of all other neurons (Fig. 17). The structure in Fig. 17 has no **self-feedback loops** (the output of a neuron is not fed back into its own input) and no hidden neurons.

Figure 18 shows another class of recurrent networks with hidden neurons. The feedback connections originate from the hidden neurons as well as from the output neurons.

Feedback loops have a profound impact on the learning capability and performance of the network. They involve branches composed of **unit-time delay elements** denoted $z^{-1}$, which produce nonlinear dynamic behavior when the network contains nonlinear units.

![Figure 17 — Recurrent network with no self-feedback loops and no hidden neurons.](images/fig-17.png)

![Figure 18 — Recurrent network with hidden neurons.](images/fig-18.png)

*(Haykin, pp. 21–23)*

---

## 1.7 Knowledge Representation

### What knowledge representation means

Haykin defines knowledge as:

> Knowledge refers to stored information or models used by a person or machine to interpret, predict, and appropriately respond to the outside world.

Knowledge representation has two primary characteristics:

1. **What information is made explicit.**
2. **How the information is physically encoded** for later use.

By nature, knowledge representation is **goal directed**. In real applications, a good solution depends on a good representation of knowledge. In neural networks the possible forms of representation, from inputs to internal parameters, are highly diverse; this makes design a real challenge.

A major task for a neural network is to learn a model of the world (environment) in which it is embedded and to keep that model sufficiently consistent with the real world to achieve the application's goals. Knowledge of the world consists of two kinds of information:

1. **Prior information** — the known world state, represented by facts about what is and what has been known.
2. **Observations (measurements)** — obtained by sensors that probe the environment. They are usually noisy because of sensor noise and system imperfections.

The observations provide the pool from which training examples are drawn. Examples may be **labeled** (each input paired with a desired response) or **unlabeled** (input signals alone). A set of input–output pairs is a **training sample**.

The book illustrates this with handwritten-digit recognition: the input is an image of black or white pixels, and the desired response is the identity of the digit. The design proceeds in two phases:

- **Learning** — an architecture is chosen (input nodes equal to pixels, 10 output neurons for the 10 digits) and a subset of examples is used to train the network.
- **Testing** — the trained network is presented with data not seen before, without being told the identity; successful performance on test patterns is **generalization**.

This is a fundamental difference from a classical pattern classifier. A classical design first formulates a mathematical model of the observations, validates it with real data, and builds on the model. A neural network is designed directly from real-life data, with the data set allowed to speak for itself. The network provides an implicit model of the environment and performs the information-processing function.

Training examples may be **positive** or **negative**. In passive sonar detection, positive examples contain the target (e.g., a submarine); negative examples (e.g., echoes from marine life) are included to teach the network not to confuse marine life with the target.

For a network of specified architecture, the knowledge representation of the environment is defined by the values of the **free parameters** — the synaptic weights and biases. The form of this representation is the very design of the network and holds the key to its performance.

*(Haykin, pp. 24–26)*

### Four rules of knowledge representation

The book gives four commonsense rules.

#### Rule 1 — Similar inputs from similar classes should produce similar representations

Similar patterns should be represented similarly inside the network and should therefore be classified as belonging to the same class.

A common measure of similarity is **Euclidean distance**. Let $\mathbf{x}_i$ be an $m\times 1$ vector of real elements,

$$\mathbf{x}_i = [x_{i1}, x_{i2}, \dots, x_{im}]^T$$

where $T$ denotes transposition. The vector defines a point in $m$-dimensional **Euclidean space** $\mathbb{R}^m$. The Euclidean distance between $\mathbf{x}_i$ and $\mathbf{x}_j$ is

$$d(\mathbf{x}_i,\mathbf{x}_j) = \|\mathbf{x}_i - \mathbf{x}_j\| = \left[\sum_{k=1}^{m}(x_{ik}-x_{jk})^2\right]^{1/2} \tag{23}$$

The similarity between the inputs is defined as this distance. The closer the elements of $\mathbf{x}_i$ and $\mathbf{x}_j$, the smaller the distance and the greater the similarity.

Another measure is the **inner product** (dot product), $\mathbf{x}_i^T\mathbf{x}_j$, which is the projection of $\mathbf{x}_i$ onto $\mathbf{x}_j$:

$$(\mathbf{x}_i,\mathbf{x}_j) = \mathbf{x}_i^T\mathbf{x}_j = \sum_{k=1}^{m} x_{ik}x_{jk} \tag{24}$$

The inner product divided by the product $\|\mathbf{x}_i\|\,\|\mathbf{x}_j\|$ is the **cosine of the angle** between the vectors.

The two measures are intimately related (Fig. 19). The smaller the Euclidean distance, the larger the inner product and the greater the similarity. To make this formal, normalize the vectors to unit length:

$$\|\mathbf{x}_i\| = \|\mathbf{x}_j\| = 1$$

Then

$$\begin{aligned} d^2(\mathbf{x}_i,\mathbf{x}_j) &= (\mathbf{x}_i-\mathbf{x}_j)^T(\mathbf{x}_i-\mathbf{x}_j) \\ &= 2 - 2\mathbf{x}_i^T\mathbf{x}_j \end{aligned} \tag{25}$$

So minimizing the Euclidean distance corresponds to maximizing the inner product and hence the similarity.

![Figure 19 — Illustrating the relationship between inner product and Euclidean distance as measures of similarity between patterns.](images/fig-19.png)

If the vectors are **stochastic**, drawn from two populations or ensembles, suppose the difference between the populations lies solely in their mean vectors. Let

$$\boldsymbol{\mu}_i = \mathbb{E}[\mathbf{x}_i] \tag{26}$$

where $\mathbb{E}$ is the statistical expectation over the ensemble of data vectors. The mean vector $\boldsymbol{\mu}_j$ is defined similarly. A measure of distance between the populations is the **Mahalanobis distance**:

$$d_{ij}^2 = (\mathbf{x}_i-\boldsymbol{\mu}_i)^T\mathbf{C}^{-1}(\mathbf{x}_j-\boldsymbol{\mu}_j) \tag{27}$$

where $\mathbf{C}^{-1}$ is the inverse of the covariance matrix. The covariance matrix is assumed to be the same for both populations:

$$\begin{aligned} \mathbf{C} &= \mathbb{E}[(\mathbf{x}_i-\boldsymbol{\mu}_i)(\mathbf{x}_i-\boldsymbol{\mu}_i)^T] \\ &= \mathbb{E}[(\mathbf{x}_j-\boldsymbol{\mu}_j)(\mathbf{x}_j-\boldsymbol{\mu}_j)^T] \end{aligned} \tag{28}$$

For a prescribed $\mathbf{C}$, the smaller $d_{ij}$, the more similar the vectors. In the special case $\mathbf{x}_j = \mathbf{x}_i$, $\boldsymbol{\mu}_i = \boldsymbol{\mu}_j = \boldsymbol{\mu}$, and $\mathbf{C} = \mathbf{I}$ (identity matrix), the Mahalanobis distance reduces to the Euclidean distance between the sample vector $\mathbf{x}_i$ and the mean vector $\boldsymbol{\mu}$.

#### Rule 2 — Separate classes should have widely different representations

Items to be categorized as separate classes should be given widely different representations. According to Rule 1, patterns from one class have a small algebraic measure (e.g., Euclidean distance), while patterns from different classes have a large measure. Rule 2 is therefore the **dual** of Rule 1.

#### Rule 3 — Important features should involve many neurons

If a particular feature is important, there should be a large number of neurons involved in representing that item.

The book's example is radar detection of a target (e.g., aircraft) in clutter. Detection performance is measured by:

- **Probability of detection** — the probability that the system decides a target is present when it is.
- **Probability of false alarm** — the probability that the system decides a target is present when it is not.

According to the **Neyman–Pearson criterion**, the probability of detection is maximized subject to the constraint that the probability of false alarm does not exceed a prescribed value. The actual presence of a target is an important feature, so many neurons should be involved in deciding that a target is present when it is. By the same token, many neurons should be involved in deciding that the input is clutter only when it is. The large number assures high accuracy and tolerance to faulty neurons.

#### Rule 4 — Build prior information and invariances into the design

Prior information and invariances should be built into the design whenever available, so that the network does not have to learn them.

This produces a network with a **specialized structure**, which is desirable because:

1. Biological visual and auditory networks are known to be very specialized.
2. A specialized network usually has fewer free parameters than a fully connected network. It therefore requires a smaller training set, learns faster, and often generalizes better.
3. Information transmission through the network (throughput) is accelerated.
4. The cost of building the network is reduced because it is smaller.

The caveat is that incorporating prior knowledge restricts the network to the particular problem addressed by that knowledge.

*(Haykin, pp. 26–29)*

### Building prior information: receptive fields and weight sharing

There are no well-defined rules for building prior information; the book describes ad hoc procedures that combine two techniques:

1. **Restricting the network architecture** through local connections called **receptive fields**.
2. **Constraining the synaptic weights** through **weight sharing**.

Both techniques, especially weight sharing, reduce the number of free parameters.

The **receptive field** of a neuron is the region of the input field over which incoming stimuli can influence the output of that neuron. It is a shorthand description of the neuron's behavior and output.

Figure 20 shows a partially connected feedforward network. The top six source nodes form the receptive field of hidden neuron 1, and so on. All four hidden neurons share the same set of weights for their six synaptic connections. With six local connections per hidden neuron and four hidden neurons, the induced local field of hidden neuron $j$ is

$$v_j = \sum_{i=1}^{6} w_i x_{i+j-1}, \qquad j = 1,2,3,4 \tag{29}$$

where $\{w_i\}_{i=1}^{6}$ is the shared weight set and $x_k$ is the signal from source node $k = i+j-1$. Equation (29) is a **convolution sum**, so a feedforward network using local connections and weight sharing in this way is called a **convolutional network**.

![Figure 20 — Illustrating the combined use of a receptive field and weight sharing. All four hidden neurons share the same set of weights exactly for their six synaptic connections.](images/fig-20.png)

### Building invariances

Physical phenomena motivate invariance:

- When an object rotates, its perceived image usually changes correspondingly.
- In coherent radar, the echo from a moving target is shifted in frequency by the Doppler effect.
- A person's utterance may be soft or loud, slow or quick.

A pattern-recognition system must cope with a range of transformations of the observed signal. A **class estimate** must not be affected by transformations applied to the classifier input. The book gives three techniques for making classifier-type networks invariant.

**1. Invariance by structure.** The design is structured so that transformed versions of the same input produce the same output. For in-plane rotation invariance about the image center, if $w_{ji}$ is the weight of neuron $j$ connected to pixel $i$, enforce $w_{ji} = w_{jk}$ for all pixels $i$ and $k$ at equal distances from the center. The shortcoming is that the weight must be duplicated for every pixel at the same radial distance, so the number of synaptic connections becomes prohibitively large even for moderate image sizes.

**2. Invariance by training.** The network is trained with many examples of the same object under different transformations (different aspect views). If the number of examples is large enough and the network learns to discriminate between the views, it may generalize to other transformations. Two disadvantages: training for invariance to known transformations does not guarantee invariance for other object classes, and the computational demand may be severe, especially in high-dimensional feature spaces.

**3. Invariant feature space.** Features are extracted that characterize the essential information content of the input and are invariant to transformations (Fig. 21). The classifier is then relieved of having to delineate the range of transformations with complicated decision boundaries; the only differences between instances of the same object are due to noise and occlusion. Advantages: the number of features can be reduced to realistic levels, network design requirements are relaxed, and invariance for all objects with respect to known transformations is assured.

![Figure 21 — Block diagram of an invariant-feature-space type of system.](images/fig-21.png)

*(Haykin, pp. 29–31)*

### Example 1: autoregressive models

A coherent radar used for air surveillance must distinguish aircraft, weather systems, flocks of migrating birds, and ground objects. Their echoes have different spectral characteristics, and the signals can be modeled fairly closely as an **autoregressive (AR) process** of moderate order. For complex-valued data, an AR model is

$$x(n) = \sum_{i=1}^{M} a_i^* x(n-i) + e(n) \tag{30}$$

where $\{a_i\}_{i=1}^{M}$ are the AR coefficients, $M$ is the model order, $x(n)$ is the input, $e(n)$ is white-noise error, and the asterisk denotes complex conjugation. Figure 22a shows the tapped-delay-line realization for $M=2$; Fig. 22b shows an equivalent lattice filter whose coefficients are **reflection coefficients**. There is a one-to-one correspondence between the AR coefficients and the reflection coefficients. The reflection coefficients have a computational advantage because efficient algorithms compute them directly from the input data.

![Figure 22 — Autoregressive model of order 2: (a) tapped-delay-line model; (b) lattice-filter model. (The asterisk denotes complex conjugation.)](images/fig-22.png)

Moving objects produce varying Doppler frequencies depending on their radial velocities, which obscures the spectral content of the reflection coefficients as feature discriminants. **Doppler invariance** must therefore be built into the computation. The phase angle of the first reflection coefficient equals the Doppler frequency of the radar signal. Doppler-frequency normalization removes the mean Doppler shift by defining new coefficients

$$\kappa'_m = \kappa_m e^{-jm\theta}, \qquad m = 1,2,\dots,M \tag{31}$$

where $\theta$ is the phase angle of the first reflection coefficient. This operation is called **heterodyning**. The set $\kappa'_1,\dots,\kappa'_M$ is a set of Doppler-invariant radar features, with $\kappa'_1$ the only real-valued coefficient.

Weather, birds, and aircraft are moving targets; ground is not. Ground echoes resemble aircraft echoes, but have a small Doppler shift. The classifier therefore includes a **postprocessor** (Fig. 23) that operates on the classified labels to identify the ground class. The **preprocessor** performs Doppler-shift-invariant feature extraction at the classifier input, while the postprocessor uses the stored Doppler signature to distinguish aircraft from ground returns.

![Figure 23 — Doppler-shift-invariant classifier of radar signals.](images/fig-23.png)

### Example 2: echolocating bat

The bat's biological sonar is a fascinating example of knowledge representation. Most bats use **frequency-modulated (FM, or "chirp")** signals for acoustic imaging: the instantaneous frequency varies with time. The bat broadcasts short-duration FM signals with its mouth and uses its auditory system as the receiver. Echoes are represented by neurons selective to combinations of acoustic parameters. There are three principal neural dimensions of the bat's auditory representation:

- **Echo frequency** — encoded by "place" originating in the frequency map of the cochlea and preserved as an orderly arrangement across neurons tuned to different frequencies.
- **Echo amplitude** — encoded by neurons with different dynamic ranges; manifested as amplitude tuning and as the number of discharges per stimulus.
- **Echo delay** — encoded through neural computations based on cross-correlation that produce delay-selective responses; manifested as target-range tuning.

The two principal characteristics of an echo for image formation are **spectrum** (target shape) and **delay** (target range). The bat perceives "shape" in terms of the arrival times of echoes from different reflecting surfaces (glints) within the target. Frequency information in the echo spectrum is converted into estimates of the target's time structure. Experiments on the big brown bat, *Eptesicus fuscus*, identify this conversion as parallel time-domain and frequency-to-time-domain transforms whose converging outputs create a common delay or range axis in the perceived image. Feature invariances are built into the sonar image-forming process, making it essentially independent of the target's motion and the bat's own motion.

### Final remarks

Knowledge representation is directly related to network architecture. There is no well-developed theory for optimizing the architecture of a network that must interact with an environment, nor for evaluating how architecture changes affect the representation of knowledge. Satisfactory answers are usually found through exhaustive experimental study for a specific application, with the designer becoming part of the **structural learning loop**.

*(Haykin, pp. 32–34)*

---

## 1.8 Learning Processes

Learning processes fall into two broad categories:

1. **Learning with a teacher** (supervised learning).
2. **Learning without a teacher**, which is subdivided into:
   - **reinforcement learning**;
   - **unsupervised learning**.

These forms parallel human learning.

### Learning with a teacher (supervised learning)

The teacher has knowledge of the environment, represented by a set of input–output examples. The environment itself is unknown to the network. Both the teacher and the network are exposed to a **training vector** drawn from the same environment. The teacher provides the **desired response** — the "optimum" action for that training vector. Network parameters are adjusted under the combined influence of the training vector and the **error signal**, which is the difference between the desired response and the actual response:

$$e_k = d_k - y_k$$

The adjustment is iterative, with the aim of making the network emulate the teacher; the emulation is presumed optimal in some statistical sense. Knowledge of the environment is thereby transferred to the network and stored as "fixed" synaptic weights, representing **long-term memory**. Once that condition is reached, the teacher can be dispensed with and the network can deal with the environment by itself.

![Figure 24 — Block diagram of learning with a teacher; the part of the figure representing the feedback loop is shown in blue in this copy.](images/fig-24.png)

This is the basis of **error-correction learning**. The supervised-learning process is a closed-loop feedback system, but the unknown environment is outside the loop.

A performance measure is the **mean-square error**, or the sum of squared errors over the training sample, expressed as a function of the free parameters. It can be visualized as a multidimensional **error-performance surface** (error surface), with the free parameters as coordinates. The true error surface is averaged over all possible input–output examples. Any operation under the teacher's supervision is a point on the surface. To improve, the operating point must move down successively toward a minimum — local or global. The system uses information about the **gradient** of the error surface. The gradient at a point is a vector pointing in the direction of **steepest descent**. With supervised learning from examples, the system may use an instantaneous estimate of the gradient, with example indices treated as time. This produces a motion that is typically a **"random walk"**. Nevertheless, with a suitable cost-minimizing algorithm, an adequate set of examples, and enough training time, a supervised system can usually approximate an unknown input–output mapping reasonably well.

### Learning without a teacher: reinforcement learning

In **reinforcement learning**, an input–output mapping is learned through continued interaction with the environment in order to minimize a **scalar index of performance**. Figure 25 shows a system built around a **critic** that converts a **primary reinforcement signal** from the environment into a higher-quality **heuristic reinforcement signal**. Both are scalar inputs. The system learns under **delayed reinforcement**: it observes a temporal sequence of stimuli that eventually produce the heuristic reinforcement signal.

![Figure 25 — Block diagram of reinforcement learning; the learning system and the environment are both inside the feedback loop.](images/fig-25.png)

The goal is to minimize a **cost-to-go function** — the expectation of the cumulative cost of actions over a sequence of steps, rather than simply the immediate cost. Actions taken earlier in the sequence may be the best determinants of overall behavior, and the learning system must discover them and feed them back to the environment.

Delayed-reinforcement learning is difficult for two reasons:

- There is no teacher to provide a desired response at each step.
- The delay in generating the primary reinforcement signal means the learning machine must solve a **temporal credit assignment problem**: it must assign credit and blame individually to each action in the sequence that led to the final outcome, even though the primary reinforcement may evaluate only the outcome.

Nevertheless, delayed-reinforcement learning is appealing: it lets the system interact with its environment and learn a prescribed task solely from the outcomes of its experience.

### Learning without a teacher: unsupervised learning

In **unsupervised** (self-organized) learning there is no external teacher or critic (Fig. 26). Instead, a **task-independent measure** of the quality of representation is provided, and the free parameters are optimized with respect to that measure. Once the network is tuned to the statistical regularities of the input data, it develops internal representations that encode features of the input and can create new classes automatically.

A common approach is a **competitive-learning rule**. For example, a network may have two layers: an input layer that receives the data, and a competitive layer whose neurons compete for the "opportunity" to respond to features in the input. In its simplest form the network uses a **"winner-takes-all"** strategy: the neuron with the greatest total input wins the competition and turns on, while all other neurons switch off.

![Figure 26 — Block diagram of unsupervised learning.](images/fig-26.png)

*(Haykin, pp. 34–37)*

---

## 1.9 Learning Tasks

The choice of learning rule is influenced by the learning task. The diversity of tasks reflects the universality of neural networks.

### Pattern association

An **associative memory** is a brainlike distributed memory that learns by association. Association has two forms:

- **Autoassociation** — the network stores a set of patterns by repeated presentation. It is later presented with a partial or distorted (noisy) version of a stored pattern and must retrieve (recall) the original. Autoassociation uses **unsupervised learning**.
- **Heteroassociation** — an arbitrary set of input patterns is paired with another arbitrary set of output patterns. Heteroassociation uses **supervised learning**.

Let $\mathbf{x}_k$ be a **key pattern** and $\mathbf{y}_k$ a **memorized pattern**. Pattern association is

$$\mathbf{x}_k \rightarrow \mathbf{y}_k, \qquad k = 1,2,\dots,q \tag{32}$$

where $q$ is the number of stored patterns. The key pattern determines both the storage location of $\mathbf{y}_k$ and the key for its retrieval.

In an autoassociative memory, $\mathbf{y}_k = \mathbf{x}_k$, so input and output spaces have the same dimensionality. In a heteroassociative memory, $\mathbf{y}_k \ne \mathbf{x}_k$, so the output dimensionality may or may not equal the input dimensionality.

Associative memory has two phases:

- **Storage phase** — training in accordance with Eq. (32).
- **Recall phase** — retrieval of a memorized pattern in response to a noisy or distorted key pattern.

Let the stimulus $\mathbf{x}$ be a noisy version of key pattern $\mathbf{x}_j$, producing response $\mathbf{y}$. Perfect recall requires $\mathbf{y} = \mathbf{y}_j$. If $\mathbf{y} \ne \mathbf{y}_j$ when $\mathbf{x} = \mathbf{x}_j$, the memory has made an **error in recall**.

The number $q$ of stored patterns is a direct measure of **storage capacity**. The design challenge is to make $q$ (as a percentage of the total number $N$ of neurons) as large as possible while still recalling a large fraction of the memorized patterns correctly.

![Figure 27 — Input–output relation of pattern associator.](images/fig-27.png)

### Pattern recognition

**Pattern recognition** is the process whereby a received pattern or signal is assigned to one of a prescribed number of classes. A neural network performs it by first undergoing a training session in which it is repeatedly presented with input patterns and their categories. It is then presented with a new pattern from the same population and identifies its class from information extracted during training.

Pattern recognition by a neural network is statistical: patterns are points in a multidimensional **decision space**, divided into regions, each associated with a class. **Decision boundaries** are determined by training, and their construction is statistical because of variability within and between classes.

A pattern-recognition machine using neural networks may take one of two forms:

1. **Feature extraction followed by classification.** An unsupervised network extracts features and a supervised network classifies them (Fig. 28a). A pattern is a point $\mathbf{x}$ in an $m$-dimensional observation (data) space. Feature extraction maps $\mathbf{x}$ to an intermediate point $\mathbf{y}$ in a $q$-dimensional **feature space**, with $q < m$; this is dimensionality reduction (data compression) and simplifies classification. Classification maps $\mathbf{y}$ to one of the classes in an $r$-dimensional **decision space**, where $r$ is the number of classes.
2. **A feedforward network trained with a supervised algorithm.** Feature extraction is performed by the computational units in the hidden layer(s).

![Figure 28 — Illustration of the classical approach to pattern classification.](images/fig-28.png)

### Function approximation

Consider a nonlinear input–output mapping

$$\mathbf{d} = \mathbf{f}(\mathbf{x}) \tag{33}$$

where $\mathbf{x}$ is the input and $\mathbf{d}$ the output. The vector-valued function $\mathbf{f}(\cdot)$ is unknown. To compensate, we are given a set of labeled examples:

$$\mathcal{T} = \{(\mathbf{x}_i,\mathbf{d}_i)\}_{i=1}^{N} \tag{34}$$

The task is to design a network that approximates $\mathbf{f}(\cdot)$ so that the function $\mathbf{F}(\cdot)$ actually realized by the network is close to $\mathbf{f}(\cdot)$ in a Euclidean sense over all inputs:

$$\|\mathbf{F}(\mathbf{x}) - \mathbf{f}(\mathbf{x})\| < \varepsilon \qquad \text{for all } \mathbf{x} \tag{35}$$

where $\varepsilon$ is a small positive number. If the training-sample size $N$ is large enough and the network has enough free parameters, the approximation error can be made small enough for the task.

This is a natural supervised-learning problem: $\mathbf{x}_i$ is the input and $\mathbf{d}_i$ the desired response. Conversely, supervised learning can be viewed as an approximation problem.

The approximation capability is exploited in two ways:

1. **System identification.** Let Eq. (33) describe an unknown memoryless multiple-input–multiple-output (MIMO) system ("memoryless" means time invariant). Train a network as a model of the system using the labeled examples. If $\mathbf{y}_i$ is the network output for $\mathbf{x}_i$, the error vector is $\mathbf{e}_i = \mathbf{d}_i - \mathbf{y}_i$ (Fig. 29). The error adjusts the free parameters to minimize the squared difference between the unknown system and the network in a statistical sense over the training sample.
2. **Inverse modeling.** Given a known memoryless MIMO system described by Eq. (33), construct an inverse model that produces $\mathbf{x}$ in response to $\mathbf{d}$:

$$\mathbf{x} = \mathbf{f}^{-1}(\mathbf{d}) \tag{36}$$

Here $\mathbf{f}^{-1}(\cdot)$ denotes the inverse of $\mathbf{f}(\cdot)$, not its reciprocal. The inverse may be too complex to formulate directly. Given the labeled examples, a network can approximate $\mathbf{f}^{-1}(\cdot)$ as in Fig. 30: the roles of $\mathbf{x}_i$ and $\mathbf{d}_i$ are interchanged — $\mathbf{d}_i$ is the input and $\mathbf{x}_i$ is the desired response. The error $\mathbf{e}_i$ between $\mathbf{x}_i$ and the network output adjusts the weights. Inverse modeling is typically harder than system identification because a unique solution may not exist.

![Figure 29 — Block diagram of system identification: The neural network, doing the identification, is part of the feedback loop.](images/fig-29.png)

![Figure 30 — Block diagram of inverse system modeling. The neural network, acting as the inverse model, is part of the feedback loop.](images/fig-30.png)

### Control

The control of a **plant** — a process or critical part of a system to be maintained in a controlled condition — is another learning task suited to neural networks. The brain is living proof that a generalized controller can use parallel distributed hardware, control many thousands of actuators in parallel, handle nonlinearity and noise, and optimize over a long-range planning horizon.

Figure 31 shows a feedback control system with **unity feedback** around the plant: the plant output $\mathbf{y}$ is fed back directly and subtracted from a reference signal $\mathbf{d}$. The resulting error $\mathbf{e}$ is applied to a neural controller to adjust its free parameters. The controller must supply inputs that make the plant output track the reference, i.e., it must **invert the plant's input–output behavior**.

![Figure 31 — Block diagram of feedback control system.](images/fig-31.png)

The error must propagate through the neural controller before reaching the plant. To adjust the plant's free parameters with an error-correction algorithm, we need the **Jacobian**:

$$\mathbf{J} = \left\{\frac{\partial y_k}{\partial u_j}\right\}_{j,k} \tag{37}$$

where $y_k$ is an element of the plant output $\mathbf{y}$ and $u_j$ is an element of the plant input $\mathbf{u}$. The partial derivatives depend on the plant's operating point and are not known, so one of two approaches is used:

1. **Indirect learning.** Using actual input–output measurements, first build a neural model that copies the plant. This model provides an estimate of the Jacobian, which is then used in the error-correction learning algorithm for the controller.
2. **Direct learning.** The signs of the partial derivatives are generally known and usually constant over the plant's dynamic range, so the derivatives can be approximated by their signs. Their absolute values are represented in a distributed way in the controller's free parameters. The controller then learns directly from the plant.

### Beamforming

**Beamforming** distinguishes the spatial properties of a target signal from background noise; the device is a **beamformer**. The task is compatible with feature mapping in the cortical layers of auditory systems of echolocating bats: the bat broadcasts FM sonar signals and uses its ears to focus attention on prey.

In radar and sonar, beamforming detects and tracks a target in the presence of receiver noise and interfering signals (jammers). The task is complicated because the target direction is unknown and no prior information about the interferers is available. One solution is the **generalized sidelobe canceller (GSLC)** in Fig. 32. Its components are:

- An **array of antenna elements** sampling the observation-space signal at discrete points in space.
- A **linear combiner** with fixed weights $\{w_i\}_{i=1}^{m}$, whose output acts as the desired response. It behaves like a spatial filter with a radiation pattern whose mainlobe points in a prescribed direction, where the GSLC is constrained to produce a distortionless response. Its output $d(n)$ is the desired response for the beamformer.
- A **signal-blocking matrix** $\mathbf{C}_a$ that cancels interference leaking through the sidelobes of the spatial filter.
- A **neural network** with adjustable parameters that accommodates statistical variations in the interfering signals.

The network is adjusted by an error-correcting algorithm using the error

$$e(n) = d(n) - y(n)$$

the difference between the linear combiner output $d(n)$ and the network output $y(n)$. The GSLC operates under the supervision of the linear combiner, which acts as a "teacher"; as in ordinary supervised learning, the linear combiner is outside the feedback loop acting on the network. A beamformer that uses a neural network for learning is a **neuro-beamformer**, part of the general class of **attentional neurocomputers**.

![Figure 32 — Block diagram of generalized sidelobe canceller.](images/fig-32.png)

*(Haykin, pp. 38–44)*

---

## 1.10 Concluding Remarks

The unit is motivated by the human brain, but the property of neural networks that stands out is **learning**. The book categorizes it as follows:

1. **Supervised learning** — requires a target or desired response; realizes a specific input–output mapping by minimizing a cost function.
2. **Unsupervised learning** — relies on a task-independent measure of the quality of representation; the network learns in a self-organized manner.
3. **Reinforcement learning** — performs input–output mapping through continued interaction between a learning system and its environment, minimizing a scalar index of performance.

Supervised learning needs a training sample of **labeled** examples, each consisting of an input (stimulus) and the corresponding desired (target) response. Collecting labeled examples is time-consuming and expensive, especially for large-scale problems, so labeled data are usually in short supply. Unsupervised learning uses only **unlabeled** examples, which are usually plentiful.

Between these two lies **semisupervised learning**, which uses a training sample containing both labeled and unlabeled examples. The challenge is to design a learning system that scales reasonably well for large-scale pattern-classification problems.

Reinforcement learning also lies between supervised and unsupervised learning. It operates through continuing interaction between a learning system (agent) and the environment: the system performs an action and learns from the environment's response to that action. In effect, the teacher of supervised learning is replaced by a **critic** integrated into the learning machinery.

*(Haykin, pp. 45–46)*

---

## Key takeaways

- A neural network is a **massively parallel distributed processor** of simple units that acquires knowledge through learning and stores it in **synaptic weights**.
- Its power comes from **massive parallelism** and **generalization** — reasonable outputs for unseen inputs.
- The biological inspiration is real but limited: the brain has about $10^{10}$ neurons and $6\times10^{13}$ synapses, is highly plastic, and is far more structurally complex than any artificial network.
- A neuron is modeled by weighted inputs, a bias (affine transformation), and a nonlinear activation: $v_k = \sum_j w_{kj}x_j + b_k$, $y_k = \varphi(v_k)$.
- The main activation functions are the **threshold/Heaviside**, **logistic sigmoid**, **signum**, and **hyperbolic tangent**; the stochastic neuron replaces the deterministic output with a probabilistic firing rule controlled by a pseudotemperature $T$.
- Signal-flow graphs use three rules: direction of flow, algebraic summation at a node (fan-in), and independent transmission along outgoing links (fan-out).
- A network can be described by a **block diagram** (function), an **architectural graph** (layout), or a **signal-flow graph** (complete signal flow).
- **Feedback** creates closed-loop dynamics. For a single-loop linear system the closed-loop operator is $\mathbf{A}/(1-\mathbf{AB})$; with $\mathbf{A}=w$ and $\mathbf{B}=z^{-1}$ the system is stable only for $|w|<1$.
- The three architecture classes are **single-layer feedforward**, **multilayer feedforward** (with hidden layers), and **recurrent** (with feedback loops and unit delays).
- Knowledge is represented by the network's free parameters. The four rules concern similarity, separation of classes, allocation of neurons to important features, and building in prior information and invariances.
- Similarity is measured by **Euclidean distance**, **inner product/cosine**, or **Mahalanobis distance**; prior information can be built in with **receptive fields** and **weight sharing**, and invariance by **structure**, **training**, or an **invariant feature space**.
- Learning is **supervised**, **reinforcement**, or **unsupervised**. Supervised learning follows an error surface by gradient/steepest-descent information; reinforcement learning faces delayed reinforcement and temporal credit assignment; unsupervised learning uses a task-independent quality measure and competitive learning.
- The main learning tasks are **pattern association**, **pattern recognition**, **function approximation** (system identification and inverse modeling), **control**, and **beamforming**.

---

## Syllabus checklist

| Syllabus topic | Where covered |
|---|---|
| Basics of neural networks and the human brain | 1.1, 1.2 |
| Models of a neuron | 1.3 |
| Neural networks viewed as directed graphs | 1.4 |
| Feedback | 1.5 |
| Network architectures | 1.6 |
| Knowledge representation | 1.7 |
| Learning processes | 1.8 |
| Learning tasks | 1.9 |
| *Supporting material:* summary and discussion | 1.10 |

