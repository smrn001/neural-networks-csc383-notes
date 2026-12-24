# Unit 1 Notes — Implementation Plan

> For the executor: build `unit-01/notes.md` and its figures, following the design
> in `.planning/design.md`. Steps use `- [ ]` checkboxes.

**Goal:** Produce a complete, exam-ready Unit 1 note ("Introduction to Neural
Networks", 4 hrs) from Haykin 3e pp. 1–46, with correct LaTeX and book figures.

**Architecture:** One Markdown file in book section order, with figures cropped
from rendered PDF pages into `unit-01/images/`. Every equation is verified
against a page image; the PDF text layer is used only for outline and wording.

**Tech Stack:** PyMuPDF (rendering/cropping), Python stdlib, KaTeX (math check),
Obsidian-flavoured Markdown.

**Spec:** `.planning/design.md`

## Global Constraints

- Source: Haykin, *Neural Networks and Learning Machines*, 3rd ed., only.
- Book pages 1–46 = PDF pages 32–77.
- Preserve book equation numbers: Unit 1 uses plain numbers, e.g. `\tag{11}`.
- Preserve notation: `w_{kj}`, `v_k`, `\varphi(\cdot)`, `y_k`, `\eta`.
- One `notes.md` per unit; figures in `images/` with relative Markdown links.
- No invented examples, exercises, or outside theory.

## Review Focus

- Equations with piecewise cases (threshold, signum, stochastic neuron) are the
  most likely to be transcribed wrongly — verify each against the page image.
- Figure crops that cut axis labels or captions — check every crop visually.
- Symbol drift between sections (e.g. `\mathbf{x}` vs `x`) — keep one notation.
- Claims about the brain/biology must stay within what Haykin states.

---

### Task 0: Tooling and note skeleton

**Files:**
- Create: `.tools/render_pages.py`
- Create: `.tools/crop_figures.py`
- Create: `unit-01/notes.md` (header + empty section headings)
- Create: `unit-01/images/`

- [ ] **Step 1:** Write `render_pages.py` that renders PDF pages 32–77 at 200 DPI
  into `.planning/pages/unit-01/pXX.png`.
- [ ] **Step 2:** Run it; confirm 46 PNGs exist and page 32 is legible.
- [ ] **Step 3:** Write `crop_figures.py` that finds `FIGURE n` caption blocks,
  unions nearby vector drawings, pads 24 pt, and saves
  `unit-01/images/fig-n.png` at 300 DPI.
- [ ] **Step 4:** Run it; generate a contact sheet and inspect; fix bad crops via
  a per-figure override dictionary.
- [ ] **Step 5:** Create `notes.md` with title, metadata, syllabus topic list,
  and section headings I.1–I.9. Verify it opens and renders in Obsidian.

### Task 1: Sections I.1–I.2 (What is a neural network; the human brain)

**Files:** Modify `unit-01/notes.md`; figures 1–4.

- [ ] Read PDF pages 32–41 as images.
- [ ] Write I.1: definition, benefits (1–9), brain-style vs. computer, examples.
- [ ] Write I.2: brain structure levels, neuron anatomy, synapse, plasticity,
  topographic maps, comparison with digital computers.
- [ ] Embed Figures 1–4 with book captions.
- [ ] Verify every equation/number (e.g. 10^11 neurons, 10^4 synapses) against
  the pages.

### Task 2: Section I.3 (Models of a neuron)

**Files:** Modify `unit-01/notes.md`; figures 5–8.

- [ ] Read PDF pages 41–46 as images.
- [ ] Write the three basic elements, nonlinear model, Eqs. (1)–(7).
- [ ] Write affine transformation and expanded model, `w_{k0}=b_k`.
- [ ] Write activation functions: threshold Eq. (8), output Eq. (9), induced
  field Eq. (10), sigmoid Eq. (11), signum Eq. (12), tanh Eq. (13).
- [ ] Write stochastic model, Eqs. (14)–(15), temperature `T`.
- [ ] Embed Figures 5–8.
- [ ] Check every piecewise equation against the page image.

### Task 3: Sections I.4–I.5 (Directed graphs; feedback)

**Files:** Modify `unit-01/notes.md`; figures 9–18.

- [ ] Read PDF pages 46–52 as images.
- [ ] Write signal-flow graph rules 1–3, synaptic vs. activation links.
- [ ] Write feedback loop, open-loop vs. closed-loop operator, Eq. (16)–(17),
  `A/(1-AB)`, stability, example with `w` and `z^{-1}`.
- [ ] Write positive/negative feedback and the potential instability argument.
- [ ] Embed Figures 9–18.

### Task 4: Section I.6 (Network architectures)

**Files:** Modify `unit-01/notes.md`; figures 19–22.

- [ ] Read PDF pages 52–55 as images.
- [ ] Write single-layer feedforward, multilayer feedforward (hidden neurons,
  fully connected), recurrent networks (feedback paths, unit delays).
- [ ] Embed Figures 19–22.

### Task 5: Section I.7 (Knowledge representation)

**Files:** Modify `unit-01/notes.md`; figures 23–26.

- [ ] Read PDF pages 55–65 as images.
- [ ] Write the four rules of knowledge representation.
- [ ] Write similarity: Euclidean distance Eq. (25), inner product, cosine,
  Mahalanobis distance Eq. (26).
- [ ] Write how to build prior information and invariances (structure, training,
  invariant feature space), weight sharing.
- [ ] Write Examples 1–2 (autoregressive model, echolocating bat) briefly.
- [ ] Embed Figures 23–26.

### Task 6: Section I.8 (Learning processes)

**Files:** Modify `unit-01/notes.md`; figures 27–28.

- [ ] Read PDF pages 65–69 as images.
- [ ] Write learning with a teacher, error-correction learning, Eqs. (27)–(30),
  learning-rate parameter.
- [ ] Write learning without a teacher: reinforcement and unsupervised learning.
- [ ] Embed Figures 27–28.

### Task 7: Section I.9 (Learning tasks)

**Files:** Modify `unit-01/notes.md`; figures 29–32.

- [ ] Read PDF pages 69–75 as images.
- [ ] Write pattern association (auto/hetero), pattern recognition, function
  approximation (system identification, inverse modeling), control, beamforming.
- [ ] Embed Figures 29–32.
- [ ] Write Key Takeaways and the syllabus checklist.

### Task 8: Verification and hand-off

- [ ] Math check: extract every `$...$`/`$$...$$` block and render with KaTeX;
  zero errors.
- [ ] Figure check: all 32 figures exist, no cut-off labels, captions match.
- [ ] Content check: every syllabus topic mapped to a section.
- [ ] Notation check: `w_{kj}`, `v_k`, `\varphi` used consistently.
- [ ] Create root `README.md` index with Unit 1 marked complete.
- [ ] Report word count and known limitations; pause for user feedback.
