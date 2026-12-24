# Design — CSC383 Neural Networks Study Notes (Haykin 3e)

Date: 2026-12-06
Status: awaiting approval

## Intent

Build complete, exam-oriented, unit-wise notes for the CSC383 syllabus, derived
**only** from Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed.
The notes are read in Obsidian, so they must be plain Markdown with working
LaTeX and locally stored figures. They should follow the book's notation,
symbols, equation numbering, and section order, while explaining ideas in
clearer, more compact prose than the book.

## Audience and use

Samir, 6th semester, exam preparation. Used for a first full read and later
targeted revision. Book page pointers are included so any statement can be
checked against the source. The notes are not a verbatim reproduction and do
not replace the book.

## Scope mapping (syllabus → book)

| Unit | Syllabus title | Hrs | Book location | Book pages | PDF pages |
|---|---|---|---|---|---|
| 1 | Introduction to Neural Network | 4 | Introduction | 1–46 | 32–77 |
| 2 | Rosenblatt's Perceptron | 3 | Ch. 1 | 47–67 | 78–98 |
| 3 | Model Building through Regression | 5 | Ch. 2 | 68–90 | 99–121 |
| 4 | The Least-Mean-Square Algorithm | 5 | Ch. 3 | 91–121 | 122–152 |
| 5 | Multilayer Perceptron | 8 | Ch. 4 | 122–229 | 153–260 |
| 6 | Kernel Methods and RBF Networks | 7 | Ch. 5 | 230–267 | 261–298 |
| 7 | Self-Organizing Maps | 6 | Ch. 9 | 425–474 | 456–505 |
| 8 | Dynamic Driven Recurrent Networks | 7 | Ch. 15 | 790–846 | 821–877 |

Total: 45 credit hours, ~375 book pages. Chapters outside this table (SVM,
regularization theory, PCA, etc.) are out of scope.

## Deliverables

```
notes-samir/
├── README.md                 # vault index: units, status, links
├── unit-01/
│   ├── notes.md
│   └── images/
│       └── fig-<bookfig>.png
├── unit-02/ ...
└── unit-08/ ...
```

- One `notes.md` per unit (chosen by user).
- Figures stored per unit, referenced with standard Markdown relative paths so
  they work in Obsidian and any Markdown viewer.
- `README.md` at root as a progress index.

## Structure of each `notes.md`

1. **Header**: unit number/title, credit hours, book chapter and page range,
   the exact syllabus topic list.
2. **Notation box**: only symbols introduced in that unit, in a table.
3. **Sections in book order**, using the book's own headings. Each section has:
   - concise explanation of the concept (original wording, book meaning);
   - definitions highlighted in an Obsidian callout;
   - equations with the book's own numbers, e.g. `$$ ... \tag{4.12} $$`;
   - derivations worked step by step wherever the book derives a result;
   - every relevant figure, cropped from the book, with its book caption;
   - a page pointer such as `*(Haykin, p. 37)*` after major results.
4. **Key takeaways**: a short bullet summary of the unit's results.
5. **Syllabus checklist**: every syllabus topic → section where it is covered.

## Style and notation rules

- Preserve Haykin's notation exactly: `w_{kj}` (neuron *k*, input *j*), `v_k`
  induced local field, `\varphi(\cdot)` activation, `y_k`, `\eta` learning
  rate, etc.
- Vectors/matrices in bold, following the book: `\mathbf{x}`, `\mathbf{w}`,
  `\mathbf{R}`.
- Equation numbers are copied from the book. Unnumbered equations stay
  unnumbered; no invented numbering.
- Book terminology is used throughout ("induced local field", "synaptic
  weight", "credit assignment", ...).
- No knowledge from other textbooks, papers, blogs, or model memory is added.
- Short quotations are allowed for definitions; the rest is paraphrased.
- Obsidian callouts (`> [!note]`, `> [!important]`) used sparingly for
  definitions and must-know results.

## Figures

- Cropped from rendered PDF pages at 300 DPI (vector source → sharp images).
- File names follow book figure numbers: `fig-1-5.png`, `fig-4-12.png`.
  Unit 1 figures use their plain numbers (`fig-5.png`).
- Embedded as:
  `![Figure 1.5 — Nonlinear model of a neuron](images/fig-1-5.png)`
- Every crop is checked on a contact sheet for cut-off labels; bad crops are
  adjusted manually.

## Production method (chosen approach A)

1. Extract the page text layer to build an outline and locate sections.
2. Render the relevant book pages at 200–300 DPI and read them as images.
3. Write the notes section by section from the verified pages.
4. Crop figures; inspect contact sheets; correct bounding boxes.
5. Validate all math with a KaTeX/MathJax render pass.
6. Check the syllabus checklist, then hand over the unit for review.

Approaches rejected: text-layer-only drafting (mangles subscripts and
equations) and automatic math OCR (unreliable for this book's notation).

## Verification per unit

- [ ] Every syllabus topic covered, in syllabus order.
- [ ] Every equation checked against the page image; numbers match the book.
- [ ] Every relevant figure embedded, legible, correctly captioned.
- [ ] All math renders without errors in a KaTeX/MathJax check.
- [ ] No content from outside Haykin 3e.
- [ ] Image paths resolve; page pointers are correct.
- [ ] Notes are self-contained enough to revise without opening the book.

## Non-goals and anti-goals

- Not a verbatim transcription of the book.
- No extra examples, exercises, or "exam tips" unless requested later.
- No coverage of out-of-syllabus chapters.
- Anti-goal: notes that look complete but contain plausible-but-wrong
  equations or notation drift.

## Build order

Unit 1 first as the calibration unit → review/feedback → Units 2–8 in order.
Each unit is delivered as a finished `notes.md` plus its images.
