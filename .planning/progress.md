# Progress ledger

Design: `.planning/design.md`

## Unit 1 — Introduction (4 hrs)

Book: Introduction, pp. 1–46 (PDF 32–77). Plan: `.planning/plan-unit-01.md`.

- Read and verified all 46 book pages against rendered images.
- Wrote `unit-01/notes.md`: 1.1–1.10, 10,339 words.
- Cropped all 32 figures; fixed the three-panel Figure 14 crop.
- Math check: 44 display + 229 inline, 0 errors.
- Figures 32/32; equations (1)–(37), no gaps or duplicates.
- Spelling normalized to American usage.
- Created `README.md` vault index.

Decisions:

- Unit 1 figures use plain book numbers (`fig-5.png`).
- Equation numbers are reproduced exactly; Unit 1 uses plain numbers.
- Figure 24's feedback loop is blue in this PDF copy although the book caption
  says red; the caption notes this.
- $e_k=d_k-y_k$ is unnumbered because the book does not number it.

## Unit 2 — Rosenblatt's Perceptron (3 hrs)

Book: Ch. 1, pp. 47–67 (PDF 78–98). Sections 1.1–1.7.

- Read and verified all 21 book pages against rendered images.
- Wrote `unit-02/notes.md`: 5,930 words, sections 1.1–1.7.
- Extended `crop_figures.py` to handle chapter-prefixed captions
  (`FIGURE 1.5` → `fig-1-5.png`) and reject body references such as
  "Figure 1.5a depicts …".
- Cropped Figures 1.1–1.10. Manual overrides added for the multi-panel
  Figures 1.4, 1.5, 1.9 and 1.10.
- Math check: 57 display + 268 inline, 0 errors.
- Figures 10/10; equations (1.1)–(1.42), no gaps or duplicates.
- Reproduced Table 1.1 as a callout.

Decisions:

- Section numbers in the note are the book's Chapter 1 numbers, matching the
  equation and figure numbering.
- Eq. (1.25) prints a stray `x` instead of `dx` in one integral in this copy;
  the note uses `d\mathbf{x}` throughout.
- Eq. (1.21) is labeled as the quantized desired response; Table 1.1 repeats
  the same definition, as in the book.

## Unit 3 — Model Building through Regression (5 hrs)

Book: Ch. 2, pp. 68–90 (PDF 99–121). Sections 2.1–2.9.

- Read and verified all 23 book pages against rendered images.
- Wrote `unit-03/notes.md`: 8,553 words, sections 2.1–2.9.
- Cropped Figures 2.1–2.5. Manual overrides added for the two-panel
  Figures 2.1 and 2.4 and for the label room in Fig. 2.5.
- Math check: 70 display + 376 inline, 0 errors.
- Figures 5/5; equations (2.1)–(2.57), no gaps or duplicates.
- Reproduced the blue-box statements as callouts and Fig. 2.5's
  explanatory notes.

Decisions:

- This PDF copy garbles the leading `1/N` in Eqs. (2.30) and (2.31) into a
  dash and adds a spurious second summation in (2.30). The note uses the
  time-averaged forms `(1/N) ∑ x_i x_i^T` and `(1/N) ∑ x_i d_i`, which are
  the forms required by the normal equation (2.33).
- The printed Eq. (2.23) sums `w_k^2` with index `i = 1`; the note uses
  `k = 1`.
- The printed book labels both the bias and the variance equations
  `(2.49)`, leaving `(2.48)` unused. The note assigns the bias to `(2.48)`
  and the variance to `(2.49)`, and flags the defect in a callout.
- The decomposition line above Eq. (2.43) prints `d - f(x,T)` on the left,
  but the expansion is for `d - F(x,T)`; the note uses `F`.
- Eq. (2.26) is printed with `max` rather than `arg max`; the note follows
  the printed form.
- The MDL data sequence is printed in italic `d`, as in the book; the note
  warns that it is not the desired response.

## Unit 4 — The Least-Mean-Square Algorithm (5 hrs)

Book: Ch. 3, pp. 91–121 (PDF 122–152). Sections 3.1–3.14.

- Read and verified all 31 book pages against rendered images.
- Wrote `unit-04/notes.md`: 11,968 words, sections 3.1–3.14.
- Cropped Figures 3.1–3.9. Manual overrides added for the two-panel
  Figures 3.1 and 3.2 and for the side-captioned Figures 3.6 and 3.7.
- Math check: 112 display + 468 inline, 0 errors.
- Figures 9/9; equations (3.1)–(3.72), no gaps or duplicates.
- Reproduced Tables 3.1 and 3.2 as callouts.

Decisions:

- Eq. (3.35) is the error definition $e(n)=d(n)-\mathbf{x}^T(n)\hat{\mathbf{w}}(n)$;
  the weight update is Eq. (3.37). An earlier planning note had mislabeled (3.35)
  as the update; the note follows the printed equations.
- Eq. (3.14) is numbered even though its tag is faint in the rendered page; the
  text explicitly refers to “Eq. (3.14)”.
- The Langevin driving noise variance is printed as $\eta^2 J_{\min}\lambda_k$;
  the note follows that form.
- Figures 3.6 and 3.7 include the plotted title because the book sets it above
  the axes; the left column caption is excluded.

## Next

Unit 5 — Multilayer Perceptron (8 hrs, Haykin Ch. 4, pp. 122–229).

---

## Unit 5 — Multilayer Perceptron (8 hrs)

Book: Ch. 4, pp. 122–229 (PDF 153–260). Sections 4.1–4.20.

- Read and verified all 108 book pages against rendered images.
- Wrote `unit-05/notes.md`: 29,103 words, sections 4.1–4.20.
- Cropped all 30 figures (4.1–4.30). Manual overrides added for multi-panel
  Figures 4.2, 4.8, 4.9, 4.11, 4.12, 4.13, and the side-captioned Figure 4.18.
- Math check: 206 display + 1,121 inline expressions, 0 errors.
- Figures 30/30; equations (4.1)–(4.171), no gaps or duplicates.
- Reproduced Tables 4.1–4.4 as Markdown tables with captions and page pointers.

Decisions:

- Figure 4.2 (side-by-side panels) crop keeps both panels and their (a)/(b) labels.
- Figure 4.8 (stacked panels a,b) and Figure 4.9 (three panels a,b,c) required
  manual bounding boxes to capture full extent including panel labels.
- Figure 4.11 (four-panel normalization diagram) required manual override to
  include all panels and flow arrows.
- Figures 4.12 and 4.13 (learning curve above testing result) needed manual
  boxes to include both sub-figures.
- Figure 4.18 (four trial rows with multifold caption to the right) required
  manual override to capture the full diagram.
- Eq. (4.75) printed with "$>$" for the second Robbins–Monro condition; corrected
  to "$<$" since the sum of squared rates must be finite.
- Eq. (4.58) omitted a closing parenthesis before $\mathbf{F}'$; restored from
  context so the error vector multiplies the derivative.
- Eq. (4.76) first line printed $\mathbf{x}(n)+1$; corrected to $\mathbf{x}(n+1)$.
- Table 4.4's $O(m(m+N))$ had a dropped $+$ in the text layer; restored from page image.
- Eq. (4.171) underbrace labels jumbled in text layer; order corrected to
  optimization, estimation, approximation from the page image.
- All equations preserve Haykin's notation: $\varphi$ for activation, $v_j$ for
  induced local field, $\delta_j$ for local gradient, $\mathbf{w}$ bold for weight
  vector, $\mathcal{E}_{\text{av}}$ for empirical risk.

## Next

Unit 6 — Kernel Methods and RBF Networks (7 hrs, Haykin Ch. 5, pp. 230–267).

---

## Unit 6 — Kernel Methods and Radial-Basis Function Networks (7 hrs)

Book: Ch. 5, pp. 230–267 (PDF 261–298). Sections 5.1–5.11.

- Read and verified all 38 book pages against rendered images.
- Wrote `unit-06/notes.md`: 3,701 words, sections 5.1–5.11.
- Cropped all 7 figures (5.1–5.7). Manual overrides added for multi-panel
  Figures 5.1, 5.2, 5.5, 5.6, 5.7 and Table 5.1.
- Math check: 37 display + 154 inline expressions, 0 errors.
- Figures 7/7; 27 key equations tagged (5.2)–(5.65); Table 5.1 reproduced.

Decisions:

- Figure 5.1 (three-panel separability) manual crop to include all panels.
- Figure 5.2 (two-panel XOR) manual crop for side-by-side (a)/(b).
- Figure 5.5/5.6 (learning curve + decision boundary) manual boxes for both sub-figures.
- Figure 5.7 (two-panel receptive field) manual crop for both panels.
- Table 5.1 (XOR hidden functions) reproduced as Markdown table.
- Eq. (5.31, 5.34) and (5.59, 5.60) kept as combined tags per book.
- RLS derivation (Eqs. 5.30–5.43) presented as algorithmic steps.
- Kernel regression (Eqs. 5.55–5.65) linked to normalized RBF networks.

## Next

Unit 7 — Self-Organizing Maps (6 hrs, Haykin Ch. 9, pp. 425–474).

---

## Unit 7 — Self-Organizing Maps (6 hrs)

Book: Ch. 9, pp. 425–474 (PDF 456–505). Sections 9.1–9.10.

- Read and verified all 50 book pages against rendered images.
- Wrote `unit-07/notes.md`: 3,163 words, sections 9.1–9.10.
- Cropped all 15 figures (9.1–9.15). Manual overrides added for multi-panel
  Figures 9.1, 9.2, 9.7, 9.8, 9.9, 9.10, 9.11, 9.12, 9.13, 9.14, 9.15.
- Math check: 22 display + 139 inline expressions, 0 errors.
- Figures 15/15; 22 key equations tagged (9.3)–(9.70); Tables 9.1–9.2 reproduced.

Decisions:

- Figure 9.1 (schematic) and 9.2 (lattice diagram) full-page manual crops.
- Figure 9.7 (two panels: linear/nonlinear mapping) manual crop.
- Figures 9.8 and 9.9 (four-panel lattice evolution each) manual crops for all panels.
- Figure 9.10 (feature map with labels) and 9.11 (semantic map) manual crops.
- Figures 9.12 and 9.13 (two-panel hierarchical VQ) manual crops.
- Figure 9.14 (multi-plot vs distance r) and 9.15 (24×24 lattice evolution) manual crops.
- Table 9.1 (SOM ↔ encoder-decoder correspondence) and 9.2 (animal attributes) reproduced.
- Eq. (9.6, 9.14), (9.27, 9.28, 9.29), (9.55, 9.56), (9.58, 9.59) kept as combined tags per book.
- SOM algorithm presented as three steps: competition, cooperation, adaptation.
- Properties derived from noisy encoder–decoder model (Fig. 9.6).
- Kernel SOM updates derived from mutual information maximization and KL divergence minimization.

## Next

Unit 8 — Dynamic Driven Recurrent Networks (7 hrs, Haykin Ch. 15, pp. 790–846).

---

## Unit 8 — Dynamic Driven Recurrent Networks (7 hrs)

Book: Ch. 15, pp. 790–846 (PDF 821–877). Sections 15.1–15.14.

- Read and verified all 57 book pages against rendered images.
- Wrote `unit-08/notes.md`: comprehensive notes, sections 15.1–15.14.
- Cropped all 18 figures (15.1–15.18) at 300 DPI; re-verified page-by-page (fixed off-by-one page index and clipped labels, December 2026).
- Math check: 27 display + 104 inline expressions, 0 errors.
- Figures 18/18; 27 key equations tagged (15.1)–(15.56); Tables 15.1–15.2 reproduced.

Decisions:

- Figures 15.1–15.6 (architectures) cropped to diagram areas.
- Figure 15.7 (Turing machine) and 15.8 (Theorems I/II) full manual crops.
- Figure 15.9 (two-panel BPTT unfolding) manual crop for both panels.
- Figures 15.12 (vanishing gradients), 15.13 (state-space), 15.14 (closed-loop EKF) manual crops.
- Figure 15.16 (error curves), 15.17 (adaptive critic), 15.18 (neurocontrol) manual crops.
- Tables 15.1 (RTRL summary) and 15.2 (EKF summary) reproduced as Markdown.
- Eq. (15.6, 15.14), (15.27, 15.28, 15.29), (15.31, 15.34) kept as combined tags per book.
- BPTT presented as epochwise, truncated, and ordered-derivative variants.
- RTRL complexity $O(q^2 W)$ noted; DEKF block-diagonal approximation for efficiency.
- Vanishing gradient explained via Jacobian spectral radius; mitigation strategies listed.
- EKF training framed as weight-state estimation; DEKF for decoupled neurons.
- Neurocontrol case study: MRAC with RNN inverse model.

---

All 8 syllabus units complete. Total: 8 units, ~80k words, 130+ figures, 1000+ equations.
