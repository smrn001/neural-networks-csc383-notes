# CSC383 Neural Networks — Study Notes

Exam-oriented, unit-wise notes built from **Simon Haykin, *Neural Networks and
Learning Machines*, 3rd ed.** Only the syllabus units are covered. Equations keep
the book's own numbering and notation; figures are cropped from the book.

## Download PDFs

Prebuilt PDFs for every unit are in [`pdf/`](pdf/) and are rebuilt automatically on every push.

| Unit | Topic | PDF |
|---|---|---|
| 1 | Introduction to Neural Networks | [Download PDF](pdf/unit-01.pdf) |
| 2 | Rosenblatt's Perceptron | [Download PDF](pdf/unit-02.pdf) |
| 3 | Model Building through Regression | [Download PDF](pdf/unit-03.pdf) |
| 4 | The Least-Mean-Square Algorithm | [Download PDF](pdf/unit-04.pdf) |
| 5 | Multilayer Perceptron | [Download PDF](pdf/unit-05.pdf) |
| 6 | Kernel Methods and RBF Networks | [Download PDF](pdf/unit-06.pdf) |
| 7 | Self-Organizing Maps | [Download PDF](pdf/unit-07.pdf) |
| 8 | Dynamic Driven Recurrent Networks | [Download PDF](pdf/unit-08.pdf) |
| All | Complete study notes | [Download combined PDF](pdf/CSC383-Complete-Notes.pdf) |

The latest build is also attached to the [latest GitHub release](https://github.com/smrn001/neural-networks-csc383-notes/releases/latest).

## Units

| Unit | Title | Hours | Book | Status |
|---|---|---|---|---|
| 1 | Introduction to Neural Networks | 4 | Introduction, pp. 1–46 | ✅ Complete |
| 2 | Rosenblatt's Perceptron | 3 | Ch. 1, pp. 47–67 | ✅ Complete |
| 3 | Model Building through Regression | 5 | Ch. 2, pp. 68–90 | ✅ Complete |
| 4 | The Least-Mean-Square Algorithm | 5 | Ch. 3, pp. 91–121 | ✅ Complete |
| 5 | Multilayer Perceptron | 8 | Ch. 4, pp. 122–229 | ✅ Complete |
| 6 | Kernel Methods and RBF Networks | 7 | Ch. 5, pp. 230–267 | ✅ Complete |
| 7 | Self-Organizing Maps | 6 | Ch. 9, pp. 425–474 | ✅ Complete |
| 8 | Dynamic Driven Recurrent Networks | 7 | Ch. 15, pp. 790–846 | ✅ Complete |

## Notes

- [Unit 1 — Introduction to Neural Networks](unit-01/notes.md)
- [Unit 2 — Rosenblatt's Perceptron](unit-02/notes.md)
- [Unit 3 — Model Building through Regression](unit-03/notes.md)
- [Unit 4 — The Least-Mean-Square Algorithm](unit-04/notes.md)
- [Unit 5 — Multilayer Perceptron](unit-05/notes.md)
- [Unit 6 — Kernel Methods and RBF Networks](unit-06/notes.md)
- [Unit 7 — Self-Organizing Maps](unit-07/notes.md)
- [Unit 8 — Dynamic Driven Recurrent Networks](unit-08/notes.md)

## Important Questions

Exam-ready answers written in the CSC383 format: 10-mark long-answer questions followed by 5-mark short-answer questions for each unit.

- [Unit 1 — Important Questions & Exam-Ready Answers](unit-01/important-questions.md)
- [Unit 2 — Important Questions & Exam-Ready Answers](unit-02/important-questions.md)
- [Unit 3 — Important Questions & Exam-Ready Answers](unit-03/important-questions.md)
- [Unit 4 — Important Questions & Exam-Ready Answers](unit-04/important-questions.md)
- [Unit 5 — Important Questions & Exam-Ready Answers](unit-05/important-questions.md)
- [Unit 6 — Important Questions & Exam-Ready Answers](unit-06/important-questions.md)
- [Unit 7 — Important Questions & Exam-Ready Answers](unit-07/important-questions.md)
- [Unit 8 — Important Questions & Exam-Ready Answers](unit-08/important-questions.md)

## Solutions

Worked solutions using only the question text from the linked question pages; every answer is derived from these notes and Haykin's text.

- [2078 Board Exam — Worked Solutions](solutions/2078-board-solutions.md)
- [Model Question — Worked Solutions](solutions/model-question-solutions.md)

## How to read

- Each unit is one `notes.md` with a notation table, sections in book order,
  figures with book captions, a key-takeaways section, and a syllabus checklist.
- Equation numbers such as `(4.12)` or `(11)` are the book's, not renumbered.
- Figures live in each unit's `images/` folder and use standard relative
  Markdown links, so they render in Obsidian and in any Markdown viewer.
- Page pointers like *(Haykin, p. 37)* mark the source of major results.
- PDFs live in `pdf/` and can be rebuilt locally with `node .tools/build_pdfs.mjs`
  (after `npm ci` and `npx playwright install chromium` in `.tools/`).
