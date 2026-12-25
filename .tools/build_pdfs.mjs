#!/usr/bin/env node
/**
 * Build print-ready PDFs for the CSC383 study notes.
 *
 * Outputs:
 *   pdf/unit-01.pdf ... pdf/unit-08.pdf
 *   pdf/CSC383-Complete-Notes.pdf
 *
 * Usage:
 *   node .tools/build_pdfs.mjs            # all units + combined PDF
 *   node .tools/build_pdfs.mjs --unit=5   # just one unit (for quick checks)
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import MarkdownIt from "markdown-it";
import katex from "katex";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const TOOLS = path.join(ROOT, ".tools");
const OUT_DIR = path.join(ROOT, "pdf");

const UNITS = [
  {
    num: 1,
    title: "Introduction to Neural Networks",
    book: "Introduction, pp. 1–46",
  },
  {
    num: 2,
    title: "Rosenblatt's Perceptron",
    book: "Ch. 1, pp. 47–67",
  },
  {
    num: 3,
    title: "Model Building through Regression",
    book: "Ch. 2, pp. 68–90",
  },
  {
    num: 4,
    title: "The Least-Mean-Square Algorithm",
    book: "Ch. 3, pp. 91–121",
  },
  {
    num: 5,
    title: "Multilayer Perceptron",
    book: "Ch. 4, pp. 122–229",
  },
  {
    num: 6,
    title: "Kernel Methods and RBF Networks",
    book: "Ch. 5, pp. 230–267",
  },
  {
    num: 7,
    title: "Self-Organizing Maps",
    book: "Ch. 9, pp. 425–474",
  },
  {
    num: 8,
    title: "Dynamic Driven Recurrent Networks",
    book: "Ch. 15, pp. 790–846",
  },
];

const MATH_TOKEN_RE = /ZZZMATH(\d+)ZZZ/g;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function stripLeadingTitle(markdown) {
  return markdown.replace(/^#\s+[^\n]*\n+/, "");
}

function expandCallouts(markdown) {
  return markdown
    .split("\n")
    .map((line) =>
      line.replace(
        /^(>\s*)\[!([A-Za-z0-9_-]+)\]\s*(.*)$/,
        (_, prefix, type, title) => {
          const clean = title.trim();
          const label = clean
            ? clean
            : type.charAt(0).toUpperCase() + type.slice(1);
          return `${prefix}**${label}**`;
        }
      )
    )
    .join("\n");
}

function extractMath(markdown) {
  const items = [];

  let text = markdown.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => {
    const id = items.length;
    items.push({ tex, display: true });
    return `\n\nZZZMATH${id}ZZZ\n\n`;
  });

  text = text.replace(/(?<!\\)\$([^$\n]+?)(?<!\\)\$/g, (_, tex) => {
    const id = items.length;
    items.push({ tex, display: false });
    return `ZZZMATH${id}ZZZ`;
  });

  return { text, items };
}

function makeMathRenderer(items) {
  const cache = new Map();

  function renderItem(id) {
    const index = Number(id);
    const item = items[index];
    if (!item) {
      throw new Error(`Unknown math placeholder: ${id}`);
    }
    if (!cache.has(index)) {
      try {
        cache.set(
          index,
          katex.renderToString(item.tex.trim(), {
            displayMode: item.display,
            throwOnError: true,
            strict: "ignore",
          })
        );
      } catch (err) {
        throw new Error(
          `KaTeX failed for ${item.display ? "display" : "inline"} math "${item.tex
            .trim()
            .slice(0, 160)}": ${err.message}`
        );
      }
    }
    return cache.get(index);
  }

  function renderText(text) {
    return escapeHtml(text).replace(MATH_TOKEN_RE, (_, id) =>
      renderItem(id)
    );
  }

  function restoreHtml(html) {
    // Turn standalone display-math placeholders into block equations.
    html = html.replace(
      /<p>\s*ZZZMATH(\d+)ZZZ\s*<\/p>/g,
      (match, id) => {
        if (!items[Number(id)]?.display) return match;
        return `<div class="equation">${renderItem(id)}</div>`;
      }
    );
    return html.replace(MATH_TOKEN_RE, (_, id) => renderItem(id));
  }

  return { renderText, restoreHtml };
}

function createMarkdown() {
  const md = new MarkdownIt({
    html: false,
    linkify: false,
    typographer: false,
    breaks: false,
  });

  md.renderer.rules.image = (tokens, idx, options, env, self) => {
    const token = tokens[idx];
    const src = token.attrGet("src");
    if (!src) return self.renderToken(tokens, idx, options);

    const imagePath = path.resolve(env.unitDir, src);
    if (!fs.existsSync(imagePath)) {
      throw new Error(`Missing image: ${imagePath}`);
    }

    const ext = path.extname(imagePath).toLowerCase();
    const mime =
      ext === ".jpg" || ext === ".jpeg"
        ? "image/jpeg"
        : ext === ".webp"
          ? "image/webp"
          : "image/png";
    const dataUri = `data:${mime};base64,${fs
      .readFileSync(imagePath)
      .toString("base64")}`;

    const rawAlt = token.content || "";
    const captionHtml = env.math.renderText(rawAlt);
    const plainAlt = rawAlt.replace(MATH_TOKEN_RE, (_, id) => {
      return env.items[Number(id)]?.tex.replace(/\s+/g, " ").trim() || "";
    });

    return (
      `<figure>` +
      `<img src="${dataUri}" alt="${escapeHtml(plainAlt)}">` +
      `<figcaption>${captionHtml}</figcaption>` +
      `</figure>`
    );
  };

  return md;
}

function renderUnitBody(unit) {
  const unitDir = path.join(ROOT, `unit-0${unit.num}`);
  const sourcePath = path.join(unitDir, "notes.md");
  const raw = fs.readFileSync(sourcePath, "utf8");
  const withCallouts = expandCallouts(stripLeadingTitle(raw));
  const { text, items } = extractMath(withCallouts);
  const math = makeMathRenderer(items);
  const md = createMarkdown();
  const env = { unitDir, items, math };
  const html = math.restoreHtml(md.render(text, env));
  return html;
}

function unitCoverHtml(unit) {
  return `
  <section class="cover">
    <p class="eyebrow">CSC383 · Neural Networks</p>
    <div class="cover-rule"></div>
    <p class="unit-number">Unit ${unit.num}</p>
    <h1>${escapeHtml(unit.title)}</h1>
    <p class="book-source">${escapeHtml(unit.book)}</p>
    <p class="cover-note">Exam-oriented study notes based on<br>
      Simon Haykin, <em>Neural Networks and Learning Machines</em>, 3rd ed.</p>
  </section>`;
}

function mainCoverHtml() {
  return `
  <section class="cover main-cover">
    <p class="eyebrow">CSC383 · Neural Networks</p>
    <div class="cover-rule"></div>
    <h1>Complete Study Notes</h1>
    <p class="subtitle">All eight syllabus units</p>
    <p class="book-source">Simon Haykin · <em>Neural Networks and Learning Machines</em> · 3rd ed.</p>
    <p class="cover-note">Equation numbering and notation follow the textbook.<br>
      Figures are reproduced from the book for study use.</p>
  </section>`;
}

function katexCss() {
  const distDir = path.join(TOOLS, "node_modules", "katex", "dist");
  const cssPath = path.join(distDir, "katex.min.css");
  let css = fs.readFileSync(cssPath, "utf8");

  css = css.replace(/url\(fonts\/([^)]+)\)/g, (_, rawFile) => {
    const file = rawFile.replaceAll('"', "").replaceAll("'", "");
    const fontPath = path.join(distDir, "fonts", file);
    const ext = path.extname(file).slice(1).toLowerCase();
    const mime =
      ext === "woff2"
        ? "font/woff2"
        : ext === "woff"
          ? "font/woff"
          : "font/ttf";
    const data = fs.readFileSync(fontPath).toString("base64");
    return `url(data:${mime};base64,${data})`;
  });

  return css;
}

function printCss() {
  return `
@page { size: A4; }

* { box-sizing: border-box; }

html {
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

body {
  margin: 0;
  font-family: "Noto Sans", "Liberation Sans", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.8pt;
  line-height: 1.48;
  color: #1f2937;
  background: #ffffff;
}

p { margin: 0 0 0.62em; orphans: 2; widows: 2; }

.cover {
  min-height: 247mm;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 10mm 4mm 16mm;
  break-after: page;
  page-break-after: always;
}

.cover .eyebrow {
  margin: 0;
  font-size: 10pt;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #2563eb;
  font-weight: 700;
}

.cover-rule {
  width: 28mm;
  height: 2.2mm;
  background: #1d4ed8;
  border-radius: 2mm;
  margin: 8mm 0 10mm;
}

.cover .unit-number {
  margin: 0 0 2mm;
  font-size: 13pt;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #475569;
  text-transform: uppercase;
}

.cover h1 {
  margin: 0 0 6mm;
  max-width: 155mm;
  font-size: 30pt;
  line-height: 1.14;
  color: #0f172a;
  letter-spacing: -0.015em;
}

.cover.main-cover h1 {
  font-size: 34pt;
}

.cover .subtitle {
  margin: 0 0 4mm;
  font-size: 15pt;
  color: #334155;
}

.cover .book-source {
  margin: 0 0 12mm;
  padding-top: 5mm;
  border-top: 1px solid #cbd5e1;
  max-width: 135mm;
  font-size: 11pt;
  color: #334155;
}

.cover .cover-note {
  margin: 0;
  max-width: 128mm;
  font-size: 9.5pt;
  line-height: 1.55;
  color: #64748b;
}

.unit-section {
  break-before: page;
  page-break-before: always;
}

.unit-section .cover {
  min-height: 240mm;
}

h2, h3, h4 {
  color: #123b5c;
  line-height: 1.25;
  break-after: avoid;
  page-break-after: avoid;
}

h2 {
  margin: 1.35em 0 0.55em;
  padding-bottom: 0.22em;
  border-bottom: 1.4px solid #93b4cc;
  font-size: 16pt;
}

h3 {
  margin: 1.05em 0 0.42em;
  font-size: 12.2pt;
}

h4 {
  margin: 0.9em 0 0.35em;
  font-size: 10.7pt;
}

h2 + h3, h2 + p, h3 + p, h4 + p {
  margin-top: 0.15em;
}

strong { color: #0f172a; }
em { color: inherit; }

ul, ol {
  margin: 0.35em 0 0.8em;
  padding-left: 1.55em;
}

li { margin: 0.16em 0; }
li > p { margin: 0.18em 0; }

hr {
  border: 0;
  border-top: 1px solid #d7e0e8;
  margin: 1.15em 0;
}

blockquote {
  margin: 0.8em 0;
  padding: 0.55em 0.85em;
  border-left: 3px solid #3b82f6;
  background: #f3f7fb;
  color: #243746;
  border-radius: 0 3px 3px 0;
}

blockquote p:last-child { margin-bottom: 0; }
blockquote strong:first-child { color: #0b4a7a; }

figure {
  margin: 0.9em 0 1.05em;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}

figure img {
  display: block;
  max-width: 100%;
  max-height: 128mm;
  width: auto;
  height: auto;
  margin: 0 auto;
}

figcaption {
  max-width: 92%;
  margin: 0.42em auto 0;
  font-size: 8.4pt;
  line-height: 1.38;
  color: #4b5563;
  text-align: center;
}

.equation {
  margin: 0.65em 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

.katex { font-size: 1em; }

.katex-display {
  margin: 0.55em 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

table {
  width: 100%;
  margin: 0.7em 0 1em;
  border-collapse: collapse;
  font-size: 8.35pt;
  line-height: 1.34;
}

thead { display: table-header-group; }

tr {
  break-inside: avoid;
  page-break-inside: avoid;
}

th {
  background: #e8f0f7;
  color: #0f3d5e;
  font-weight: 700;
  text-align: left;
}

th, td {
  border: 0.6px solid #b9c9d6;
  padding: 3.4px 5.5px;
  vertical-align: top;
  overflow-wrap: anywhere;
  word-break: normal;
}

td .katex, th .katex { font-size: 0.98em; }
`;

}

function buildHtml({ unit = null, body }) {
  const css = `${katexCss()}\n${printCss()}`;

  if (!unit) {
    const combined = `${mainCoverHtml()}\n${body}`;
    return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSC383 Neural Networks — Complete Study Notes</title>
<style>${css}</style>
</head>
<body>${combined}</body>
</html>`;
  }

  const title = `CSC383 Unit ${unit.num} — ${unit.title}`;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>${css}</style>
</head>
<body>
${unitCoverHtml(unit)}
${body}
</body>
</html>`;
}

const FOOTER_TEMPLATE = `
<div style="width:100%; font-family: Arial, Helvetica, sans-serif; font-size:8px; color:#64748b; padding:0 17mm; display:flex; justify-content:space-between; align-items:center;">
  <span>CSC383 Neural Networks · Study Notes</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>`;

const HEADER_TEMPLATE = `<span></span>`;

async function renderPdf(browser, html, outputPath) {
  const page = await browser.newPage();
  try {
    await page.emulateMedia({ media: "print" });
    await page.setContent(html, { waitUntil: "load", timeout: 180_000 });
    await page.evaluate(async () => {
      if (document.fonts?.ready) await document.fonts.ready;
    });
    await page.pdf({
      path: outputPath,
      format: "A4",
      printBackground: true,
      displayHeaderFooter: true,
      headerTemplate: HEADER_TEMPLATE,
      footerTemplate: FOOTER_TEMPLATE,
      margin: { top: "17mm", bottom: "18mm", left: "17mm", right: "17mm" },
      outline: true,
      tagged: true,
    });
  } finally {
    await page.close();
  }
}

async function main() {
  const args = process.argv.slice(2);
  const onlyArg = args.find((arg) => arg.startsWith("--unit="));
  const onlyUnit = onlyArg ? Number(onlyArg.split("=")[1]) : null;
  if (onlyArg && !Number.isInteger(onlyUnit)) {
    throw new Error(`Invalid --unit value: ${onlyArg}`);
  }

  const selected = onlyUnit
    ? UNITS.filter((unit) => unit.num === onlyUnit)
    : UNITS;
  if (selected.length === 0) {
    throw new Error(`No unit matches --unit=${onlyUnit}`);
  }

  fs.mkdirSync(OUT_DIR, { recursive: true });

  console.log("Rendering Markdown and KaTeX…");
  const rendered = selected.map((unit) => ({
    unit,
    html: renderUnitBody(unit),
  }));

  const browser = await chromium.launch();
  try {
    for (const { unit, html } of rendered) {
      const filename = `unit-0${unit.num}.pdf`;
      const outputPath = path.join(OUT_DIR, filename);
      const documentHtml = buildHtml({ unit, body: html });
      process.stdout.write(`  ${filename} … `);
      await renderPdf(browser, documentHtml, outputPath);
      const size = (fs.statSync(outputPath).size / 1024).toFixed(0);
      console.log(`done (${size} KB)`);
    }

    if (!onlyUnit) {
      console.log("Rendering combined PDF…");
      const combinedHtml = rendered
        .map(
          ({ unit, html }) =>
            `<section class="unit-section">${unitCoverHtml(unit)}${html}</section>`
        )
        .join("\n");
      const documentHtml = buildHtml({ body: combinedHtml });
      const outputPath = path.join(OUT_DIR, "CSC383-Complete-Notes.pdf");
      process.stdout.write("  CSC383-Complete-Notes.pdf … ");
      await renderPdf(browser, documentHtml, outputPath);
      const size = (fs.statSync(outputPath).size / 1024).toFixed(0);
      console.log(`done (${size} KB)`);
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(`\nPDF build failed: ${err.stack || err.message}`);
  process.exit(1);
});
