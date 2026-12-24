import fs from "node:fs";
import katex from "katex";

const file = process.argv[2];
const src = fs.readFileSync(file, "utf8");

const display = [...src.matchAll(/\$\$([\s\S]*?)\$\$/g)].map((m, i) => ({
  kind: "display",
  index: i + 1,
  tex: m[1],
  offset: m.index,
}));

const withoutDisplay = src.replace(/\$\$[\s\S]*?\$\$/g, (m) => " ".repeat(m.length));
const inline = [...withoutDisplay.matchAll(/(?<!\\)\$([^$\n]+?)(?<!\\)\$/g)].map((m, i) => ({
  kind: "inline",
  index: i + 1,
  tex: m[1],
  offset: m.index,
}));

let errors = 0;
for (const item of [...display, ...inline]) {
  try {
    katex.renderToString(item.tex, {
      displayMode: item.kind === "display",
      throwOnError: true,
      strict: "ignore",
    });
  } catch (err) {
    errors += 1;
    const line = src.slice(0, item.offset).split("\n").length;
    console.log(`\n[${item.kind} ${item.index}] line ${line}: ${err.message}`);
    console.log("TEX:", item.tex.trim().slice(0, 300));
  }
}

console.log(
  `\nkaTeX: ${display.length} display + ${inline.length} inline expressions, ${errors} error(s)`
);
process.exit(errors ? 1 : 0);
