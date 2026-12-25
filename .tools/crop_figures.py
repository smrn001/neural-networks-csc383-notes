#!/usr/bin/env python3
"""Crop book figures from a Haykin PDF into per-unit PNG files.

Figures are found by rendering the page, masking out body text and captions,
then taking the connected ink bands left over.  This keeps diagram labels
while ignoring the surrounding prose.  Crops are rendered at 300 DPI, and a
contact sheet makes cut-off labels easy to spot.

Usage:
    python3 .tools/crop_figures.py --pdf book.pdf --start 32 --end 77 \
        --out unit-01/images --contact .planning/figures-unit-01.png \
        --name-prefix fig-

Manual fixes live in OVERRIDES, keyed by (pdf_page, figure_number), in PDF
points: (x0, y0, x1, y1).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

# Manual crop fixes, in PDF points: (pdf_page, fig_key): (x0, y0, x1, y1)
# fig_key is "14" for Introduction figure 14, "1-5" for Chapter 1 figure 1.5.
OVERRIDES: dict[tuple[int, str], tuple[float, float, float, float]] = {
    # Unit 1 figure fixes: include all labels and exclude captions/body text.
    (43, "6"): (275, 50, 452, 242),
    # Four stacked panels (a)-(d); the band detector kept only panel (a).
    (47, "9"): (210, 52, 331, 318),
    (49, "12"): (200, 540, 345, 605),
    (50, "13"): (85, 50, 430, 217),
    # Three stacked panels (a)-(c); the band detector split them.
    (51, "14"): (200, 50, 378, 392),
    (73, "30"): (88, 48, 445, 169),
    # Arch/Bayes plots; box keeps the full labels, right-side caption excluded.
    (80, "1-2"): (60, 395, 238, 605),
    # Side-by-side panels; keep both and their (a)/(b) labels.
    (82, "1-4"): (100, 50, 420, 192),
    # Panels (a) and (b) stacked; caption starts at y=590.
    (88, "1-5"): (60, 370, 460, 589.5),
    # Learning curve (a) above testing result (b); caption starts at y=559.
    (94, "1-9"): (110, 58, 415, 555),
    (95, "1-10"): (112, 58, 420, 555),
    # Two panels (a) and (b) stacked; captions start at y=327 and y=567.
    (101, "2-1"): (110, 55, 430, 324),
    (113, "2-4"): (88, 405, 438, 562),
    # Bias-variance sketch; text label at right needs room.
    (116, "2-5"): (98, 488, 395, 584),
    # Panels (a) and (b) stacked, with the caption in the left column.
    (123, "3-1"): (208, 395, 450, 610),
    # Two panels (a) small-eta above (b) large-eta; caption starts at y=522.
    (128, "3-2"): (67, 55, 388, 520),
    # Side captions; the crop keeps only the plot area.
    (143, "3-6"): (158, 52, 452, 300),
    (144, "3-7"): (28, 50, 322, 298),
    # Side caption; keep the full two-neuron graph and its labels.
    (156, "4-2"): (64, 452, 242, 592),
    # Panels (a) and (b) stacked; the caption sits to the right.
    (174, "4-8"): (64, 52, 280, 322),
    # Three stacked panels (a)-(c); the caption sits in the left column.
    (175, "4-9"): (174, 52, 318, 442),
    # Four-panel normalization diagram (mean removal, decorrelation,
    # covariance equalization) with flow arrows between panels.
    (178, "4-11"): (100, 214, 412, 575),
    # Learning curve (a) above testing result (b).
    (182, "4-12"): (108, 52, 406, 557),
    (183, "4-13"): (108, 52, 406, 562),
    # Panels (a) and (b) stacked; caption at top right, keep both panels.
    (196, "4-16"): (108, 50, 440, 472),
    # Early-stopping plot; keep axis labels and bottom title.
    (205, "4-17"): (176, 430, 385, 613),
    # Four trial rows with the multifold caption to the right.
    (206, "4-18"): (62, 50, 214, 174),
    # Two panels (a) and (b) side by side; caption to the right.
    (220, "4-20"): (60, 430, 340, 603),
    # Figure 5.1: three-panel (a)(b)(c)
    (264, "5-1"): (64, 424, 138, 614),
    # Figure 5.2: two panels (a)(b) side by side, caption at top right
    (266, "5-2"): (30, 54, 302, 340),
    # Table 5.1 on same page
    (266, "5-1"): (138, 345, 365, 370),
    # Figure 5.3: RBF network structure (interpolation theory)
    (271, "5-3"): (68, 54, 448, 325),
    # Figure 5.4: practical RBF network
    (272, "5-4"): (68, 308, 448, 578),
    # Figure 5.5: learning curve (a) above decision boundary (b)
    (282, "5-5"): (108, 54, 414, 587),
    # Figure 5.6: learning curve (a) above decision boundary (b)
    (284, "5-6"): (106, 53, 410, 567),
    # Figure 5.7: two panels (a) 1D, (b) 2D receptive field
    (285, "5-7"): (130, 475, 386, 578.5),
    # Figure 9.7: two panels (a) linear and (b) nonlinear, caption on left
    (475, "9-7"): (200, 200, 410, 600),
    # Figure 9.8: four panels (a)(b)(c)(d) - lattice evolution
    (477, "9-8"): (88, 54, 425, 340),
    # Figure 9.9: four panels (a)(b)(c)(d) - 1D lattice
    (478, "9-9"): (86, 54, 430, 340),
    # Figure 9.10: feature map with labeled neurons
    (480, "9-10"): (88, 338, 428, 563),
    # Figure 9.11: semantic map
    (481, "9-11"): (88, 54, 428, 284),
    # Figure 9.12: two panels (a) single-stage, (b) two-stage
    (483, "9-12"): (202, 54, 418, 252),
    # Figure 9.13: two-stage encoding-decoding results
    (483, "9-13"): (64, 290, 420, 553),
    # Figure 9.14: plots vs distance r
    (488, "9-14"): (116, 54, 400, 325.5),
    # Figure 9.15: 24x24 lattice evolution (large multi-panel)
    (494, "9-15"): (64, 50, 257, 470),
    # Unit 8 (Chapter 15). Verified page-by-page against rendered pages:
    # boxes include all diagram labels and exclude captions/body text.
    (823, "15-1"): (228, 48, 452, 505),
    (824, "15-2"): (64, 460, 452, 586),
    (825, "15-3"): (112, 50, 404, 194),
    (826, "15-4"): (84, 50, 431, 191),
    (827, "15-5"): (66, 50, 450, 401),
    (830, "15-6"): (74, 50, 442, 411),
    (836, "15-7"): (64, 52, 308, 190),
    (837, "15-8"): (250, 50, 455, 195),
    (839, "15-9"): (82, 374, 430, 589),
    (844, "15-10"): (48, 48, 456, 407),
    (849, "15-11"): (92, 58, 418, 263),
    (850, "15-12"): (54, 300, 312, 604),
    (853, "15-13"): (32, 438, 455, 588),
    (856, "15-14"): (82, 50, 434, 270),
    (858, "15-15"): (64, 448, 220, 602),
    (862, "15-16"): (126, 52, 386, 260),
    (864, "15-17"): (106, 50, 410, 225),
    (865, "15-18"): (60, 50, 454, 212),
}

# A caption line starts "FIGURE 3" or "FIGURE 1.5"; trailing caption text is
# allowed. Body references such as "Figure 1.5a depicts ..." are title case and
# must not be mistaken for captions.
CAPTION_RE = re.compile(r"^FIGURE\s+(\d+)(?:\.(\d+))?(?=\s|$)")

DPI = 300
INK_THRESHOLD = 232
BAND_ROW_GAP = 16          # px at DPI
MIN_BAND_HEIGHT = 40       # px at DPI
MIN_BAND_INK = 700         # px


def caption_number(text: str) -> str | None:
    # Captions are sometimes merged into the same block as a figure's title,
    # so scan every line, not just the first.
    for line in text.strip().splitlines():
        m = CAPTION_RE.match(line.strip())
        if m:
            major, minor = m.group(1), m.group(2)
            return f"{major}-{minor}" if minor else major
    return None


def rects_touch(a: pymupdf.Rect, b: pymupdf.Rect, pad: float = 0.0) -> bool:
    a = pymupdf.Rect(a.x0 - pad, a.y0 - pad, a.x1 + pad, a.y1 + pad)
    return not (a.x1 < b.x0 or b.x1 < a.x0 or a.y1 < b.y0 or b.y1 < a.y0)


def page_bands(page: pymupdf.Page):
    """Return (bands, scale), bands as pixel boxes (x0,y0,x1,y1) of figure ink."""
    pix = page.get_pixmap(dpi=DPI)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    draw = ImageDraw.Draw(im)
    scale = DPI / 72.0

    # Text blocks used as captions; blank them completely.
    caption_rects = []
    for b in page.get_text("blocks"):
        if caption_number(b[4]) is not None:
            caption_rects.append(pymupdf.Rect(b[:4]))

    # Drawings: spans near these are figure labels, even at body size.
    draw_rects = []
    w, h = page.rect.width, page.rect.height
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.is_empty:
            continue
        if r.width > 0.98 * w and r.height > 0.98 * h:
            continue
        draw_rects.append(r)

    def near_drawing(r: pymupdf.Rect) -> bool:
        return any(rects_touch(r, d, 6) for d in draw_rects)

    def blank(rect: pymupdf.Rect) -> None:
        x0 = max(0, int((rect.x0 - 1.5) * scale))
        y0 = max(0, int((rect.y0 - 1.5) * scale))
        x1 = min(im.width, int((rect.x1 + 1.5) * scale))
        y1 = min(im.height, int((rect.y1 + 1.5) * scale))
        draw.rectangle([x0, y0, x1, y1], fill=255)

    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                sb = pymupdf.Rect(span["bbox"])
                # page header/footer
                if sb.y1 < 60 or sb.y0 > 618:
                    blank(sb)
                    continue
                if span["size"] >= 9.7 and not near_drawing(sb):
                    blank(sb)
    for cr in caption_rects:
        blank(cr)

    arr = np.array(im)
    ink = arr < INK_THRESHOLD
    row_ink = ink.sum(axis=1)
    active = row_ink > 2
    bands = []
    y = 0
    rows = np.where(active)[0]
    if len(rows) == 0:
        return [], scale
    start = prev = rows[0]
    groups = []
    for r in rows[1:]:
        if r - prev > BAND_ROW_GAP:
            groups.append((start, prev))
            start = r
        prev = r
    groups.append((start, prev))

    for y0, y1 in groups:
        if y1 - y0 < MIN_BAND_HEIGHT:
            continue
        sub = ink[y0:y1 + 1]
        if sub.sum() < MIN_BAND_INK:
            continue
        cols = sub.sum(axis=0)
        xs = np.where(cols > 1)[0]
        if len(xs) == 0:
            continue
        bands.append((int(xs.min()), int(y0), int(xs.max()), int(y1)))
    return bands, scale


def gap_between(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    return math.hypot(dx, dy)


def build_contact_sheet(items: list[tuple[str, Path]], out: Path, cols: int = 4, thumb_w: int = 380) -> None:
    if not items:
        return
    thumbs = []
    for label, path in items:
        im = Image.open(path).convert("RGB")
        ratio = thumb_w / im.width
        im = im.resize((thumb_w, max(1, int(im.height * ratio))), Image.LANCZOS)
        thumbs.append((label, im))
    rows = math.ceil(len(thumbs) / cols)
    row_h = [0] * rows
    for i, (_, im) in enumerate(thumbs):
        row_h[i // cols] = max(row_h[i // cols], im.height)
    pad, label_h = 16, 30
    width = cols * (thumb_w + pad) + pad
    height = sum(row_h) + rows * (label_h + pad) + pad
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = pad
    for r in range(rows):
        x = pad
        for c in range(cols):
            i = r * cols + c
            if i >= len(thumbs):
                break
            label, im = thumbs[i]
            draw.text((x, y), label, fill="black")
            sheet.paste(im, (x, y + label_h))
            x += thumb_w + pad
        y += row_h[r] + label_h + pad
    sheet.save(out)
    print(f"contact sheet: {out} ({sheet.width}x{sheet.height})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contact", required=True)
    ap.add_argument("--name-prefix", default="fig-")
    ap.add_argument("--captions-json", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    cropped: list[tuple[str, Path]] = []
    caption_data: dict[str, str] = {}

    for pno in range(args.start, args.end + 1):
        page = doc[pno - 1]
        captions = []
        for b in page.get_text("blocks"):
            num = caption_number(b[4])
            if num is not None:
                captions.append((num, pymupdf.Rect(b[:4]), b[4]))
        if not captions:
            continue

        bands, scale = page_bands(page)
        band_rects = [pymupdf.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale)
                      for (x0, y0, x1, y1) in bands]
        used: set[int] = set()

        for num, crect, ctext in sorted(captions, key=lambda t: t[1].y0):
            key = (pno, num)
            if key in OVERRIDES:
                # Manual boxes do not depend on band detection; this also
                # rescues figures whose ink never formed a usable band.
                x0, y0, x1, y1 = OVERRIDES[key]
                box = pymupdf.Rect(x0, y0, x1, y1)
            else:
                best_i, best_gap = None, float("inf")
                for i, br in enumerate(band_rects):
                    if i in used:
                        continue
                    g = gap_between(br, crect)
                    if g < best_gap:
                        best_i, best_gap = i, g
                if best_i is None or best_gap > 120:
                    print(f"!! p{pno} fig {num}: no band (gap {best_gap:.0f})")
                    continue
                used.add(best_i)
                box = band_rects[best_i]
                box = pymupdf.Rect(box.x0 - 6, box.y0 - 6, box.x1 + 6, box.y1 + 6)
                box = box & page.rect

            pix = page.get_pixmap(dpi=DPI, clip=box)
            target = out / f"{args.name_prefix}{num}.png"
            pix.save(target)
            cropped.append((f"Fig {num} (p{pno})", target))
            caption_data[target.name] = ctext.strip()
            print(f"p{pno} fig {num:>4}: {target.name}  "
                  f"[{box.x0:.0f},{box.y0:.0f},{box.x1:.0f},{box.y1:.0f}] "
                  f"{pix.width}x{pix.height}")

    build_contact_sheet(cropped, Path(args.contact))
    if args.captions_json:
        Path(args.captions_json).write_text(json.dumps(caption_data, indent=2, ensure_ascii=False))
        print(f"captions: {args.captions_json}")


if __name__ == "__main__":
    main()
