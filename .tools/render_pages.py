#!/usr/bin/env python3
"""Render selected PDF pages to PNG for close reading and figure crops.

Usage:
    python3 .tools/render_pages.py --pdf book.pdf --start 32 --end 77 \
        --out .planning/pages/unit-01 --dpi 200
"""
import argparse
from pathlib import Path

import pymupdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--start", type=int, required=True, help="first PDF page (1-based)")
    ap.add_argument("--end", type=int, required=True, help="last PDF page (1-based, inclusive)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    for pno in range(args.start, args.end + 1):
        page = doc[pno - 1]
        pix = page.get_pixmap(dpi=args.dpi)
        target = out / f"p{pno:03d}.png"
        pix.save(target)
        print(f"{target}  {pix.width}x{pix.height}")


if __name__ == "__main__":
    main()
