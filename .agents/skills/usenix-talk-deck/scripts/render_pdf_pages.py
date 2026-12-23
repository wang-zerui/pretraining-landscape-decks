#!/usr/bin/env python3
"""render_pdf_pages.py — render slide-PDF pages to PNG + a contact sheet, for self-review or for studying corpus decks.

Usage:
  uv run --with pymupdf --with pillow python3 render_pdf_pages.py deck.pdf [--out DIR] [--pages 1,5,9-12] [--width 512] [--sheet-only]

Writes DIR/pNNN.png for each requested page (default all) and DIR/sheet_NN.png contact sheets (12 pages per sheet,
3x4 grid, labels "pN" and "(build)" when a page is a near-duplicate of the previous one, i.e. an animation step).
Default DIR = <pdf basename>_pages next to the PDF.
"""
import argparse, math, os, sys
try:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # older pymupdf
    from PIL import Image, ImageDraw
except ImportError:
    sys.exit("needs pymupdf + pillow:  uv run --with pymupdf --with pillow python3 render_pdf_pages.py ...")

def parse_pages(spec, n):
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [p for p in out if 1 <= p <= n]

def phash(img, size=8):
    g = img.convert("L").resize((size, size))
    px = list(g.tobytes()); avg = sum(px) / len(px)
    return [1 if p > avg else 0 for p in px]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("--out"); ap.add_argument("--pages"); ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--sheet-only", action="store_true", help="only write contact sheets")
    a = ap.parse_args()
    doc = fitz.open(a.pdf)
    out = a.out or os.path.splitext(os.path.abspath(a.pdf))[0] + "_pages"
    os.makedirs(out, exist_ok=True)
    pages = parse_pages(a.pages, doc.page_count)
    thumbs, labels, prev = [], [], None
    for pno in pages:
        page = doc[pno - 1]
        zoom = a.width / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if not a.sheet_only:
            img.save(os.path.join(out, "p%03d.png" % pno), optimize=True)
        h = phash(img)
        build = prev is not None and sum(x != y for x, y in zip(h, prev)) <= 6
        prev = h
        thumbs.append(img); labels.append("p%d%s" % (pno, " (build)" if build else ""))
    cols, rows_per = 3, 4
    per = cols * rows_per
    tw = 480
    for si in range(0, len(thumbs), per):
        chunk = thumbs[si:si + per]
        th = int(tw * chunk[0].size[1] / chunk[0].size[0])
        pad, lab = 8, 18
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + lab) + pad), (40, 40, 40))
        d = ImageDraw.Draw(sheet)
        for j, im in enumerate(chunk):
            r, c = divmod(j, cols)
            x, y = pad + c * (tw + pad), pad + r * (th + pad + lab)
            sheet.paste(im.resize((tw, th)), (x, y + lab))
            d.text((x + 2, y + 2), labels[si + j], fill=(255, 255, 0))
        sheet.save(os.path.join(out, "sheet_%02d.png" % (si // per + 1)), optimize=True)
    print("rendered %d pages of %s → %s (%d sheet(s))" % (len(pages), os.path.basename(a.pdf), out, math.ceil(len(thumbs) / per)))

if __name__ == "__main__":
    main()
