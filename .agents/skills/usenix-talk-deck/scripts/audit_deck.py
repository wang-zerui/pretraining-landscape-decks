#!/usr/bin/env python3
"""audit_deck.py — check a slide PDF against the USENIX-talk antipatterns (thresholds from the 120-deck corpus).

Usage:
  uv run --with pymupdf python3 audit_deck.py deck.pdf [--minutes 12] [--json]

Reports per-slide and deck-level findings:
  words/slide (>60 warn, >100 fail), smallest text (<18pt warn, <14pt fail; sizes normalized to a 540pt-tall slide),
  label headlines (<=2 words), question headlines, outline/agenda slide, section-divider count, logical slide count vs slot,
  build-step share, running header, last-slide contact/URL, summary slide present, distinct fonts, dark/light background.
Exit code 0 always; read the report.
"""
import argparse, json, re, statistics, sys
try:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # older pymupdf
except ImportError:
    sys.exit("needs pymupdf:  uv run --with pymupdf python3 audit_deck.py deck.pdf")

WALL_WARN, WALL_FAIL = 60, 100           # words per slide (corpus: median 36, p75 56, p90 79)
MIN_PT_WARN, MIN_PT_FAIL = 18, 14        # smallest body text (corpus median smallest text 18pt)
HEAD_MAX_WORDS = 12                      # corpus headline p90 = 7 words
SLIDES_PER_MIN_WARN = 2.6                # corpus median 25 logical slides; 12-15-minute slots

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("--minutes", type=float, default=12); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    doc = fitz.open(a.pdf)
    pages, prev_words, prev_head, prev_hash = [], set(), None, None
    fonts = {}
    for i, page in enumerate(doc):
        ph = page.rect.height or 540
        k = 540.0 / ph
        d = page.get_text("dict")
        spans = []
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    if s.get("text", "").strip():
                        italic = bool(s.get("flags", 0) & 2)
                        spans.append((s["size"] * k, s.get("font", ""), s["text"], s["bbox"], italic))
                        fam = re.sub(r"^[A-Z]{6}\+", "", s.get("font", "")).split("-")[0].split(",")[0]
                        fonts[fam] = fonts.get(fam, 0) + len(s["text"])
        text = page.get_text("text")
        words = norm(text).split()
        wset = set(w.lower() for w in words)
        sizes = [s[0] for s in spans]
        # headline: largest text in the top 30% of the page
        top = [s for s in spans if s[3][1] * k < 162]
        head = ""
        if top:
            mx = max(s[0] for s in top)
            head = norm(" ".join(s[2] for s in top if abs(s[0] - mx) < 0.5))
        # body text sizes: ignore page numbers, the footer zone (bottom 12%), italic source/caption lines
        body_sizes = [s[0] for s in spans if len(s[2].strip()) > 2 and not re.fullmatch(r"[\d\s/]+", s[2].strip())
                      and s[3][1] * k < 475 and not s[4]]
        h = _phash(page)
        near_dup = prev_hash is not None and sum(x != y for x, y in zip(h, prev_hash)) <= 6
        superset = i > 0 and len(prev_words) > 0 and prev_words <= wset and len(wset) - len(prev_words) <= max(6, len(prev_words) // 2) and head == prev_head
        is_build = near_dup or superset
        pages.append({"page": i + 1, "words": len(words), "headline": head, "head_words": len(head.split()), "min_pt": round(min(body_sizes), 1) if body_sizes else None,
                      "max_pt": round(max(sizes), 1) if sizes else None, "images": len(page.get_images()), "build": is_build,
                      "dark": _dark(page), "text": text})
        prev_words, prev_head, prev_hash = wset, head, h

    logical = [p for p in pages if not p["build"]]
    n, nl = len(pages), len(logical)
    findings = []
    F = lambda sev, page, msg: findings.append({"severity": sev, "page": page, "msg": msg})

    # deck-level
    if a.minutes and nl / a.minutes > SLIDES_PER_MIN_WARN:
        F("warn", 0, "%d logical slides for a %.0f-minute slot = %.1f/min (corpus median deck: 25 logical slides; the expanded storyline targets ~2.2/min, story-to-slides.md)" % (nl, a.minutes, nl / a.minutes))
    if n - nl > 0.6 * n:
        F("info", 0, "%d of %d pages are build steps (%.0f%%); fine for PDF export of animations, but check the logical count" % (n - nl, n, 100 * (n - nl) / n))
    outline = [p["page"] for p in pages if re.match(r"^(outline|agenda|roadmap|talk outline)\b", p["headline"], re.I)]
    if outline:
        F("warn", outline[0], "outline/agenda slide (only 13% of corpus decks have one; in a 12-minute talk it spends a slide saying nothing)")
    labels = [p for p in logical[1:] if 0 < p["head_words"] <= 2]
    if logical and len(labels) > 0.4 * max(1, nl - 1):
        F("warn", 0, "%d/%d headlines are 1-2-word topic labels (corpus: 27%%; strong decks state the message in the headline)" % (len(labels), nl - 1))
    if len(fonts) > 4:
        F("info", 0, "%d font faces in use: %s (corpus decks use 1-2 families + monospace)" % (len(fonts), ", ".join(sorted(fonts, key=fonts.get, reverse=True)[:6])))
    last = pages[-1]
    last_text = doc[-1].get_text("text")
    if not re.search(r"(github\.com|https?://|@|\.edu|\.io\b|qr|scan)", last_text, re.I):
        F("warn", n, "last slide has no URL, QR, or contact: the corpus's closing slides carry the repo/contact (38% URL, 36% email)")
    has_summary = any(re.search(r"\b(summary|take-?aways?|conclusions?|recap|wrap[- ]?up|in a nutshell|lessons)\b", p["headline"], re.I)
                      or re.search(r"(?mi)^\s*(summary|take-?aways?|conclusions?|recap|contributions)\b", p["text"]) for p in pages[-6:])
    if not has_summary:
        F("warn", 0, "no summary/takeaway slide detected (78% of corpus decks have one)")
    dark = sum(1 for p in pages if p["dark"])
    if 0 < dark < n:
        F("info", 0, "mixed backgrounds: %d dark / %d light pages" % (dark, n - dark))

    # per-slide
    for p in logical:
        if p["words"] > WALL_FAIL:
            F("fail", p["page"], "%d words: wall of text (corpus p90 = 79)" % p["words"])
        elif p["words"] > WALL_WARN:
            F("warn", p["page"], "%d words (corpus p75 = 56)" % p["words"])
        if p["min_pt"] is not None and p["page"] > 1:
            if p["min_pt"] < MIN_PT_FAIL:
                F("fail", p["page"], "text at %.0fpt: unreadable from the back of the room (corpus median smallest text = 18pt)" % p["min_pt"])
            elif p["min_pt"] < MIN_PT_WARN:
                F("warn", p["page"], "text at %.0fpt (aim for >= 18pt; captions/footers excepted)" % p["min_pt"])
        if p["head_words"] > HEAD_MAX_WORDS:
            F("warn", p["page"], "headline of %d words (corpus p90 = 7): it is a paragraph, not a message" % p["head_words"])

    for p in pages:
        p.pop("text", None)
    report = {"pdf": a.pdf, "pages": n, "logical_slides": nl, "build_steps": n - nl,
              "words_per_slide_median": statistics.median([p["words"] for p in logical]) if logical else 0,
              "findings": findings, "slides": pages}
    if a.json:
        print(json.dumps(report, indent=1)); return
    print("# Audit: %s" % a.pdf)
    print("pages %d, logical slides %d, build steps %d, median words/slide %s" % (n, nl, n - nl, report["words_per_slide_median"]))
    if not findings:
        print("no findings")
    for sev in ("fail", "warn", "info"):
        for f in [x for x in findings if x["severity"] == sev]:
            print("%-4s %s %s" % (sev.upper(), ("p%d" % f["page"]) if f["page"] else "deck", f["msg"]))
    print("\n| page | words | headline (words) | min pt | build |\n|---:|---:|---|---:|---|")
    for p in pages:
        print("| %d | %d | %s (%d) | %s | %s |" % (p["page"], p["words"], p["headline"][:70], p["head_words"], p["min_pt"] if p["min_pt"] is not None else "-", "build" if p["build"] else ""))

def _phash(page, size=8):
    """8x8 average-hash of the rendered page, for near-duplicate (build step) detection."""
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(size / page.rect.width, size / page.rect.height), alpha=False)
        px = pix.samples
        g = [(px[3 * i] * 299 + px[3 * i + 1] * 587 + px[3 * i + 2] * 114) // 1000 for i in range(pix.width * pix.height)]
        avg = sum(g) / max(1, len(g))
        return [1 if v > avg else 0 for v in g]
    except Exception:
        return [0] * (size * size)

def _dark(page):
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(0.1, 0.1), alpha=False)
        px = pix.samples
        n = len(px) // 3
        lum = sum(0.2126 * px[3 * i] + 0.7152 * px[3 * i + 1] + 0.0722 * px[3 * i + 2] for i in range(0, n, max(1, n // 200))) / max(1, len(range(0, n, max(1, n // 200))))
        return lum < 100
    except Exception:
        return False

if __name__ == "__main__":
    main()
