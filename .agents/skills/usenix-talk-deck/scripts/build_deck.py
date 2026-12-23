#!/usr/bin/env python3
"""build_deck.py — slide-markdown → 16:9 PPTX (editable deliverable) + HTML twin (for Chrome PDF preview),
in the USENIX (OSDI/NSDI) talk style.

Usage:
  uv run --with python-pptx --with pillow --with qrcode python3 build_deck.py deck.md [-o deck.pptx] [--html deck.html]
                                                                      [--no-builds] [--theme light|dark] [--no-pptx]
  Then:  bash preview.sh deck.md    (build → Chrome print-to-PDF → page PNGs + contact sheet; LOOK at the sheet)

Figures must be PNG/JPG/SVG (SVG works in the HTML preview; PPTX gets a placeholder for SVG — export a PNG for the PPTX).

Slide-markdown format (full example: ../templates/deck_template.md):

  ---                       front matter (key: value), all optional
  title: ...                 talk title (title slide)
  subtitle: ...
  authors: Jane Doe*, ...    presenter marked with *
  affiliations: ...
  venue: NSDI 2026
  url: github.com/x/y        printed on the title slide footer
  logos: a.png, b.png        affiliation logos, top of the title slide
  minutes: 12                talk slot; used for the slides-per-minute budget line
  theme: light               light (default; 108/120 corpus decks) | dark
  font: Calibri              body font
  accent: "#1F4E79"          "ours"/headline color   problem: "#C00000"   good: "#2E7D32"
  footer: Short running text (optional; only 13% of corpus decks use one)
  page_numbers: true
  ---

  # Headline as a full message sentence          -> new slide; keep it <= 9 words
  - bullet (<= 3 per slide, fragments not sentences)
    - sub-bullet
  plain paragraph text                           -> body text without bullet
  ![alt](fig.png){right 55%}                     -> figure; options: left|right|full|center, width %
  > Takeaway: one boxed sentence                 -> callout strip (accent border, tinted fill)
  --                                             -> build step: everything above is step 1, below adds step 2
  %% big: 84%                                    -> big-number slide (+ optional %% sub: caption, %% source: footnote)
  %% layout: figure-left | figure-right | figure-full | two-col   (two-col: split body at a line containing only |||)
  %% qr: https://...                             -> QR code bottom-right (needs `qrcode`; else prints the URL)
  %% caption: ...                                -> small gray caption under a figure
  %% notes: speaker notes (or an HTML comment <!-- notes: ... -->)
  %% beat: villain                               -> story beat (references/story-to-slides.md); not rendered, drives
                                                    the STORY lint (figures, notes, ❶❷❸ threading); --story-map prints the map
  ## Section title                               -> section divider slide (use sparingly in a 12-minute talk)

Inline emphasis: **bold**, `code` (monospace), ==ours== (accent bold), !!problem!! (problem-red bold).
"""
import argparse, base64, html, io, os, re, sys

# ------------------------------------------------------------------ style defaults (from the 120-deck corpus)
SLIDE_W_IN, SLIDE_H_IN = 13.333, 7.5      # 16:9, 96% of corpus decks
MARGIN_IN = 0.6
HEAD_TOP_IN, HEAD_H_IN = 0.42, 1.0
BODY_TOP_IN, BODY_BOTTOM_IN = 1.6, 6.7
FONT_HEAD = 36          # corpus median headline size (p25 32, p75 44)
FONT_BODY = 24          # body start size; auto-fit shrinks toward FONT_MIN
FONT_MIN = 18           # corpus median smallest text; never go below
FONT_SMALL = 14         # captions / footer / source lines only
FONT_CODE = "Menlo"
CALLOUT_PT = 22
BIG_PT = 96

THEMES = {
    "light": {"bg": "FFFFFF", "text": "222222", "muted": "6E6E6E", "callout_fill": "EAF1F8", "rule": "D9D9D9", "placeholder": "F3F3F3"},
    "dark":  {"bg": "1E1E1E", "text": "F2F2F2", "muted": "B0B0B0", "callout_fill": "2C3A4A", "rule": "444444", "placeholder": "2A2A2A"},
}

# ------------------------------------------------------------------ parsing
def parse_front_matter(lines):
    meta = {}
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            m = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", lines[i])
            if m:
                meta[m.group(1).lower()] = m.group(2).strip().strip('"').strip("'")
            i += 1
        return meta, lines[i + 1:]
    return meta, lines

def parse_slides(lines):
    slides, cur = [], None

    def new_slide(kind, headline):
        nonlocal cur
        cur = {"kind": kind, "headline": headline.strip(), "steps": [[]], "directives": {}, "notes": ""}
        slides.append(cur)

    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\n").rstrip()
        if "<!--" in line and "notes:" in line.lower():
            buf = line
            while "-->" not in buf and i + 1 < len(lines):
                i += 1; buf += "\n" + lines[i].rstrip("\n")
            m = re.search(r"notes:\s*(.*?)\s*-->", buf, re.S | re.I)
            if cur is not None and m:
                cur["notes"] = (cur["notes"] + "\n" + m.group(1)).strip()
            i += 1; continue
        if line.startswith("## "):
            new_slide("divider", line[3:]); i += 1; continue
        if line.startswith("# "):
            new_slide("content", line[2:]); i += 1; continue
        if cur is None:
            i += 1; continue
        step = cur["steps"][-1]
        if line.strip() == "--":
            cur["steps"].append([]); i += 1; continue
        m = re.match(r"^%%\s*([\w-]+)\s*:\s*(.*)$", line)
        if m:
            k, v = m.group(1).lower(), m.group(2).strip()
            if k == "notes":
                cur["notes"] = (cur["notes"] + "\n" + v).strip()
            elif k == "caption":
                step.append({"t": "caption", "text": v})  # per build step: the latest caption wins
            else:
                cur["directives"][k] = v
            i += 1; continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*(\{([^}]*)\})?\s*$", line)
        if m:
            step.append({"t": "img", "alt": m.group(1), "path": m.group(2), "opts": (m.group(4) or "").strip()})
            i += 1; continue
        if line.lstrip().startswith("> "):
            step.append({"t": "callout", "text": line.lstrip()[2:].strip()}); i += 1; continue
        m = re.match(r"^(\s*)[-*•]\s+(.*)$", line)
        if m:
            level = min(2, len(m.group(1).replace("\t", "    ")) // 2)
            step.append({"t": "bullet", "level": level, "text": m.group(2).strip()}); i += 1; continue
        if line.strip() == "|||":
            step.append({"t": "colsplit"}); i += 1; continue
        if line.strip():
            step.append({"t": "para", "text": line.strip()})
        i += 1
    return slides

# ------------------------------------------------------------------ shared helpers
INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|==.+?==|!!.+?!!)")

def plain(text):
    return re.sub(r"\*\*(.+?)\*\*|`([^`]+)`|==(.+?)==|!!(.+?)!!", lambda m: next(g for g in m.groups() if g is not None), text)

def word_count(blocks):
    return sum(len(plain(b["text"]).split()) for b in blocks if b["t"] in ("bullet", "para", "callout"))

def estimate_lines(blocks, width_in, size_pt):
    chars_per_line = max(10, int(width_in * 72 / (0.5 * size_pt)))
    n = 0.0
    for b in blocks:
        if b["t"] in ("bullet", "para"):
            eff = max(8, chars_per_line - 8 * b.get("level", 0))
            n += max(1, -(-len(plain(b["text"])) // eff))
    return n

def fit_font(blocks, width_in, height_in, start=FONT_BODY):
    size = start
    while size > FONT_MIN:
        if estimate_lines(blocks, width_in, size) * size * 1.45 / 72 <= height_in:
            return size, False
        size -= 2
    return size, estimate_lines(blocks, width_in, size) * size * 1.45 / 72 > height_in

def figure_geometry(opts, layout):
    side, frac = "right", 0.55
    for o in opts.split():
        if o in ("left", "right", "full", "center"):
            side = o
        m = re.match(r"(\d+)%", o)
        if m:
            frac = int(m.group(1)) / 100.0
    if layout.startswith("figure-"):
        side = layout.split("-", 1)[1]
    return side, frac

def split_authors(authors):
    return [x.strip() for x in re.split(r",(?![^()]*\))", authors) if x.strip()]

def qr_png_bytes(url):
    try:
        import qrcode
        img = qrcode.make(url)
        buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()
    except Exception:
        return None

class Style:
    def __init__(self, meta, theme=None):
        self.meta = meta
        self.theme_name = theme or meta.get("theme", "light")
        self.theme = THEMES.get(self.theme_name, THEMES["light"])
        self.font = meta.get("font", "Calibri")
        self.accent = meta.get("accent", "#1F4E79").lstrip("#")
        self.problem = meta.get("problem", "#C00000").lstrip("#")
        self.good = meta.get("good", "#2E7D32").lstrip("#")
        self.page_numbers = str(meta.get("page_numbers", "true")).lower() not in ("false", "0", "no")
        self.footer = meta.get("footer", "")

# ------------------------------------------------------------------ common driver
class Warnings(list):
    def add(self, n, msg):
        self.append("slide %d: %s" % (n, msg))

def check_slide(warn, n, headline, blocks, imgs):
    words = len(plain(headline).split())
    if words > 12:
        warn.add(n, "headline has %d words (corpus median 4, p90 7)" % words)
    nw = word_count(blocks)
    if nw > 60:
        warn.add(n, "%d words on slide (corpus median 36, p75 56, p90 79; >60 is the wall-of-text threshold)" % nw)
    nb = sum(1 for b in blocks if b["t"] == "bullet")
    if nb > 6:
        warn.add(n, "%d bullets; corpus decks rarely exceed 4-5 and the strong ones use <= 3" % nb)
    if len(imgs) > 1:
        warn.add(n, "%d figures on one slide; the corpus strongly prefers one figure per slide" % len(imgs))

def collapse_steps(steps):
    """Accumulate build steps. Text/callout blocks add up; a figure or caption in a later step REPLACES the
    earlier one (so a build can advance a diagram: fig_1 → fig_2 → fig_3 with the same geometry)."""
    out = []
    for st in steps:
        if any(b["t"] == "img" for b in st):
            out = [b for b in out if b["t"] != "img"]
        if any(b["t"] == "caption" for b in st):
            out = [b for b in out if b["t"] != "caption"]
        out = out + list(st)
    return out

def drive(renderer, slides, meta, no_builds):
    if meta.get("title"):
        renderer.title_slide()
    for sl in slides:
        if sl["kind"] == "divider":
            renderer.divider_slide(sl); continue
        steps = sl["steps"]
        if no_builds or len(steps) == 1:
            renderer.emit(sl, collapse_steps(steps), last=True)
        else:
            cum = []
            for k, st in enumerate(steps):
                cum = collapse_steps([cum, st])
                renderer.emit(sl, list(cum), last=(k == len(steps) - 1))
        if sl["notes"]:
            renderer.notes(sl["notes"])

# ------------------------------------------------------------------ PPTX renderer
class PptxDeck:
    def __init__(self, style, warn, base_dir, out_path):
        from pptx import Presentation
        from pptx.util import Inches
        self.S, self.warn, self.base_dir, self.out_path = style, warn, base_dir, out_path
        self.prs = Presentation()
        self.prs.slide_width = Inches(SLIDE_W_IN); self.prs.slide_height = Inches(SLIDE_H_IN)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    # primitives ---------------------------------------------------
    def _rgb(self, hexstr):
        from pptx.dml.color import RGBColor
        h = hexstr.lstrip("#"); return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def _slide(self):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill; bg.solid(); bg.fore_color.rgb = self._rgb(self.S.theme["bg"])
        self.n += 1
        return s

    def _textbox(self, s, l, t, w, h, anchor="top"):
        from pptx.util import Inches
        from pptx.enum.text import MSO_ANCHOR
        tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
        return tf

    def _runs(self, p, text, size, color, bold=False, italic=False, align=None):
        from pptx.util import Pt
        from pptx.enum.text import PP_ALIGN
        if align:
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        for part in INLINE_RE.split(text):
            if not part:
                continue
            r = p.add_run(); f = r.font
            f.size = Pt(size); f.name = self.S.font; f.bold = bold; f.italic = italic; f.color.rgb = self._rgb(color)
            if part.startswith("**") and part.endswith("**"):
                r.text = part[2:-2]; f.bold = True
            elif part.startswith("`") and part.endswith("`"):
                r.text = part[1:-1]; f.name = FONT_CODE; f.size = Pt(max(FONT_MIN, size - 2))
            elif part.startswith("==") and part.endswith("=="):
                r.text = part[2:-2]; f.bold = True; f.color.rgb = self._rgb(self.S.accent)
            elif part.startswith("!!") and part.endswith("!!"):
                r.text = part[2:-2]; f.bold = True; f.color.rgb = self._rgb(self.S.problem)
            else:
                r.text = part

    def _bullet(self, p, level):
        from pptx.util import Inches
        from pptx.oxml.ns import qn
        from lxml import etree
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.35 + 0.45 * level)))); pPr.set("indent", str(-int(Inches(0.32))))
        bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•" if level == 0 else "–")

    def _nobullet(self, p):
        from pptx.oxml.ns import qn
        from lxml import etree
        pPr = p._p.get_or_add_pPr(); pPr.set("marL", "0"); pPr.set("indent", "0")
        etree.SubElement(pPr, qn("a:buNone"))

    def _rect(self, s, l, t, w, h, fill, line=None, rounded=False, line_pt=None):
        from pptx.util import Inches, Pt
        from pptx.enum.shapes import MSO_SHAPE
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
        if rounded:
            shp.adjustments[0] = 0.12
        shp.fill.solid(); shp.fill.fore_color.rgb = self._rgb(fill)
        if line:
            shp.line.color.rgb = self._rgb(line); shp.line.width = Pt(line_pt or 1)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def _headline(self, s, text):
        tf = self._textbox(s, MARGIN_IN, HEAD_TOP_IN, SLIDE_W_IN - 2 * MARGIN_IN, HEAD_H_IN, "middle")
        size = FONT_HEAD if len(plain(text)) <= 62 else FONT_HEAD - 4
        self._runs(tf.paragraphs[0], text, size, self.S.accent, bold=True)

    def _footer(self, s):
        if self.S.footer:
            tf = self._textbox(s, MARGIN_IN, SLIDE_H_IN - 0.45, SLIDE_W_IN - 2 * MARGIN_IN - 1.0, 0.3)
            self._runs(tf.paragraphs[0], self.S.footer, 12, self.S.theme["muted"])
        if self.S.page_numbers:
            tf = self._textbox(s, SLIDE_W_IN - MARGIN_IN - 0.8, SLIDE_H_IN - 0.45, 0.8, 0.3)
            self._runs(tf.paragraphs[0], str(self.n), 12, self.S.theme["muted"], align="right")

    def _callout(self, s, text, l, t, w):
        from pptx.util import Inches
        from pptx.enum.text import MSO_ANCHOR
        h = 0.9 if len(plain(text)) <= 70 else 1.3
        shp = self._rect(s, l, t, w, h, self.S.theme["callout_fill"], self.S.accent, rounded=True, line_pt=2)
        tf = shp.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_right = Inches(0.25); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        self._runs(tf.paragraphs[0], text, CALLOUT_PT, self.S.theme["text"], bold=True, align="left")
        return h

    def _image(self, s, path, l, t, max_w, max_h):
        from pptx.util import Inches
        p = path if os.path.isabs(path) else os.path.join(self.base_dir, path)
        ok = os.path.exists(p) and not p.lower().endswith(".svg")
        if not ok:
            if os.path.exists(p):
                self.warn.add(self.n, "SVG figure %s: placeholder in PPTX (export a PNG for PowerPoint); the HTML preview shows it" % path)
            else:
                self.warn.add(self.n, "figure not found: %s (placeholder drawn)" % path)
            shp = self._rect(s, l, t, max_w, max_h, self.S.theme["placeholder"], "BBBBBB")
            self._runs(shp.text_frame.paragraphs[0], "[figure: %s]" % os.path.basename(path), 16, "888888", align="center")
            return
        try:
            from PIL import Image
            with Image.open(p) as im:
                iw, ih = im.size
        except Exception:
            iw, ih = 4, 3
        scale = min(max_w / iw, max_h / ih)
        w, h = iw * scale, ih * scale
        s.shapes.add_picture(p, Inches(l + (max_w - w) / 2), Inches(t + (max_h - h) / 2), width=Inches(w), height=Inches(h))

    def _body(self, s, blocks, l, t, w, h, start=FONT_BODY):
        from pptx.util import Pt
        text_blocks = [b for b in blocks if b["t"] in ("bullet", "para")]
        callouts = [b for b in blocks if b["t"] == "callout"]
        avail = h - 1.05 * len(callouts)
        if text_blocks:
            fsize, overflow = fit_font(text_blocks, w, avail, start)
            if overflow:
                self.warn.add(self.n, "body text likely overflows even at %dpt: cut words" % fsize)
            tf = self._textbox(s, l, t, w, avail)
            for i, b in enumerate(text_blocks):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.space_after = Pt(fsize * 0.45)
                if b["t"] == "bullet":
                    self._bullet(p, b["level"]); self._runs(p, b["text"], fsize - 3 * b["level"], self.S.theme["text"])
                else:
                    self._nobullet(p); self._runs(p, b["text"], fsize, self.S.theme["text"])
        y = t + avail + 0.1 if text_blocks else t + h - 1.0 * len(callouts)
        for c in callouts:
            y += self._callout(s, c["text"], l, y, w) + 0.1

    # slide kinds ----------------------------------------------------
    def title_slide(self):
        from pptx.util import Pt
        m, S = self.S.meta, self.S
        s = self._slide()
        tf = self._textbox(s, MARGIN_IN, 1.5, SLIDE_W_IN - 2 * MARGIN_IN, 2.2, "bottom")
        self._runs(tf.paragraphs[0], m.get("title", "Untitled talk"), 40, S.accent, bold=True)
        if m.get("subtitle"):
            p2 = tf.add_paragraph(); p2.space_before = Pt(6); self._runs(p2, m["subtitle"], 26, S.theme["text"])
        self._rect(s, MARGIN_IN, 3.85, 1.6, 0.06, S.accent)
        tf = self._textbox(s, MARGIN_IN, 4.1, SLIDE_W_IN - 2 * MARGIN_IN, 1.3)
        p = tf.paragraphs[0]
        auth = split_authors(m.get("authors", ""))
        for i, a in enumerate(auth):
            r = p.add_run(); pres = a.endswith("*"); r.text = a.rstrip("*") + ("" if i == len(auth) - 1 else ", ")
            r.font.size = Pt(22); r.font.name = S.font; r.font.color.rgb = self._rgb(S.theme["text"]); r.font.bold = pres; r.font.underline = pres
        if m.get("affiliations"):
            p2 = tf.add_paragraph(); p2.space_before = Pt(6); self._runs(p2, m["affiliations"], 18, S.theme["muted"])
        foot = " · ".join(x for x in [m.get("venue", ""), m.get("url", "")] if x)
        if foot:
            tf = self._textbox(s, MARGIN_IN, SLIDE_H_IN - 1.0, SLIDE_W_IN - 2 * MARGIN_IN, 0.5)
            self._runs(tf.paragraphs[0], foot, 16, S.theme["muted"])
        x = MARGIN_IN
        for lg in [q.strip() for q in m.get("logos", "").split(",") if q.strip()]:
            self._image(s, lg, x, 0.45, 1.8, 0.7); x += 2.0

    def divider_slide(self, sl):
        S = self.S
        s = self._slide()
        tf = self._textbox(s, MARGIN_IN, 2.6, SLIDE_W_IN - 2 * MARGIN_IN, 1.6, "middle")
        self._runs(tf.paragraphs[0], sl["headline"], 40, S.accent, bold=True)
        self._rect(s, MARGIN_IN, 4.3, 1.6, 0.06, S.accent)
        sub = " ".join(b["text"] for st in sl["steps"] for b in st if b["t"] == "para")
        if sub:
            tf = self._textbox(s, MARGIN_IN, 4.5, SLIDE_W_IN - 2 * MARGIN_IN, 1.0); self._runs(tf.paragraphs[0], sub, 22, S.theme["muted"])
        self._footer(s)
        self.warn.add(self.n, "section divider: fine for >= 20-minute talks, padding in a 12-minute one (see antipatterns)")

    def big_number_slide(self, sl, blocks):
        S = self.S; d = sl["directives"]
        s = self._slide(); self._headline(s, sl["headline"])
        tf = self._textbox(s, MARGIN_IN, 2.2, SLIDE_W_IN - 2 * MARGIN_IN, 2.2, "middle")
        self._runs(tf.paragraphs[0], d["big"], BIG_PT, S.accent if d.get("tone") == "ours" else S.problem, bold=True, align="center")
        if d.get("sub"):
            tf = self._textbox(s, MARGIN_IN, 4.4, SLIDE_W_IN - 2 * MARGIN_IN, 0.9); self._runs(tf.paragraphs[0], d["sub"], 26, S.theme["text"], align="center")
        rest = [b for b in blocks if b["t"] in ("bullet", "para", "callout")]
        if rest:
            self._body(s, rest, MARGIN_IN, 5.3, SLIDE_W_IN - 2 * MARGIN_IN, 1.3, 20)
        if d.get("source"):
            tf = self._textbox(s, MARGIN_IN, SLIDE_H_IN - 0.85, SLIDE_W_IN - 2 * MARGIN_IN, 0.35); self._runs(tf.paragraphs[0], d["source"], FONT_SMALL, S.theme["muted"], italic=True)
        self._footer(s)

    def content_slide(self, sl, blocks):
        S = self.S; d = sl["directives"]
        s = self._slide(); self._headline(s, sl["headline"])
        imgs = [b for b in blocks if b["t"] == "img"]
        texts = [b for b in blocks if b["t"] in ("bullet", "para", "callout")]
        layout = d.get("layout", "")
        bw, bh = SLIDE_W_IN - 2 * MARGIN_IN, BODY_BOTTOM_IN - BODY_TOP_IN
        cap = d.get("caption") or next((b["text"] for b in blocks if b.get("t") == "caption"), None); cap_h = 0.4 if cap else 0
        if any(b["t"] == "colsplit" for b in blocks) or layout == "two-col":
            idx = next((i for i, b in enumerate(blocks) if b["t"] == "colsplit"), len(blocks) // 2)
            colw = (bw - 0.5) / 2
            callouts = [b for b in blocks if b["t"] == "callout"]
            colh = bh - 1.05 * len(callouts)
            self._body(s, [b for b in blocks[:idx] if b["t"] in ("bullet", "para")], MARGIN_IN, BODY_TOP_IN, colw, colh)
            self._body(s, [b for b in blocks[idx + 1:] if b["t"] in ("bullet", "para")], MARGIN_IN + colw + 0.5, BODY_TOP_IN, colw, colh)
            y = BODY_TOP_IN + colh + 0.1
            for c in callouts:
                y += self._callout(s, c["text"], MARGIN_IN, y, bw) + 0.1
        elif imgs:
            im = imgs[0]
            side, frac = figure_geometry(im["opts"], layout)
            callouts = [b for b in texts if b["t"] == "callout"]
            bullets = [b for b in texts if b["t"] != "callout"]
            if side in ("full", "center") or not bullets:
                fig_h = bh - cap_h - (1.1 if callouts else 0)
                self._image(s, im["path"], MARGIN_IN, BODY_TOP_IN, bw, fig_h)
                y = BODY_TOP_IN + fig_h
                if cap:
                    tf = self._textbox(s, MARGIN_IN, y, bw, cap_h); self._runs(tf.paragraphs[0], cap, FONT_SMALL, S.theme["muted"], italic=True, align="center"); y += cap_h
                for c in callouts:
                    y += self._callout(s, c["text"], MARGIN_IN, y + 0.1, bw) + 0.1
                if bullets:
                    self.warn.add(self.n, "text dropped under a full-width figure; use {right 55%} to keep it")
            else:
                fig_w = bw * frac; txt_w = bw - fig_w - 0.4
                fig_l = MARGIN_IN + txt_w + 0.4 if side == "right" else MARGIN_IN
                txt_l = MARGIN_IN if side == "right" else MARGIN_IN + fig_w + 0.4
                fig_h = bh - cap_h - (1.1 if callouts else 0)
                self._image(s, im["path"], fig_l, BODY_TOP_IN, fig_w, fig_h)
                if cap:
                    tf = self._textbox(s, fig_l, BODY_TOP_IN + fig_h, fig_w, cap_h); self._runs(tf.paragraphs[0], cap, FONT_SMALL, S.theme["muted"], italic=True, align="center")
                self._body(s, bullets, txt_l, BODY_TOP_IN, txt_w, fig_h)
                y = BODY_BOTTOM_IN - 0.95 * len(callouts)
                for c in callouts:
                    y += self._callout(s, c["text"], MARGIN_IN, y, bw) + 0.1
        else:
            self._body(s, texts, MARGIN_IN, BODY_TOP_IN, bw, bh)
        if d.get("qr"):
            self._qr(s, d["qr"])
        self._footer(s)

    def _qr(self, s, url):
        from pptx.util import Inches
        png = qr_png_bytes(url)
        if png:
            s.shapes.add_picture(io.BytesIO(png), Inches(SLIDE_W_IN - MARGIN_IN - 1.8), Inches(BODY_BOTTOM_IN - 1.9), width=Inches(1.8), height=Inches(1.8))
        else:
            self.warn.add(self.n, "qrcode module missing; URL printed without QR (add --with qrcode)")
        tf = self._textbox(s, SLIDE_W_IN - MARGIN_IN - 7.0, BODY_BOTTOM_IN - 0.05, 7.0, 0.35)
        self._runs(tf.paragraphs[0], url, 16, self.S.accent, bold=True, align="right")

    def emit(self, sl, blocks, last):
        imgs = [b for b in blocks if b["t"] == "img"]
        if "big" in sl["directives"]:
            self.big_number_slide(sl, blocks)
        else:
            self.content_slide(sl, blocks)
        if last:
            check_slide(self.warn, self.n, sl["headline"], blocks, imgs)

    def notes(self, text):
        self.prs.slides[len(self.prs.slides) - 1].notes_slide.notes_text_frame.text = text

    def save(self):
        self.prs.save(self.out_path)

# ------------------------------------------------------------------ HTML renderer (twin geometry, for Chrome print-to-PDF)
class HtmlDeck:
    def __init__(self, style, warn, base_dir, out_path):
        self.S, self.warn, self.base_dir, self.out_path = style, warn, base_dir, out_path
        self.n = 0
        self.parts = []

    def _inline(self, text):
        out = []
        for part in INLINE_RE.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                out.append("<b>%s</b>" % html.escape(part[2:-2]))
            elif part.startswith("`") and part.endswith("`"):
                out.append("<code>%s</code>" % html.escape(part[1:-1]))
            elif part.startswith("==") and part.endswith("=="):
                out.append('<b class="ours">%s</b>' % html.escape(part[2:-2]))
            elif part.startswith("!!") and part.endswith("!!"):
                out.append('<b class="problem">%s</b>' % html.escape(part[2:-2]))
            else:
                out.append(html.escape(part))
        return "".join(out)

    def _box(self, l, t, w, h, inner, cls="", style=""):
        return '<div class="abs %s" style="left:%.3fin;top:%.3fin;width:%.3fin;height:%.3fin;%s">%s</div>' % (cls, l, t, w, h, style, inner)

    def _img_src(self, path):
        p = path if os.path.isabs(path) else os.path.join(self.base_dir, path)
        if not os.path.exists(p):
            self.warn.add(self.n, "figure not found: %s (placeholder drawn in HTML)" % path)
            return None
        return "file://" + os.path.abspath(p)

    def _image(self, path, l, t, w, h):
        src = self._img_src(path)
        if not src:
            return self._box(l, t, w, h, '<div class="ph">[figure: %s]</div>' % html.escape(os.path.basename(path)))
        return self._box(l, t, w, h, '<img src="%s" alt="">' % html.escape(src), "fig")

    def _callout_html(self, text, l, t, w):
        h = 0.9 if len(plain(text)) <= 70 else 1.3
        return self._box(l, t, w, h, '<div class="co"><span>%s</span></div>' % self._inline(text), "callout"), h

    def _body(self, blocks, l, t, w, h, start=FONT_BODY):
        text_blocks = [b for b in blocks if b["t"] in ("bullet", "para")]
        callouts = [b for b in blocks if b["t"] == "callout"]
        avail = h - 1.05 * len(callouts)
        out = []
        if text_blocks:
            fsize, overflow = fit_font(text_blocks, w, avail, start)
            if overflow:
                self.warn.add(self.n, "body text likely overflows even at %dpt: cut words" % fsize)
            items = []
            for b in text_blocks:
                if b["t"] == "bullet":
                    items.append('<li class="l%d" style="font-size:%dpt">%s</li>' % (b["level"], fsize - 3 * b["level"], self._inline(b["text"])))
                else:
                    items.append('<p style="font-size:%dpt">%s</p>' % (fsize, self._inline(b["text"])))
            out.append(self._box(l, t, w, avail, '<ul class="body" style="font-size:%dpt">%s</ul>' % (fsize, "".join(items))))
        y = t + avail + 0.1 if text_blocks else t + h - 1.0 * len(callouts)
        for c in callouts:
            frag, ch = self._callout_html(c["text"], l, y, w); out.append(frag); y += ch + 0.1
        return "".join(out)

    def _headline(self, text):
        size = FONT_HEAD if len(plain(text)) <= 62 else FONT_HEAD - 4
        return self._box(MARGIN_IN, HEAD_TOP_IN, SLIDE_W_IN - 2 * MARGIN_IN, HEAD_H_IN, '<h1 style="font-size:%dpt">%s</h1>' % (size, self._inline(text)), "head")

    def _footer(self):
        out = []
        if self.S.footer:
            out.append(self._box(MARGIN_IN, SLIDE_H_IN - 0.45, SLIDE_W_IN - 2 * MARGIN_IN - 1.0, 0.3, '<div class="foot">%s</div>' % html.escape(self.S.footer)))
        if self.S.page_numbers:
            out.append(self._box(SLIDE_W_IN - MARGIN_IN - 0.8, SLIDE_H_IN - 0.45, 0.8, 0.3, '<div class="foot" style="text-align:right">%d</div>' % self.n))
        return "".join(out)

    def _open(self):
        self.n += 1
        return '<section class="slide">'

    def title_slide(self):
        m = self.S.meta
        s = [self._open()]
        inner = '<div class="title">%s</div>' % self._inline(m.get("title", "Untitled talk"))
        if m.get("subtitle"):
            inner += '<div class="subtitle">%s</div>' % self._inline(m["subtitle"])
        s.append(self._box(MARGIN_IN, 1.5, SLIDE_W_IN - 2 * MARGIN_IN, 2.2, inner, "vbottom"))
        s.append(self._box(MARGIN_IN, 3.85, 1.6, 0.06, "", "rule"))
        auth = split_authors(m.get("authors", ""))
        ah = ", ".join(('<span class="presenter">%s</span>' % html.escape(a.rstrip("*"))) if a.endswith("*") else html.escape(a) for a in auth)
        inner = '<div class="authors">%s</div>' % ah
        if m.get("affiliations"):
            inner += '<div class="affil">%s</div>' % self._inline(m["affiliations"])
        s.append(self._box(MARGIN_IN, 4.1, SLIDE_W_IN - 2 * MARGIN_IN, 1.3, inner))
        foot = " · ".join(x for x in [m.get("venue", ""), m.get("url", "")] if x)
        if foot:
            s.append(self._box(MARGIN_IN, SLIDE_H_IN - 1.0, SLIDE_W_IN - 2 * MARGIN_IN, 0.5, '<div class="venue">%s</div>' % html.escape(foot)))
        x = MARGIN_IN
        for lg in [q.strip() for q in m.get("logos", "").split(",") if q.strip()]:
            s.append(self._image(lg, x, 0.45, 1.8, 0.7)); x += 2.0
        s.append("</section>"); self.parts.append("".join(s))

    def divider_slide(self, sl):
        s = [self._open()]
        s.append(self._box(MARGIN_IN, 2.6, SLIDE_W_IN - 2 * MARGIN_IN, 1.6, '<div class="title">%s</div>' % self._inline(sl["headline"]), "vmiddle"))
        s.append(self._box(MARGIN_IN, 4.3, 1.6, 0.06, "", "rule"))
        sub = " ".join(b["text"] for st in sl["steps"] for b in st if b["t"] == "para")
        if sub:
            s.append(self._box(MARGIN_IN, 4.5, SLIDE_W_IN - 2 * MARGIN_IN, 1.0, '<div class="affil" style="font-size:22pt">%s</div>' % self._inline(sub)))
        s.append(self._footer()); s.append("</section>"); self.parts.append("".join(s))

    def big_number_slide(self, sl, blocks):
        d = sl["directives"]
        s = [self._open(), self._headline(sl["headline"])]
        cls = "ours" if d.get("tone") == "ours" else "problem"
        s.append(self._box(MARGIN_IN, 2.2, SLIDE_W_IN - 2 * MARGIN_IN, 2.2, '<div class="big %s">%s</div>' % (cls, self._inline(d["big"])), "vmiddle"))
        if d.get("sub"):
            s.append(self._box(MARGIN_IN, 4.4, SLIDE_W_IN - 2 * MARGIN_IN, 0.9, '<div class="sub">%s</div>' % self._inline(d["sub"])))
        rest = [b for b in blocks if b["t"] in ("bullet", "para", "callout")]
        if rest:
            s.append(self._body(rest, MARGIN_IN, 5.3, SLIDE_W_IN - 2 * MARGIN_IN, 1.3, 20))
        if d.get("source"):
            s.append(self._box(MARGIN_IN, SLIDE_H_IN - 0.85, SLIDE_W_IN - 2 * MARGIN_IN, 0.35, '<div class="src">%s</div>' % self._inline(d["source"])))
        s.append(self._footer()); s.append("</section>"); self.parts.append("".join(s))

    def content_slide(self, sl, blocks):
        d = sl["directives"]
        s = [self._open(), self._headline(sl["headline"])]
        imgs = [b for b in blocks if b["t"] == "img"]
        texts = [b for b in blocks if b["t"] in ("bullet", "para", "callout")]
        layout = d.get("layout", "")
        bw, bh = SLIDE_W_IN - 2 * MARGIN_IN, BODY_BOTTOM_IN - BODY_TOP_IN
        cap = d.get("caption") or next((b["text"] for b in blocks if b.get("t") == "caption"), None); cap_h = 0.4 if cap else 0
        if any(b["t"] == "colsplit" for b in blocks) or layout == "two-col":
            idx = next((i for i, b in enumerate(blocks) if b["t"] == "colsplit"), len(blocks) // 2)
            colw = (bw - 0.5) / 2
            callouts = [b for b in blocks if b["t"] == "callout"]
            colh = bh - 1.05 * len(callouts)
            s.append(self._body([b for b in blocks[:idx] if b["t"] in ("bullet", "para")], MARGIN_IN, BODY_TOP_IN, colw, colh))
            s.append(self._body([b for b in blocks[idx + 1:] if b["t"] in ("bullet", "para")], MARGIN_IN + colw + 0.5, BODY_TOP_IN, colw, colh))
            y = BODY_TOP_IN + colh + 0.1
            for c in callouts:
                frag, ch = self._callout_html(c["text"], MARGIN_IN, y, bw); s.append(frag); y += ch + 0.1
        elif imgs:
            im = imgs[0]
            side, frac = figure_geometry(im["opts"], layout)
            callouts = [b for b in texts if b["t"] == "callout"]
            bullets = [b for b in texts if b["t"] != "callout"]
            if side in ("full", "center") or not bullets:
                fig_h = bh - cap_h - (1.1 if callouts else 0)
                s.append(self._image(im["path"], MARGIN_IN, BODY_TOP_IN, bw, fig_h))
                y = BODY_TOP_IN + fig_h
                if cap:
                    s.append(self._box(MARGIN_IN, y, bw, cap_h, '<div class="cap">%s</div>' % self._inline(cap))); y += cap_h
                for c in callouts:
                    frag, ch = self._callout_html(c["text"], MARGIN_IN, y + 0.1, bw); s.append(frag); y += ch + 0.1
                if bullets:
                    self.warn.add(self.n, "text dropped under a full-width figure; use {right 55%} to keep it")
            else:
                fig_w = bw * frac; txt_w = bw - fig_w - 0.4
                fig_l = MARGIN_IN + txt_w + 0.4 if side == "right" else MARGIN_IN
                txt_l = MARGIN_IN if side == "right" else MARGIN_IN + fig_w + 0.4
                fig_h = bh - cap_h - (1.1 if callouts else 0)
                s.append(self._image(im["path"], fig_l, BODY_TOP_IN, fig_w, fig_h))
                if cap:
                    s.append(self._box(fig_l, BODY_TOP_IN + fig_h, fig_w, cap_h, '<div class="cap">%s</div>' % self._inline(cap)))
                s.append(self._body(bullets, txt_l, BODY_TOP_IN, txt_w, fig_h))
                y = BODY_BOTTOM_IN - 0.95 * len(callouts)
                for c in callouts:
                    frag, ch = self._callout_html(c["text"], MARGIN_IN, y, bw); s.append(frag); y += ch + 0.1
        else:
            s.append(self._body(texts, MARGIN_IN, BODY_TOP_IN, bw, bh))
        if d.get("qr"):
            png = qr_png_bytes(d["qr"])
            if png:
                s.append(self._box(SLIDE_W_IN - MARGIN_IN - 1.8, BODY_BOTTOM_IN - 1.9, 1.8, 1.8, '<img src="data:image/png;base64,%s" alt="">' % base64.b64encode(png).decode(), "fig"))
            s.append(self._box(SLIDE_W_IN - MARGIN_IN - 7.0, BODY_BOTTOM_IN - 0.05, 7.0, 0.35, '<div class="url">%s</div>' % html.escape(d["qr"])))
        s.append(self._footer()); s.append("</section>"); self.parts.append("".join(s))

    def emit(self, sl, blocks, last):
        if "big" in sl["directives"]:
            self.big_number_slide(sl, blocks)
        else:
            self.content_slide(sl, blocks)

    def notes(self, text):
        pass

    def save(self):
        S = self.S; T = S.theme
        css = """
@page { size: %.3fin %.3fin; margin: 0; }
html, body { margin: 0; padding: 0; background: #%s; }
* { box-sizing: border-box; }
.slide { position: relative; width: %.3fin; height: %.3fin; overflow: hidden; page-break-after: always; break-after: page; background: #%s; color: #%s; font-family: "%s", Carlito, "Helvetica Neue", Arial, sans-serif; }
.slide:last-child { page-break-after: auto; }
.abs { position: absolute; }
.head { display: flex; align-items: center; }
h1 { margin: 0; font-weight: 700; color: #%s; line-height: 1.15; }
ul.body { list-style: none; margin: 0; padding: 0; line-height: 1.3; }
ul.body li { position: relative; padding-left: 0.4in; margin-bottom: 0.45em; }
ul.body li::before { content: "\\2022"; position: absolute; left: 0.08in; }
ul.body li.l1 { margin-left: 0.45in; } ul.body li.l1::before { content: "\\2013"; }
ul.body li.l2 { margin-left: 0.9in; } ul.body li.l2::before { content: "\\2013"; }
ul.body p { margin: 0 0 0.45em 0; }
code { font-family: %s, Menlo, Consolas, monospace; font-size: 0.92em; }
b.ours { color: #%s; } b.problem { color: #%s; }
.fig { display: flex; align-items: center; justify-content: center; }
.fig img { max-width: 100%%; max-height: 100%%; }
.ph { width: 100%%; height: 100%%; background: #%s; border: 1px solid #bbb; color: #888; display: flex; align-items: center; justify-content: center; font-size: 16pt; }
.callout .co { width: 100%%; height: 100%%; border: 2pt solid #%s; background: #%s; border-radius: 0.14in; display: flex; align-items: center; padding: 0 0.25in; font-size: %dpt; font-weight: 700; }
.foot { font-size: 12pt; color: #%s; }
.vbottom { display: flex; flex-direction: column; justify-content: flex-end; } .vmiddle { display: flex; flex-direction: column; justify-content: center; }
.title { font-size: 40pt; font-weight: 700; color: #%s; line-height: 1.15; } .subtitle { font-size: 26pt; margin-top: 6pt; }
.rule { background: #%s; }
.authors { font-size: 22pt; } .presenter { font-weight: 700; text-decoration: underline; } .affil { font-size: 18pt; color: #%s; margin-top: 6pt; }
.venue { font-size: 16pt; color: #%s; }
.big { font-size: %dpt; font-weight: 700; text-align: center; line-height: 1; } .big.problem { color: #%s; } .big.ours { color: #%s; }
.sub { font-size: 26pt; text-align: center; } .src, .cap { font-size: %dpt; color: #%s; font-style: italic; text-align: center; }
.url { font-size: 16pt; color: #%s; font-weight: 700; text-align: right; }
""" % (SLIDE_W_IN, SLIDE_H_IN, T["bg"], SLIDE_W_IN, SLIDE_H_IN, T["bg"], T["text"], S.font, S.accent, FONT_CODE, S.accent, S.problem, T["placeholder"],
       S.accent, T["callout_fill"], CALLOUT_PT, T["muted"], S.accent, S.accent, T["muted"], T["muted"], BIG_PT, S.problem, S.accent, FONT_SMALL, T["muted"], S.accent)
        doc = '<!doctype html><html><head><meta charset="utf-8"><title>%s</title><style>%s</style></head><body>%s</body></html>' % (
            html.escape(S.meta.get("title", "deck")), css, "\n".join(self.parts))
        with open(self.out_path, "w", encoding="utf-8") as f:
            f.write(doc)

# ------------------------------------------------------------------ story lint (references/story-to-slides.md)
# Slides may declare their beat with `%% beat: <name>`. The lint checks the expanded IPADS storyline:
# figures where something must be understood, an insight slide, tags threaded challenge → mechanism → result,
# speaker notes that narrate mechanism figures.
FIG_BEATS = {"background", "suitor", "villain", "dark", "observation", "insight", "overview", "quest",
             "strawman", "mechanism", "example", "together", "result", "breakdown", "overhead"}
NOTE_BEATS = {"background", "suitor", "villain", "dark", "insight", "overview", "quest", "strawman",
              "mechanism", "example", "together"}
MECH_BEATS = {"quest", "strawman", "mechanism", "example"}
TAG_RE = re.compile(r"[❶-❿①-⑨]")

def story_lint(slides, meta):
    off = 2 if meta.get("title") else 1
    out, rows, beats = [], [], []
    tags_ch, tags_mech, tags_res = set(), {}, set()
    for i, sl in enumerate(slides):
        n = i + off
        beat = sl["directives"].get("beat", "").lower()
        blocks = [b for st in sl["steps"] for b in st]
        has_fig = any(b["t"] == "img" for b in blocks) or "big" in sl["directives"]
        nsteps = len(sl["steps"])
        text = sl["headline"] + " " + " ".join(b["text"] for b in blocks if isinstance(b.get("text"), str))
        tags = set(TAG_RE.findall(text))
        beats.append(beat)
        rows.append("%3d  %-11s %s%s  %s" % (n, beat or "-", "F" if has_fig else ".", nsteps if nsteps > 1 else " ", sl["headline"][:70]))
        if beat in FIG_BEATS and not has_fig:
            out.append("slide %d [%s]: no figure; this beat explains something, draw it (references/slide-figures.md)" % (n, beat))
        if beat in NOTE_BEATS and len(sl["notes"].split()) < 40:
            out.append("slide %d [%s]: speaker notes %d words; narrate the figure step by step (60-120 words)" % (n, beat, len(sl["notes"].split())))
        if beat == "challenges":
            tags_ch |= tags
        if beat in MECH_BEATS:
            for t in tags:
                tags_mech.setdefault(t, []).append(n)
        if beat in ("result", "breakdown", "summary"):
            tags_res |= tags
    if not any(beats):
        return ["story: no `%% beat:` directives; tag slides to get the storyline lint (references/story-to-slides.md)"], rows
    if "insight" not in beats:
        out.append("story: no `%% beat: insight` slide (beat 9: one boxed sentence on a measured fact)")
    elif "challenges" in beats and beats.index("challenges") < beats.index("insight"):
        out.append("story: challenges come before the insight (ANTI-STORY 6); move them after it")
    if not any(b in MECH_BEATS for b in beats):
        out.append("story: no quest/mechanism slides tagged")
    for t in sorted(tags_ch):
        ns = tags_mech.get(t, [])
        if not ns:
            out.append("story: tag %s never reaches a mechanism slide (dropped thread)" % t)
        elif len(ns) < 2:
            out.append("story: tag %s gets 1 mechanism slide; the quest needs 3-5 (re-invoke, strawman, mechanism builds, verdict)" % t)
        if t not in tags_res:
            out.append("story: tag %s never stamped on a result/breakdown/summary slide" % t)
    for t in sorted(tags_mech):
        if not any(len(slides[k - off]["steps"]) > 1 for k in tags_mech[t]):
            out.append("story: tag %s has no built (multi-state) mechanism figure; split one with scripts/svg_builds.py" % t)
    return out, rows

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("markdown")
    ap.add_argument("-o", "--out", help="output .pptx (default: <markdown>.pptx)")
    ap.add_argument("--html", help="output .html twin (default: <markdown>.html)")
    ap.add_argument("--no-pptx", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--no-builds", action="store_true", help="collapse -- build steps into single slides")
    ap.add_argument("--theme", choices=["light", "dark"])
    ap.add_argument("--story-map", action="store_true", help="print the beat map (slide, %%%% beat, figure, builds, headline)")
    a = ap.parse_args()
    with open(a.markdown, encoding="utf-8") as f:
        lines = f.read().splitlines()
    meta, body = parse_front_matter(lines)
    slides = parse_slides(body)
    base = os.path.splitext(a.markdown)[0]
    base_dir = os.path.dirname(os.path.abspath(a.markdown))
    style = Style(meta, a.theme)
    warn = Warnings()
    n_logical = len(slides) + (1 if meta.get("title") else 0)
    emitted = None
    if not a.no_pptx:
        try:
            import pptx  # noqa
        except ImportError:
            sys.exit("python-pptx missing. Run:  uv run --with python-pptx --with pillow --with qrcode python3 build_deck.py ...")
        out = a.out or base + ".pptx"
        d = PptxDeck(style, warn, base_dir, out); drive(d, slides, meta, a.no_builds); d.save(); emitted = d.n
        print("wrote %s" % out)
    if not a.no_html:
        hw = Warnings() if not a.no_pptx else warn  # avoid duplicate warnings
        h = HtmlDeck(style, hw, base_dir, a.html or base + ".html"); drive(h, slides, meta, a.no_builds); h.save(); emitted = emitted or h.n
        print("wrote %s" % h.out_path)
    print("%d slides emitted (%d logical + %d build steps)" % (emitted, n_logical, emitted - n_logical))
    mins = float(meta.get("minutes", 0) or 0)
    if mins:
        print("budget: %.1f logical slides/minute for a %.0f-minute slot (corpus median deck: 25 logical slides, storyline target ~2.2/min: 15 min = 32-36)" % (n_logical / mins, mins))
    for w in warn:
        print("WARN", w)
    story, rows = story_lint(slides, meta)
    if a.story_map:
        print("beat map (F = has figure, digit = build states):")
        for r in rows:
            print(r)
    for w in story:
        print("STORY", w)

if __name__ == "__main__":
    main()
