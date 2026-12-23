#!/usr/bin/env python3
"""svg_builds.py — split ONE hand-authored slide figure into build states and render each to PNG.

Draw the whole mechanism once (ipads-arch-figures style, slide-scale canvas from
templates/slide-fig-*.svg), then tag elements/groups with attributes:

  data-build="k"       element appears from build step k on (default: always visible)
  data-until="k"       element is visible only up to step k (swap a "before" state out)
  data-dim-after="k"   element is drawn at 30% opacity after step k ("dim what is done")
  data-hot="k"         element gets the problem/accent emphasis only AT step k:
                       adds stroke-width +1.5 and keeps full opacity (use on the live stage)

Usage:
  python3 svg_builds.py figures/fig_mech1.svg [--out figures] [--no-render] [--scale 3]

Writes fig_mech1_s1.svg … fig_mech1_sN.svg (+ .png unless --no-render) and prints the
slide-markdown snippet for the build sequence. Rendering tries, in order:
  1. the sibling ipads-arch-figures skill's scripts/render.sh (Chrome or rsvg-convert)
  2. rsvg-convert on PATH
  3. cairosvg (python; `uv run --with cairosvg python3 svg_builds.py ...`)
"""
import argparse, copy, os, re, shutil, subprocess, sys
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
ATTRS = ("data-build", "data-until", "data-dim-after", "data-hot")


def n_steps(root):
    hi = 1
    for el in root.iter():
        for a in ("data-build", "data-dim-after", "data-hot"):
            v = el.get(a)
            if v and v.isdigit():
                hi = max(hi, int(v) + (1 if a == "data-dim-after" else 0))
        v = el.get("data-until")
        if v and v.isdigit():
            hi = max(hi, int(v) + 1)
    return hi


def state(root, k):
    r = copy.deepcopy(root)
    parent = {c: p for p in r.iter() for c in p}
    drop = []
    for el in r.iter():
        b, u = el.get("data-build"), el.get("data-until")
        d, h = el.get("data-dim-after"), el.get("data-hot")
        if (b and int(b) > k) or (u and int(u) < k):
            drop.append(el); continue
        if d and k > int(d):
            el.set("opacity", "0.3")
        if h and k == int(h):
            sw = float(el.get("stroke-width", "1.5"))
            el.set("stroke-width", "%g" % (sw + 1.5))
        for a in ATTRS:
            el.attrib.pop(a, None)
    for el in drop:
        if el in parent:
            parent[el].remove(el)
    return r


def find_render_sh():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "..", "..", "ipads-arch-figures", "scripts", "render.sh"),
                 os.path.expanduser("~/.claude/skills/ipads-arch-figures/scripts/render.sh")):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def has_chrome():
    return any(shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser")) or \
        os.path.exists("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def render(svg, scale):
    png = svg[:-4] + ".png"
    rs = find_render_sh()
    if rs and (has_chrome() or shutil.which("rsvg-convert")):
        env = dict(os.environ, SCALE=str(scale))
        subprocess.run(["bash", rs, svg], check=True, env=env, stdout=subprocess.DEVNULL)
        return png
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-f", "png", "--zoom", str(scale), "-o", png, svg], check=True)
        return png
    try:
        import cairosvg
    except ImportError:
        sys.exit("no renderer: install Chrome or librsvg, or run with `uv run --with cairosvg python3 svg_builds.py ...`")
    cairosvg.svg2png(url=svg, write_to=png, scale=scale, background_color="white")
    return png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("svg")
    ap.add_argument("--out", help="output dir (default: next to the SVG)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--scale", type=float, default=3)
    ap.add_argument("--place", default="full", help="figure option for the printed snippet, e.g. 'full' or 'right 55%%'")
    a = ap.parse_args()
    tree = ET.parse(a.svg)
    root = tree.getroot()
    out = a.out or os.path.dirname(os.path.abspath(a.svg))
    os.makedirs(out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.svg))[0]
    n = n_steps(root)
    if n > 4:
        print("warn: %d build states; the corpus keeps a built slide to 3 pages at the median, 6 at most" % n, file=sys.stderr)
    paths = []
    for k in range(1, n + 1):
        p = os.path.join(out, "%s_s%d.svg" % (base, k))
        ET.ElementTree(state(root, k)).write(p, encoding="utf-8", xml_declaration=False)
        paths.append(render(p, a.scale) if not a.no_render else p)
    rel = os.path.relpath(out, os.getcwd())
    print("%d build state(s):" % n)
    for p in paths:
        print("  " + p)
    print("\nslide-markdown:")
    for i, p in enumerate(paths):
        if i:
            print("--")
        print("![%s step %d](%s/%s){%s}" % (base, i + 1, os.path.basename(rel) if rel != "." else ".",
                                           os.path.basename(re.sub(r"\.svg$", ".png", p)), a.place))


if __name__ == "__main__":
    main()
