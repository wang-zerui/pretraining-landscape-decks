#!/usr/bin/env python3
"""IPADS paper corpus, backed by the private GitHub repo wang-zerui/ipads-figures-pdfs.

The repo holds the 80 English IPADS papers (2023-2026) as pdf/<zoteroid>-<stem>.pdf.
This tool clones it on first use and rebuilds, in a local cache, the layout the
ipads-* skills were written against (the old Dropbox "SJTU IPADS - Recent 3 Years"
folder):

    <root>/files/<zoteroid>/<stem>.pdf          symlinks into the clone
    <root>/fulltext/<zoteroid>_<stem>.txt       pypdf text, pages joined by "\\n"
    <root>/arch-figures/all_captions.tsv        every "Figure N:" caption (pdf, figure, page, caption, class)
    <root>/index.tsv                            id <TAB> caption, id = <stem>_p<page>_fig<n>

Commands
    root                      build (if needed) and print <root>; use it as ROOT / CORPUS_DIR
    list                      zoteroid <TAB> stem <TAB> pdf path, one per paper
    pdf  <stem|zid|zid_stem>  path of one paper's PDF
    text <paper>...           path of each paper's fulltext (extracting if needed); --all for all
    page <id>...              render PDF page(s) to PNG for ids like kunserve-eurosys26_p4_fig3
                              (or a bare page, kunserve-eurosys26_p4, e.g. for a table);
                              prints "<png> <TAB> (Figure n on page p) <TAB> caption"
    grep <regex>              search all figure captions (case-insensitive); prints id <TAB> caption
    sample <seed> <n> [regex] seeded random pick of n papers (optionally among stems matching regex)

Locations (env): IPADS_PDFS = clone dir (default ~/ipads-figures-pdfs);
IPADS_CORPUS = cache root (default ~/.cache/ipads-corpus). Needs: git, pypdf
(pip install pypdf), and pdftoppm (poppler) or PyMuPDF for `page`.
"""
import csv
import os
import random
import re
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/wang-zerui/ipads-figures-pdfs"
CLONE = os.path.expanduser(os.environ.get("IPADS_PDFS", "~/ipads-figures-pdfs"))
ROOT = os.path.expanduser(os.environ.get("IPADS_CORPUS", "~/.cache/ipads-corpus"))
CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.)\s*(\d+)\s*[:.]\s*(.*)$")


def die(msg, code=2):
    print("ERROR: " + msg, file=sys.stderr)
    sys.exit(code)


def ensure_clone():
    if os.path.isdir(os.path.join(CLONE, "pdf")):
        return
    print(f"cloning {REPO_URL} -> {CLONE} (private, ~340MB) ...", file=sys.stderr)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", "clone", "--depth", "1", "-q", REPO_URL, CLONE], env=env)
    if r.returncode != 0:
        die(f"could not clone {REPO_URL} (private repo).\n"
            "  - Local machine: log git/gh in to a GitHub account with access.\n"
            "  - Claude cloud session: attach the repo first (add_repo owner=wang-zerui\n"
            "    repo=ipads-figures-pdfs), clone it as that tool says, and export\n"
            "    IPADS_PDFS=<clone dir>.")


def papers():
    """[(zid, stem, path)] sorted by zid."""
    ensure_clone()
    out = []
    for f in sorted(os.listdir(os.path.join(CLONE, "pdf"))):
        m = re.match(r"^(\d+)-(.+)\.pdf$", f)
        if m:
            out.append((m.group(1), m.group(2), os.path.join(CLONE, "pdf", f)))
    if not out:
        die(f"no PDFs under {CLONE}/pdf")
    return out


def find(name):
    name = os.path.basename(name)
    name = re.sub(r"\.(pdf|txt)$", "", name)
    hits = [p for p in papers() if name in (p[1], p[0], f"{p[0]}_{p[1]}", f"{p[0]}-{p[1]}")]
    if len(hits) > 1:
        die(f"'{name}' names {len(hits)} papers; use <zoteroid>_<stem>: "
            + ", ".join(f"{z}_{s}" for z, s, _ in hits))
    if not hits:
        die(f"no paper '{name}' in the corpus (try: ipads_corpus.py list)")
    return hits[0]


def paper_id(zid, stem, all_papers):
    """Stem, or <zoteroid>_<stem> when two papers share the stem (e.g. arXiv ids)."""
    return f"{zid}_{stem}" if sum(1 for _, s, _ in all_papers if s == stem) > 1 else stem


def page_texts(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        die("pypdf is required: pip install pypdf")
    return [(pg.extract_text() or "") for pg in PdfReader(path).pages]


def build_root(need_text=True):
    ps = papers()
    for sub in ("files", "fulltext", "arch-figures"):
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    for zid, stem, path in ps:
        d = os.path.join(ROOT, "files", zid)
        os.makedirs(d, exist_ok=True)
        link = os.path.join(d, stem + ".pdf")
        if not os.path.lexists(link):
            os.symlink(path, link)
    cap_tsv = os.path.join(ROOT, "arch-figures", "all_captions.tsv")
    index = os.path.join(ROOT, "index.tsv")
    todo = [p for p in ps if not os.path.exists(os.path.join(ROOT, "fulltext", f"{p[0]}_{p[1]}.txt"))]
    if not need_text or (not todo and os.path.exists(cap_tsv) and os.path.exists(index)):
        return ROOT
    print(f"extracting text + captions from {len(ps)} papers (once, a few minutes) ...", file=sys.stderr)
    rows = []
    for zid, stem, path in ps:
        pages = page_texts(path)
        ft = os.path.join(ROOT, "fulltext", f"{zid}_{stem}.txt")
        if not os.path.exists(ft):
            with open(ft + ".tmp", "w", encoding="utf-8") as f:
                f.write("\n".join(pages))
            os.replace(ft + ".tmp", ft)
        seen = set()
        for i, txt in enumerate(pages, 1):
            for line in txt.splitlines():
                m = CAPTION_RE.match(line)
                if m and (m.group(1), i) not in seen:
                    seen.add((m.group(1), i))
                    cap = re.sub(r"\s+", " ", line.strip())[:200]
                    rows.append((stem, m.group(1), i, cap, paper_id(zid, stem, ps)))
    with open(cap_tsv + ".tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["pdf", "figure", "page", "caption", "class"])
        for stem, fig, pg, cap, _ in rows:
            w.writerow([stem + ".pdf", fig, pg, cap, ""])
    os.replace(cap_tsv + ".tmp", cap_tsv)
    with open(index + ".tmp", "w", encoding="utf-8") as f:
        for _, fig, pg, cap, pid in rows:
            f.write(f"{pid}_p{pg}_fig{fig}\t{cap}\n")
    os.replace(index + ".tmp", index)
    return ROOT


def text_path(zid, stem):
    ft = os.path.join(ROOT, "fulltext", f"{zid}_{stem}.txt")
    if not os.path.exists(ft):
        build_root()
    return ft


def render(path, page, out_png):
    if shutil.which("pdftoppm"):
        base = out_png[:-4]
        subprocess.run(["pdftoppm", "-q", "-f", str(page), "-l", str(page), "-r", "150",
                        "-png", "-singlefile", path, base], check=True)
        return
    try:
        import fitz  # PyMuPDF
    except ImportError:
        die("rendering needs poppler (brew install poppler / apt install poppler-utils) "
            "or PyMuPDF (pip install pymupdf)")
    doc = fitz.open(path)
    doc[page - 1].get_pixmap(dpi=150).save(out_png)


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    if cmd == "root":
        print(build_root())
    elif cmd == "list":
        for zid, stem, path in papers():
            print(f"{zid}\t{stem}\t{path}")
    elif cmd == "pdf":
        for a in args or die("usage: pdf <paper>"):
            print(find(a)[2])
    elif cmd == "text":
        if args == ["--all"]:
            build_root()
            args = [f"{z}_{s}" for z, s, _ in papers()]
        for a in args or die("usage: text <paper>... | --all"):
            zid, stem, _ = find(a)
            print(text_path(zid, stem))
    elif cmd == "page":
        outdir = os.path.join(ROOT, "pages")
        os.makedirs(outdir, exist_ok=True)
        caps = {}
        cap_tsv = os.path.join(ROOT, "arch-figures", "all_captions.tsv")
        if os.path.exists(cap_tsv):
            with open(cap_tsv, encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    caps[(r["pdf"][:-4], r["figure"], r["page"])] = r["caption"]
        for a in args or die("usage: page <stem>_p<N>[_fig<M>]..."):
            m = re.match(r"^(.+)_p(\d+)(?:_fig(\d+))?$", re.sub(r"\.png$", "", os.path.basename(a)))
            if not m:
                print(f"ERROR: '{a}' is not <stem>_p<N>[_fig<M>]", file=sys.stderr)
                continue
            stem, pg, fig = m.group(1), int(m.group(2)), m.group(3)
            zid, stem, path = find(stem)
            png = os.path.join(outdir, f"{zid}_{stem}_p{pg}.png")
            if not os.path.exists(png):
                render(path, pg, png)
            if fig is None:
                print(f"{png}\t(page {pg})\t")
                continue
            cap = None if paper_id(zid, stem, papers()) != stem else caps.get((stem, fig, str(pg)))
            if cap is None:
                for line in page_texts(path)[pg - 1].splitlines():
                    mm = CAPTION_RE.match(line)
                    if mm and mm.group(1) == fig:
                        cap = re.sub(r"\s+", " ", line.strip())
                        break
            print(f"{png}\t(Figure {fig} on page {pg})\t{cap or 'caption not found on page'}")
    elif cmd == "grep":
        if not args:
            die("usage: grep <regex>")
        build_root()
        rx = re.compile(args[0], re.I)
        hits = 0
        with open(os.path.join(ROOT, "index.tsv"), encoding="utf-8") as f:
            for line in f:
                if rx.search(line.split("\t", 1)[1]):
                    sys.stdout.write(line)
                    hits += 1
        if not hits:
            print(f"no caption matches '{args[0]}'", file=sys.stderr)
    elif cmd == "sample":
        if len(args) < 2:
            die("usage: sample <seed> <n> [stem-regex]")
        pool = papers()
        if len(args) > 2:
            pool = [p for p in pool if re.search(args[2], p[1], re.I)]
        rnd = random.Random(int(args[0]))
        pool = list(pool)
        rnd.shuffle(pool)
        for zid, stem, path in pool[: int(args[1])]:
            print(f"{zid}\t{stem}\t{path}")
    else:
        die(f"unknown command '{cmd}' (see --help)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except BrokenPipeError:  # e.g. `... grep x | head`
        sys.stderr.close()
        sys.exit(0)
