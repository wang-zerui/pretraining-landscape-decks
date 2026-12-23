#!/usr/bin/env python3
"""get_deck.py - fetch a corpus slide deck on demand and (optionally) render pages.

Usage:
  python3 scripts/get_deck.py <deck_id> [--pages 2-9|18|3,7,12] [--out DIR]
  python3 scripts/get_deck.py --list [substring]

deck_id is the file stem used in the guides, e.g. nsdi26_slides-gu or osdi25_slides_zhu_jinhao.

Resolution order (first hit wins; the PDF is verified against the manifest's SHA-256):
  1. bundled page images  exemplars/pages.pdf (567 cited pages, one per PDF page; extracted on use)
  2. skill-local PDF      corpus/<conf>/<deck_id>.pdf
  3. cache                $USENIX_SLIDES_CACHE (default ~/.cache/usenix-talk-deck)
  4. GitHub               sparse partial clone of the private repo, fetching only this one PDF
  5. official USENIX URL  from the manifest (may be blocked by sandbox network rules)

Prints bundled page paths, then (if anything was missing) the PDF path and freshly rendered pages.
"""
import argparse, csv, hashlib, os, shutil, subprocess, sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
REPO_URL = os.environ.get("USENIX_SLIDES_REPO", "https://github.com/wang-zerui/personal-agent-skills")
REPO_BRANCH = os.environ.get("USENIX_SLIDES_BRANCH", "main")
REPO_SUBDIR = "claude/usenix-talk-slides/corpus"
CACHE = Path(os.environ.get("USENIX_SLIDES_CACHE", Path.home() / ".cache" / "usenix-talk-deck"))


def manifest():
    rows = {}
    for mf in ("slides_manifest.csv", "nsdi26_slides_manifest.csv"):
        p = SKILL / "corpus" / mf
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[Path(r["local_file"]).stem] = r
    return rows


def sha_ok(path, sha):
    if not path.exists():
        return False
    if not sha:
        return True
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == sha


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def from_github(rel, sha):
    repo = CACHE / "repo"
    target = repo / REPO_SUBDIR / rel
    if sha_ok(target, sha):
        return target
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
    if not (repo / ".git").exists():
        if repo.exists():
            shutil.rmtree(repo)
        repo.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                            "--no-checkout", "-b", REPO_BRANCH, REPO_URL, str(repo)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            log(f"github: clone failed: {r.stderr.strip()[:300]}")
            return None
        git("sparse-checkout", "set", "--no-cone", f"/{REPO_SUBDIR}/*.csv")
    r = git("sparse-checkout", "add", f"/{REPO_SUBDIR}/{rel}")
    r = git("checkout", "-q", REPO_BRANCH)
    if r.returncode != 0:
        log(f"github: checkout failed: {r.stderr.strip()[:300]}")
        return None
    return target if sha_ok(target, sha) else None


def from_usenix(url, dest, sha):
    if not url:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "2", "--max-time", "180", "-o", str(dest), url],
                       capture_output=True, text=True)
    if r.returncode == 0 and sha_ok(dest, sha):
        return dest
    log(f"usenix: download failed ({r.stderr.strip()[:200] or 'checksum mismatch'})")
    dest.unlink(missing_ok=True)
    return None


def bundled_pages(deck, pages, out):
    """Pull requested pages out of exemplars/pages.pdf (one embedded JPEG per PDF page, located via
    exemplars/INDEX.tsv) into `out`. Returns (paths, missing_pages)."""
    book, index = SKILL / "exemplars" / "pages.pdf", SKILL / "exemplars" / "INDEX.tsv"
    if not (book.exists() and index.exists()):
        return [], list(pages)
    where = {}
    with open(index, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["deck_id"] == deck:
                where[int(r["page"])] = int(r["pdf_page"])
    found, missing = [], []
    for p in pages:
        if p not in where:
            missing.append(p)
            continue
        dest = out / f"p{p:03d}.jpg"
        if not dest.exists() and not extract_page(book, where[p], dest):
            missing.append(p)
            continue
        found.append(dest)
    return found, missing


def extract_page(book, n, dest):
    """Write PDF page n of the exemplar book to dest: the original JPEG if possible, else a render."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.with_suffix("")
    if shutil.which("pdfimages"):
        subprocess.run(["pdfimages", "-j", "-f", str(n), "-l", str(n), str(book), str(stem)],
                       capture_output=True)
        got = sorted(dest.parent.glob(stem.name + "-*.jpg"))
        if got:
            got[0].rename(dest)
            for extra in got[1:]:
                extra.unlink()
            return True
    try:
        import fitz  # pymupdf
        doc = fitz.open(book)
        xref = doc[n - 1].get_images()[0][0]
        dest.write_bytes(doc.extract_image(xref)["image"])
        return True
    except Exception:
        pass
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-jpeg", "-r", "72", "-f", str(n), "-l", str(n), "-singlefile",
                        str(book), str(stem)], capture_output=True)
        return dest.exists()
    return False


def parse_pages(spec):
    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages += range(int(a), int(b) + 1)
        elif part:
            pages.append(int(part))
    return pages


def render(pdf, pages, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in pages:
        base = out / f"p{p:03d}"
        if shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm", "-png", "-r", "110", "-f", str(p), "-l", str(p), "-singlefile",
                            str(pdf), str(base)], capture_output=True)
        else:
            try:
                import fitz  # pymupdf
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymupdf"], capture_output=True)
                import fitz
            doc = fitz.open(pdf)
            if 1 <= p <= doc.page_count:
                doc[p - 1].get_pixmap(dpi=110).save(str(base) + ".png")
        if base.with_suffix(".png").exists():
            paths.append(base.with_suffix(".png"))
        else:
            log(f"render: page {p} not found in {pdf.name}")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck_id", nargs="?")
    ap.add_argument("--pages")
    ap.add_argument("--out")
    ap.add_argument("--list", nargs="?", const="", metavar="SUBSTR")
    a = ap.parse_args()
    rows = manifest()

    if a.list is not None:
        for k, r in sorted(rows.items()):
            if a.list.lower() in (k + r["title"]).lower():
                print(f"{k}\t{r['title']}")
        return

    deck = a.deck_id.removesuffix(".pdf") if a.deck_id else None
    if not deck or deck not in rows:
        sys.exit(f"unknown deck_id {deck!r}; try --list")
    row = rows[deck]
    rel, sha = row["local_file"], row.get("sha256", "")
    pages = parse_pages(a.pages) if a.pages else []
    out = Path(a.out) if a.out else CACHE / "pages" / deck

    # 1. bundled exemplar images (exemplars/pages.pdf) -> extract what we have; fetch the PDF only
    #    for pages the bundle does not contain (or for the whole deck when no --pages given).
    found, missing = bundled_pages(deck, pages, out) if pages else ([], [])
    if pages and not missing:
        print("(bundled exemplar pages; PDF not fetched)")
        for f in found:
            print(f)
        return
    for f in found:
        print(f)
    if found:
        pages = missing

    pdf = None
    for cand in (SKILL / "corpus" / rel, CACHE / "pdf" / rel):
        if sha_ok(cand, sha):
            pdf = cand
            break
    if pdf is None:
        pdf = from_github(rel, sha)
    if pdf is None:
        pdf = from_usenix(row.get("slide_url"), CACHE / "pdf" / rel, sha)
    if pdf is None:
        sys.exit(f"could not fetch {deck}. GitHub: {REPO_URL}/blob/{REPO_BRANCH}/{REPO_SUBDIR}/{rel}  "
                 f"official: {row.get('slide_url')}")
    print(pdf)
    for p in render(pdf, pages, out) if pages else []:
        print(p)


if __name__ == "__main__":
    main()
