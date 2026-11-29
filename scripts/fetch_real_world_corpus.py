"""
Download the real-world validation PDFs listed in data/real_world/SOURCES.json, verify each
original's SHA-256, and cut the page excerpts used by the real-world eval.

  originals -> data/real_world/_downloads/<file>.pdf     (not committed)
  excerpts  -> data/real_world/corpus/<document_id>.pdf  (not committed)

Why excerpts: a 152-page annual report would take minutes to embed on CPU for every
benchmark run, and the eval only asks about the statements pages. The excerpt keeps the
original page objects (text layer, fonts, ruling lines) untouched -- PyMuPDF copies pages,
it does not re-render them -- so extraction behaves exactly as on the full file.

Run:  python scripts/fetch_real_world_corpus.py           (skips files already present)
      python scripts/fetch_real_world_corpus.py --force   (re-download)
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import json
import sys
import urllib.request
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "real_world"
MANIFEST = REAL / "SOURCES.json"
DOWNLOADS = REAL / "_downloads"
CORPUS = REAL / "corpus"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> None:
    # A browser-like User-Agent: some publisher CDNs reject the default Python one.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (LARP corpus fetcher)"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        f.write(resp.read())


def excerpt(src: Path, dest: Path, pages) -> None:
    with pymupdf.open(src) as doc:
        if pages == "all":
            shutil.copyfile(src, dest)
            return
        out = pymupdf.open()
        for p in pages:                          # manifest pages are 1-based
            out.insert_pdf(doc, from_page=p - 1, to_page=p - 1)
        # Deterministic bytes: copy the original metadata (no fresh timestamps) and keep no
        # random file /ID, so the same source always yields the same excerpt -- and therefore
        # the same document_version and corpus_version.
        out.set_metadata({k: v for k, v in doc.metadata.items() if k not in ("format", "encryption")})
        out.save(dest, garbage=3, deflate=True, no_new_id=True)
        out.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    CORPUS.mkdir(parents=True, exist_ok=True)
    ok = True
    for d in manifest["documents"]:
        original = DOWNLOADS / Path(d["source_url"]).name
        if args.force or not original.exists():
            print(f"downloading {d['source_url']}")
            download(d["source_url"], original)
        digest = sha256(original)
        if digest != d["original_sha256"]:
            # The ground truth was verified against one exact file; a new revision may differ.
            print(f"[X] {original.name}: sha256 {digest} != manifest {d['original_sha256']} "
                  "(publisher changed the file; ground truth not re-verified)")
            ok = False
            continue
        dest = CORPUS / f"{d['document_id']}.pdf"
        excerpt(original, dest, d["excerpt_pages"])
        with pymupdf.open(dest) as doc:
            print(f"[OK] {dest.relative_to(ROOT)}  ({doc.page_count} pages, sha256 verified)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
