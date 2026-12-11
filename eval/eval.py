"""Retrieval hit-rate check.

1. Upload your PDFs through the app (or POST /api/documents).
2. Write 20-30 questions in eval/questions.json:
   {"question": "...", "filename": "file.pdf", "expected_page": 4}
3. Run from backend/:  python -m eval.eval --k 5

A question is a hit if any of the top-k chunks comes from the expected file and page.
Re-run after changing CHUNK_SIZE / CHUNK_OVERLAP / TOP_K (re-upload docs after chunk changes)
and record hit rate in your resume bullet.
"""
import argparse
import json
from pathlib import Path

from app import store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval/questions.json")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    items = json.loads(Path(args.file).read_text())
    hits, misses = 0, []
    for it in items:
        results = store.retrieve(it["question"], k=args.k)
        ok = any(r["filename"] == it["filename"] and r["page"] == it["expected_page"] for r in results)
        hits += ok
        if not ok:
            misses.append((it["question"], it["expected_page"], [(r["filename"], r["page"]) for r in results]))

    print(f"Hit@{args.k}: {hits}/{len(items)} = {hits / len(items):.1%}")
    for q, page, got in misses:
        print(f"\nMISS: {q}\n  expected page {page}, got {got}")


if __name__ == "__main__":
    main()
