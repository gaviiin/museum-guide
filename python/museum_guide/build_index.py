"""Build an on-device index + metadata bundle from a gallery.

The gallery is described by a CSV with columns:
    id,title,artist,year,medium,location,summary,image

`image` is a path relative to --gallery. Multiple rows may share an id
(several photos of the same work); each row becomes one index entry and
the app resolves any of them to the same artwork.

Usage:
    python -m museum_guide.build_index \
        --gallery data/gallery --metadata data/gallery/metadata.csv \
        --out build/index.bin --dtype int8
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .index_format import write_index


def load_metadata(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("metadata CSV is empty")
    required = {"id", "title", "image"}
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"metadata CSV missing columns: {sorted(missing)}")
    return rows


def metadata_json(rows: list[dict]) -> list[dict]:
    seen: dict[int, dict] = {}
    for row in rows:
        aid = int(row["id"])
        if aid in seen:
            continue
        seen[aid] = {
            "id": aid,
            "title": row["title"],
            "artist": row.get("artist") or None,
            "year": int(row["year"]) if row.get("year") else None,
            "medium": row.get("medium") or None,
            "location": row.get("location") or None,
            "summary": row.get("summary") or "",
        }
    return list(seen.values())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gallery", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", choices=["f32", "int8"], default="int8")
    ap.add_argument("--model", default="mobileclip_s2")
    ap.add_argument("--checkpoint", default="checkpoints/mobileclip_s2.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    rows = load_metadata(args.metadata)
    paths = [args.gallery / row["image"] for row in rows]
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing gallery image: {p}")

    from .embed import ImageEmbedder

    embedder = ImageEmbedder(args.model, args.checkpoint, args.device)
    vectors = embedder.embed_images(paths)
    ids = np.array([int(row["id"]) for row in rows], dtype=np.uint64)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_index(args.out, ids, vectors, dtype=args.dtype)

    meta_path = args.out.with_name("metadata.json")
    meta_path.write_text(
        json.dumps(metadata_json(rows), indent=2, ensure_ascii=False))

    print(f"wrote {args.out} ({len(rows)} vectors, dim {vectors.shape[1]}, "
          f"{args.dtype}) and {meta_path}")


if __name__ == "__main__":
    main()
