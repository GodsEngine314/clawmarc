#!/usr/bin/env python3
"""Build and query the opt-in Clawmarc at Scale layouts."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Match the measured single-thread BLAS policy, before NumPy import.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from at_scale.catalog_index import CatalogIndex, build


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build from explicit JSONL card manifest into a new directory")
    b.add_argument("manifest", type=Path)
    b.add_argument("output", type=Path)
    b.add_argument("--separate-lexical", action="store_true", help="Disable mBERT/MPNet payload sharing")
    b.add_argument("--keep-fixed", action="store_true", help="Retain fixed-width comparison layout")
    b.add_argument("--keep-packed", action="store_true", help="Retain packed-vector comparison layout")
    for cmd in ("lexical", "vector"):
        p = sub.add_parser(cmd)
        p.add_argument("index", type=Path)
        p.add_argument("--profile", choices=("mbert", "mpnet", "bge"), required=True)
        p.add_argument("--condition", choices=("MIXED", "SAME", "STRICT-X"), default="MIXED")
        p.add_argument("--language", help="Required for SAME and STRICT-X")
        if cmd == "lexical":
            p.add_argument("--query", required=True)
            p.add_argument("--layout", choices=("predecoded", "mapped", "fixed"), default="predecoded")
            p.add_argument("--top-k", type=int, help="Optional bounded ranking; default exhaustive")
            p.add_argument("--target-family", help="Optional exact identity rank, even outside the prefix")
            p.add_argument("--dense-reference", action="store_true", help="Use dense BM25 intermediate for regression")
        else:
            p.add_argument("--query-vector", type=Path, required=True, help="JSON array of a query vector from the matching embedding profile")
            p.add_argument("--layout", choices=("resident", "native", "packed"), default="resident")
    a = ap.parse_args()
    if a.command == "build":
        path = build(a.manifest, a.output, separate_lexical=a.separate_lexical, keep_fixed=a.keep_fixed, keep_packed=a.keep_packed)
        print(json.dumps(json.loads((path / "index.json").read_bytes()), indent=2))
        return
    index = CatalogIndex(a.index)
    kwargs = {"condition": a.condition, "language": a.language, "layout": a.layout}
    if a.command == "lexical":
        with index.lexical(a.profile, **kwargs) as session:
            result = session.search(a.query, top_k=a.top_k, target_family=a.target_family, dense_reference=a.dense_reference)
    else:
        with index.vectors(a.profile, **kwargs) as session:
            result = session.search(json.loads(a.query_vector.read_bytes()))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
