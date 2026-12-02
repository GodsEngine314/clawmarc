#!/usr/bin/env python3
"""Opt-in single-model batch minting using the audited S4 constructor reuse.

Uses the original catalog producer; does not change the card format or pooling.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REFERENCE))
import libangel_catalog as catalog
import libangel_mint as mint
from libangel_card import verify_card
from at_scale.producer import ReusableEmbedding


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def batch(manifest, output, model, issued, *, content_policy=None, verifier=None):
    """Mint into a new directory; inputs are explicit, not discovered recursively.

    Optional cached native extraction requires matching source and text SHA-256
    pins. A cache's origin is the caller's responsibility, just as in A07.
    """
    manifest = Path(manifest).resolve(strict=True)
    output = Path(output).absolute()
    require(not output.exists() and not output.is_symlink(), "Output already exists")
    profile = mint.lookup_embedding_profile(model)
    require(profile is not None, "Unknown registered model")
    names = {1: "bge", 2: "mbert", 3: "mpnet"}
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(bool(rows), "Empty source manifest")
    for r in rows:
        for k in ("doc_id", "family", "language", "source"):
            require(isinstance(r.get(k), str) and bool(r[k].strip()), f"Missing {k}")
    require(len({r['doc_id'] for r in rows}) == len(rows), "Duplicate document IDs")
    require(type(issued) is int and issued > 0, "Use an explicit positive issuance timestamp")
    worker = ReusableEmbedding(mint, model)
    old_embedding, old_tool, old_argv = catalog.document_embedding_f16le, catalog.run_text_tool, sys.argv
    # Original reference supports Python 3.11 dt.UTC; A07 used the same alias
    # for the Jetson's Python 3.10 runtime. No file edits or global model cache.
    had_utc = hasattr(dt, "UTC")
    if not had_utc:
        dt.UTC = dt.timezone.utc
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    out_rows = []
    try:
        catalog.document_embedding_f16le = worker
        for i, row in enumerate(sorted(rows, key=lambda x: x["doc_id"])):
            src = (manifest.parent / row["source"]).resolve(strict=True)
            before = file_sha(src)
            require(row.get("source_sha256", before) == before, "Source digest mismatch")
            cached = row.get("native_text")
            cached_sha = None
            catalog.run_text_tool = old_tool
            calls = 0
            if cached is not None:
                require(src.suffix.lower() == ".pdf" and row.get("source_sha256") == before, "Cached PDF extraction needs a pinned source")
                cache = (manifest.parent / cached).resolve(strict=True).read_bytes()
                cached_sha = hashlib.sha256(cache).hexdigest()
                require(row.get("native_text_sha256") == cached_sha, "Native extraction digest mismatch")
                text = cache.decode("utf-8", errors="replace")
                require(bool(catalog.clean_text(text)), "Empty cached native extraction")

                def adapter(cmd, data=None):
                    nonlocal calls
                    args = list(map(str, cmd))
                    require(data is None, "Unexpected extractor stdin")
                    if args == ["pdftotext", "-layout", "-enc", "UTF-8", str(src), "-"]:
                        calls += 1
                        return text
                    require(args == ["file", "-b", "--mime-type", str(src)], "Unexpected extraction command")
                    return old_tool(cmd)

                catalog.run_text_tool = adapter
            name = f"{i:08d}"
            card_path = temp / "cards" / (name + ".cxcc")
            meta_path = temp / "cards" / (name + ".json")
            args = [str(catalog.__file__), str(src), "--out-card", str(card_path), "--out-meta", str(meta_path),
                    "--schema", str(REFERENCE / "clawmarc_catalog_card.h"), "--embedding-model", model,
                    "--card-issued-unix", str(issued), "--no-ocr"]
            if content_policy:
                args.extend(["--content-policy", str(Path(content_policy).resolve(strict=True))])
            sys.argv = args
            catalog.main()
            raw = card_path.read_bytes()
            verify_card(raw)
            require(raw[0x50:0x70].hex() == before and file_sha(src) == before, "Source changed during minting")
            require(struct.unpack_from("<H", raw, 0x304)[0] == profile[0], "Unexpected/missing embedding profile")
            require(cached is None or calls == 1, "Cached extraction did not execute exactly once")
            if verifier:
                p = subprocess.run([str(Path(verifier).resolve(strict=True)), str(card_path), "--object", str(src)],
                                   capture_output=True, check=True)
                require(all(s in p.stdout for s in (b"crc32=ok", b"ed25519=ok", b"object=ok")), "C verifier did not report source-bound PASS")
            out_rows.append({**{k: row[k] for k in ("doc_id", "family", "language")},
                             "profile": names[profile[0]], "card": card_path.relative_to(temp).as_posix(),
                             "card_sha256": hashlib.sha256(raw).hexdigest(), "source_sha256": before,
                             "native_text_sha256": cached_sha})
        (temp / "cards.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out_rows), encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), "Output appeared during batch")
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    finally:
        catalog.document_embedding_f16le, catalog.run_text_tool, sys.argv = old_embedding, old_tool, old_argv
        if not had_utc:
            del dt.UTC
    return {"documents": len(out_rows), "model_loads": worker.loads, "model_reuses": worker.reuses,
            "issuer": "original reference test seed (not production trust)", "output": str(output)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--model", required=True, help="Registered model name or exact local checkpoint directory")
    ap.add_argument("--issued-unix", required=True, type=int)
    ap.add_argument("--content-policy", type=Path)
    ap.add_argument("--verifier", type=Path, help="Optional existing original C cxcc-verify executable")
    a = ap.parse_args()
    print(json.dumps(batch(a.manifest, a.output, a.model, a.issued_unix,
                           content_policy=a.content_policy, verifier=a.verifier), indent=2))


if __name__ == "__main__":
    main()
