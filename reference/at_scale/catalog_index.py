"""Portable adapters for the audited kernels; not the historical benchmark runner.

Input is an explicit JSONL card manifest. No corpus discovery or query partition access.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from libangel_card import verify_card
from . import access, bounded, codec, lexical_index as ix, scoring, sparse, vector_kernel, vector_math

PROFILES = {1: ("bge", 384), 2: ("mbert", 768), 3: ("mpnet", 768)}
DIMS = {name: dim for name, dim in PROFILES.values()}
FIELDS = ("doc_id", "family", "language")
FORMAT = "clawmarc-at-scale-index-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_sha(value, label):
    require(isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value), f"Invalid {label}")


def read_manifest(path):
    """Resolve only explicit card paths relative to the manifest."""
    path = Path(path).resolve(strict=True)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        require(isinstance(row, dict), "Manifest entries must be objects")
        for k in FIELDS + ("card",):
            require(isinstance(row.get(k), str) and bool(row[k].strip()), f"Missing {k}")
        r = dict(row)
        r["card"] = (path.parent / row["card"]).resolve(strict=True)
        require(r["card"].is_file(), "Card must be a regular file")
        for k in ("card_sha256", "source_sha256", "native_text_sha256"):
            if k in r and r[k] is not None:
                check_sha(r[k], k)
        rows.append(r)
    require(bool(rows), "Empty card manifest")
    return rows


def read_card(row):
    """Verify layout, signature, CRC and embedded text/vector hashes.

    Signature verification uses the embedded key, not an external trust policy.
    Source object hash is checked against the manifest when supplied; PDFs are not read.
    """
    raw = row["card"].read_bytes()
    require(len(raw) == 4096 and raw[:8] == b"CXCC" + struct.pack("<HH", 1, 3), "Expected layout 1.3")
    card_sha = digest(raw)
    require(row.get("card_sha256", card_sha) in (None, card_sha), "Card hash mismatch")
    verify_card(raw)
    profile_id = struct.unpack_from("<H", raw, 0x304)[0]
    require(profile_id in PROFILES, "Only registered embedding profiles 1-3 supported")
    profile, dim = PROFILES[profile_id]
    require(row.get("profile", profile) == profile, "Manifest profile mismatch")
    require(struct.unpack_from("<H", raw, 8)[0] == 2 * dim, "Unexpected vector split")
    vector = raw[1216:1216 + 2 * dim]
    require(digest(vector) == raw[0x330:0x350].hex(), "Vector digest mismatch")
    source_sha = raw[0x50:0x70].hex()
    require(row.get("source_sha256", source_sha) in (None, source_sha), "Source hash mismatch")
    used = raw[1216 + 2 * dim:4032].rstrip(b"\0")
    require(digest(used) == raw[0x310:0x330].hex(), "Text digest mismatch")
    sizes = struct.unpack_from("<HHHH", raw, 0x306)
    require(sum(sizes) <= len(used), "Invalid text fields")
    # Same field concatenation as A08.3c. No full PDF read during card indexing.
    parts, offset = [], 0
    for n in sizes + (len(used) - sum(sizes),):
        parts.append(used[offset:offset + n].decode("utf-8", errors="strict"))
        offset += n
    text = " ".join(s for s in parts if s)
    require(bool(text.strip()), "Empty card text")
    vector_math.norm(np.frombuffer(vector, dtype="<f2"))
    return profile, raw, text, {**{k: row[k] for k in FIELDS},
                                "source_sha256": source_sha,
                                "native_text_sha256": row.get("native_text_sha256"),
                                "card_sha256": card_sha,
                                "human_text_sha256": digest(text.encode("utf-8")),
                                "fp16_sha256": digest(vector)}


def _profile_layout(root, profile, entries, packed):
    folder = root / "vectors" / profile
    folder.mkdir(parents=True)
    dim = DIMS[profile]
    rows = []
    with (folder / "cards.cxccs").open("xb") as cards, (folder / "norms.f64le").open("xb") as norms:
        packed_file = (folder / "packed.f16le").open("xb") if packed else None
        try:
            for i, (entry, expected) in enumerate(entries):
                p, raw, _, r = read_card(entry)
                require(p == profile and r == expected, "Card changed during build")
                v = raw[1216:1216 + 2 * dim]
                cards.write(raw)
                norms.write(struct.pack("<d", vector_math.norm(np.frombuffer(v, dtype="<f2"))))
                if packed_file:
                    packed_file.write(v)
                rows.append({"row": i, **r})
        finally:
            if packed_file:
                packed_file.close()
    ix.put(folder / "row_map.json", rows)
    # Read back the deployable native cards, norms and optional packed vectors.
    with (folder / "cards.cxccs").open("rb") as cards, (folder / "norms.f64le").open("rb") as norms:
        packed_file = (folder / "packed.f16le").open("rb") if packed else None
        try:
            for row in rows:
                raw = ix.read_exact(cards, 4096)
                v = raw[1216:1216 + 2 * dim]
                require(digest(raw) == row["card_sha256"] and digest(v) == row["fp16_sha256"], "Vector layout readback mismatch")
                require(ix.read_exact(norms, 8) == struct.pack("<d", vector_math.norm(np.frombuffer(v, dtype="<f2"))), "Norm readback mismatch")
                if packed_file:
                    require(ix.read_exact(packed_file, len(v)) == v, "Packed vector readback mismatch")
            require(not cards.read(1) and not norms.read(1) and (packed_file is None or not packed_file.read(1)), "Unexpected trailing vector data")
        finally:
            if packed_file:
                packed_file.close()
    return rows


def _check_same_text(a, b):
    """Sharing only when identity, source and exact lexical text agree."""
    require(len(a) == len(b), "Profiles have different coverage; use --separate-lexical")
    keys = FIELDS + ("source_sha256", "native_text_sha256", "human_text_sha256")
    for (_, x), (_, y) in zip(a, b):
        require(all(x[k] == y[k] for k in keys), "Cross-profile lexical/metadata mismatch; use --separate-lexical")
        require(x["card_sha256"] != y["card_sha256"], "Expected distinct profile cards")


def _lexical_layout(root, name, profiles, entries, keep_fixed):
    primary = profiles[0]
    selected = entries[primary]
    folder = root / "lexical" / name
    folder.mkdir(parents=True)
    fixed = folder / "fixed"
    source_rows = [{**r, "text_sha256": r["native_text_sha256"], "entry": entry} for entry, r in selected]

    def load_text(r):
        p, raw, text, actual = read_card(r["entry"])
        require(p == primary and all(actual[k] == r[k] for k in actual), "Card changed during lexical build")
        return text, {"card_sha256": actual["card_sha256"], "human_text_sha256": actual["human_text_sha256"]}, len(raw)

    stats = ix.build_index(fixed, source_rows, load_text)
    maps = json.loads((fixed / "row_map.json").read_bytes())
    # Keep both profile-specific card hashes. No shared vector or card provenance.
    for p in profiles:
        rows = []
        for row, (entry, expected) in zip(maps, entries[p]):
            pp, _, text, actual = read_card(entry)
            require(pp == p and actual == expected and digest(text.encode("utf-8")) == row["lexical_sha256"], "Profile text readback mismatch")
            rows.append({**row, "card_sha256": actual["card_sha256"]})
        ix.put(folder / f"row_map_{p}.json", rows)
    # Same codec materializer, exact expanded readback before publishing.
    compressed = folder / "compressed"
    compressed.mkdir()
    report = codec.compress(fixed, compressed, {"rows": len(maps), "terms": stats["terms"],
                                                "pairs": stats["doc_term_pairs"], "logical_sha256": stats["postings_logical_sha256"]})
    db = codec.rodb(compressed / "lexicon.sqlite3")
    try:
        codec.db_integrity(db, ["term", "off", "n", "byte_len"])
        old = ix.ro_db(fixed / "lexicon.sqlite3")
        try:
            with (fixed / "postings.u32le").open("rb") as f, (compressed / "postings.uleb128").open("rb") as c:
                prior = old.execute("SELECT term,off,n FROM lexicon ORDER BY term")
                offset = raw_offset = seen = 0
                for term, off, n, size in db.execute("SELECT term,off,n,byte_len FROM lexicon ORDER BY term"):
                    require(next(prior, None) == (term, raw_offset, n) and off == offset, "Dictionary readback mismatch")
                    raw = ix.read_exact(f, n * 8)
                    require(codec.decode(ix.read_exact(c, size), n, len(maps)) == raw, "Lossless compression readback mismatch")
                    offset += size
                    raw_offset += n * 8
                    seen += 1
                require(next(prior, None) is None and not f.read(1) and not c.read(1) and seen == stats["terms"], "Incomplete codec readback")
        finally:
            old.close()
    finally:
        db.close()
    if not keep_fixed:
        shutil.rmtree(fixed)
    return {"profiles": profiles, "rows": len(maps), "pairs": stats["doc_term_pairs"],
            "terms": stats["terms"], "logical_sha256": stats["postings_logical_sha256"],
            "raw_posting_sha256": report["raw_posting_sha256"], "fixed_retained": keep_fixed,
            "codec": codec.CODEC, "compressed_posting_bytes": report["compressed_posting_bytes"],
            "original_posting_bytes": report["original_posting_bytes"]}


def build(manifest, output, *, separate_lexical=False, keep_fixed=False, keep_packed=False):
    """Build a new immutable layout. Original card files are never modified."""
    output = Path(output).absolute()
    require(not output.exists() and not output.is_symlink(), "Output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    for entry in read_manifest(manifest):
        p, _, _, meta = read_card(entry)
        entries.setdefault(p, []).append((entry, meta))
    for p, rows in entries.items():
        rows.sort(key=lambda r: r[1]["doc_id"])
        require(len({r[1]["doc_id"] for r in rows}) == len(rows), f"Duplicate {p} document ID")
    groups = {p: [p] for p in entries}
    if not separate_lexical and {"mbert", "mpnet"}.issubset(entries):
        _check_same_text(entries["mbert"], entries["mpnet"])
        del groups["mbert"], groups["mpnet"]
        groups["multilingual"] = ["mbert", "mpnet"]
    root = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        profiles = {}
        for p, rows in sorted(entries.items()):
            _profile_layout(root, p, rows, keep_packed)
            profiles[p] = {"rows": len(rows), "dimension": DIMS[p], "packed_retained": keep_packed}
        lex = {}
        for name, ps in sorted(groups.items()):
            lex[name] = _lexical_layout(root, name, ps, entries, keep_fixed)
            for p in ps:
                profiles[p]["lexical_group"] = name
        files = {f.relative_to(root).as_posix(): ix.file_record(f) for f in sorted(root.rglob("*")) if f.is_file()}
        ix.put(root / "index.json", {"format": FORMAT, "profiles": profiles, "lexical_groups": lex, "files": files})
        require(not output.exists() and not output.is_symlink(), "Output appeared during build")
        root.rename(output)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return output


def _pool_ids(rows, condition, language):
    require(condition in ("MIXED", "SAME", "STRICT-X"), "Unknown candidate condition")
    require(condition == "MIXED" or bool(language), "Language required for filtered pool")
    ids = [r["doc_id"] for r in rows if condition == "MIXED" or
           (condition == "SAME" and r["language"] == language) or
           (condition == "STRICT-X" and r["language"] != language)]
    require(bool(ids), "Empty candidate pool")
    return sorted(ids)


class CatalogIndex:
    """Read-only deployment index. Verify manifest and file hashes once at startup."""
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.info = json.loads((self.path / "index.json").read_bytes())
        require(self.info.get("format") == FORMAT, "Unsupported index manifest")
        for rel, expected in self.info["files"].items():
            p = (self.path / rel).resolve(strict=True)
            require(p.is_relative_to(self.path) and p.is_file(), "Unsafe index path")
            require(ix.file_record(p) == expected, f"Index file mismatch: {rel}")

    def lexical(self, profile, *, condition="MIXED", language=None, layout="predecoded"):
        return LexicalSession(self, profile, condition, language, layout)

    def vectors(self, profile, *, condition="MIXED", language=None, layout="resident"):
        return VectorSession(self, profile, condition, language, layout)


class LexicalSession:
    def __init__(self, index, profile, condition, language, layout):
        p = index.info["profiles"][profile]
        group = p["lexical_group"]
        info = index.info["lexical_groups"][group]
        folder = index.path / "lexical" / group
        rows = json.loads((folder / f"row_map_{profile}.json").read_bytes())
        self.pool = scoring.Pool(rows, _pool_ids(rows, condition, language))
        modes = {"fixed": access.ARMS[0], "mapped": access.ARMS[1], "predecoded": access.ARMS[2]}
        require(layout in modes, "Unknown lexical layout")
        require(layout != "fixed" or info["fixed_retained"], "Fixed-width layout not retained")
        self.reader = access.Access(modes[layout], folder / ("fixed" if layout == "fixed" else "compressed"),
                                    len(rows), info["pairs"], info["raw_posting_sha256"])

    def search(self, query, *, top_k=None, target_family=None, dense_reference=False):
        require(top_k is None or (type(top_k) is int and top_k > 0), "Invalid top_k")
        self.reader.reset()
        if dense_reference:
            values, visited, matched = scoring.score(self.reader, self.pool, query)
            work = {}
        else:
            values, visited, matched, work = sparse.score(self.reader, self.pool, query)
        best = bounded.family_scores(self.pool, values)
        if top_k is None:
            docs, families = scoring.rank(self.pool, values)
        else:
            docs, families = bounded.top(values, top_k), bounded.top(best, top_k)
        result = {"documents": [{"doc_id": self.pool.ids[i], "score": float(values[i])} for i in docs],
                  "families": [{"family": self.pool.families[i], "score": float(best[i])} for i in families],
                  "candidate_count": self.pool.n, "scores_computed": self.pool.n,
                  "complete_rankings": top_k is None,
                  "work": {"posting_pairs_visited": visited, "posting_pairs_in_pool": matched, **work}}
        if top_k is not None:
            result["certificates"] = {"documents": bounded.certificate(values, docs, top_k), "families": bounded.certificate(best, families, top_k)}
        if target_family is not None:
            r = bounded.target_rank(self.pool, best, target_family)
            result["target_family_rank"] = r
            result["identity_metrics"] = bounded.metrics_from_rank(r)
        return result

    def close(self):
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VectorSession:
    """V3 mapped or V4 predecoded FP64 pool, optionally V2 packed comparator."""
    def __init__(self, index, profile, condition, language, layout):
        from types import SimpleNamespace
        info = index.info["profiles"][profile]
        path = index.path / "vectors" / profile
        n, dim = info["rows"], info["dimension"]
        self.dim = dim
        rows = json.loads((path / "row_map.json").read_bytes())
        require(len(rows) == n and [r["row"] for r in rows] == list(range(n)), "Invalid vector row map")
        require(layout in ("native", "resident", "packed"), "Unknown vector layout")
        require(layout != "packed" or info["packed_retained"], "Packed comparator not retained")
        self.arm = vector_kernel.ARMS[("packed", "native", "resident").index(layout)]
        self.raw = np.memmap(path / "cards.cxccs", dtype="u1", mode="r", shape=(n * 4096,))
        self.native = np.ndarray((n, dim), dtype="<f2", buffer=self.raw, offset=1216, strides=(4096, 2))
        self.norms = np.memmap(path / "norms.f64le", dtype="<f8", mode="r", shape=(n,))
        self.pack = np.memmap(path / "packed.f16le", dtype="<f2", mode="r", shape=(n, dim)) if layout == "packed" else self.native
        ids = set(_pool_ids(rows, condition, language))
        indices = np.array([i for i, r in enumerate(rows) if r["doc_id"] in ids], dtype=np.int64)
        if layout == "resident":
            self.pool = vector_kernel.Pool(indices, rows, self.native, self.norms)
        else:
            doc_ids = [rows[i]["doc_id"] for i in indices]
            families = [rows[i]["family"] for i in indices]
            fnames = sorted(set(families))
            fmap = {f: i for i, f in enumerate(fnames)}
            self.pool = SimpleNamespace(rr=indices, ids=doc_ids, families=families, fnames=fnames,
                                        fc=np.array([fmap[f] for f in families], dtype=np.int64))

    def search(self, query_vector):
        q = np.asarray(query_vector, dtype=np.float64)
        require(q.shape == (self.dim,) and np.isfinite(q).all(), "Invalid query vector dimensions or values")
        vector_math.norm(q)
        (values, docs, families), timings = vector_kernel.eval_arm(self.arm, q, self.pool, self.pack, self.native, self.norms, self.norms)
        best = np.full(len(self.pool.fnames), -np.inf)
        np.maximum.at(best, self.pool.fc, values)
        return {"documents": [{"doc_id": self.pool.ids[i], "score": float(values[i])} for i in docs],
                "families": [{"family": self.pool.fnames[i], "score": float(best[i])} for i in families],
                "candidate_count": len(values), "scores_computed": len(values), "complete_rankings": True,
                "near_tie_refined_rows": timings["refined_rows"]}

    def close(self):
        if isinstance(self.pack, np.memmap):
            self.pack._mmap.close()
        self.pack = self.native = None
        self.norms._mmap.close()
        self.raw._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
