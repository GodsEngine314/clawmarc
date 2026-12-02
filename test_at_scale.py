#!/usr/bin/env python3
"""Offline regression tests for the opt-in at-scale implementation."""
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "reference/scripts"))
import libangel_card as card
import libangel_mint as mint
import libangel_catalog as catalog
import at_scale_mint
from at_scale import bounded, codec, reference_scoring as ref
from at_scale.catalog_index import CatalogIndex, build, read_card


def fixture_card(path, text, dim, profile_id, source, seed):
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    inp = card.CardInput(card_issued_unix=1782071790, work_created_unix=1782071790,
                         work_revised_unix=1782071790, sequence=1, arena_class=card.CLASS_TEXT,
                         size_class=1, schema_sha256=bytes(32), object_sha256=hashlib.sha256(source).digest(),
                         source_or_manifest_sha256=bytes(32), issuer_private_key=card.deterministic_private_key("at-scale regression test"),
                         responsible_orcid="", author_count=0, classification_count=1, url_count=0,
                         primary_author_fpr=bytes(32), author_list_sha256=bytes(32), license_id="CC0-1.0",
                         swarm_reference=b"", ipfs_cid="", ipns_name="", http_hint="", locator_set_sha256=bytes(32),
                         text=card.TextSegments(text, "Abstract", "", "pdftotext", ""),
                         embedding=vec.astype("<f2").tobytes(), embedding_profile_id=profile_id)
    raw, _ = card.pack_unsigned_card(inp)
    path.write_bytes(card.sign_card(raw, inp.issuer_private_key))


class AtScaleTests(unittest.TestCase):
    def test_codec_and_ties(self):
        raw = b"".join(struct.pack("<II", row, tf) for row, tf in [(0, 1), (127, 128), (16384, 2**32-1)])
        encoded = codec.encode(raw, 20000)
        self.assertEqual(codec.decode(encoded, 3, 20000), raw)
        for malformed in (b"\0\1", b"\x81\0\1", b"\x80"*6, b"\1\1\1"):
            with self.assertRaises((ValueError, RuntimeError)):
                codec.decode(malformed, 1, 20000)
        for n in (1, 100, 101, 24680):
            v = np.ones(n)
            ids = bounded.top(v)
            np.testing.assert_array_equal(ids, np.arange(min(n, 100)))
            bounded.certificate(v, ids)
        rng = np.random.default_rng(20261202)
        for _ in range(100):
            v = rng.integers(0, 5, size=301).astype(float)
            ids = bounded.top(v, 100)
            np.testing.assert_array_equal(ids, np.argsort(-v, kind="stable")[:100])
            bounded.certificate(v, ids)

    def test_shared_index_and_retrieval(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            items = [("a::en", "a", "en", "Legal law regulation 2026"),
                     ("a::de", "a", "de", "Gesetz Recht 2026"),
                     ("b::en", "b", "en", "Water water quality rules"),
                     ("c::hu", "c", "hu", "Víz törvény minőség"),
                     ("d::es", "d", "es", "Ley agua agua calidad")]
            rows = []
            for i, (doc, family, lang, text) in enumerate(items):
                for name, pid in [("mbert", 2), ("mpnet", 3)]:
                    path = root / f"{i}-{name}.cxcc"
                    fixture_card(path, text, 768, pid, doc.encode(), i+pid*100)
                    rows.append(dict(doc_id=doc, family=family, language=lang, card=path.name, profile=name))
            manifest = root / "cards.jsonl"
            manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            out = build(manifest, root / "index", keep_fixed=True, keep_packed=True)
            index = CatalogIndex(out)
            self.assertEqual(set(index.info["lexical_groups"]), {"multilingual"})
            base = {r["doc_id"]: read_card({**r,"card":root/r["card"]})[2] for r in rows if r["profile"] == "mbert"}
            langs = {doc:lang for doc, _, lang, _ in items}
            for condition in ("MIXED", "SAME", "STRICT-X"):
                expected_docs = {doc:text for doc,text in base.items() if condition=="MIXED" or (langs[doc]=="en")==(condition=="SAME")}
                bm = ref.BM25Index(expected_docs)
                for query in ("law LAW 2026", "water agua VÍZ", "nothing", ""):
                    expected = bm.scores(query)
                    for p in ("mbert", "mpnet"):
                        for layout in ("fixed", "mapped", "predecoded"):
                            with index.lexical(p, condition=condition, language="en", layout=layout) as s:
                                result = s.search(query)
                                got = {r["doc_id"]:r["score"] for r in result["documents"]}
                                self.assertEqual(got, expected)
                                dense = s.search(query, dense_reference=True)
                                self.assertEqual(result["documents"], dense["documents"])
                                self.assertEqual(result["families"], dense["families"])
                                limited = s.search(query, top_k=2, target_family="a")
                                self.assertEqual(limited["documents"], result["documents"][:2])
                                self.assertEqual(limited["families"], result["families"][:2])
                                self.assertEqual(limited["target_family_rank"], 1+next(i for i,r in enumerate(result["families"]) if r["family"]=="a"))
            q = np.random.default_rng(7).standard_normal(768)
            for p in ("mbert", "mpnet"):
                expected = {r["doc_id"]:ref.cosine(q,np.frombuffer((root/r["card"]).read_bytes()[1216:2752],dtype="<f2")) for r in rows if r["profile"]==p}
                for layout in ("packed", "native", "resident"):
                    with index.vectors(p, layout=layout) as s:
                        result = s.search(q)
                    self.assertEqual([x["doc_id"] for x in result["documents"]],ref.rank_pdfs(expected))
                    for x in result["documents"]:
                        self.assertAlmostEqual(x["score"],expected[x["doc_id"]],places=12)
            with self.assertRaises(ValueError):
                build(manifest,out)
            # Different source metadata must not silently share a payload.
            rows[-1]["family"] = "different"
            manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaises(ValueError):
                build(manifest,root/"bad-index")
            # Tampering must be rejected before search.
            path = out / "lexical/multilingual/compressed/postings.uleb128"
            path.write_bytes(path.read_bytes()+b"x")
            with self.assertRaises(ValueError):
                CatalogIndex(out)

    def test_model_reuse_with_original_producer(self):
        class Tok:
            model_max_length=512
            def encode(self, text, add_special_tokens):
                assert not add_special_tokens and self.model_max_length >= 1000000
                return list(map(ord,text))
            def decode(self, chunk, **kwargs):
                return "".join(map(chr,chunk))
        class FakeST:
            loads=0
            def __init__(self,name):
                FakeST.loads+=1
                self.tokenizer=Tok()
                self.dim=mint.lookup_embedding_profile(name)[1]
            def encode(self,texts,**kwargs):
                assert self.tokenizer.model_max_length==512
                vec=[]
                for t in texts:
                    seed=int.from_bytes(hashlib.sha256(t.encode()).digest()[:8],"little")
                    v=np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
                    vec.append(v/np.linalg.norm(v))
                return np.stack(vec)
        fake=types.ModuleType("sentence_transformers")
        fake.SentenceTransformer=FakeST
        with patch.dict(sys.modules, {"sentence_transformers":fake}), tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[]
            for i,text in enumerate(("short legal text 2026", "Long legal document "*160)):
                f=root/f"source{i}.txt";f.write_text(text)
                rows.append(dict(doc_id=str(i),family=str(i),language="en",source=f.name))
            manifest=root/"sources.jsonl";manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            for profile in mint.EMBEDDING_PROFILES:
                FakeST.loads=0
                baseline=[]
                for i,row in enumerate(rows):
                    cp=root/f"ref{i}.cxcc";mp=root/f"ref{i}.json"
                    argv=[str(catalog.__file__),str(root/row["source"]),"--out-card",str(cp),"--out-meta",str(mp),"--schema",str(ROOT/"reference/clawmarc_catalog_card.h"),"--embedding-model",profile,"--card-issued-unix","1782071790","--no-ocr"]
                    with patch.object(sys,"argv",argv),contextlib.redirect_stdout(io.StringIO()):catalog.main()
                    baseline.append((cp.read_bytes(),mp.read_bytes()))
                self.assertEqual(FakeST.loads,2)
                FakeST.loads=0
                output=root/str(mint.lookup_embedding_profile(profile)[0])
                with contextlib.redirect_stdout(io.StringIO()):
                    report=at_scale_mint.batch(manifest,output,profile,1782071790)
                self.assertEqual((FakeST.loads, report["model_loads"], report["model_reuses"]),(1,1,1))
                for i,(raw,meta) in enumerate(baseline):
                    self.assertEqual((output/"cards"/f"{i:08d}.cxcc").read_bytes(),raw)
                    self.assertEqual((output/"cards"/f"{i:08d}.json").read_bytes(),meta)
            # Cached extraction path: only the specified PDF and exact native
            # text pins are accepted; the original catalog tool is restored.
            pdf=root/"cache-source.pdf";pdf.write_bytes(b"%PDF-1.4 synthetic source binding fixture")
            native=root/"native.txt";native.write_text("Native PDF text fixture 2026")
            row=dict(doc_id="cache::en",family="cache",language="en",source=pdf.name,
                     source_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),native_text=native.name,
                     native_text_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
            manifest.write_text(json.dumps(row)+"\n")
            tool=catalog.run_text_tool
            def simulated_tool(cmd,data=None):
                if list(cmd)==["file","-b","--mime-type",str(pdf)]:return "application/pdf"
                raise AssertionError("Unexpected actual PDF extraction")
            with patch.object(catalog,"run_text_tool",simulated_tool),contextlib.redirect_stdout(io.StringIO()):
                at_scale_mint.batch(manifest,root/"cache-output",mint.DEFAULT_EMBEDDING_MODEL,1782071790)
                self.assertIs(catalog.run_text_tool,simulated_tool)
                row["native_text_sha256"]="0"*64;manifest.write_text(json.dumps(row)+"\n")
                with self.assertRaises(ValueError):
                    at_scale_mint.batch(manifest,root/"bad-cache-output",mint.DEFAULT_EMBEDDING_MODEL,1782071790)
            self.assertIs(catalog.run_text_tool,tool)
            self.assertFalse((root/"bad-cache-output").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
