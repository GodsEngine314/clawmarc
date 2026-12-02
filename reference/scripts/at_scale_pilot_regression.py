#!/usr/bin/env python3
"""Optional offline regression against the already exposed Pilot A archive only.

Requires the original pinned A07 handoff plus A08.4b and A08.5b feedback ZIPs.
No broader-validation or reserved-test members are opened. No new inference.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from at_scale.catalog_index import CatalogIndex, build, require
from at_scale.lexical_index import fsha
from at_scale import reference_scoring as ref

HANDOFF_SHA = "763d14efc5965c47664c7717ac0e9e42b0194ca73bd10e6099ebce76bd184e99"
COMPRESSION_SHA = "0be6d5f3bf2120888c23601990ed04eccee076231d28c1bca796d25d6c949ac9"
BOUNDED_SHA = "c11133b9e58d05d456d5951830542eaaeffef5ea9ff441234a54cb8013e0edc7"
PILOT_MEMBER = "current/evidence/S5_A07_PILOT_PARITY_20261128T103015Z_gkkgz05d.zip"
DATA_MEMBER = "data/Clawmarc_Research_Data_and_Reproducibility_V4_20261128.zip"
PILOT_SHA = "5e09877ca0f3c36270330f90f9dc6d4b2475e31839e63a2dab484b6d2795dd83"
QUERY_SHA = "784ad7e75d361ee17eafc7382c7308603cf1f90b470f0ec15c70f6393a7ccfc9"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("handoff", type=Path)
    ap.add_argument("compression_feedback", type=Path)
    ap.add_argument("bounded_feedback", type=Path)
    a = ap.parse_args()
    for path, digest in [(a.handoff,HANDOFF_SHA),(a.compression_feedback,COMPRESSION_SHA),(a.bounded_feedback,BOUNDED_SHA)]:
        require(fsha(path)==digest, "Unexpected evidence archive: " + str(path))
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); rows=[]
        with zipfile.ZipFile(a.handoff) as hand:
            raw=hand.read(PILOT_MEMBER);require(sha(raw)==PILOT_SHA,"Pilot archive digest")
            with zipfile.ZipFile(io.BytesIO(raw)) as pilot:
                for name in sorted(pilot.namelist()):
                    # Explicitly allowed pilot profile members only.
                    fields=name.split("/")
                    if len(fields)!=4 or fields[0]!="pilot" or fields[1] not in ("mbert","mpnet") or fields[3]!="result.json":
                        continue
                    meta=json.loads(pilot.read(name)); raw=pilot.read(name.rsplit("/",1)[0]+"/card.cxcc")
                    require(sha(raw)==meta["card_sha256"] and meta["exact_anchor_parity"], "Pilot card mismatch")
                    f=root/(fields[1]+"-"+fields[2]+".cxcc");f.write_bytes(raw)
                    family, lang=meta["doc_id"].rsplit("::",1)
                    rows.append(dict(doc_id=meta["doc_id"],family=family,language=lang,profile=fields[1],card=f.name,
                                     card_sha256=meta["card_sha256"],source_sha256=meta["source_sha256"],native_text_sha256=meta["text_sha256"]))
            with zipfile.ZipFile(io.BytesIO(hand.read(DATA_MEMBER))) as data:
                raw=data.read("data/pilot/queries.jsonl");require(sha(raw)==QUERY_SHA,"Pilot query digest")
                queries={r["query_id"]:r for r in map(json.loads,raw.splitlines())}
        require(len(rows)==398 and len(queries)==200,"Pilot roster")
        manifest=root/"cards.jsonl";manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
        out=build(manifest,root/"index",keep_fixed=True,keep_packed=True)
        idx=CatalogIndex(out);folder=out/"lexical/multilingual"
        with zipfile.ZipFile(a.compression_feedback) as z:
            route=json.loads(z.read("layouts/A199/routing.json"))
        require(fsha(folder/"fixed/postings.u32le")==route["uncompressed_postings_sha256"],"Fixed postings differ")
        require(fsha(folder/"compressed/postings.uleb128")==route["shared_payload"]["postings.uleb128"]["sha256"],"Compressed postings differ")
        for p in ("mbert","mpnet"):
            require(fsha(folder/f"row_map_{p}.json")==route["profiles"][p]["row_map"]["sha256"],"Row map differs")
        with zipfile.ZipFile(a.bounded_feedback) as z:
            records=[r for r in map(json.loads,z.read("paired_timings.jsonl").splitlines()) if r["scale"]=="A199" and r["batch"]==1]
        require(len(records)==600,"Pilot replay roster")
        cases=scores=0
        with contextlib.ExitStack() as stack:
            sessions={}
            for r in records:
                for p in ("mbert","mpnet"):
                    key=(p,r["condition"],r["query_language"] if r["condition"]!="MIXED" else None)
                    if key not in sessions:
                        sessions[key]=stack.enter_context(idx.lexical(p,condition=key[1],language=key[2]))
                    s=sessions[key]; q=queries[r["query_id"]]["query_text"]
                    result=s.search(q,target_family=r["law_id"]); selected=s.search(q,top_k=100,target_family=r["law_id"])
                    bydoc={x["doc_id"]:x["score"] for x in result["documents"]}
                    pdf_index={doc:i for i,doc in enumerate(s.pool.ids)}; fam_index={f:i for i,f in enumerate(s.pool.families)}
                    digests={"score_sha256":sha(np.asarray([bydoc[doc] for doc in s.pool.ids],dtype="<f8").tobytes()),
                             "pdf_rank_sha256":sha(np.asarray([pdf_index[x["doc_id"]] for x in result["documents"]],dtype="<u4").tobytes()),
                             "family_rank_sha256":sha(np.asarray([fam_index[x["family"]] for x in result["families"]],dtype="<u4").tobytes())}
                    require(digests==r["historical_digest"],"Historical score or rank mismatch")
                    require([x["doc_id"] for x in selected["documents"]]==r["pdf_top100"] and [x["family"] for x in selected["families"]]==r["family_top100"],"Prefix mismatch")
                    require(selected["certificates"]=={"documents":r["certificates"]["pdf"],"families":r["certificates"]["family"]},"Certificate mismatch")
                    require(result["target_family_rank"]==selected["target_family_rank"]==r["target_family_rank"],"Target rank mismatch")
                    cases+=1;scores+=len(bydoc)
        # Separate software-only dense regression using a supplied deterministic
        # synthetic vector. This is not a new identity-retrieval measurement.
        vector_checks=0
        for p in ("mbert","mpnet"):
            q=np.random.default_rng(42).standard_normal(768)
            with idx.vectors(p,layout="native") as native:
                expected={doc:ref.cosine(q,native.native[i]) for i,doc in enumerate(native.pool.ids)}
            for layout in ("packed","native","resident"):
                with idx.vectors(p,layout=layout) as s:
                    got=s.search(q)
                require([x["doc_id"] for x in got["documents"]]==ref.rank_pdfs(expected),"Dense rank mismatch")
                require(all(abs(x["score"]-expected[x["doc_id"]])<=1e-12 for x in got["documents"]),"Dense tolerance exceeded")
                vector_checks+=len(expected)
        print(json.dumps({"status":"PILOT_PORT_REGRESSION_PASS","genuine_cards":len(rows),"fixed_posting_sha256":route["uncompressed_postings_sha256"],"compressed_posting_sha256":route["shared_payload"]["postings.uleb128"]["sha256"],"profile_row_map_hashes_matched":2,"historical_cases_per_profile":len(records),"profile_cases":cases,"candidate_scores_exact":scores,"prefix_certificates_matched":cases*2,"synthetic_vector_scores_checked":vector_checks,"new_model_inference":False,"held_out_access":False},indent=2))

if __name__=="__main__":
    main()
