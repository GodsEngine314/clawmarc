"""Deterministic lossless posting construction and readback. No research-query IO."""
from __future__ import annotations
import collections, hashlib, heapq, json, math, os, re, resource, sqlite3, struct, time, unicodedata
from contextlib import ExitStack
from pathlib import Path

HDR=struct.Struct('<II')
U32=struct.Struct('<I')
PAIR=struct.Struct('<II')
PAIR_LIMIT=250_000
TERM_BYTES_LIMIT=32*1024*1024
FAN_IN=24
RE=re.compile(r'\w+',re.UNICODE)

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def put(p,x):
    with Path(p).open('xb') as f:f.write(canon(x)+b'\n')
def file_record(p):return {'bytes':p.stat().st_size,'sha256':fsha(p)}
def read_exact(f,n):
    b=f.read(n);need(len(b)==n,'Truncated record');return b

def term_counts(text):
    need(isinstance(text,str) and text.strip(),'Empty searchable string')
    c=collections.Counter(m.group(0).encode('utf-8') for m in RE.finditer(unicodedata.normalize('NFKC',text).casefold()))
    need(bool(c),'Zero-token document');return c

def tf_digest(c):
    h=hashlib.sha256()
    for t,n in sorted(c.items()):h.update(U32.pack(len(t))+t+U32.pack(n))
    return h.hexdigest()

def iter_run(f):
    prev=None
    while True:
        h=f.read(HDR.size)
        if not h:return
        need(len(h)==HDR.size,'Partial run header');nt,np=HDR.unpack(h);need(nt>0 and np>0,'Invalid run header')
        term=read_exact(f,nt);data=read_exact(f,np*PAIR.size)
        need(prev is None or prev<term,'Non-increasing run terms');prev=term
        yield term,data

def write_run(path,post):
    with path.open('xb') as f:
        for term,data in sorted(post.items()):
            need(len(data)%PAIR.size==0,'Posting alignment');f.write(HDR.pack(len(term),len(data)//PAIR.size));f.write(term);f.write(data)

def merge_terms(paths):
    # Input ranges are in ascending row order; terms are merged in sorted byte order.
    with ExitStack() as stack:
        streams=[iter_run(stack.enter_context(p.open('rb'))) for p in paths]
        heap=[]
        def advance(i):
            try:t,b=next(streams[i]);heapq.heappush(heap,(t,i,b))
            except StopIteration:pass
        for i in range(len(streams)):advance(i)
        while heap:
            t,i,b=heapq.heappop(heap);chunks=[b];advance(i)
            while heap and heap[0][0]==t:
                _,i,b=heapq.heappop(heap);chunks.append(b);advance(i)
            yield t,b''.join(chunks)

def merge_to_run(paths,out):
    with out.open('xb') as f:
        for t,b in merge_terms(paths):f.write(HDR.pack(len(t),len(b)//PAIR.size));f.write(t);f.write(b)

def ro_db(path):return sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)

def verify_index(out,rows):
    start=time.perf_counter_ns();n=len(rows);hs=[hashlib.sha256() for _ in rows];pairs=[0]*n;lens=[0]*n
    physical_rows=json.loads((out/'row_map.json').read_bytes());need(physical_rows==rows,'Row map readback')
    need(all(r['row']==i for i,r in enumerate(rows)),'Row ordinals')
    pairs_total=0;offset=0;terms=0;prev=None;global_hash=hashlib.sha256()
    db=ro_db(out/'lexicon.sqlite3')
    try:
        need(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'SQLite integrity check')
        with (out/'postings.u32le').open('rb') as f:
            for term,off,count in db.execute('SELECT term,off,n FROM lexicon ORDER BY term'):
                need(isinstance(term,bytes) and term and (prev is None or prev<term),'Lexicon order');term.decode('utf-8',errors='strict');prev=term
                need(off==offset and 0<count<=n,'Lexicon offsets/counts')
                b=read_exact(f,count*PAIR.size);prefix=U32.pack(len(term))+term;last=-1
                for row,tf in PAIR.iter_unpack(b):
                    need(last<row<n and tf>0,'Posting row or tf');last=row
                    hs[row].update(prefix+U32.pack(tf));pairs[row]+=1;lens[row]+=tf
                global_hash.update(HDR.pack(len(term),count)+term);global_hash.update(b)
                terms+=1;pairs_total+=count;offset+=len(b)
            need(not f.read(1),'Trailing postings')
        for i,r in enumerate(rows):need((hs[i].hexdigest(),pairs[i],lens[i])==(r['tf_sha256'],r['term_count'],r['tokens']),'Document TF reconstruction '+r['doc_id'])
    finally:db.close()
    bylang={}
    for r in rows:
        d=bylang.setdefault(r['language'],{'documents':0,'tokens':0,'pairs':0});d['documents']+=1;d['tokens']+=r['tokens'];d['pairs']+=r['term_count']
    need(pairs_total==sum(pairs) and offset==8*pairs_total,'Posting denominator')
    return {'terms':terms,'doc_term_pairs':pairs_total,'tokens':sum(lens),'documents':n,'by_language':bylang,'postings_logical_sha256':global_hash.hexdigest(),'verified_rows':n,'verification_ns':time.perf_counter_ns()-start}

def build_index(out,source_rows,load_text,*,pair_limit=PAIR_LIMIT,term_limit=TERM_BYTES_LIMIT,fan_in=FAN_IN,progress=None,capture_legacy=False):
    need(fan_in>=2 and pair_limit>0 and term_limit>0,'Invalid construction limits')
    out.mkdir(parents=True,exist_ok=False);tmp=out/'temp_runs';tmp.mkdir();start=time.perf_counter_ns();cpu=time.process_time_ns()
    post={};pairs=termbytes=0;paths=[];rows=[];source_ns=token_ns=accum_ns=spill_ns=0;source_bytes=0;peak_pairs=peak_term_bytes=0;temp_current=temp_peak=0;spill_count=0;max_doc_pairs=0;max_doc_tokens=0
    def spill():
        nonlocal post,pairs,termbytes,spill_ns,temp_current,temp_peak,spill_count
        if not post:return
        t=time.perf_counter_ns();p=tmp/('s%06d.run'%len(paths));write_run(p,post);paths.append(p);temp_current+=p.stat().st_size;temp_peak=max(temp_peak,temp_current);spill_count+=1;post={};pairs=termbytes=0;spill_ns+=time.perf_counter_ns()-t
    legacy=hashlib.sha256() if capture_legacy else None
    if legacy:legacy.update(b'[')
    for i,r in enumerate(source_rows):
        need(i==0 or rows[-1]['doc_id']<r['doc_id'],'Input roster order')
        t=time.perf_counter_ns();text,binding,nb=load_text(r);source_ns+=time.perf_counter_ns()-t;source_bytes+=nb
        t=time.perf_counter_ns();c=term_counts(text);tc=sum(c.values());nt=len(c);tb=sum(map(len,c));dig=tf_digest(c);token_ns+=time.perf_counter_ns()-t
        need(tc<2**32 and nt<2**32,'Document exceeds uint32 count');max_doc_pairs=max(max_doc_pairs,nt);max_doc_tokens=max(max_doc_tokens,tc)
        if post and (pairs+nt>pair_limit or termbytes+tb>term_limit):spill()
        t=time.perf_counter_ns()
        for k,v in c.items():
            if k not in post:post[k]=bytearray();termbytes+=len(k)
            post[k].extend(PAIR.pack(i,v))
        pairs+=nt;peak_pairs=max(peak_pairs,pairs);peak_term_bytes=max(peak_term_bytes,termbytes)
        lexsha=sha(text.encode('utf-8'))
        if legacy:
            if i:legacy.update(b',')
            extra=binding if binding else {'native_text_sha256':r['text_sha256']}
            legacy.update(canon({'doc_id':r['doc_id'],'family':r['family'],'language':r['language'],'source_sha256':r['source_sha256'],'text':text,'lexical_sha256':lexsha,**extra}))
        rows.append({'row':i,'doc_id':r['doc_id'],'family':r['family'],'language':r['language'],'source_sha256':r['source_sha256'],'native_text_sha256':r['text_sha256'],'lexical_sha256':lexsha,'tokens':tc,'term_count':nt,'tf_sha256':dig,**binding})
        accum_ns+=time.perf_counter_ns()-t
        if progress and (i+1)%1000==0:progress(i+1,spill_count)
    if legacy:legacy.update(b']')
    spill();need(bool(paths),'Empty build');row_start=time.perf_counter_ns();put(out/'row_map.json',rows);row_ns=time.perf_counter_ns()-row_start
    merge_start=time.perf_counter_ns();passes=0;merge_files=0
    while len(paths)>fan_in:
        next_paths=[];passes+=1
        for j in range(0,len(paths),fan_in):
            group=paths[j:j+fan_in]
            if len(group)==1:next_paths.extend(group);continue
            p=tmp/('m%03d_%06d.run'%(passes,j));merge_to_run(group,p);merge_files+=1;temp_current+=p.stat().st_size;temp_peak=max(temp_peak,temp_current)
            for x in group:temp_current-=x.stat().st_size;x.unlink()
            next_paths.append(p)
        paths=next_paths
    merge_ns=time.perf_counter_ns()-merge_start
    final_start=time.perf_counter_ns();db=sqlite3.connect(out/'lexicon.sqlite3');offset=0;terms=0;entries=[]
    try:
        db.execute('PRAGMA page_size=4096');db.execute('PRAGMA cache_size=-32768');db.execute('PRAGMA temp_store=FILE');db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE lexicon (term BLOB PRIMARY KEY, off INTEGER NOT NULL, n INTEGER NOT NULL) WITHOUT ROWID')
        with (out/'postings.u32le').open('xb') as f:
            for term,data in merge_terms(paths):
                count=len(data)//PAIR.size;need(count>0 and len(data)==count*PAIR.size,'Final posting alignment');entries.append((term,offset,count));f.write(data);offset+=len(data);terms+=1
                if len(entries)>=4096:db.executemany('INSERT INTO lexicon VALUES (?,?,?)',entries);entries.clear()
            if entries:db.executemany('INSERT INTO lexicon VALUES (?,?,?)',entries)
        db.commit()
    finally:db.close()
    final_ns=time.perf_counter_ns()-final_start
    for x in paths:temp_current-=x.stat().st_size;x.unlink()
    need(temp_current==0,'Temporary size accounting');tmp.rmdir()
    construction_ns=time.perf_counter_ns()-start;construction_cpu_ns=time.process_time_ns()-cpu;build_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=verify_index(out,rows);need(terms==result['terms'] and offset==result['doc_term_pairs']*8,'Build/readback counts')
    result.update({'construction_ns':construction_ns,'construction_cpu_ns':construction_cpu_ns,'source_read_verify_ns':source_ns,'tokenize_tf_digest_ns':token_ns,'accumulate_ns':accum_ns,'spill_ns':spill_ns,'rowmap_ns':row_ns,'merge_ns':merge_ns,'final_write_ns':final_ns,'source_bytes_read':source_bytes,'initial_runs':spill_count,'merge_passes_before_final':passes,'intermediate_merge_files':merge_files,'max_buffered_doc_term_pairs':peak_pairs,'max_buffered_distinct_term_bytes':peak_term_bytes,'max_single_doc_pairs':max_doc_pairs,'max_single_doc_tokens':max_doc_tokens,'peak_temp_run_bytes_observed':temp_peak,'build_peak_rss_kib':build_rss,'worker_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'artifacts':{p.name:file_record(p) for p in sorted(out.iterdir())},'sqlite_version':sqlite3.sqlite_version,'unicode_version':unicodedata.unidata_version})
    result['persistent_bytes']=sum(x['bytes'] for x in result['artifacts'].values());result['legacy_pilot_input_sha256']=legacy.hexdigest() if legacy else None;return result

def query_fixture(out,rows,query,eligible):
    # Exact reference arithmetic; only used with synthetic strings in this experiment.
    n=len(eligible);need(n>0,'Empty candidate pool');avg=math.fsum(rows[i]['tokens'] for i in eligible)/n
    contributions={i:[] for i in eligible};norm={i:1.2*(1-.75+.75*rows[i]['tokens']/avg) for i in eligible}
    db=ro_db(out/'lexicon.sqlite3')
    try:
        with (out/'postings.u32le').open('rb') as f:
            for t in dict.fromkeys(m.group(0).encode('utf-8') for m in RE.finditer(unicodedata.normalize('NFKC',query).casefold())):
                hit=db.execute('SELECT off,n FROM lexicon WHERE term=?',(t,)).fetchone()
                if hit is None:continue
                f.seek(hit[0]);a=[(i,tf) for i,tf in PAIR.iter_unpack(read_exact(f,8*hit[1])) if i in eligible]
                if not a:continue
                idf=math.log1p((n-len(a)+.5)/(len(a)+.5))
                for i,tf in a:contributions[i].append(idf*tf*(1.2+1)/(tf+norm[i]))
    finally:db.close()
    return {rows[i]['doc_id']:math.fsum(contributions[i]) for i in eligible}
