"""A08.4b lossless positive ULEB128 posting codec and materializer."""
import hashlib, sqlite3, struct, time
from .lexical_index import need, ro_db as rodb
PAIR=struct.Struct("<II")

CODEC='row-gap-positive-tf-interleaved-uleb128-u32-v1'

MAX=2**32-1

def varint_into(out,value):
    need(type(value) is int and 0<value<=MAX,'Nonpositive or overflowing uint32')
    while value>=128:
        out.append((value&127)|128);value>>=7
    out.append(value)

def encode(raw,nrows):
    need(len(raw)%8==0 and 0<len(raw)//8<=nrows,'Invalid fixed-width block length')
    out=bytearray();last=-1
    for row,tf in PAIR.iter_unpack(raw):
        need(last<row<nrows,'Invalid source row order/range')
        varint_into(out,row-last);varint_into(out,tf);last=row
    return out

def decode_value(buf,i):
    # Arithmetic decoder uses base-128 positional accumulation, not bit-shift encoder.
    value=0;factor=1
    for j in range(5):
        need(i<len(buf),'Truncated ULEB128');v=buf[i];i+=1;digit=v%128;value+=digit*factor
        if v<128:
            need(value>0 and value<=MAX and (j==0 or digit!=0),'Zero, overflow or noncanonical ULEB128')
            return value,i
        factor*=128
    raise ValueError('ULEB128 exceeds five bytes')

def decode(buf,n,nrows):
    need(type(n) is int and 0<n<=nrows and 2*n<=len(buf)<=10*n,'Invalid compressed list bounds')
    i=0;row=-1;raw=bytearray(8*n)
    for k in range(n):
        gap,i=decode_value(buf,i);tf,i=decode_value(buf,i);row+=gap
        need(0<=row<nrows and row<=MAX,'Decoded row out of range');PAIR.pack_into(raw,8*k,row,tf)
    need(i==len(buf),'Trailing compressed bytes')
    return raw

def db_integrity(db,cols):
    need(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'SQLite integrity failed')
    need([r[1] for r in db.execute('PRAGMA table_info(lexicon)')]==cols,'Unexpected lexicon schema')

def compress(src,out,s):
    old=rodb(src/'lexicon.sqlite3');new=sqlite3.connect(out/'lexicon.sqlite3')
    rowoff=byteoff=terms=pairs=0;prev=None;encode_ns=read_ns=write_ns=0;longest=0;logical=hashlib.sha256();raw_hash=hashlib.sha256();gap_hist=[0]*5;tf_hist=[0]*5
    start=time.monotonic_ns()
    try:
        db_integrity(old,['term','off','n']);new.execute('PRAGMA page_size=4096');new.execute('PRAGMA journal_mode=OFF');new.execute('PRAGMA synchronous=OFF')
        new.execute('CREATE TABLE lexicon(term BLOB PRIMARY KEY, off INTEGER NOT NULL, n INTEGER NOT NULL, byte_len INTEGER NOT NULL) WITHOUT ROWID')
        with (src/'postings.u32le').open('rb') as f,(out/'postings.uleb128').open('xb') as w:
            for term,off,n in old.execute('SELECT term,off,n FROM lexicon ORDER BY term'):
                need(isinstance(term,bytes) and len(term)>0 and (prev is None or prev<term),'Source term ordering');term.decode('utf-8','strict');prev=term
                need(type(off) is int and type(n) is int and off==rowoff and 0<n<=s['rows'],'Source dictionary offset/count')
                t=time.monotonic_ns();raw=f.read(8*n);need(len(raw)==8*n,'Truncated input postings');read_ns+=time.monotonic_ns()-t
                t=time.monotonic_ns();enc=encode(raw,s['rows']);encode_ns+=time.monotonic_ns()-t
                t=time.monotonic_ns();w.write(enc);new.execute('INSERT INTO lexicon VALUES(?,?,?,?)',(term,byteoff,n,len(enc)));write_ns+=time.monotonic_ns()-t
                logical.update(PAIR.pack(len(term),n));logical.update(term);logical.update(raw);raw_hash.update(raw)
                prior=-1
                for row,tf in PAIR.iter_unpack(raw):
                    gap_hist[((row-prior).bit_length()-1)//7]+=1;tf_hist[(tf.bit_length()-1)//7]+=1;prior=row
                rowoff+=len(raw);byteoff+=len(enc);pairs+=n;terms+=1;longest=max(longest,len(enc))
            need(not f.read(1),'Trailing source posting bytes')
        new.commit()
    finally:old.close();new.close()
    need((terms,pairs,logical.hexdigest())==(s['terms'],s['pairs'],s['logical_sha256']),'Source logical posting fingerprint mismatch')
    need(byteoff==sum((i+1)*(g+t) for i,(g,t) in enumerate(zip(gap_hist,tf_hist))),'Codec histogram byte reconciliation')
    return {'terms':terms,'posting_pairs':pairs,'original_posting_bytes':rowoff,'compressed_posting_bytes':byteoff,'raw_posting_sha256':raw_hash.hexdigest(),'logical_sha256':logical.hexdigest(),'gap_width_counts_1_to_5':gap_hist,'tf_width_counts_1_to_5':tf_hist,'maximum_encoded_term_bytes':longest,'source_block_read_ns':read_ns,'integer_encode_ns':encode_ns,'posting_dictionary_write_ns':write_ns,'encoding_total_ns':time.monotonic_ns()-start}
