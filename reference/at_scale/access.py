"""A08.4c fixed-width, mapped compressed and predecoded access."""
import time
import numpy as np
from . import codec
from .lexical_index import need, sha
now=time.perf_counter_ns

ARMS=('L4_shared_mapped','L5_compressed_mapped','L6_compressed_predecoded')

class Access:
    """All arms expose the exact same uint32 posting-list interface."""
    def __init__(self,arm,folder,nrows,pairs,expected_raw_sha=None):
        self.arm=arm;self.db=None;self.table=None;self.post=None;self.comp=None;self.nrows=nrows;self.init_decode_ns=0;self.init_hash_ns=0;self.reset()
        try:
            self.db=codec.rodb(folder/'lexicon.sqlite3');self.db.execute('PRAGMA cache_size=-32768')
            cols=[x[1] for x in self.db.execute('PRAGMA table_info(lexicon)')]
            need(cols==(['term','off','n'] if arm==ARMS[0] else ['term','off','n','byte_len']),'Dictionary schema')
            if arm==ARMS[0]:self.post=np.memmap(folder/'postings.u32le',dtype='<u4',mode='r').reshape(-1,2);need(len(self.post)==pairs,'Fixed posting size')
            else:
                self.comp=np.memmap(folder/'postings.uleb128',dtype='u1',mode='r')
                if arm==ARMS[2]:
                    self.post=np.empty((pairs,2),dtype='<u4');self.table={};off=pos=0
                    for term,offset,n,size in self.db.execute('SELECT term,off,n,byte_len FROM lexicon ORDER BY term'):
                        need(offset==off and pos+n<=pairs and offset+size<=len(self.comp),'Predecode dictionary offsets')
                        t=now();raw=codec.decode(self.comp[offset:offset+size].tobytes(),n,nrows);self.init_decode_ns+=now()-t
                        self.post[pos:pos+n]=np.frombuffer(raw,dtype='<u4').reshape(n,2);self.table[term]=(pos,n);pos+=n;off+=size
                    need(pos==pairs and off==len(self.comp),'Predecode coverage')
                    if expected_raw_sha is not None:
                        t=now();need(sha(self.post.tobytes())==expected_raw_sha,'Predecoded raw SHA differs');self.init_hash_ns=now()-t
                    self.db.close();self.db=None;self.comp._mmap.close();self.comp=None
        except BaseException:self.close();raise
    def reset(self):self.access_ns=0;self.decode_ns=0;self.lookup_ns=0;self.decoded_bytes=0;self.term_lookups=0
    def get(self,term):
        start=now();self.term_lookups+=1
        if self.table is not None:hit=self.table.get(term)
        else:hit=self.db.execute('SELECT off,n'+(',byte_len' if self.arm==ARMS[1] else '')+' FROM lexicon WHERE term=?',(term,)).fetchone()
        t=now();self.lookup_ns+=t-start
        if hit is None:out=None
        elif self.arm==ARMS[1]:
            off,n,size=hit;need(off>=0 and off+size<=len(self.comp),'Posting bounds');raw=codec.decode(self.comp[off:off+size].tobytes(),n,self.nrows);out=np.frombuffer(raw,dtype='<u4').reshape(n,2);self.decode_ns+=now()-t;self.decoded_bytes+=size
        elif self.arm==ARMS[0]:off,n=hit;out=self.post[off//8:off//8+n]
        else:off,n=hit;out=self.post[off:off+n]
        self.access_ns+=now()-start;return out
    def record(self):
        return {'lookup_ns':self.lookup_ns,'on_demand_decode_ns':self.decode_ns,'posting_access_ns':self.access_ns,'compressed_bytes_decoded':self.decoded_bytes,'term_lookups':self.term_lookups}
    def memory(self):
        return {'posting_array_bytes':self.post.nbytes if self.post is not None else 0,'mapped_compressed_bytes':self.comp.nbytes if self.comp is not None else 0,'resident_dictionary_entries':len(self.table) if self.table is not None else 0,'initialization_decode_ns':self.init_decode_ns,'initialization_expanded_hash_ns':self.init_hash_ns}
    def close(self):
        if self.db is not None:self.db.close();self.db=None
        for name in ('post','comp'):
            a=getattr(self,name,None)
            if isinstance(a,np.memmap):a._mmap.close()
            setattr(self,name,None)
        self.table=None
