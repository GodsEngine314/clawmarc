"""A08.3d pool-local BM25 and exhaustive reference ranking."""
import math
import numpy as np
from . import reference_scoring as ref
from .lexical_index import need, sha, canon

class Pool:
    def __init__(self,rows,ids):
        idx={r['doc_id']:i for i,r in enumerate(rows)};self.ids=list(ids);need(self.ids==sorted(set(self.ids)) and self.ids,'Pool order/nonempty')
        self.indices=np.array([idx[d] for d in ids],dtype=np.int64);self.pos=np.full(len(rows),-1,dtype=np.int64);self.pos[self.indices]=np.arange(len(ids));self.n=len(ids)
        self.lengths=[rows[i]['tokens'] for i in self.indices];self.avg=math.fsum(self.lengths)/self.n
        self.norm=np.array([1.2*(1-.75+.75*dl/self.avg) for dl in self.lengths],dtype=np.float64)
        families=[rows[i]['family'] for i in self.indices];self.families=sorted(set(families));fidx={f:i for i,f in enumerate(self.families)};self.fcodes=np.array([fidx[f] for f in families],dtype=np.int64);self.fmap=dict(zip(self.ids,families));self.idsha=sha(canon(self.ids));self.fsha=sha(canon(self.families))
    def record(self):return {'documents':self.n,'families':len(self.families),'document_ids_sha256':self.idsha,'family_ids_sha256':self.fsha,'total_tokens':sum(self.lengths),'avgdl':self.avg,'pool_array_bytes':sum(x.nbytes for x in (self.indices,self.pos,self.norm,self.fcodes))}

def score(access,pool,query):
    terms=[t.encode('utf-8') for t in dict.fromkeys(ref.tokens(query))]
    # Each column follows frozen first-occurrence query-term order. Positive RSJ
    # contributions use the reference operation order, no approximate reductions.
    a=np.zeros((pool.n,len(terms)),dtype=np.float64);visited=0;matched=0
    for j,term in enumerate(terms):
        post=access.get(term)
        if post is None:continue
        visited+=len(post);pos=pool.pos[post[:,0]];mask=pos>=0;rows=pos[mask];n=len(rows)
        if not n:continue
        matched+=n;tf=post[mask,1].astype(np.float64);idf=math.log1p((pool.n-n+.5)/(n+.5));a[rows,j]=idf*tf*(1.2+1)/(tf+pool.norm[rows])
    # fsum with extra zeros is exactly the same sum for nonnegative contributions.
    out=np.zeros(pool.n,dtype=np.float64);nonzero=np.flatnonzero(np.any(a!=0,axis=1));out[nonzero]=np.fromiter(map(math.fsum,a[nonzero].tolist()),dtype=np.float64,count=len(nonzero))
    return out,visited,matched

def rank(pool,values):
    pr=np.argsort(-values,kind='stable');best=np.full(len(pool.families),-np.inf);np.maximum.at(best,pool.fcodes,values);fr=np.argsort(-best,kind='stable');return pr,fr
