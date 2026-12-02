"""A08.5a exact sparse BM25 kernel."""
import math
import numpy as np
from . import reference_scoring as ref

def score(access,pool,query):
    terms=[t.encode('utf-8') for t in dict.fromkeys(ref.tokens(query))]
    row_blocks=[]; value_blocks=[]; visited=matched=0
    for term in terms:
        post=access.get(term)
        if post is None:continue
        visited+=len(post);pos=pool.pos[post[:,0]];mask=pos>=0;rows=pos[mask];n=len(rows)
        if not n:continue
        matched+=n;tf=post[mask,1].astype(np.float64);idf=math.log1p((pool.n-n+.5)/(n+.5))
        # Same binary64 operations and query-term order as frozen dense scorer.
        values=idf*tf*(1.2+1)/(tf+pool.norm[rows])
        row_blocks.append(rows);value_blocks.append(values)
    out=np.zeros(pool.n,dtype=np.float64)
    unique=multi=0
    if matched:
        # COO in term-major order. Stable row sort retains the original term order.
        rows=np.concatenate(row_blocks);values=np.concatenate(value_blocks)
        del row_blocks,value_blocks
        order=np.argsort(rows,kind='stable');sr=rows[order];sv=values[order]
        del rows,values,order
        starts=np.r_[0,np.flatnonzero(sr[1:]!=sr[:-1])+1];ends=np.r_[starts[1:],matched];sizes=ends-starts
        unique=len(starts);single=sizes==1;multi=unique-int(np.count_nonzero(single))
        # One positive binary64 value is already its exact fsum; absent terms are zero.
        singles=starts[single];out[sr[singles]]=sv[singles]
        if multi:
            vals=sv.tolist()
            for i,j in zip(starts[~single].tolist(),ends[~single].tolist()):
                out[int(sr[i])]=math.fsum(vals[i:j])
    return out,visited,matched,{'query_unique_terms':len(terms),'nonzero_rows':unique,'multi_contribution_rows':multi,'sparse_coo_logical_bytes':matched*16}
