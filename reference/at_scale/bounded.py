"""A08.5b exact bounded ranking; every candidate is scored."""
import math
import numpy as np
from .lexical_index import need

K=100

def top(values,k=K):
    n=len(values);need(n>0 and k>0 and bool(np.isfinite(values).all()),'Invalid top-k inputs')
    k=min(k,n)
    if n==k:
        return np.argsort(-values,kind='stable')
    # Partition only determines the boundary value, never arbitrary tie membership.
    cutoff=np.partition(values,n-k)[n-k]
    hi=np.flatnonzero(values>cutoff)
    tied=np.flatnonzero(values==cutoff)
    remaining=k-len(hi)
    need(0<remaining<=len(tied),'Boundary count')
    keep=np.concatenate((hi,tied[:remaining]))
    # Lexicographic ordering uses original row indices (IDs in sorted order).
    return keep[np.lexsort((keep,-values[keep]))]

def family_scores(pool,values):
    best=np.full(len(pool.families),-np.inf,dtype=np.float64)
    np.maximum.at(best,pool.fcodes,values)
    return best

def certificate(values,rank,k=K):
    # Audit outside the timed retrieval path. Check order, unique indices, exact
    # length, and that no omitted row outranks the boundary under the frozen tie rule.
    n=len(values);need(n>0 and k>0 and bool(np.isfinite(values).all()),'Invalid certificate inputs')
    need(len(rank)==min(k,n) and np.issubdtype(rank.dtype,np.integer) and bool(((rank>=0)&(rank<n)).all()),'Prefix length or bounds')
    need(len(np.unique(rank))==len(rank),'Duplicate prefix row')
    v=values[rank];need(bool(((v[:-1]>v[1:])|((v[:-1]==v[1:])&(rank[:-1]<rank[1:]))).all()),'Prefix order')
    boundary=int(rank[-1]);cutoff=float(values[boundary]);better=(values>cutoff)|((values==cutoff)&(np.arange(n)<boundary))
    need(int(np.count_nonzero(better))==len(rank)-1 and bool(better[rank[:-1]].all()),'Boundary certificate')
    return {'universe':n,'returned':len(rank),'boundary_index':boundary,'boundary_score':cutoff,'strictly_higher':int(np.count_nonzero(values>cutoff)),'equal_score':int(np.count_nonzero(values==cutoff)),'omitted':n-len(rank)}

def target_rank(pool,best,law):
    if law not in pool.families:return None
    i=pool.families.index(law);v=best[i]
    return 1+int(np.count_nonzero(best>v))+int(np.count_nonzero(best[:i]==v))

def metrics_from_rank(r):
    if r is None:return None
    return {'ndcg_at_10':1/math.log2(r+1) if r<=10 else 0.,'mrr_at_10':1/r if r<=10 else 0.,'recall_at_100':float(r<=100),'hit_at_1':float(r==1),'top_5':float(r<=5),'average_precision':1/r,'hit_at_10':float(r<=10)}
