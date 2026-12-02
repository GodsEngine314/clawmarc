"""A08.2 scalar norms and exact reference cosine reduction."""
import math
from .lexical_index import need

def norm(v):
    n=math.sqrt(math.fsum(float(x)*float(x) for x in v));need(math.isfinite(n) and n>0,'Invalid vector norm');return n

def cached(q,nq,row,nr):
    return max(-1.,min(1.,math.fsum(float(x)*y for x,y in zip(row,q))/(nr*nq)))
