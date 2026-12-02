"""A08.3b exhaustive FP64 cosine with near-tie refinement."""
import time
import numpy as np
from . import vector_math as pilot
from .lexical_index import need
BLOCK=256
TIE=2e-12

ARMS=('V2_packed_fp64','V3_native_fp64','V4_resident_fp64')

class Pool:
    def __init__(self,indices,allrows,pack,norms):
        t=time.perf_counter_ns();self.rr=np.asarray(indices,dtype=np.int64);need(self.rr.ndim==1 and len(self.rr)>0 and (np.diff(self.rr)>0).all(),'Pool rows')
        self.ids=[allrows[i]['doc_id'] for i in self.rr];self.families=[allrows[i]['family'] for i in self.rr];self.fnames=sorted(set(self.families));fm={f:i for i,f in enumerate(self.fnames)};self.fc=np.asarray([fm[f] for f in self.families],dtype=np.int64);self.family_lookup=fm;self.prep_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns();self.dense=np.asarray(pack[self.rr],dtype=np.float64,order='C');self.dense_norm=np.asarray(norms[self.rr],dtype=np.float64);need(np.isfinite(self.dense).all(),'Nonfinite vectors');self.resident_prep_ns=time.perf_counter_ns()-t
        self.resident_bytes=self.dense.nbytes+self.dense_norm.nbytes

def rank(pool,values):
    need(len(values)==len(pool.rr) and np.isfinite(values).all(),'Score coverage')
    # Sorted row-map order is doc-ID order; family-code order is family-ID order.
    pdf=np.lexsort((pool.rr,-values));best=np.full(len(pool.fnames),-np.inf,dtype=np.float64);np.maximum.at(best,pool.fc,values);family=np.lexsort((np.arange(len(best)), -best));return pdf,family

def eval_arm(arm,q,pool,pack,native,pn,nn):
    t=time.perf_counter_ns();qq=list(map(float,q));nq=pilot.norm(qq);qa=np.asarray(qq,dtype=np.float64);norms=nn if arm==ARMS[1] else pn;mat=native if arm==ARMS[1] else pack
    if arm==ARMS[2]:
        values=np.clip((pool.dense@qa)/(pool.dense_norm*nq),-1.,1.)
    else:
        values=np.empty(len(pool.rr),dtype=np.float64)
        for start in range(0,len(pool.rr),BLOCK):
            ii=pool.rr[start:start+BLOCK]
            # Equal contiguous-slice optimization for both layouts.
            sel=slice(int(ii[0]),int(ii[-1])+1) if int(ii[-1])-int(ii[0])+1==len(ii) else ii
            x=np.asarray(mat[sel],dtype=np.float64);values[start:start+len(ii)]=np.clip((x@qa)/(np.asarray(norms[sel],dtype=np.float64)*nq),-1.,1.)
    kernel=time.perf_counter_ns()-t;t2=time.perf_counter_ns()
    order=np.lexsort((pool.rr,-values));edges=np.flatnonzero(values[order[:-1]]-values[order[1:]]<=TIE);ties=np.unique(np.concatenate((order[edges],order[edges+1])))
    for i in ties:
        j=pool.rr[i];v=pool.dense[i] if arm==ARMS[2] else mat[j];nr=float(pool.dense_norm[i] if arm==ARMS[2] else norms[j]);values[i]=pilot.cached(qq,nq,v,nr)
    refine=time.perf_counter_ns()-t2;t3=time.perf_counter_ns();pdf,fam=rank(pool,values);ranking=time.perf_counter_ns()-t3
    return (values,pdf,fam),{'kernel_ns':kernel,'near_tie_ns':refine,'ranking_ns':ranking,'total_ns':kernel+refine+ranking,'refined_rows':len(ties)}
