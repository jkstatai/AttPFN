#!/usr/bin/env python3
"""Stage 1 (GPU): joint-shift simulation on OpenML + NEW optimal-transport views.

Same simulator, splits, source preprocessing, target-prior sampling and 12 alpha
mean-shift profiles as eval_save_probs_tableshift_joint_shift.py (the cache behind
Table 1). The code above run_dataset is copied from that file unchanged.

NEW (label-free; no cal/test labels, simulator family, strength or shifted-column
mask is used by the method):
  1. Bures-Wasserstein (optimal-transport) affine views. On the source-continuous
     columns (standardized by source mean/sd), estimate Sigma_s (source) and
     Sigma_t (unlabeled cal U test X), both Ledoit-Wolf. Directions whose spread
     changed are the eigenvectors of Sigma_s^-1/2 Sigma_t Sigma_s^-1/2 with
     |log eigenvalue| above a permutation-null 95% quantile (at most --ot-max-dim);
     all other eigenvalues are set to 1. M = Sigma_t^-1/2 (Sigma_t^1/2 Sigma_s
     Sigma_t^1/2)^1/2 Sigma_t^-1/2 and
         T_a(z) = z + a[(mu_s - mu_t) + (M - I)(z - mu_t)],  a in --ot-alphas.
     If Sigma_t = Sigma_s then M = I and T_a is the original mean translation.
  2. Slope views for the rotation features: at x* = T_1(x), for each detected
     direction d_k = Sigma_s^1/2 v_k, TabPFN predicts x* +/- h d_k (h=--slope-step).
     The whitened coordinates c_k(x*) are saved too. Stage 2 builds
         phi_kl = G_k c_l - G_l c_k  (k<l),  G_k = [logit p(x*+h d_k) - logit p(x*-h d_k)]/2h.

REUSE: --reuse-cache-dir points at the ORIGINAL joint_shift_benchmark cache. The 12
alpha profiles are copied from it only after the source hash, scenario hash (rows,
shifted X, shift vector), alpha grid, labels, row ids and model metadata match,
and a prediction probe at alpha=0 agrees with the cached probabilities. So
tabpfn / distpfn_t / response_transport inputs are exactly the Table 1 inputs.
--recompute-alpha ignores the old cache and recomputes all 12 alpha profiles.
--ids-from-reuse schedules only datasets that completed in the old cache.

One TabPFN fit per dataset/seed; new profiles need fresh predict_proba calls
(5 OT views + 2 per detected direction per scenario). Atomic per-view checkpoints
and a per-dataset/seed lock support restart. Only load trusted pickle files.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
import warnings
import uuid

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split

SCHEMA = 'joint_shift_ot_probability_benchmark_v1'
LEVELS = {'none': 0.0, 'medium': 0.5, 'hard': 1.0}
LABEL_ODDS = {'none': 1.0, 'medium': 2.0, 'hard': 4.0}
FAMILIES = ('location_scale', 'correlation', 'nonlinear_subgroup', 'mixed')
DEFAULT_ALPHAS = (0., .1, .2, .3, .4, .5, .6, .8, 1., 1.2, 1.5, 2.)


class SkipDataset(ValueError):
    """Predeclared data/support exclusion, recorded in the coverage manifest."""


@dataclass
class Config:
    data_source: str = 'openml'
    loader: str = 'project'
    max_samples: int = 4000
    max_train: int = 2000
    max_val: int = 1000
    max_test: int = 1000
    min_train: int = 80
    min_val: int = 60
    min_test: int = 100
    min_class: int = 10
    shift_fraction: float = .5
    shift_columns: tuple = ()  # optional whitelist of ORIGINAL numeric column names
    families: tuple = ('mixed',)
    feature_levels: tuple = ('none', 'medium', 'hard')
    label_levels: tuple = ('none', 'medium', 'hard')
    alphas: tuple = DEFAULT_ALPHAS
    rt_scope: str = 'all'
    model_version: str = 'v3'
    n_estimators: int = 8
    device: str = 'cuda'
    batch_size: int = 1024
    max_encoded_features: int = 500
    synthetic_features: int = 12

    def check(self):
        if self.data_source not in ('openml', 'synthetic'):
            raise ValueError('data_source must be openml or synthetic')
        if self.loader not in ('project', 'openml'):
            raise ValueError('loader must be project or openml')
        if not self.families or set(self.families)-set(FAMILIES):
            raise ValueError('Unknown/empty feature family list')
        if set(self.feature_levels)-set(LEVELS) or set(self.label_levels)-set(LABEL_ODDS):
            raise ValueError('Unknown severity level')
        if not self.feature_levels or not self.label_levels:
            raise ValueError('Empty severity list')
        if len(set(self.alphas)) != len(self.alphas) or 0. not in self.alphas or len(self.alphas)<2:
            raise ValueError('Use >=2 unique alphas including zero')
        if any(not np.isfinite(a) or a<0 for a in self.alphas):
            raise ValueError('Alphas must be finite and nonnegative')
        for name in ('max_samples','max_train','max_val','max_test','min_train','min_val',
                     'min_test','min_class','n_estimators','batch_size','max_encoded_features'):
            if getattr(self,name)<1: raise ValueError(f'{name} must be positive')
        if not 0<self.shift_fraction<=1 or self.rt_scope not in ('all','continuous'):
            raise ValueError('Invalid shift_fraction/rt_scope')
        if self.model_version not in ('v2','v2.5','v2.6','v3','v3.5'):
            raise ValueError('Explicit supported --model-version required')
        return self


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=plain).encode()).hexdigest()


def rng_for(*parts):
    seed=int(hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:16],16)
    return np.random.default_rng(seed)


def array_digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def atomic_pickle(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with tmp.open('wb') as f:
            pickle.dump(obj,f,protocol=pickle.HIGHEST_PROTOCOL)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()


def atomic_json(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=plain),encoding='utf-8')
    os.replace(tmp,path)


@contextmanager
def task_lock(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    path=directory/'RUNNING.lock'
    try:
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as e:
        raise RuntimeError(f'{path} exists. Check for a live job; remove only a confirmed stale lock.') from e
    with os.fdopen(fd,'w') as f: f.write(f'pid={os.getpid()} host={os.uname().nodename}\n')
    try: yield
    finally: path.unlink(missing_ok=True)


def project_package():
    # Supports both python -m src.evals.<file> and python <file> from project root.
    root=__package__.rsplit('.',1)[0] if __package__ and '.' in __package__ else 'src'
    return importlib.import_module(root), importlib.import_module(root+'.utils')


def numpy_array(a):
    if hasattr(a,'detach'): a=a.detach().cpu().numpy()
    return np.asarray(a)


def load_dataset(did,cfg,seed):
    if cfg.data_source=='synthetic':
        # Random multimodal class-conditional geometry. The unknown posterior is
        # NOT evaluated analytically: REAL TabPFN must predict it in run_dataset.
        n=cfg.max_samples; d=max(6,cfg.synthetic_features)
        rp=rng_for('synthetic_parameters',did)
        rr=rng_for('synthetic_samples',did,seed)
        Q,_=np.linalg.qr(rp.normal(size=(d,d)))
        y=(rr.random(n)<.35).astype(int); component=rr.choice([-1.,1.],n)
        Z=rr.normal(size=(n,d))
        Z[:,0]+=.8*(2*y-1)
        Z[:,1]+=component*.9
        Z[:,2]+=component*(2*y-1)*.9
        Z[:,3]=.55*(2*y-1)*Z[:,4]+np.sqrt(1-.55**2)*Z[:,3]
        X=Z@Q
        return X,y,[],[f'x{j}' for j in range(d)],{'kind':'synthetic_multimodal','note':'Real TabPFN required; no exact posterior used.'}
    if cfg.loader=='project':
        _,utils=project_package()
        X,y,cats,names=utils.get_openml_classification(int(did),max_samples=cfg.max_samples,
                                                     multiclass=True,shuffled=True)
        if X is None: raise SkipDataset('Project loader returned no array')
        return numpy_array(X),numpy_array(y).reshape(-1),list(cats),list(map(str,names)),{'kind':'project_get_openml_classification','openml_id':int(did)}
    import openml
    ds=openml.datasets.get_dataset(int(did))
    frame,y,cat,names=ds.get_data(dataset_format='dataframe',target=ds.default_target_attribute)
    X=frame.to_numpy(dtype=object); y=np.asarray(y)
    order=rng_for('openml_cap',did).permutation(len(y))[:cfg.max_samples]
    return X[order],y[order],list(np.flatnonzero(cat)),list(map(str,names)),{'kind':'openml_direct','openml_id':int(did),'openml_version':getattr(ds,'version',None)}


class SourceEncoder:
    """Fit medians and category levels on source ONLY; categories are never corrupted.

    Numeric columns with <=12 distinct source values are not shifted. This is an
    eligibility heuristic, not knowledge of physical measurement units. Use
    --shift-columns to predeclare scientifically appropriate numeric variables.
    Missing numeric entries use a source median. No domain-specific normalization.
    """
    def fit(self,X,cats,names):
        X=np.asarray(X); self.n_input=X.shape[1]; self.names=list(map(str,names))
        cats=set(int(x) for x in cats)
        if any(c<0 or c>=self.n_input for c in cats): raise ValueError('Bad categorical indices')
        self.specs=[]; self.output_names=[]; self.continuous=[]; self.categorical_output=[]
        for j in range(self.n_input):
            v=X[:,j]
            if j in cats:
                s=pd.Series(v).astype('string').fillna('__MISSING__').to_numpy(str)
                values=sorted(np.unique(s).tolist())
                start=len(self.output_names)
                self.specs.append(('cat',j,values))
                self.output_names.extend([f'{names[j]}=={c}' for c in values])
                self.categorical_output.extend(range(start,start+len(values)))
            else:
                a=pd.to_numeric(pd.Series(v),errors='coerce').to_numpy(float)
                a[~np.isfinite(a)]=np.nan
                med=float(np.nanmedian(a)) if np.isfinite(a).any() else 0.
                clean=np.where(np.isnan(a),med,a)
                k=len(self.output_names)
                self.specs.append(('num',j,med)); self.output_names.append(str(names[j]))
                if np.unique(clean).size>12 and clean.std()>1e-6: self.continuous.append(k)
        return self
    def transform(self,X):
        X=np.asarray(X)
        if X.ndim!=2 or X.shape[1]!=self.n_input: raise ValueError('Feature schema mismatch')
        arrays=[]
        for kind,j,param in self.specs:
            if kind=='cat':
                v=pd.Series(X[:,j]).astype('string').fillna('__MISSING__').to_numpy(str)
                arrays.extend([(v==c).astype(float)[:,None] for c in param])
            else:
                v=pd.to_numeric(pd.Series(X[:,j]),errors='coerce').to_numpy(float)
                arrays.append(np.where(np.isfinite(v),v,param)[:,None])
        out=np.concatenate(arrays,axis=1).astype(np.float32)
        if not np.isfinite(out).all(): raise ValueError('Nonfinite features after source preprocessing')
        return out
    def metadata(self):
        return {'names':self.output_names,'continuous_indices':self.continuous,
                'categorical_output_indices':self.categorical_output,'specs':self.specs}


def split_pools(X,y,cfg,seed):
    y=np.asarray(y).reshape(-1)
    if pd.isna(y).any(): raise SkipDataset('Missing outcomes')
    values=np.unique(y)
    if len(values)!=2: raise SkipDataset(f'Current unchanged RT is binary; found {len(values)} classes. Not collapsed or filtered to two classes.')
    y=(y==values[1]).astype(int)
    ids=np.arange(len(y))
    if np.bincount(y,minlength=2).min()<3*cfg.min_class:
        raise SkipDataset('Insufficient per-class support for disjoint source/calibration/test pools')
    ss,tt=train_test_split(ids,train_size=.5,stratify=y,random_state=seed)
    vv,ee=train_test_split(tt,train_size=.5,stratify=y[tt],random_state=seed+1)
    if len(ss)>cfg.max_train:
        ss,_=train_test_split(ss,train_size=cfg.max_train,stratify=y[ss],random_state=seed+2)
    if len(ss)<cfg.min_train: raise SkipDataset('Source context below min_train')
    if any(np.intersect1d(a,b).size for a,b in ((ss,vv),(ss,ee),(vv,ee))): raise AssertionError('Row overlap')
    return y,ss,vv,ee,[str(v) for v in values]


def target_priors(source_prior,levels):
    direction=1. if source_prior<=.5 else -1.
    return {lev:float(expit(logit(source_prior)+direction*np.log(LABEL_ODDS[lev]))) for lev in levels}


def shared_sample_size(y_pool,priors,cap,min_n,min_class):
    counts=np.bincount(y_pool,minlength=2)
    n=min(cap,len(y_pool),*(int(np.floor(min(counts[1]/p,counts[0]/(1-p)))) for p in priors))
    while n>=min_n:
        draws=[np.array([n-int(np.rint(n*p)),int(np.rint(n*p))]) for p in priors]
        if all((d<=counts).all() and d.min()>=min_class for d in draws): return n
        n-=1
    raise SkipDataset(f'Cannot support all requested label levels without replacement: pool counts={counts.tolist()}, priors={list(priors)}, minimum={min_n}/{min_class} per class')


def sample_prior(pool_ids,y,prior,n,order_seed):
    rng=rng_for('class_subsample',order_seed)
    n1=int(np.rint(n*prior)); n0=n-n1
    parts=[]
    for c,count in [(0,n0),(1,n1)]:
        candidates=np.asarray(pool_ids)[y[pool_ids]==c]
        if count>len(candidates): raise ValueError('Requested unavailable class rows')
        parts.append(rng.permutation(candidates)[:count])
    out=np.concatenate(parts); rng.shuffle(out)
    if len(np.unique(out))!=len(out): raise AssertionError('Replacement was used')
    return out


class FeatureShift:
    """Label-blind, source-fitted target measurement shifts with common random numbers."""
    def fit(self,X_source,continuous,seed,fraction=.5):
        if len(continuous)<2: raise SkipDataset('Need >=2 genuinely continuous source columns for all shift families')
        rng=rng_for('feature_plan',seed)
        k=max(2,int(math.ceil(len(continuous)*fraction)))
        chosen=np.sort(rng.choice(np.asarray(continuous),k,replace=False))
        self.cols=chosen
        Z=np.asarray(X_source[:,chosen],float)
        self.mean=Z.mean(0); self.sd=np.maximum(Z.std(0),1e-6)
        U=(Z-self.mean)/self.sd
        self.sign=rng.choice([-1.,1.],k)
        self.bias=self.sign*rng.uniform(.75,1.25,k)
        self.scale_sign=rng.choice([-1.,1.],k)
        self.gate=np.median(U,axis=0)
        self.pairs=[(j,j+1) for j in range(0,k-1,2)]
        self.corr=np.array([float(np.corrcoef(U[:,j],U[:,l])[0,1]) for j,l in self.pairs])
        self.seed=seed
        return self
    def transform(self,X,family,rho,noise_seed):
        X=np.asarray(X,np.float32)
        if rho==0: return X.copy()
        if family not in FAMILIES: raise ValueError('Unknown feature family')
        if rho<0: raise ValueError('Negative severity')
        z=(X[:,self.cols].astype(float)-self.mean)/self.sd
        u=z.copy()
        if family in ('location_scale','mixed'):
            u=u*np.exp(.6*rho*self.scale_sign)+rho*self.bias
        if family in ('correlation','mixed'):
            original=u.copy()
            for pair,(j,k) in enumerate(self.pairs):
                a=1.5*rho*self.sign[j]
                # A shear, not a rotation of an isotropic Gaussian. For source
                # moments, this normalization preserves the recipient's variance.
                den=np.sqrt(max(1+a*a+2*a*self.corr[pair],.1))
                u[:,k]=(original[:,k]+a*original[:,j])/den
        if family in ('nonlinear_subgroup','mixed'):
            original=u.copy()
            for j in range(len(self.cols)):
                k=(j+1)%len(self.cols)
                driver=(j+2)%len(self.cols) if len(self.cols)>2 else k
                gate=(z[:,k]>self.gate[k]).astype(float)
                u[:,j]+=1.5*rho*self.sign[j]*gate*np.tanh(original[:,driver])
        if family=='mixed':
            rng=rng_for('measurement_noise',self.seed,noise_seed)
            noise=rng.standard_normal(u.shape)
            # Same underlying noise draw for all nonzero strengths in a split.
            u+=.25*rho*(.5+np.abs(np.tanh(z)))*noise
        out=X.copy(); out[:,self.cols]=(self.mean+self.sd*u).astype(np.float32)
        if not np.isfinite(out).all(): raise ValueError('Nonfinite shifted inputs')
        return out
    def metadata(self):
        return {k:plain(v) if isinstance(v,np.ndarray) else v for k,v in self.__dict__.items()}


def scenarios(cfg):
    # No-feature controls are identical across families and counted only once.
    result=[]
    for fl in cfg.feature_levels:
        ff=('none',) if fl=='none' else cfg.families
        for family,ll in itertools.product(ff,cfg.label_levels):
            result.append(dict(family=family,feature_level=fl,label_level=ll,rho=LEVELS[fl]))
    return result


def distributions(yv,yt,ps):
    pv=float(np.mean(yv)); pt=float(np.mean(yt))
    def kl(p):
        q=np.clip([1-p,p],1e-12,1); s=np.array([1-ps,ps])
        return float(np.sum(q*np.log(q/s)))
    return dict(source_positive_rate=ps,cal_positive_rate=pv,test_positive_rate=pt,
                test_label_tv=abs(pt-ps),test_label_kl=kl(pt))


def model_factory(cfg,seed):
    import torch
    import tabpfn
    from tabpfn import TabPFNClassifier
    try: from tabpfn.constants import ModelVersion
    except ImportError as e: raise RuntimeError('Explicit TabPFN version API unavailable. Use a compatible environment; no automatic substitution.') from e
    names={'v2':'V2','v2.5':'V2_5','v2.6':'V2_6','v3':'V3','v3.5':'V3_5'}
    enum=getattr(ModelVersion,names[cfg.model_version],None)
    if enum is None or not hasattr(TabPFNClassifier,'create_default_for_version'):
        raise RuntimeError(f'Installed TabPFN cannot explicitly select {cfg.model_version}. No version fallback.')
    if cfg.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU/model fallback.')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=TabPFNClassifier.create_default_for_version(enum,device=cfg.device,
                 n_estimators=cfg.n_estimators,random_state=seed)
    meta=dict(predictor='real_tabpfn',requested_version=cfg.model_version,
              package_version=importlib.metadata.version('tabpfn'),torch_version=torch.__version__,
              n_estimators=cfg.n_estimators,device=cfg.device,model_path=str(getattr(model,'model_path',None)))
    return model,meta


def probability(model,X,batch_size):
    parts=[]
    for start in range(0,len(X),batch_size):
        p=np.asarray(model.predict_proba(X[start:start+batch_size]),float)
        if p.shape!=(min(batch_size,len(X)-start),2) or not np.isfinite(p).all():
            raise ValueError('Invalid model probability shape/values')
        if (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-6):
            raise ValueError('Invalid model probability normalization')
        parts.append(p)
    return np.concatenate(parts)


REUSE_SCHEMA = 'joint_shift_probability_benchmark_v1'   # the original Table 1 cache


@dataclass
class OTConfig:
    """Label-free optimal-transport view settings, fixed before any results."""
    ot_alphas: tuple = (.25, .5, .75, 1., 1.25)
    max_dim: int = 6
    n_perm: int = 20
    perm_quantile: float = .95
    slope_step: float = .5
    expansion_alpha: float = 1.

    def check(self):
        if not self.ot_alphas or len(set(self.ot_alphas))!=len(self.ot_alphas):
            raise ValueError('OT alphas must be unique and nonempty')
        if any(not np.isfinite(a) or a<=0 for a in self.ot_alphas):
            raise ValueError('OT alphas must be finite and positive')
        if self.max_dim<0 or self.n_perm<5 or not .5<self.perm_quantile<1:
            raise ValueError('Invalid OT direction/permutation settings')
        if not self.slope_step>0 or not self.expansion_alpha>0:
            raise ValueError('slope_step and expansion_alpha must be positive')
        return self


def _sym_pow(S,power,floor=1e-10):
    w,V=np.linalg.eigh((S+S.T)/2)
    w=np.clip(w,floor,None)
    return (V*w**power)@V.T


def _bw_map(St,Ss):
    """Symmetric PD M with M St M = Ss (Gaussian optimal-transport linear map)."""
    r=_sym_pow(St,.5); ri=_sym_pow(St,-.5)
    return ri@_sym_pow(r@Ss@r,.5)@ri


def fit_ot_map(Xs,Xu,continuous,oc,seed_parts):
    """Fit the label-free Bures-Wasserstein map on source-continuous columns.

    Xs: source rows (encoded); Xu: UNLABELED target rows (cal and test X stacked).
    No labels, simulator family/strength or shifted-column mask enter this function.
    """
    from sklearn.covariance import LedoitWolf
    xs_all=np.asarray(Xs,float)
    ix=np.array([int(j) for j in continuous if xs_all[:,int(j)].std()>1e-6],int)
    if len(ix)<2:
        return dict(available=False,columns=ix,n_continuous=len(ix),n_directions=0,
                    reason='fewer than two continuous source columns')
    xs=xs_all[:,ix]; xu=np.asarray(Xu,float)[:,ix]
    mean=xs.mean(0); sd=np.maximum(xs.std(0),1e-6)
    zs=(xs-mean)/sd; zu=(xu-mean)/sd
    p=len(ix)
    lws=LedoitWolf().fit(zs); lwt=LedoitWolf().fit(zu)
    Ss=lws.covariance_; St=lwt.covariance_
    Sh=_sym_pow(Ss,.5); Shi=_sym_pow(Ss,-.5)
    lam,V=np.linalg.eigh(Shi@St@Shi)
    lam=np.clip(lam,1e-10,None)
    # Permutation null for the largest |log eigenvalue| of the covariance ratio.
    rng=rng_for('ot_permutation_null',*seed_parts)
    pool=np.vstack((zs,zu)); null=[]
    for _ in range(oc.n_perm):
        idx=rng.permutation(len(pool))
        a=LedoitWolf().fit(pool[idx[:len(zs)]]).covariance_
        b=LedoitWolf().fit(pool[idx[len(zs):]]).covariance_
        ah=_sym_pow(a,-.5)
        null.append(float(np.abs(np.log(np.clip(np.linalg.eigvalsh(ah@b@ah),1e-10,None))).max()))
    thr=float(np.quantile(null,oc.perm_quantile))
    score=np.abs(np.log(lam))
    order=np.argsort(-score)[:oc.max_dim]
    keep=order[score[order]>thr]
    lam_d=np.ones(p); lam_d[keep]=lam[keep]
    St_d=Sh@((V*lam_d)@V.T)@Sh
    M=_bw_map(St_d,Ss)
    if not np.isfinite(M).all(): raise FloatingPointError('Nonfinite transport matrix')
    return dict(available=True,columns=ix,n_continuous=p,mean=mean,sd=sd,mu_s=zs.mean(0),mu_t=zu.mean(0),
                M=M,Ss_half=Sh,Ss_inv_half=Shi,V_keep=V[:,keep],lambda_keep=lam[keep],
                n_directions=int(len(keep)),threshold=thr,null_max_abs_log_eig=null,
                top_abs_log_eig=score[np.argsort(-score)[:10]].tolist(),
                shrinkage=dict(source=float(lws.shrinkage_),target=float(lwt.shrinkage_)),
                transport_rms_at_1=float(np.sqrt(np.mean((((zu-zu.mean(0))@(M-np.eye(p)).T)
                                                         +(zs.mean(0)-zu.mean(0)))**2))))


def apply_ot(X,state,alpha):
    """T_alpha on the continuous columns; every other column is left unchanged."""
    X=np.asarray(X,np.float32)
    if alpha==0 or not state.get('available',False): return X.copy()
    ix=state['columns']; z=(X[:,ix].astype(float)-state['mean'])/state['sd']
    zn=z+alpha*((state['mu_s']-state['mu_t'])+(z-state['mu_t'])@(state['M']-np.eye(len(ix))).T)
    out=X.copy(); out[:,ix]=(state['mean']+state['sd']*zn).astype(np.float32)
    if not np.isfinite(out).all(): raise FloatingPointError('Nonfinite OT-transported features')
    return out


def slope_inputs(X_star,state,k,h):
    """x* +/- h d_k with d_k = Sigma_s^1/2 v_k (one unit Mahalanobis step along v_k)."""
    ix=state['columns']; d=state['Ss_half']@state['V_keep'][:,k]
    z=(np.asarray(X_star,float)[:,ix]-state['mean'])/state['sd']
    plus=np.asarray(X_star,np.float32).copy(); minus=plus.copy()
    plus[:,ix]=(state['mean']+state['sd']*(z+h*d)).astype(np.float32)
    minus[:,ix]=(state['mean']+state['sd']*(z-h*d)).astype(np.float32)
    return plus,minus


def slope_coordinates(X_star,state):
    """Whitened coordinates c_k(x*) = v_k' Sigma_s^-1/2 (z* - mu_s), one column per direction."""
    n=len(X_star)
    if not state.get('available',False) or state['n_directions']==0: return np.zeros((n,0))
    ix=state['columns']; z=(np.asarray(X_star,float)[:,ix]-state['mean'])/state['sd']
    return (z-state['mu_s'])@(state['Ss_inv_half']@state['V_keep'])


def resolve_protocol_dir(root,prefix=''):
    root=Path(root)
    if (root/'protocol.json').exists(): candidates=[root]
    else: candidates=sorted(root.glob('protocol_*'))
    if prefix:
        candidates=[q for q in candidates
                    if json.loads((q/'protocol.json').read_text())['protocol_hash'].startswith(prefix)]
    if len(candidates)!=1:
        raise ValueError(f'Need exactly one original protocol under {root} (found {len(candidates)}); use --reuse-protocol')
    return candidates[0]


def load_reuse(reuse_dir,did,seed,filename,source_hash,case_hash,cfg,y,sv,st):
    """Return the verified original pickle for this scenario, or None if absent."""
    rp=Path(reuse_dir)/f'dataset_{did}'/f'seed_{seed}'/filename
    if not rp.exists(): return None,rp
    with rp.open('rb') as f: reuse=pickle.load(f)
    if reuse.get('schema')!=REUSE_SCHEMA or not reuse.get('complete'):
        raise RuntimeError(f'Reuse cache {rp} is not a complete ORIGINAL Stage 1 cache')
    if reuse.get('source_hash')!=source_hash or reuse.get('case_hash')!=case_hash:
        raise RuntimeError(f'Reuse hashes differ for {rp}: data order/context/preprocessing/scenario changed')
    if list(map(float,reuse['alpha_grid']))!=list(map(float,cfg.alphas)):
        raise RuntimeError('Reuse alpha grid differs from --alpha-grid')
    if (not np.array_equal(reuse['y_val'],y[sv]) or not np.array_equal(reuse['y_test'],y[st])
            or not np.array_equal(reuse['row_ids_val'],sv) or not np.array_equal(reuse['row_ids_test'],st)):
        raise RuntimeError(f'Reuse row/label integrity check failed for {rp}')
    return reuse,rp


def run_dataset(did,name,seed,cfg,run_dir,protocol_hash,*,factory=model_factory,data=None,
                ot_cfg=None,reuse_dir=None,recompute_alpha=False):
    oc=(ot_cfg or OTConfig()).check()
    cfg.check(); directory=Path(run_dir)/f'dataset_{did}'/f'seed_{seed}'
    with task_lock(directory):
        requested=scenarios(cfg)
        if data is None: data=load_dataset(did,cfg,seed)
        X,y,cats,names,origin=data
        X=numpy_array(X); y=numpy_array(y).reshape(-1)
        if X.ndim!=2 or len(X)!=len(y) or X.shape[1]!=len(names): raise SkipDataset('Invalid loader shapes')
        y,si,vi,ti,classes=split_pools(X,y,cfg,seed)
        enc=SourceEncoder().fit(X[si],cats,names)
        Xs=enc.transform(X[si]); Xv_pool=enc.transform(X[vi]); Xt_pool=enc.transform(X[ti])
        if Xs.shape[1]>cfg.max_encoded_features:
            raise SkipDataset(f'Encoded width {Xs.shape[1]} exceeds predeclared limit {cfg.max_encoded_features}')
        ps=float(y[si].mean()); priors=target_priors(ps,cfg.label_levels)
        nv=shared_sample_size(y[vi],priors.values(),cfg.max_val,cfg.min_val,cfg.min_class)
        nt=shared_sample_size(y[ti],priors.values(),cfg.max_test,cfg.min_test,cfg.min_class)
        eligible=enc.continuous
        if cfg.shift_columns:
            missing=set(cfg.shift_columns)-set(enc.output_names[j] for j in eligible)
            if missing: raise SkipDataset(f'Whitelisted columns are missing/not eligible numeric: {sorted(missing)}')
            eligible=[j for j in eligible if enc.output_names[j] in set(cfg.shift_columns)]
        plan=FeatureShift().fit(Xs,eligible,(str(did),seed),cfg.shift_fraction)
        source_hash=array_digest(si,Xs,y[si]); std=Xs.std(0)
        selections={}
        for ll,p in priors.items():
            sv=sample_prior(vi,y,p,nv,(did,seed,'cal'))
            st=sample_prior(ti,y,p,nt,(did,seed,'test'))
            vloc=pd.Index(vi).get_indexer(sv); tloc=pd.Index(ti).get_indexer(st)
            selections[ll]=(sv,st,vloc,tloc)
        print(f'[{name} seed={seed}] context={len(si)} cal={nv} test={nt}; '
              f'{len(requested)} scenarios; encoded features={Xs.shape[1]}',flush=True)
        files=[directory/f"{s['family']}__f-{s['feature_level']}__l-{s['label_level']}.pkl" for s in requested]
        model=None; model_meta=None; fit_seconds=0.; completed=[]; probe_verified=False
        for sc,path in zip(requested,files):
            if path.exists():
                with path.open('rb') as f: saved=pickle.load(f)
                if saved.get('protocol_hash')!=protocol_hash or saved.get('source_hash')!=source_hash:
                    raise RuntimeError('Resume fingerprint mismatch; use a new cache directory')
                if saved.get('complete'):
                    completed.append(str(path)); continue
            else: saved=None
            sv,st,vl,tl=selections[sc['label_level']]
            fam='mixed' if sc['family']=='none' else sc['family']
            # Transform the entire pool so each row retains the same noise draw
            # even when label resampling changes which rows are included.
            av=plan.transform(Xv_pool,fam,sc['rho'],(did,seed,'cal'))[vl]
            at=plan.transform(Xt_pool,fam,sc['rho'],(did,seed,'test'))[tl]
            shift=(av.mean(0)-Xs.mean(0)).astype(np.float32)
            shift[std<.01]=0. # EXACT legacy mean-shift direction convention.
            if cfg.rt_scope=='continuous':
                mask=np.zeros(len(shift),bool); mask[enc.continuous]=True; shift[~mask]=0
            case_hash=array_digest(sv,st,av,at,shift)
            if saved is not None and saved.get('case_hash')!=case_hash:
                raise RuntimeError('Resume target-data fingerprint mismatch')
            reuse=None; reuse_path=None
            if reuse_dir is not None and not recompute_alpha and (saved is None or not saved['results']):
                reuse,reuse_path=load_reuse(reuse_dir,did,seed,path.name,source_hash,case_hash,cfg,y,sv,st)
                if reuse is None:
                    print(f'  no original cache for {path.name}; its 12 alpha profiles will be computed',flush=True)
            if model is None:
                model,model_meta=factory(cfg,seed)
                t=time.perf_counter(); model.fit(Xs,y[si]); fit_seconds=time.perf_counter()-t
                if not np.array_equal(model.classes_,[0,1]): raise ValueError('Expected model classes [0,1]')
                print(f'Fitted {model_meta["predictor"]}, version={model_meta.get("requested_version")}; '
                      f'fit wall time={fit_seconds:.3f}s',flush=True)
            if reuse is not None:
                for field in ('predictor','requested_version','package_version','torch_version','n_estimators'):
                    if reuse['model'].get(field)!=model_meta.get(field):
                        raise RuntimeError(f'Reuse model metadata mismatch on {field}: cached={reuse["model"].get(field)!r}, '
                                           f'now={model_meta.get(field)!r}. Use --recompute-alpha to recompute all profiles.')
            reference=reuse if reuse is not None else saved
            if not probe_verified and reference is not None and 0. in reference.get('results',{}):
                count=min(cfg.batch_size,len(av))
                probe=probability(model,av[:count],cfg.batch_size)
                expected=np.asarray(reference['results'][0.]['p_val'],float)[:count]
                if not np.allclose(probe,expected,atol=1e-5,rtol=1e-5):
                    raise RuntimeError(f'Refitted model disagrees with cached alpha-0 probabilities '
                                       f'(max abs diff {np.max(np.abs(probe-expected)):.2e}); refusing mixed predictors. '
                                       'Use --recompute-alpha to recompute all profiles with the current model.')
                probe_verified=True
                print(f'  probe check passed: refitted model reproduces cached alpha-0 probabilities ({count} rows)',flush=True)
            if saved is None:
                saved=dict(schema=SCHEMA,protocol_hash=protocol_hash,source_hash=source_hash,case_hash=case_hash,
                           dataset_id=str(did),dataset=name,seed=seed,scenario=sc,config=asdict(cfg),
                           origin=origin,model=model_meta,complete=False,results={},alpha_grid=list(cfg.alphas),
                           y_val=y[sv].copy(),y_test=y[st].copy(),row_ids_source=si,row_ids_val=sv,row_ids_test=st,
                           train_pos_rate=ps,class_names=classes,requested_target_positive_rate=priors[sc['label_level']],
                           shift_dir=shift,feature_plan=plan.metadata(),preprocessing=enc.metadata(),
                           n_source=len(si),n_val=nv,n_test=nt,distribution=distributions(y[sv],y[st],ps),
                           source_fit_seconds=fit_seconds,source_fit_shared_across_scenarios=True,
                           ot_config=asdict(oc),ot_profiles={},slope_profiles={},alpha_profile_source='computed',
                           notes='Independent positional row pools; no replacement. Seed the model once. '
                                 'Stage2 must not receive true feature transformation or target prior as an oracle input. '
                                 'Generated shifts use continuous columns only; RT translation scope is recorded separately. '
                                 'OT views and slope views are label-free and use all source-continuous columns.')
            elif saved['model']!=model_meta:
                raise RuntimeError('Model metadata changed on resume; refusing mixed-version cache')
            if reuse is not None and not saved['results']:
                saved['results']={a:reuse['results'][a] for a in cfg.alphas}
                saved['alpha_profile_source']=str(reuse_path)
                saved['reused_original_protocol']=reuse['protocol_hash']
                atomic_pickle(saved,path)
                print(f'  {sc["family"]}/{sc["feature_level"]}/{sc["label_level"]}: 12 alpha profiles reused from {reuse_path}',flush=True)
            for alpha in cfg.alphas:
                if alpha in saved['results']: continue
                t=time.perf_counter()
                pv=probability(model,(av-alpha*shift).astype(np.float32),cfg.batch_size)
                pt=probability(model,(at-alpha*shift).astype(np.float32),cfg.batch_size)
                saved['results'][alpha]=dict(p_val=pv,p_test=pt,predict_seconds=time.perf_counter()-t)
                atomic_pickle(saved,path)
                print(f'  {sc["family"]}/{sc["feature_level"]}/{sc["label_level"]} alpha={alpha:g}: saved',flush=True)
            # ---------------- NEW: label-free optimal-transport views ----------------
            if 'ot_state' not in saved:
                t=time.perf_counter()
                # IMPORTANT: enc.continuous, not plan.cols; no simulator information enters.
                saved['ot_state']=fit_ot_map(Xs,np.vstack((av,at)),enc.continuous,oc,
                                             (did,seed,sc['family'],sc['feature_level'],sc['label_level']))
                saved['ot_fit_seconds']=time.perf_counter()-t
                atomic_pickle(saved,path)
                s_=saved['ot_state']
                print(f'  OT map: {s_["n_continuous"]} continuous columns, {s_["n_directions"]} changed directions '
                      f'(threshold {s_.get("threshold",float("nan")):.3f})',flush=True)
            state=saved['ot_state']
            for a in oc.ot_alphas:
                key=float(a)
                if key in saved['ot_profiles']: continue
                t=time.perf_counter()
                pv=probability(model,apply_ot(av,state,key),cfg.batch_size)
                pt=probability(model,apply_ot(at,state,key),cfg.batch_size)
                saved['ot_profiles'][key]=dict(p_val=pv,p_test=pt,predict_seconds=time.perf_counter()-t)
                atomic_pickle(saved,path)
                print(f'  {sc["family"]}/{sc["feature_level"]}/{sc["label_level"]} OT alpha={key:g}: saved',flush=True)
            xv=apply_ot(av,state,oc.expansion_alpha); xt=apply_ot(at,state,oc.expansion_alpha)
            if 'slope_coords' not in saved:
                saved['slope_coords']=dict(val=slope_coordinates(xv,state),test=slope_coordinates(xt,state),
                                           step=float(oc.slope_step),expansion_alpha=float(oc.expansion_alpha))
                atomic_pickle(saved,path)
            for k in range(state['n_directions']):
                if k in saved['slope_profiles']: continue
                t=time.perf_counter()
                vp,vm=slope_inputs(xv,state,k,oc.slope_step); tp,tm=slope_inputs(xt,state,k,oc.slope_step)
                saved['slope_profiles'][k]=dict(p_val_plus=probability(model,vp,cfg.batch_size),
                                                p_val_minus=probability(model,vm,cfg.batch_size),
                                                p_test_plus=probability(model,tp,cfg.batch_size),
                                                p_test_minus=probability(model,tm,cfg.batch_size),
                                                predict_seconds=time.perf_counter()-t)
                atomic_pickle(saved,path)
                print(f'  {sc["family"]}/{sc["feature_level"]}/{sc["label_level"]} slope direction {k}: saved',flush=True)
            saved['complete']=True; saved['prediction_sha256']=array_digest(
                *(saved['results'][a][s] for a in cfg.alphas for s in ['p_val','p_test']),
                *(saved['ot_profiles'][float(a)][s] for a in oc.ot_alphas for s in ['p_val','p_test']),
                *(saved['slope_profiles'][k][s] for k in range(state['n_directions'])
                  for s in ['p_val_plus','p_val_minus','p_test_plus','p_test_minus']),
                saved['slope_coords']['val'],saved['slope_coords']['test'])
            atomic_pickle(saved,path); completed.append(str(path))
        atomic_json(dict(status='complete',dataset_id=str(did),dataset=name,seed=seed,
                         files=completed,protocol_hash=protocol_hash,source_hash=source_hash),directory/'status.json')
        return completed


def parse_list(s,cast=str): return tuple(cast(x.strip()) for x in s.split(',') if x.strip())


def datasets_from_reuse(reuse_proto):
    """Datasets with at least one COMPLETE dataset/seed task in the original cache."""
    found={}
    for f in Path(reuse_proto).glob('dataset_*/seed_*/status.json'):
        try: s=json.loads(f.read_text())
        except Exception: continue
        if s.get('status')=='complete':
            found.setdefault(str(s['dataset_id']),str(s.get('dataset',f'OpenML_{s["dataset_id"]}')))
    key=lambda d: (0,int(d)) if d.isdigit() else (1,d)
    return [(d,found[d]) for d in sorted(found,key=key)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-source',choices=['openml','synthetic'],default='openml')
    p.add_argument('--loader',choices=['project','openml'],default='project')
    p.add_argument('--ids',default='',help='OpenML IDs; empty uses project OPENML_LIST')
    p.add_argument('--synthetic-tasks',type=int,default=3)
    p.add_argument('--seeds',default='2025,2026,2027,2028,2029')
    p.add_argument('--families',default='mixed',help='mixed or all, or comma-separated family names')
    p.add_argument('--feature-levels',default='none,medium,hard'); p.add_argument('--label-levels',default='none,medium,hard')
    p.add_argument('--alpha-grid',default=','.join(map(str,DEFAULT_ALPHAS)))
    p.add_argument('--rt-scope',choices=['all','continuous'],default='all')
    p.add_argument('--model-version',default='v3',choices=['v2','v2.5','v2.6','v3','v3.5'])
    p.add_argument('--device',default='cuda'); p.add_argument('--n-estimators',type=int,default=8)
    for name,default in [('max-samples',4000),('max-train',2000),('max-val',1000),('max-test',1000),
                         ('min-train',80),('min-val',60),('min-test',100),('min-class',10),
                         ('batch-size',1024),('max-encoded-features',500),('synthetic-features',12)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--shift-fraction',type=float,default=.5)
    p.add_argument('--shift-columns',default='',help='Optional comma-separated original numeric column names; do not perturb IDs/counts without scientific justification')
    p.add_argument('--cache-dir',default='data/joint_shift_ot')
    p.add_argument('--task-index',type=int,default=None,help='One dataset/seed task; defaults to SLURM_ARRAY_TASK_ID if present')
    p.add_argument('--list-tasks',action='store_true'); p.add_argument('--ignore-slurm',action='store_true')
    p.add_argument('--fail-fast',action='store_true')
    # NEW options
    p.add_argument('--reuse-cache-dir',default='',help='ORIGINAL joint_shift_benchmark cache (root or protocol_* dir)')
    p.add_argument('--reuse-protocol',default='',help='protocol hash prefix of the original cache, e.g. 3cd008212ee9')
    p.add_argument('--ids-from-reuse',action='store_true',help='schedule only datasets that completed in the original cache')
    p.add_argument('--recompute-alpha',action='store_true',help='ignore the original cache and recompute all 12 alpha profiles')
    p.add_argument('--ot-alphas',default='0.25,0.5,0.75,1.0,1.25')
    p.add_argument('--ot-max-dim',type=int,default=6); p.add_argument('--ot-perm',type=int,default=20)
    p.add_argument('--slope-step',type=float,default=.5)
    args=p.parse_args(argv)
    values={k:getattr(args,k) for k in Config.__dataclass_fields__ if hasattr(args,k)}
    values.update(families=FAMILIES if args.families=='all' else parse_list(args.families),
                  feature_levels=parse_list(args.feature_levels),label_levels=parse_list(args.label_levels),
                  alphas=parse_list(args.alpha_grid,float),shift_columns=parse_list(args.shift_columns))
    cfg=Config(**values).check(); seeds=parse_list(args.seeds,int)
    oc=OTConfig(ot_alphas=parse_list(args.ot_alphas,float),max_dim=args.ot_max_dim,n_perm=args.ot_perm,
                slope_step=args.slope_step).check()
    if not seeds or len(seeds)!=len(set(seeds)): raise ValueError('Seeds must be unique and nonempty')
    reuse_dir=None
    if args.reuse_cache_dir and not args.recompute_alpha:
        reuse_dir=resolve_protocol_dir(args.reuse_cache_dir,args.reuse_protocol)
        print('Reusing 12 alpha profiles from original cache:',reuse_dir,flush=True)
    if cfg.data_source=='synthetic':
        if args.synthetic_tasks<1: raise ValueError('synthetic_tasks must be positive')
        datasets=[(f'synthetic_{i:03d}',f'synthetic_{i:03d}') for i in range(args.synthetic_tasks)]
    elif args.ids_from_reuse:
        if not args.reuse_cache_dir: raise ValueError('--ids-from-reuse needs --reuse-cache-dir')
        datasets=datasets_from_reuse(resolve_protocol_dir(args.reuse_cache_dir,args.reuse_protocol))
        if not datasets: raise ValueError('No completed datasets found in the original cache')
    elif args.ids:
        datasets=[(str(i),f'OpenML_{i}') for i in parse_list(args.ids,int)]
    else:
        module,_=project_package(); table=module.OPENML_LIST
        datasets=[(str(int(r['id'])),str(r.get('Name',f'OpenML_{int(r["id"])}'))) for _,r in table.iterrows()]
    datasets=list(dict.fromkeys(datasets))
    # Prevent two display names from scheduling duplicate OpenML datasets.
    unique={}
    for did,name in datasets: unique.setdefault(did,name)
    datasets=list(unique.items())
    tasks=[(did,name,seed) for did,name in datasets for seed in seeds]
    if args.list_tasks:
        for i,(did,name,seed) in enumerate(tasks): print(f'{i}\t{did}\t{name}\t{seed}')
        print(f'TOTAL_TASKS={len(tasks)}; one task runs {len(scenarios(cfg))} scenarios'); return
    index=args.task_index
    if index is None and not args.ignore_slurm and 'SLURM_ARRAY_TASK_ID' in os.environ:
        index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if index is not None:
        if not 0<=index<len(tasks):
            print(f'task-index {index} is outside [0,{len(tasks)-1}]; nothing to do, exiting cleanly.',flush=True); return
        work=[tasks[index]]
    else: work=tasks
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol=digest(dict(schema=SCHEMA,config=asdict(cfg),ot=asdict(oc),stage1_sha256=code_hash))
    run_dir=Path(args.cache_dir)/('protocol_'+protocol[:12]); run_dir.mkdir(parents=True,exist_ok=True)
    atomic_json(dict(protocol_hash=protocol,config=asdict(cfg),ot=asdict(oc),stage1_sha256=code_hash,
                     reuse_cache=str(reuse_dir) if reuse_dir else None,
                     scenarios=scenarios(cfg),all_tasks=[dict(dataset_id=x,name=y,seed=z) for x,y,z in tasks],
                     note='Failed/skipped datasets must be reported; do not claim 253 datasets when binary/support exclusions occur.'),
                run_dir/'protocol.json')
    print('Cache protocol directory:',run_dir,flush=True)
    failures=0
    for did,name,seed in work:
        directory=run_dir/f'dataset_{did}'/f'seed_{seed}'
        try: run_dataset(did,name,seed,cfg,run_dir,protocol,ot_cfg=oc,reuse_dir=reuse_dir,
                         recompute_alpha=args.recompute_alpha)
        except SkipDataset as exc:
            print(f'SKIP {did}/{seed}: {exc}',flush=True)
            atomic_json(dict(status='skipped',dataset_id=did,dataset=name,seed=seed,reason=str(exc)),directory/'status.json')
        except Exception as exc:
            failures+=1; traceback.print_exc()
            atomic_json(dict(status='failed',dataset_id=did,dataset=name,seed=seed,error=repr(exc),
                             traceback=traceback.format_exc()),directory/'failure.json')
            if args.fail_fast: raise
    print('Finished. Failure count:',failures,'(see coverage/status manifests).',flush=True)
    if failures: raise SystemExit(1)


if __name__=='__main__': main()
