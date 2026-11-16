#!/usr/bin/env python3
"""Stage 1: original mean-shift profiles PLUS learned class-conditional input maps.

Based on the user's attached stage1_save_joint_shift_probs.py. Simulator, source
preprocessing, target-prior sampling and the original alpha profiles are preserved.
The method itself cannot see the corruption family/strength/affected-column mask.

New: one affine map and optional small RBF-residual map, fitted ONLY to labeled
adaptation rows (a fixed split of the former validation pool). The RT calibration
rows are disjoint. No test label, clean target value or source-target pairing is
used to fit a map. All eligible source-continuous columns are available, not the
simulator's hidden subset. Identity on categorical/discrete columns and outside a
source-only PCA subspace (at most --alignment-max-dim=32).

One source-context TabPFN fit per dataset/seed. Fresh inference IS needed for new
profiles; no model-weight updates or target-label context augmentation. Existing
raw/mean-shift probabilities can be reused via --reuse-cache-dir after strict
source/target hashes, version metadata and a prediction-probe check. A changed
OpenML order fails instead of silently matching by labels. No old files overwritten.

Default adds affine and nonlinear maps, at strengths .5,1. Use --maps affine for
an affine-only pilot. Every corruption scenario receives the same map procedure;
--families controls the simulator, never the correction chosen for that scenario.
Stage 2 needs the companion stage2_eval_alignment_rt.py (no import dependency).
Only load trusted pickle files. No claim of an identifiable inverse, new theory,
guaranteed improvement, or actual TabPFN results from software-only tests.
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

SCHEMA = 'conditional_alignment_probability_benchmark_v1'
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


@dataclass
class AlignmentConfig:
    """All settings are fixed before reading performance results."""
    maps: tuple = ('affine', 'nonlinear')
    strengths: tuple = (.5, 1.)
    adaptation_fraction: float = .5
    min_class: int = 4
    max_dim: int = 32
    affine_steps: int = 300
    nonlinear_steps: int = 200
    learning_rate: float = .025
    affine_ridge: float = .05
    displacement_ridge: float = .02
    nonlinear_ridge: float = .05
    n_basis: int = 16
    rff_features: int = 256
    per_class_cap: int = 512
    threads: int = 2
    seed: int = 7301

    def check(self):
        if not self.maps or set(self.maps)-{'affine', 'nonlinear'}:
            raise ValueError('maps must be affine, nonlinear, or affine,nonlinear')
        if len(set(self.maps)) != len(self.maps): raise ValueError('Duplicate maps')
        if not self.strengths or len(set(self.strengths)) != len(self.strengths) or any(not 0<a<=1 for a in self.strengths):
            raise ValueError('alignment strengths must be unique and in (0,1]')
        if not 0<self.adaptation_fraction<1: raise ValueError('Bad adaptation fraction')
        if min(self.min_class,self.max_dim,self.affine_steps,self.nonlinear_steps,self.n_basis,self.rff_features,self.per_class_cap,self.threads)<1:
            raise ValueError('Positive alignment dimensions/steps required')
        if self.min_class<2 or self.per_class_cap<self.min_class: raise ValueError('Need >=2 rows per class')
        if min(self.affine_ridge,self.displacement_ridge,self.nonlinear_ridge)<0 or not 0<self.learning_rate<=.2:
            raise ValueError('Invalid regularization/learning rate')
        return self


def split_adaptation(y, cfg, seed):
    """Uses only the labeled validation pool. Final test is never passed here."""
    ids=np.arange(len(y))
    a,c=train_test_split(ids,train_size=cfg.adaptation_fraction,stratify=y,random_state=seed)
    a,c=np.sort(a),np.sort(c)
    if min(np.bincount(np.asarray(y)[c],minlength=2))<2:
        raise SkipDataset('Insufficient independent RT calibration labels after adaptation split')
    assert not np.intersect1d(a,c).size
    return a,c


def _map_basis(u, centers, width):
    dist=((u[:,None,:]-centers[None,:,:])**2).sum(2)
    return np.exp(-.5*dist/width**2)


def apply_alignment(X, state, strength=1., nonlinear=False):
    """Prediction-only: takes no labels, domain name, corruption parameters or row pairs."""
    X=np.asarray(X,np.float32)
    if not 0<=strength<=1: raise ValueError('Strength outside [0,1]')
    if strength==0 or state.get('identity',False): return X.copy()
    ix=np.asarray(state['columns'],int)
    z=(X[:,ix].astype(float)-state['mean'])/state['sd']
    u=z@state['projection']
    moved=u@state['A'].T+state['b']
    if nonlinear:
        if state.get('C') is None: return apply_alignment(X,state,strength,False)
        phi=_map_basis(u,state['centers'],state['width'])-state['basis_mean']
        moved+=phi@state['C']
    # Identity in the orthogonal complement; no target labels needed at prediction.
    out=X.copy()
    out[:,ix]=(state['mean']+state['sd']*(z+strength*(moved-u)@state['projection'].T)).astype(np.float32)
    if not np.isfinite(out).all(): raise FloatingPointError('Nonfinite aligned features')
    return out


def fit_alignment(X_source,y_source,X_adapt,y_adapt,continuous,cfg):
    """One shared target->source map, fit with equal class weights.

    No clean target X, paired latent rows, test X/Y, corruption family, true shift,
    true target prior or corrupted-column mask is accepted. All source-eligible
    continuous columns are considered, not just the simulator's changed columns.
    Affine objective: conditional mean + Ledoit-Wolf covariance discrepancies.
    Nonlinear objective: conditional finite-RFF MMD + moment/displacement penalties.
    This is an estimated alignment, NOT an identifiable inverse in general.
    """
    cfg.check()
    from sklearn.covariance import LedoitWolf
    from sklearn.cluster import MiniBatchKMeans
    import torch
    from threadpoolctl import threadpool_limits
    xs=np.asarray(X_source,float); xa=np.asarray(X_adapt,float)
    ys=np.asarray(y_source,int); ya=np.asarray(y_adapt,int)
    if xs.ndim!=2 or xa.ndim!=2 or xs.shape[1]!=xa.shape[1] or len(ys)!=len(xs) or len(ya)!=len(xa):
        raise ValueError('Alignment features and outcomes do not align')
    if not np.isfinite(xs).all() or not np.isfinite(xa).all(): raise ValueError('Alignment needs finite source-encoded features')
    if not np.isin(ys,[0,1]).all() or not np.isin(ya,[0,1]).all(): raise ValueError('Binary alignment only')
    cs=np.bincount(ys,minlength=2); ct=np.bincount(ya,minlength=2)
    ix=np.array([int(j) for j in continuous if xs[:,int(j)].std()>1e-6],int)
    if len(set(ix.tolist()))!=len(ix) or (len(ix) and (ix.min()<0 or ix.max()>=xs.shape[1])):
        raise ValueError('Invalid continuous column list')
    if len(ix)==0 or min(cs.min(),ct.min())<cfg.min_class:
        return dict(identity=True, reason='insufficient continuous/class support',
                    source_class_counts=cs.tolist(),adapt_class_counts=ct.tolist())
    rng=np.random.default_rng(cfg.seed)
    mean=xs[:,ix].mean(0); sd=np.maximum(xs[:,ix].std(0),1e-6)
    zs=(xs[:,ix]-mean)/sd; za=(xa[:,ix]-mean)/sd
    rank=min(cfg.max_dim,len(ix),int(ct.min())-1,len(xs)-1)
    if rank<len(ix):
        # SOURCE-only PCA; no knowledge of which columns were shifted.
        from sklearn.decomposition import PCA
        with threadpool_limits(limits=cfg.threads):
            projection=PCA(n_components=rank,svd_solver='randomized',random_state=cfg.seed).fit(zs).components_.T
    else: projection=np.eye(len(ix))
    us,ua=zs@projection,za@projection
    used_s=[]; used_t=[]
    for y in [0,1]:
        si=np.flatnonzero(ys==y); ti=np.flatnonzero(ya==y)
        used_s.append(rng.permutation(si)[:cfg.per_class_cap])
        used_t.append(rng.permutation(ti)[:cfg.per_class_cap])
    dtype=torch.float64; tensor=lambda z:torch.as_tensor(z,dtype=dtype,device='cpu')
    sm=[tensor(us[j].mean(0)) for j in used_s]; tm=[tensor(ua[j].mean(0)) for j in used_t]
    sc=[]; tc=[]; shrink=[]
    for si,ti in zip(used_s,used_t):
        lws=LedoitWolf().fit(us[si]); lwt=LedoitWolf().fit(ua[ti])
        sc.append(tensor(lws.covariance_)); tc.append(tensor(lwt.covariance_))
        shrink.append(dict(source=float(lws.shrinkage_),target=float(lwt.shrinkage_)))
    eye=torch.eye(rank,dtype=dtype)
    A=eye.clone().requires_grad_(); b=torch.zeros(rank,dtype=dtype,requires_grad=True)
    pooled_t=tensor(np.concatenate([ua[j] for j in used_t]))
    counts=[len(j) for j in used_t]
    def affine_loss():
        loss=torch.zeros((),dtype=dtype)
        for y in [0,1]:
            loss=loss+.5*((A@tm[y]+b-sm[y]).square().mean()
                +(A@tc[y]@A.T-sc[y]).square().mean())
        displacement=pooled_t@A.T+b-pooled_t
        return (loss+cfg.affine_ridge*((A-eye).square().sum()/rank+b.square().mean())
                    +cfg.displacement_ridge*displacement.square().mean())
    old_threads=torch.get_num_threads(); torch.set_num_threads(cfg.threads)
    try:
        with threadpool_limits(limits=cfg.threads):
            optimizer=torch.optim.Adam([A,b],lr=cfg.learning_rate)
            initial=float(affine_loss().detach()); best=initial; bestA=A.detach().clone(); bestb=b.detach().clone()
            for _ in range(cfg.affine_steps):
                optimizer.zero_grad(); loss=affine_loss()
                if not torch.isfinite(loss): raise FloatingPointError('Affine alignment objective became nonfinite')
                loss.backward(); torch.nn.utils.clip_grad_norm_([A,b],10.); optimizer.step()
                with torch.no_grad():
                    U,s,Vh=torch.linalg.svd(A,full_matrices=False)
                    A.copy_((U*s.clamp(.25,4.))@Vh); b.clamp_(-3,3)
                    value=float(affine_loss())
                    # The interpolation profiles also must have nonsingular linear parts.
                    stable=all(float(torch.linalg.svdvals((1-a)*eye+a*A).min())>=.2 for a in cfg.strengths)
                    if stable and value<best:
                        best=value; bestA=A.detach().clone(); bestb=b.detach().clone()
            A=bestA; b=bestb
            state=dict(identity=False, columns=ix, mean=mean, sd=sd, projection=projection,
                A=A.numpy(),b=b.numpy(),C=None,source_class_counts=cs.tolist(),adapt_class_counts=ct.tolist(),
                diagnostics=dict(rank=rank,n_continuous=len(ix),covariance_shrinkage=shrink,
                    affine_initial_objective=initial,affine_final_objective=best,
                    affine_singular_values=torch.linalg.svdvals(A).numpy().tolist(),
                    affine_rms_displacement=float(((pooled_t@A.T+b-pooled_t).square().mean()).sqrt()),
                    objective_selection='training objective only; not validation prediction selection'))
            if 'nonlinear' not in cfg.maps: return state
            pool=np.concatenate([us[j] for j in used_s]+[ua[j] for j in used_t])
            nb=min(cfg.n_basis,len(pool))
            km=MiniBatchKMeans(n_clusters=nb,random_state=cfg.seed,n_init=3,batch_size=min(256,len(pool)))
            centers=km.fit(pool).cluster_centers_
            sample=pool[rng.permutation(len(pool))[:min(len(pool),256)]]
            dd=np.sqrt(((sample[:,None,:]-sample[None,:,:])**2).sum(2))
            positive=dd[np.triu_indices(len(sample),1)]
            width=max(float(np.median(positive[positive>1e-8])) if (positive>1e-8).any() else 1.,.5)
            # The matching kernel is a fixed multi-bandwidth Gaussian approximation.
            R=cfg.rff_features
            widths=np.array([.5,1.,2.])*width
            W=rng.normal(size=(rank,R))/rng.choice(widths,R)[None,:]
            phase=rng.uniform(0,2*np.pi,R)
            Wt,phase_t=tensor(W),tensor(phase)
            def rff(u): return math.sqrt(2./R)*torch.cos(u@Wt+phase_t)
            target_u=[tensor(ua[j]) for j in used_t]
            source_u=[tensor(us[j]) for j in used_s]
            source_rff=[rff(v).mean(0) for v in source_u]
            basis_mean=_map_basis(ua,centers,width).mean(0)
            phis=[tensor(_map_basis(ua[j],centers,width)-basis_mean) for j in used_t]
            affine_u=[u@A.T+b for u in target_u]
            C=torch.zeros((nb,rank),dtype=dtype,requires_grad=True)
            def nonlinear_loss():
                val=torch.zeros((),dtype=dtype)
                for y in [0,1]:
                    z=affine_u[y]+phis[y]@C
                    val=val+.5*((rff(z).mean(0)-source_rff[y]).square().sum()
                        +.1*(z.mean(0)-source_u[y].mean(0)).square().mean()
                        +cfg.displacement_ridge*(phis[y]@C).square().mean())
                return val+cfg.nonlinear_ridge*C.square().sum()/rank
            opt=torch.optim.Adam([C],lr=cfg.learning_rate)
            ninitial=float(nonlinear_loss().detach()); nbest=ninitial; bestC=C.detach().clone()
            # RBF derivative norm <= exp(-1/2)/width. This conservative bound
            # prevents a learned residual from folding an interpolation map.
            margin=min(float(torch.linalg.svdvals((1-a)*eye+a*A).min())/a for a in cfg.strengths)
            lipschitz_budget=.45*margin
            for _ in range(cfg.nonlinear_steps):
                opt.zero_grad(); loss=nonlinear_loss()
                if not torch.isfinite(loss): raise FloatingPointError('Nonlinear objective became nonfinite')
                loss.backward(); torch.nn.utils.clip_grad_norm_([C],10.); opt.step()
                with torch.no_grad():
                    bound=math.exp(-.5)/width*torch.linalg.vector_norm(C,dim=1).sum()
                    if float(bound)>lipschitz_budget: C.mul_(lipschitz_budget/float(bound))
                    v=float(nonlinear_loss())
                    if v<nbest: nbest=v; bestC=C.detach().clone()
            state.update(C=bestC.numpy(),centers=centers,width=width,basis_mean=basis_mean)
            state['diagnostics'].update(nonlinear_initial_objective=ninitial,nonlinear_final_objective=nbest,
                n_basis=nb,rff_features=R,nonlinear_lipschitz_bound=float(math.exp(-.5)/width*np.linalg.norm(state['C'],axis=1).sum()),
                nonlinear_lipschitz_budget=lipschitz_budget,
                matching_objective='class-balanced finite random Fourier feature approximation to MMD')
            return state
    finally:
        torch.set_num_threads(old_threads)


def map_displacement(X, transformed, state):
    if state.get('identity',False): return dict(rms_source_sd=0.,max_abs_source_sd=0.)
    cols=state['columns']; delta=(np.asarray(transformed)[:,cols]-np.asarray(X)[:,cols])/state['sd']
    return dict(rms_source_sd=float(np.sqrt(np.mean(delta**2))),max_abs_source_sd=float(np.abs(delta).max()))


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


def run_dataset(did,name,seed,cfg,run_dir,protocol_hash,*,factory=model_factory,data=None,alignment_cfg=None,reuse_dir=None):
    ac=(alignment_cfg or AlignmentConfig()).check()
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
            reuse=None
            if saved is None and reuse_dir is not None:
                rp=Path(reuse_dir)/f'dataset_{did}'/f'seed_{seed}'/path.name
                if rp.exists():
                    with rp.open('rb') as f: reuse=pickle.load(f)
                    if reuse.get('schema')!='joint_shift_probability_benchmark_v1' or not reuse.get('complete'):
                        raise RuntimeError('Reuse cache must be a complete ORIGINAL stage-1 cache')
                    if reuse.get('source_hash')!=source_hash or reuse.get('case_hash')!=case_hash:
                        raise RuntimeError('Reuse data hashes differ; data order/context/preprocessing or scenario changed')
                    if list(map(float,reuse['alpha_grid']))!=list(cfg.alphas):
                        raise RuntimeError('Reuse alpha grid differs')
                    if not np.array_equal(reuse['y_val'],y[sv]) or not np.array_equal(reuse['row_ids_test'],st):
                        raise RuntimeError('Reuse row integrity check failed')
                    print('Reusing verified raw/mean-shift cache:',rp,flush=True)
            if model is None:
                model,model_meta=factory(cfg,seed)
                t=time.perf_counter(); model.fit(Xs,y[si]); fit_seconds=time.perf_counter()-t
                if not np.array_equal(model.classes_,[0,1]): raise ValueError('Expected model classes [0,1]')
                print(f'Fitted {model_meta["predictor"]}, version={model_meta.get("requested_version")}; '
                      f'fit wall time={fit_seconds:.3f}s',flush=True)
            if reuse is not None:
                for field in ('predictor','requested_version','package_version','torch_version','n_estimators'):
                    if reuse['model'].get(field)!=model_meta.get(field):
                        raise RuntimeError(f'Reuse model metadata mismatch: {field}')
            reference=reuse if reuse is not None else saved
            if not probe_verified and reference is not None and 0. in reference.get('results',{}):
                count=min(cfg.batch_size,len(av))
                probe=probability(model,av[:count],cfg.batch_size)
                expected=reference['results'][0.]['p_val'][:count]
                if not np.allclose(probe,expected,atol=1e-5,rtol=1e-5):
                    raise RuntimeError('Recreated TabPFN disagrees with cached alpha-zero probe; refusing mixed predictors')
                probe_verified=True
            if saved is None:
                saved=dict(schema=SCHEMA,protocol_hash=protocol_hash,source_hash=source_hash,case_hash=case_hash,
                           dataset_id=str(did),dataset=name,seed=seed,scenario=sc,config=asdict(cfg),
                           origin=origin,model=model_meta,complete=False,results={},alpha_grid=list(cfg.alphas),
                           y_val=y[sv].copy(),y_test=y[st].copy(),row_ids_source=si,row_ids_val=sv,row_ids_test=st,
                           train_pos_rate=ps,class_names=classes,requested_target_positive_rate=priors[sc['label_level']],
                           shift_dir=shift,feature_plan=plan.metadata(),preprocessing=enc.metadata(),
                           n_source=len(si),n_val=nv,n_test=nt,distribution=distributions(y[sv],y[st],ps),
                           source_fit_seconds=fit_seconds,source_fit_shared_across_scenarios=True,
                           notes='Independent positional row pools; no replacement. Seed the model once. '
                                 'Stage2 must not receive true feature transformation or target prior as an oracle input. '
                                 'Generated shifts use continuous columns only; RT translation scope is recorded separately.')
            elif saved['model']!=model_meta:
                raise RuntimeError('Model metadata changed on resume; refusing mixed-version cache')
            if reuse is not None:
                saved['results']={a:reuse['results'][a] for a in cfg.alphas}
                saved['reused_original_protocol']=reuse['protocol_hash']
            if 'alignment' not in saved:
                ai,ci=split_adaptation(y[sv],ac,seed+319)
                saved['adapt_indices']=ai; saved['cal_indices']=ci
                saved['alignment_config']=asdict(ac); saved['map_profiles']={}
                print(f'Fitting input maps with {len(ai)} adaptation labels; {len(ci)} separate RT labels.',flush=True)
                fit_start=time.perf_counter()
                # IMPORTANT: enc.continuous, not plan.cols; no simulator information enters.
                state=fit_alignment(Xs,y[si],av[ai],y[sv][ai],enc.continuous,ac)
                saved['alignment']=state; saved['alignment_fit_seconds']=time.perf_counter()-fit_start
                saved['alignment_fit_row_ids']=sv[ai].copy()
                saved['alignment_calibration_row_ids']=sv[ci].copy()
                atomic_pickle(saved,path)
            else:
                if saved.get('alignment_config')!=asdict(ac): raise RuntimeError('Alignment resume mismatch')
            for alpha in cfg.alphas:
                if alpha in saved['results']: continue
                t=time.perf_counter()
                pv=probability(model,(av-alpha*shift).astype(np.float32),cfg.batch_size)
                pt=probability(model,(at-alpha*shift).astype(np.float32),cfg.batch_size)
                saved['results'][alpha]=dict(p_val=pv,p_test=pt,predict_seconds=time.perf_counter()-t)
                atomic_pickle(saved,path)
                print(f'  {sc["family"]}/{sc["feature_level"]}/{sc["label_level"]} alpha={alpha:g}: saved',flush=True)
            state=saved['alignment']; ci=saved['cal_indices']
            for family in ac.maps:
                for strength in ac.strengths:
                    key=f'{family}:{strength:g}'
                    if key in saved['map_profiles']: continue
                    start=time.perf_counter()
                    cv=apply_alignment(av[ci],state,strength,nonlinear=family=='nonlinear')
                    ct=apply_alignment(at,state,strength,nonlinear=family=='nonlinear')
                    if state.get('identity',False):
                        pv=saved['results'][0.]['p_val'][ci].copy(); pt=saved['results'][0.]['p_test'].copy()
                    else:
                        pv=probability(model,cv,cfg.batch_size); pt=probability(model,ct,cfg.batch_size)
                    saved['map_profiles'][key]=dict(family=family,strength=strength,p_val=pv,p_test=pt,
                        predict_seconds=time.perf_counter()-start,
                        calibration_displacement=map_displacement(av[ci],cv,state),
                        test_displacement=map_displacement(at,ct,state))
                    atomic_pickle(saved,path)
                    print(f'  learned {key}: saved (labels used only for map fitting, not inference)',flush=True)
            saved['complete']=True; saved['prediction_sha256']=array_digest(
                *(saved['results'][a][s] for a in cfg.alphas for s in ['p_val','p_test']),
                *(saved['map_profiles'][k][s] for k in sorted(saved['map_profiles']) for s in ['p_val','p_test']))
            saved['notes'] += (' New maps fitted only on adapt_indices. Original RT baseline may use full y_val; '
                               'enriched RT uses cal_indices only. Report both total-label and calibration-matched baselines.')
            atomic_json(dict(dataset=name,seed=seed,scenario=sc,n_adapt=len(saved['adapt_indices']),
                 n_calibration=len(ci),identity=state.get('identity'),diagnostics=state.get('diagnostics',{}),
                 maps=list(saved['map_profiles']),method_has_access_to_simulator=False),path.with_suffix('.alignment.json'))
            atomic_pickle(saved,path); completed.append(str(path))
        atomic_json(dict(status='complete',dataset_id=str(did),dataset=name,seed=seed,
                         files=completed,protocol_hash=protocol_hash,source_hash=source_hash),directory/'status.json')
        return completed


def parse_list(s,cast=str): return tuple(cast(x.strip()) for x in s.split(',') if x.strip())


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
    p.add_argument('--cache-dir',default='data/joint_alignment_benchmark')
    p.add_argument('--task-index',type=int,default=None,help='One dataset/seed task; defaults to SLURM_ARRAY_TASK_ID if present')
    p.add_argument('--list-tasks',action='store_true'); p.add_argument('--ignore-slurm',action='store_true')
    p.add_argument('--fail-fast',action='store_true')
    p.add_argument('--maps',default='affine,nonlinear',help='learned correction families, independent of --families corruption labels')
    p.add_argument('--map-strengths',default='0.5,1.0')
    p.add_argument('--adaptation-fraction',type=float,default=.5)
    p.add_argument('--alignment-max-dim',type=int,default=32)
    p.add_argument('--affine-steps',type=int,default=300); p.add_argument('--nonlinear-steps',type=int,default=200)
    p.add_argument('--alignment-threads',type=int,default=2)
    p.add_argument('--reuse-cache-dir',default='',help='one original protocol directory, or root with --reuse-protocol')
    p.add_argument('--reuse-protocol',default='')
    args=p.parse_args(argv)
    ac=AlignmentConfig(maps=parse_list(args.maps),strengths=parse_list(args.map_strengths,float),
        adaptation_fraction=args.adaptation_fraction,max_dim=args.alignment_max_dim,
        affine_steps=args.affine_steps,nonlinear_steps=args.nonlinear_steps,threads=args.alignment_threads).check()
    reuse_dir=None
    if args.reuse_cache_dir:
        rd=Path(args.reuse_cache_dir)
        candidates=([rd] if (rd/'protocol.json').exists() else sorted(rd.glob('protocol_*')))
        if args.reuse_protocol:
            candidates=[q for q in candidates if json.loads((q/'protocol.json').read_text())['protocol_hash'].startswith(args.reuse_protocol)]
        if len(candidates)!=1: raise ValueError('Choose exactly one original protocol with --reuse-protocol')
        reuse_dir=candidates[0]

    values={k:getattr(args,k) for k in Config.__dataclass_fields__ if hasattr(args,k)}
    values.update(families=FAMILIES if args.families=='all' else parse_list(args.families),
                  feature_levels=parse_list(args.feature_levels),label_levels=parse_list(args.label_levels),
                  alphas=parse_list(args.alpha_grid,float),shift_columns=parse_list(args.shift_columns))
    cfg=Config(**values).check(); seeds=parse_list(args.seeds,int)
    if not seeds or len(seeds)!=len(set(seeds)): raise ValueError('Seeds must be unique and nonempty')
    if cfg.data_source=='synthetic':
        if args.synthetic_tasks<1: raise ValueError('synthetic_tasks must be positive')
        datasets=[(f'synthetic_{i:03d}',f'synthetic_{i:03d}') for i in range(args.synthetic_tasks)]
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
        if not 0<=index<len(tasks): raise ValueError(f'task-index must be in [0,{len(tasks)-1}]')
        work=[tasks[index]]
    else: work=tasks
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol=digest(dict(schema=SCHEMA,config=asdict(cfg),alignment=asdict(ac),stage1_sha256=code_hash))
    run_dir=Path(args.cache_dir)/('protocol_'+protocol[:12]); run_dir.mkdir(parents=True,exist_ok=True)
    atomic_json(dict(protocol_hash=protocol,config=asdict(cfg),alignment=asdict(ac),stage1_sha256=code_hash,
                     scenarios=scenarios(cfg),all_tasks=[dict(dataset_id=x,name=y,seed=z) for x,y,z in tasks],
                     note='Failed/skipped datasets must be reported; do not claim 253 datasets when binary/support exclusions occur.'),
                run_dir/'protocol.json')
    print('Cache protocol directory:',run_dir,flush=True)
    failures=0
    for did,name,seed in work:
        directory=run_dir/f'dataset_{did}'/f'seed_{seed}'
        try: run_dataset(did,name,seed,cfg,run_dir,protocol,alignment_cfg=ac,reuse_dir=reuse_dir)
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
