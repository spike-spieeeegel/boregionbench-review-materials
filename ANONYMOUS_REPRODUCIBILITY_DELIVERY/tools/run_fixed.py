"""Paired full fixed-config tasks, explicit imports and isolated caches."""
import argparse,concurrent.futures,json,pathlib,time,traceback
import numpy as np
import pandas as pd
from core import *

def point_meta(p,protocol,seed,ms,rg,method,cfg):return metadata(p,protocol,seed,ms,rg,method,cfg['hgb'],__file__,'fixed_point')
def cqr_meta(p,protocol,seed,ms,rg,nom,cfg):
 c={**cfg['hgb'],'nominal':nom,'quantiles':[(1-nom)/2,1-(1-nom)/2],'upper_seed_offset':7919,'correction':'max(0,legacy_quantile)'}
 return metadata(p,protocol,seed,ms,rg,'CQR_'+str(nom),c,__file__,'cqr')
def import_points(parent,source):
 d,cfg,ns,man=load();saved=pd.read_csv(source/'04_E1_POINT_PREDICTIONS.csv');frozen=pd.read_csv(source/'04_E1_POINT_METRICS.csv')
 assert not saved.duplicated(['held_out_region','split_seed','method','role','row_id']).any()
 grouped={key:g for key,g in saved.groupby(['split_seed','held_out_region','method'])};imports=[]
 sourcehash=sha(source/'04_E1_POINT_PREDICTIONS.csv');maxdiff=0
 for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
  for rg in sorted(d.region.unique()):
   p=parts(d,man['original'],seed,rg,ms)
   for method in cfg['point_models']:
    meta,folder=point_meta(p,'original',seed,ms,rg,method,cfg)
    if cache(meta,folder):continue
    b=grouped[(seed,rg,method)];assert set(b.model_seed)=={ms};arrays={}
    for role in ['calibration','test']:
     x=b[b.role==role].set_index('row_id').loc[p[role].row_id]
     assert np.allclose(x.truth,p[role].bo_rb_stb,atol=1e-12,rtol=0)
     arrays[role+'_prediction']=x.prediction.to_numpy()
    mae=np.abs(arrays['test_prediction']-p['test'].bo_rb_stb.to_numpy()).mean()
    q=frozen[(frozen.split_seed==seed)&(frozen.held_out_region==rg)&(frozen.method==method)]
    assert len(q)==1;delta=abs(mae-q.iloc[0].mae);assert delta<1e-12;maxdiff=max(maxdiff,delta)
    save(meta,folder,arrays,'frozen_original_verified',0,extra={'source_csv_sha256':sourcehash,'frozen_mae':float(q.iloc[0].mae),'mae_difference':delta,'historical_environment':'Original saved run; not claimed fitted under EXEC03 environment'})
    imports.append(folder.relative_to(R).as_posix())
 dump(R/'records/FROZEN_POINT_IMPORT.json',{'count':len(imports),'max_mae_difference':maxdiff,'source_sha256':sourcehash,'source_code_sha256':sha(R/'inputs/frozen_paper04.py'),'tasks':imports})

def propagate_points(parent):
 d,cfg,ns,man=load();records=[]
 for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
  for rg in sorted(d.region.unique()):
   old=parts(d,man['original'],seed,rg,ms);p=parts(d,man['purged_exact_v1'],seed,rg,ms)
   same=all(list(old[r].row_id)==list(p[r].row_id) for r in p)
   for method in METHODS:
    meta,folder=point_meta(p,'purged_exact_v1',seed,ms,rg,method,cfg)
    if cache(meta,folder):continue
    origin=None;extra={};arrays=None
    if same:
     om,of=point_meta(old,'original',seed,ms,rg,method,cfg)
     if cache(om,of):
      with np.load(of/'predictions.npz') as a:arrays={k:a[k] for k in a.files}
      origin='identical_roles_reuse_original';extra={'parent_prediction_sha256':sha(of/'predictions.npz')}
    elif seed==cfg['split_seeds'][0] and method in ['Direct HGB','Standing residual HGB'] and parent:
     pf=parent/'runs/purged_exact_v1'/safe(rg)/safe(method)
     if (pf/'record.json').exists():
      rec=json.loads((pf/'record.json').read_text());assert rec['roles']=={r:list(x.row_id) for r,x in p.items()}
      assert rec['config']==cfg['hgb'] and rec['prediction_sha256']==sha(pf/'predictions.csv')
      pp=pd.read_csv(pf/'predictions.csv');arrays={}
      for role in ['calibration','test']:
       x=pp[pp.role==role].set_index('row_id').loc[p[role].row_id]
       assert np.allclose(x.truth,p[role].bo_rb_stb,atol=1e-12,rtol=0)
       arrays[role+'_prediction']=x.prediction.to_numpy()
      origin='EXEC02_purged_verified';extra={'source_prediction_sha256':sha(pf/'predictions.csv'),'source_record_sha256':sha(pf/'record.json')}
    if origin:
     save(meta,folder,arrays,origin,0,extra=extra);records.append({'origin':origin,'task':folder.relative_to(R).as_posix()})
 dump(R/'records/PURGED_POINT_REUSE.json',records)

def import_cqr(source):
 d,cfg,ns,man=load();saved=pd.read_csv(source/'04_E3_CQR_PREDICTIONS.csv');metrics=pd.read_csv(source/'04_E3_CQR_METRICS.csv')
 assert not saved.duplicated(['split_seed','held_out_region','nominal','row_id']).any()
 group={key:b for key,b in saved.groupby(['split_seed','held_out_region','nominal'])};hh=sha(source/'04_E3_CQR_PREDICTIONS.csv');count=0
 for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
  for rg in sorted(d.region.unique()):
   p=parts(d,man['original'],seed,rg,ms)
   for nom in cfg['nominal_levels']:
    meta,folder=cqr_meta(p,'original',seed,ms,rg,nom,cfg)
    if cache(meta,folder):continue
    b=group[(seed,rg,nom)].set_index('row_id').loc[p['test'].row_id];assert set(b.model_seed)=={ms}
    assert np.allclose(b.truth,p['test'].bo_rb_stb,rtol=0,atol=1e-12)
    ref=metrics[(metrics.split_seed==seed)&(metrics.held_out_region==rg)&np.isclose(metrics.nominal,nom)];assert len(ref)==1
    cov=((b.lower<=b.truth)&(b.truth<=b.upper)).mean();width=(b.upper-b.lower).mean();score=(b.upper-b.lower+2/(1-nom)*(np.maximum(b.lower-b.truth,0)+np.maximum(b.truth-b.upper,0))).mean()
    assert max(abs(cov-ref.iloc[0].coverage),abs(width-ref.iloc[0].mean_width),abs(score-ref.iloc[0].interval_score))<1e-12
    a={k:b[k].to_numpy() for k in ['lower','upper','raw_lower','raw_upper']};a['correction']=np.array(b.conformal_q.iloc[0])
    assert b.conformal_q.nunique()==1
    save(meta,folder,a,'frozen_original_CQR_verified',0,extra={'source_csv_sha256':hh,'calibration_raw_predictions_available':False,'historical_limitation':'Original saved file has test raw endpoints and correction, not calibration raw endpoints'})
    count+=1
 dump(R/'records/FROZEN_CQR_IMPORT.json',{'count':count,'source_sha256':hh,'all_frozen_metrics_tolerance':1e-12})
 for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
  for rg in sorted(d.region.unique()):
   old=parts(d,man['original'],seed,rg,ms);p=parts(d,man['purged_exact_v1'],seed,rg,ms)
   if not all(list(old[r].row_id)==list(p[r].row_id) for r in p):continue
   for nom in cfg['nominal_levels']:
    meta,folder=cqr_meta(p,'purged_exact_v1',seed,ms,rg,nom,cfg)
    if cache(meta,folder):continue
    om,of=cqr_meta(old,'original',seed,ms,rg,nom,cfg);assert cache(om,of)
    with np.load(of/'predictions.npz') as a:arr={k:a[k] for k in a.files}
    save(meta,folder,arr,'identical_roles_reuse_original_CQR',0,extra={'parent_prediction_sha256':sha(of/'predictions.npz'),'calibration_raw_predictions_available':False})

def main():
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['point','cqr'],required=True);a.add_argument('--workers',type=int,default=2);a.add_argument('--parent-exec02',type=pathlib.Path);a.add_argument('--frozen-results',type=pathlib.Path);a.add_argument('--max-new-fits',type=int,required=True);x=a.parse_args()
 d,cfg,ns,man=load();jobs=[];start=time.time()
 if x.phase=='point':
  if x.frozen_results:import_points(x.parent_exec02,x.frozen_results)
  # New original VB tasks must finish before identical-role propagation.
  for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
   for rg in sorted(d.region.unique()):
    for method in METHODS:
     p=parts(d,man['original'],seed,rg,ms);meta,folder=point_meta(p,'original',seed,ms,rg,method,cfg)
     if not cache(meta,folder):jobs.append(('original',seed,ms,rg,method,__file__))
  stage=[jobs]
 else:
  if x.frozen_results:import_cqr(x.frozen_results)
  for protocol in ['original','purged_exact_v1']:
   for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
    for rg in sorted(d.region.unique()):
     p=parts(d,man[protocol],seed,rg,ms)
     for nom in cfg['nominal_levels']:
      meta,folder=cqr_meta(p,protocol,seed,ms,rg,nom,cfg)
      if not cache(meta,folder):jobs.append((protocol,seed,ms,rg,nom,__file__))
  stage=[jobs]
 actual=0;results=[];failures=[]
 for stageno in range(2 if x.phase=='point' else 1):
  if stageno==1:
   propagate_points(x.parent_exec02);jobs=[]
   for seed,ms in zip(cfg['split_seeds'],cfg['model_seeds']):
    for rg in sorted(d.region.unique()):
     p=parts(d,man['purged_exact_v1'],seed,rg,ms)
     for method in METHODS:
      meta,folder=point_meta(p,'purged_exact_v1',seed,ms,rg,method,cfg)
      if not cache(meta,folder):jobs.append(('purged_exact_v1',seed,ms,rg,method,__file__))
  required=len(jobs)*(1 if x.phase=='point' else 2)
  if actual+required>x.max_new_fits:raise RuntimeError('Predeclared fit budget exceeded')
  print('STAGE',x.phase,stageno,'tasks',len(jobs),'fits',required,flush=True)
  worker=point_worker if x.phase=='point' else cqr_worker
  with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:
   fs={pool.submit(worker,j):j for j in jobs}
   for f in concurrent.futures.as_completed(fs):
    try:r=f.result();actual+=r['fits'];results.append(r)
    except Exception as e:failures.append({'job':list(fs[f]),'error':repr(e),'trace':traceback.format_exc()})
    if (len(results)+len(failures))%20==0:print('PROGRESS',x.phase,'completed',len(results),'new_fits',actual,'failures',len(failures),flush=True)
  dump(R/'records'/('RUN_'+x.phase+'.json'),{'actual_new_fits':actual,'results':results,'failures':failures,'elapsed_seconds':time.time()-start,'environment':environment(),'driver_sha256':sha(__file__)})
  if failures:raise RuntimeError('Some tasks failed; see run record')
 print('COMPLETE',x.phase,'new_fits',actual,flush=True)
if __name__=='__main__':main()
