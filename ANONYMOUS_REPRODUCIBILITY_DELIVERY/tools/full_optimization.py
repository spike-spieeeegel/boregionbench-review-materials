"""Registered equal-candidate source-only selection on all 160 purged tasks."""
import argparse,concurrent.futures,functools,time,traceback
from sklearn.model_selection import GroupKFold
from core import *
from optbase import train,MODELS
SPACE={
 'HGB':[dict(max_iter=n,learning_rate=lr,max_leaf_nodes=leaf,l2_regularization=l2) for n,lr,leaf,l2 in [(120,.045,11,.12),(240,.045,15,.12),(240,.03,7,1),(400,.03,31,1),(240,.08,15,0),(400,.08,31,3)]],
 'CatBoost':[dict(iterations=n,depth=dep,learning_rate=lr,l2_leaf_reg=l2) for n,dep,lr,l2 in [(120,4,.05,3),(240,6,.05,3),(400,4,.03,10),(400,8,.03,3),(240,6,.1,1),(400,8,.1,10)]],
 'XGBoost':[dict(n_estimators=n,max_depth=dep,learning_rate=lr,reg_lambda=l2,min_child_weight=m) for n,dep,lr,l2,m in [(120,3,.05,1,1),(240,5,.05,1,1),(240,2,.03,3,3),(400,7,.03,3,3),(240,5,.1,0,1),(400,7,.1,10,3)]],
}
for method in ['Random Forest','Extra Trees']:
 SPACE[method]=[dict(n_estimators=n,min_samples_leaf=leaf,max_features=f,max_depth=depth) for n,leaf,f,depth in [(120,2,1.,None),(240,1,1.,None),(240,4,.7,8),(400,2,.7,None),(240,1,1.,16),(400,1,.7,None)]]

@functools.lru_cache(maxsize=1)
def identity():
 return {'data':sha(R/'inputs/data.csv'),'manifest':sha(R/'inputs/purged_manifest.csv'),'core':sha(R/'tools/core.py'),'driver':sha(__file__),'model_helper':sha(R/'tools/optbase.py'),'frozen_model':sha(R/'inputs/frozen_paper04.py'),'declaration':sha(R/'configs/full_optimization.json'),'environment':environment()}
def prediction(folder,meta,tr,frames,ns,method,params,seed):
 path=folder/'record.json';key=digest(meta)
 if path.exists():
  rec=json.loads(path.read_text());assert rec['cache_key']==key,'CACHE_INVALIDATED'
  assert sha(folder/'predictions.npz')==rec['prediction_sha256']
  with np.load(folder/'predictions.npz') as a:return {k:a[k] for k in a.files},0
 t=time.perf_counter();pred,resolved=train(ns,tr,frames,method,params,seed)
 arr={k+'_prediction':v for k,v in pred.items()};folder.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(folder/'predictions.npz',**arr)
 dump(path,{'identity':meta,'cache_key':key,'actual_fits':1,'prediction_sha256':sha(folder/'predictions.npz'),'seconds':time.perf_counter()-t,'resolved_parameters':resolved})
 return arr,1
def worker(job):
 seed,ms,rg=job;d,cfg,ns,man=load();p=parts(d,man['purged_exact_v1'],seed,rg,ms);outer=p['train']
 group=pd.Series(d.groupby(FEATURES[:4]+['bo_rb_stb'],sort=False).ngroup().to_numpy(),index=d.row_id)
 root=R/'full_optimization'/('split_'+str(seed))/('model_'+str(ms))/safe(rg)
 checks=[];folds=[];rows=[];new=0
 for fi,(ii,jj) in enumerate(GroupKFold(n_splits=2).split(outer,groups=outer.region)):
  tr0,val=outer.iloc[ii],outer.iloc[jj];tr=tr0[~tr0.row_id.map(group).isin(set(group.loc[val.row_id]))]
  assert set(tr.region).isdisjoint(val.region) and set(group.loc[tr.row_id]).isdisjoint(group.loc[val.row_id])
  roles={'train':list(tr.row_id),'validation':list(val.row_id),'excluded':list(tr0.loc[~tr0.row_id.isin(tr.row_id),'row_id'])}
  dump(root/'roles'/('inner_'+str(fi)+'.json'),roles);folds.append((fi,tr,val,roles))
  checks.append({'split_seed':seed,'region':rg,'fold':fi,'train_n':len(tr),'validation_n':len(val),'excluded':len(tr0)-len(tr),'exact_overlap_after':0,'train_regions':sorted(tr.region.unique()),'validation_regions':sorted(val.region.unique())})
 selections=[]
 for method in MODELS:
  candidates=SPACE['HGB' if method in METHODS else method];scores=[]
  for ci,params in enumerate(candidates):
   errs=[]
   for fi,tr,val,roles in folds:
    meta={'base':identity(),'protocol':'purged_exact_v1','split_seed':seed,'model_seed':ms,'method':method,'config':params,'features':FEATURES,'roles':roles,'training_seed':ms+fi,'stage':'inner','fold':fi,'candidate':ci,'floor':1.0}
    arr,n=prediction(root/safe(method)/('candidate_'+str(ci))/('fold_'+str(fi)),meta,tr,{'validation':val},ns,method,params,ms+fi);new+=n
    for vr,g in val.assign(ae=abs(arr['validation_prediction']-val.bo_rb_stb.to_numpy())).groupby('region'):
     e=float(g.ae.mean());errs.append(e);rows.append({'split_seed':seed,'target_region':rg,'method':method,'candidate':ci,'fold':fi,'validation_region':vr,'mae':e})
   assert len(errs)==7;scores.append(float(np.mean(errs)))
  ci=min(range(6),key=lambda i:(scores[i],i));params=candidates[ci];roles={k:list(v.row_id) for k,v in p.items()};dump(root/'roles/outer.json',roles)
  meta={'base':identity(),'protocol':'purged_exact_v1','split_seed':seed,'model_seed':ms,'method':method,'config':params,'features':FEATURES,'roles':roles,'training_seed':ms,'stage':'outer_final','selected_candidate':ci,'floor':1.0}
  arr,n=prediction(root/safe(method)/'final',meta,p['train'],{'calibration':p['calibration'],'test':p['test']},ns,method,params,ms);new+=n
  selections.append({'split_seed':seed,'model_seed':ms,'region':rg,'method':method,'selected_candidate':ci,'inner_region_equal_mae':scores[ci],'target_mae':float(abs(arr['test_prediction']-p['test'].bo_rb_stb.to_numpy()).mean()),'target_n':len(p['test']),'params':params,'task':(root/safe(method)/'final').relative_to(R).as_posix()})
 dump(root/'summary.json',{'rows':rows,'selected':selections,'role_checks':checks,'actual_new_fits_this_invocation':new})
 return {'split_seed':seed,'region':rg,'new_fits':new}
def main():
 a=argparse.ArgumentParser();a.add_argument('--register',action='store_true');a.add_argument('--workers',type=int,default=4);x=a.parse_args()
 declaration={'models':MODELS,'space':SPACE,'candidates_per_model':6,'inner_folds':2,'outer_tasks':160,'selection':'MAE equally averaged over seven source validation regions, each observed once across two GroupKFold folds; no outer calibration or target selection','inner_purge':'retain validation; exclude exact predictors+Bo groups from inner training','ties':'lowest preregistered candidate index','max_logical_fits':18720,'driver_sha256':sha(__file__),'helper_sha256':sha(R/'tools/optbase.py'),'date':'2026-12-07','space_basis':'model capacity, shrinkage and regularization coverage, not EXEC03 target rankings','prediction_floor':1.0,'HGB_original_config_candidate':0,'physical_input_scope':'unchanged four recorded predictors plus derived API; source-specific measurement conventions remain under investigation'}
 f=R/'configs/full_optimization.json'
 if x.register:assert not f.exists();dump(f,declaration);print('REGISTERED 17280 inner + 1440 final = 18720 fits');return
 assert json.loads(f.read_text())==declaration
 d,cfg,ns,m=load();start=time.time();done=[];fail=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:
  jobs={pool.submit(worker,(s,ms,rg)):(s,rg) for s,ms in zip(cfg['split_seeds'],cfg['model_seeds']) for rg in sorted(d.region.unique())}
  for future in concurrent.futures.as_completed(jobs):
   try:q=future.result();done.append(q);print('OPT',len(done),'/160',q,flush=True)
   except Exception as e:fail.append({'task':jobs[future],'error':repr(e),'trace':traceback.format_exc()});print('FAILED',fail[-1],flush=True)
 dump(R/'records/FULL_OPTIMIZATION_RUN.json',{'completed':done,'failures':fail,'actual_new_fits':sum(q['new_fits'] for q in done),'seconds':time.time()-start,'identity':identity()})
 if fail:raise RuntimeError('Failures retained; no post-hoc space adjustment')
 details=[];selected=[];checks=[]
 for p in sorted((R/'full_optimization').rglob('summary.json')):
  q=json.loads(p.read_text());details+=q['rows'];selected+=q['selected'];checks+=q['role_checks']
 pd.DataFrame(details).to_csv(R/'results/OPT_ALL_INNER_SCORES.csv',index=False);b=pd.DataFrame(selected);b.to_csv(R/'results/OPT_ALL_SELECTED_AND_REGION_RESULTS.csv',index=False);pd.DataFrame(checks).to_csv(R/'results/OPT_ALL_INNER_ROLES_CHECKED.csv',index=False)
 rows=[]
 for (seed,method),g in b.groupby(['split_seed','method']):
  assert len(g)==8
  rows.append({'split_seed':seed,'method':method,'pooled_mae':np.average(g.target_mae,weights=g.target_n),'region_equal_mae':g.target_mae.mean()})
 pd.DataFrame(rows).to_csv(R/'results/OPT_SPLIT_RESULTS.csv',index=False);print('FULL_OPTIMIZATION_COMPLETE',flush=True)
if __name__=='__main__':main()
