"""Repair a duplicate constructor keyword without altering the registered space.

Non-forest tasks are read through their unchanged, hash-bound original driver.
Forest tasks bind this adapter, preserve every registered candidate and role.
"""
import argparse,concurrent.futures,time,traceback
import full_optimization as old
import optbase
from core import *
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor

def worker(job):
 old.MODELS=METHODS+['CatBoost','XGBoost']
 result=old.worker(job);seed,ms,rg=job;d,cfg,ns,man=load();p=parts(d,man['purged_exact_v1'],seed,rg,ms)
 root=R/'full_optimization'/('split_'+str(seed))/('model_'+str(ms))/safe(rg);summary=json.loads((root/'summary.json').read_text());new=0
 # The unchanged original worker regenerated these roles from source-only folds.
 byid=d.set_index('row_id');folds=[]
 for fi in [0,1]:
  roles=json.loads((root/'roles'/('inner_'+str(fi)+'.json')).read_text());tr=byid.loc[roles['train']].reset_index();val=byid.loc[roles['validation']].reset_index();folds.append((fi,tr,val,roles))
 def run(folder,meta,tr,frames,method,params,seed):
  key=digest(meta)
  if (folder/'record.json').exists():
   rec=json.loads((folder/'record.json').read_text());assert rec['cache_key']==key and rec['prediction_sha256']==sha(folder/'predictions.npz')
   with np.load(folder/'predictions.npz') as a:return {k:a[k] for k in a.files},0
  cls=RandomForestRegressor if method=='Random Forest' else ExtraTreesRegressor
  model=cls(**params,random_state=seed,n_jobs=1);t=time.perf_counter()
  with threadpool_limits(limits=1):model.fit(ns['model_features'](tr),tr.bo_rb_stb.to_numpy());arr={k+'_prediction':np.maximum(1,model.predict(ns['model_features'](v))) for k,v in frames.items()}
  folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'predictions.npz',**arr);dump(folder/'record.json',{'identity':meta,'cache_key':key,'actual_fits':1,'prediction_sha256':sha(folder/'predictions.npz'),'resolved_parameters':model.get_params(),'seconds':time.perf_counter()-t});return arr,1
 for method in ['Random Forest','Extra Trees']:
  scores=[]
  for ci,params in enumerate(old.SPACE[method]):
   es=[]
   for fi,tr,val,roles in folds:
    meta={'base':old.identity(),'forest_adapter_sha256':sha(__file__),'protocol':'purged_exact_v1','split_seed':seed,'model_seed':ms,'method':method,'config':params,'features':FEATURES,'roles':roles,'training_seed':ms+fi,'stage':'inner','fold':fi,'candidate':ci,'floor':1.0}
    arr,n=run(root/safe(method)/('candidate_'+str(ci))/('fold_'+str(fi)),meta,tr,{'validation':val},method,params,ms+fi);new+=n
    for vr,g in val.assign(ae=abs(arr['validation_prediction']-val.bo_rb_stb.to_numpy())).groupby('region'):
     e=float(g.ae.mean());es.append(e);summary['rows'].append({'split_seed':seed,'target_region':rg,'method':method,'candidate':ci,'fold':fi,'validation_region':vr,'mae':e})
   assert len(es)==7;scores.append(float(np.mean(es)))
  ci=min(range(6),key=lambda i:(scores[i],i));params=old.SPACE[method][ci];roles={k:list(v.row_id) for k,v in p.items()}
  meta={'base':old.identity(),'forest_adapter_sha256':sha(__file__),'protocol':'purged_exact_v1','split_seed':seed,'model_seed':ms,'method':method,'config':params,'features':FEATURES,'roles':roles,'training_seed':ms,'stage':'outer_final','selected_candidate':ci,'floor':1.0}
  arr,n=run(root/safe(method)/'final',meta,p['train'],{'calibration':p['calibration'],'test':p['test']},method,params,ms);new+=n
  summary['selected'].append({'split_seed':seed,'model_seed':ms,'region':rg,'method':method,'selected_candidate':ci,'inner_region_equal_mae':scores[ci],'target_mae':float(abs(arr['test_prediction']-p['test'].bo_rb_stb.to_numpy()).mean()),'target_n':len(p['test']),'params':params,'task':(root/safe(method)/'final').relative_to(R).as_posix()})
 summary['forest_adapter_new_fits']=new;dump(root/'complete_summary.json',summary);return {'split_seed':seed,'region':rg,'new_fits':new+result['new_fits']}
def main():
 a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=4);x=a.parse_args()
 assert (R/'records/FULL_OPTIMIZATION_RUN.json').exists(),'Collect original run and all constructor failures before continuation'
 declaration=json.loads((R/'configs/full_optimization.json').read_text());assert declaration['space']==old.SPACE
 dump(R/'records/OPTIMIZATION_CONSTRUCTOR_REPAIR.json',{'reason':'Duplicate max_depth passed by copied pilot constructor; exception before model fitting','space_changed':False,'selection_rule_changed':False,'unaffected_models':'Unchanged driver and helper identities, all prior caches explicitly checked','forest_models':'new adapter hash binds corrected constructor','adapter_sha256':sha(__file__)})
 d,cfg,ns,m=load();start=time.time();done=[];fails=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:
  futures={pool.submit(worker,(s,ms,rg)):(s,rg) for s,ms in zip(cfg['split_seeds'],cfg['model_seeds']) for rg in sorted(d.region.unique())}
  for f in concurrent.futures.as_completed(futures):
   try:q=f.result();done.append(q);print('COMPLETE_OPT',len(done),q,flush=True)
   except Exception as e:fails.append({'task':futures[f],'error':repr(e),'trace':traceback.format_exc()});print('FAIL',fails[-1],flush=True)
 dump(R/'records/OPTIMIZATION_COMPLETE_RUN.json',{'done':done,'failures':fails,'new_fits_this_invocation':sum(q['new_fits'] for q in done),'seconds':time.time()-start})
 assert not fails
 rows=[];selected=[];checks=[]
 for f in sorted((R/'full_optimization').rglob('complete_summary.json')):
  q=json.loads(f.read_text());rows+=q['rows'];selected+=q['selected'];checks+=q['role_checks']
 assert len(selected)==1440
 pd.DataFrame(rows).to_csv(R/'results/OPT_ALL_INNER_SCORES.csv',index=False);b=pd.DataFrame(selected);b.to_csv(R/'results/OPT_ALL_SELECTED_AND_REGION_RESULTS.csv',index=False);pd.DataFrame(checks).to_csv(R/'results/OPT_ALL_INNER_ROLES_CHECKED.csv',index=False)
 agg=[]
 for (seed,method),g in b.groupby(['split_seed','method']):
  assert len(g)==8;agg.append({'split_seed':seed,'method':method,'pooled_mae':np.average(g.target_mae,weights=g.target_n),'region_equal_mae':g.target_mae.mean()})
 pd.DataFrame(agg).to_csv(R/'results/OPT_SPLIT_RESULTS.csv',index=False);print('ALL_NINE_MODELS_COMPLETE',flush=True)
if __name__=='__main__':main()
