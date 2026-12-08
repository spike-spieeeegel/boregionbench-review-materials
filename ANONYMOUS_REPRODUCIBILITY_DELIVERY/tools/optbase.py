"""Preregistered small source-grouped selection pilot; never selects on calibration/test."""
import argparse,concurrent.futures,json,time,traceback
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from core import *
from run_fixed import point_meta

MODELS=METHODS+['CatBoost','XGBoost','Random Forest','Extra Trees']
SPACE={
 'HGB':[{'max_iter':120,'learning_rate':.045,'max_leaf_nodes':11,'l2_regularization':.12},{'max_iter':240,'learning_rate':.045,'max_leaf_nodes':15,'l2_regularization':.12}],
 'CatBoost':[{'iterations':120,'depth':4,'learning_rate':.05,'l2_leaf_reg':3},{'iterations':240,'depth':6,'learning_rate':.05,'l2_leaf_reg':3}],
 'XGBoost':[{'n_estimators':120,'max_depth':3,'learning_rate':.05,'reg_lambda':1},{'n_estimators':240,'max_depth':5,'learning_rate':.05,'reg_lambda':1}],
 'Random Forest':[{'n_estimators':120,'min_samples_leaf':2,'max_features':1.0},{'n_estimators':240,'min_samples_leaf':1,'max_features':1.0}],
 'Extra Trees':[{'n_estimators':120,'min_samples_leaf':2,'max_features':1.0},{'n_estimators':240,'min_samples_leaf':1,'max_features':1.0}]}
def train(ns,tr,frames,method,params,seed):
 if method in METHODS:return fit_hgb(ns,tr,frames,method,params,seed)
 if method=='CatBoost':model=CatBoostRegressor(**params,random_seed=seed,loss_function='RMSE',thread_count=1,verbose=False,allow_writing_files=False)
 elif method=='XGBoost':model=XGBRegressor(**params,random_state=seed,objective='reg:squarederror',tree_method='hist',device='cpu',n_jobs=1,subsample=1,colsample_bytree=1)
 elif method=='Random Forest':model=RandomForestRegressor(**params,random_state=seed,n_jobs=1,max_depth=None)
 else:model=ExtraTreesRegressor(**params,random_state=seed,n_jobs=1,max_depth=None)
 with threadpool_limits(limits=1):
  model.fit(ns['model_features'](tr),tr.bo_rb_stb.to_numpy())
  pred={k:np.maximum(1,model.predict(ns['model_features'](x))) for k,x in frames.items()}
 return pred,model.get_params()
def opt_meta(rolefile,roles,method,params,seed,ms,region,stage,candidate,fold):
 v={'scope':'optimization_pilot','protocol':'purged_exact_v1','split_seed':seed,'model_seed':ms,'region':region,'method':method,'config':params,'candidate':candidate,'fold':fold,'stage':stage,'roles_file':rolefile,'roles_sha256':digest(roles),'data_sha256':sha(R/'inputs/data.csv'),'manifest_sha256':sha(R/'inputs/purged_manifest.csv'),'features':FEATURES,'execution_code':source_identity(__file__),'environment':environment(),'selection_metric':'inner held-source-region equal MAE; never outer calibration/target'}
 v['cache_key']=digest(v)
 folder=R/'optimization/runs/purged_exact_v1'/('split_'+str(seed))/('model_'+str(ms))/('config_'+digest(params)[:12])/safe(region)/safe(method)/('candidate_'+str(candidate))/(stage+'_fold_'+str(fold))
 return v,folder
def worker(region):
 d,cfg,ns,man=load();seed=cfg['split_seeds'][0];ms=cfg['model_seeds'][0];p=parts(d,man['purged_exact_v1'],seed,region,ms);outer=p['train']
 exact=d.groupby(['rs_ft3_bl','oil_relative_density','gas_relative_density','temperature_f','bo_rb_stb'],dropna=False).ngroup();gid=pd.Series(exact.to_numpy(),index=d.row_id)
 splits=[];rolelogs=[]
 for fold,(ii,jj) in enumerate(GroupKFold(n_splits=2).split(outer,groups=outer.region)):
  tr0=outer.iloc[ii];val=outer.iloc[jj];vg=set(gid.loc[val.row_id]);tr=tr0[~tr0.row_id.map(gid).isin(vg)]
  assert len(tr)>0 and set(tr.region).isdisjoint(val.region)
  assert set(gid.loc[tr.row_id]).isdisjoint(set(gid.loc[val.row_id]))
  roles={'train':list(tr.row_id),'validation':list(val.row_id),'removed_train_exact_to_validation':list(tr0.loc[~tr0.row_id.isin(tr.row_id),'row_id'])}
  rf=R/'optimization/roles'/safe(region)/('fold_'+str(fold)+'.json');dump(rf,roles)
  splits.append((fold,tr,val,rf.relative_to(R).as_posix(),roles));rolelogs.append({'region':region,'fold':fold,'train_before':len(tr0),'train_after':len(tr),'validation_n':len(val),'train_groups':sorted(tr.region.unique()),'validation_groups':sorted(val.region.unique()),'removed':len(tr0)-len(tr),'exact_overlap_after':0})
 details=[];chosen=[];fitcount=0;reused=0;start=time.time()
 for method in MODELS:
  candidates=SPACE['HGB' if method in METHODS else method];values=[]
  for ci,params in enumerate(candidates):
   er=[]
   for fold,tr,val,rf,roles in splits:
    meta,folder=opt_meta(rf,roles,method,params,seed,ms,region,'inner',ci,fold);rec=cache(meta,folder)
    if rec:
     with np.load(folder/'predictions.npz') as a:pred=a['validation_prediction']
    else:
     t=time.perf_counter();preds,resolved=train(ns,tr,{'validation':val},method,params,ms+fold);fitcount+=1
     pred=preds['validation'];rec=save(meta,folder,{'validation_prediction':pred},'EXEC03_optimization_inner_new_fit',1,time.perf_counter()-t,{'resolved_parameters':resolved})
    for rg,g in val.assign(_ae=abs(pred-val.bo_rb_stb.to_numpy())).groupby('region'):
     er.append((rg,float(g._ae.mean())));details.append({'target_region':region,'method':method,'candidate':ci,'fold':fold,'validation_region':rg,'validation_mae':float(g._ae.mean()),'params':json.dumps(params,sort_keys=True),'task':folder.relative_to(R).as_posix()})
   assert len(er)==7 and len({x[0] for x in er})==7
   values.append((np.mean([x[1] for x in er]),ci,params))
  inner,ci,params=min(values,key=lambda x:(x[0],x[1]))
  roles={r:list(z.row_id) for r,z in p.items()};rf=R/'optimization/roles'/safe(region)/'outer_final.json';dump(rf,roles)
  meta,folder=opt_meta(rf.relative_to(R).as_posix(),roles,method,params,seed,ms,region,'final',ci,-1);rec=cache(meta,folder)
  if not rec:
   if method in METHODS and params==cfg['hgb']:
    fm,ff=point_meta(p,'purged_exact_v1',seed,ms,region,method,cfg);fr=cache(fm,ff);assert fr
    with np.load(ff/'predictions.npz') as a:arr={k:a[k] for k in a.files}
    rec=save(meta,folder,arr,'fixed_point_identical_config_reuse',0,extra={'parent_prediction_sha256':sha(ff/'predictions.npz')});reused+=1
   else:
    t=time.perf_counter();arr,resolved=train(ns,p['train'],{r:p[r] for r in ['calibration','test']},method,params,ms);fitcount+=1
    rec=save(meta,folder,{r+'_prediction':pred for r,pred in arr.items()},'EXEC03_optimization_final_new_fit',1,time.perf_counter()-t,{'resolved_parameters':resolved})
  with np.load(folder/'predictions.npz') as a:pred=a['test_prediction']
  chosen.append({'target_region':region,'method':method,'selected_candidate':ci,'inner_region_equal_mae':inner,'params':json.dumps(params,sort_keys=True),'target_mae_not_used_for_selection':float(abs(pred-p['test'].bo_rb_stb.to_numpy()).mean()),'final_origin':rec['origin'],'task':folder.relative_to(R).as_posix()})
 out={'region':region,'candidate_count_per_model':2,'inner_folds':2,'logical_candidate_fits':36,'logical_final_fits':9,'actual_new_fits_this_invocation':fitcount,'reused_final_this_invocation':reused,'seconds':time.time()-start,'details':details,'selected':chosen,'role_checks':rolelogs,'failures':[],'code_sha256':sha(__file__)}
 dump(R/'optimization'/('REGION_'+safe(region)+'.json'),out);return {'region':region,'new_fits':fitcount,'reused':reused,'seconds':out['seconds']}
def main():
 a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=2);x=a.parse_args()
 declaration={'space':SPACE,'models':MODELS,'candidates_per_model':2,'inner_folds':2,'outer_regions':8,'outer_split':2026080700,'max_logical_fits':360,'objective':'region_equal_validation_MAE','preregistered_text_sha256':sha(R/'OPTIMIZATION_PREREGISTERED.md'),'code_sha256':sha(__file__)}
 dest=R/'configs/optimization_space.json'
 if dest.exists():assert json.loads(dest.read_text())==declaration
 else:dump(dest,declaration)
 d,cfg,ns,man=load();results=[];fail=[];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:
  fs={pool.submit(worker,rg):rg for rg in sorted(d.region.unique())}
  for f in concurrent.futures.as_completed(fs):
   try:q=f.result();results.append(q);print('OPT_DONE',q,flush=True)
   except Exception as e:fail.append({'region':fs[f],'error':repr(e),'trace':traceback.format_exc()});print('OPT_FAILED',fail[-1],flush=True)
 dump(R/'records/OPTIMIZATION_RUN.json',{'tasks':results,'failures':fail,'seconds':time.time()-start,'actual_new_fits_this_invocation':sum(x['new_fits'] for x in results),'logical_fit_budget':360,'environment':environment()})
 if fail:raise RuntimeError('Pilot failures retained; no automatic space changes')
 details=[];selected=[];checks=[]
 for f in sorted((R/'optimization').glob('REGION_*.json')):
  q=json.loads(f.read_text());details+=q['details'];selected+=q['selected'];checks+=q['role_checks']
 pd.DataFrame(details).to_csv(R/'results/OPT_INNER_VALIDATION.csv',index=False)
 pd.DataFrame(selected).to_csv(R/'results/OPT_SELECTED_AND_OUTER_CHECK.csv',index=False)
 pd.DataFrame(checks).to_csv(R/'results/OPT_INNER_ROLE_CHECKS.csv',index=False)
 print('OPTIMIZATION_COMPLETE',flush=True)
if __name__=='__main__':main()
