"""Frozen numerical definitions, explicit roles and content-addressed task identity."""
import ast,functools,hashlib,importlib.metadata,json,os,pathlib,platform,sys,time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

R=pathlib.Path(__file__).resolve().parents[1]
METHODS=['Direct HGB','Standing residual HGB','Vasquez-Beggs residual HGB','Glaso residual HGB','Formula-mean residual HGB']
EMPIRICAL=['Standing','Vasquez-Beggs','Glaso','Formula-mean']
FEATURES=['rs_ft3_bl','oil_relative_density','gas_relative_density','temperature_f','derived_api']
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest().upper()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest().upper()
def dump(p,v):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def safe(v):return str(v).replace(' ','_').replace('(','').replace(')','').replace('/','_')
def environment():
 return {'python':sys.version,'platform':platform.platform(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','catboost','xgboost']},'threads':1}
def source_identity(driver):
 return {'core':sha(__file__),'driver':sha(driver),'frozen_paper04':sha(R/'inputs/frozen_paper04.py'),'frozen_common':sha(R/'inputs/frozen_common.py')}
@functools.lru_cache(maxsize=1)
def load():
 cfg=json.loads((R/'configs/fixed.json').read_text());d=pd.read_csv(R/'inputs/data.csv');d['row_id']=d.region+':'+d.local_id.astype(str)
 assert d.row_id.is_unique and len(d)==896
 ns={'np':np,'pd':pd,'Any':object,'CFG':cfg,'FEATURES':FEATURES[:4],'HistGradientBoostingRegressor':HistGradientBoostingRegressor}
 names=['api_gravity','standing','vazquez_beggs','glaso','formula_matrix','model_features','ood_mask','ood_distance','normalized_scale','_api_groups']
 for n in ast.parse((R/'inputs/frozen_paper04.py').read_text(encoding='utf-8-sig')).body:
  if isinstance(n,ast.FunctionDef) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),'verified_frozen_functions','exec'),ns)
 m={}
 for protocol,name in [('original','original_manifest.csv'),('purged_exact_v1','purged_manifest.csv')]:
  a=pd.read_csv(R/'inputs'/name)
  if 'action' not in a:a['action']='retain'
  assert set(a.action)<={'retain','exclude_target_duplicate','exclude_train_calibration_duplicate'}
  assert not a.duplicated(['split_seed','held_out_region','row_id']).any()
  m[protocol]=a
 return d,cfg,ns,m
def parts(d,m,seed,region,modelseed):
 t=m[(m.split_seed==seed)&(m.held_out_region==region)]
 assert len(t)==len(d) and set(t.row_id)==set(d.row_id) and set(t.model_seed)=={modelseed}
 assert set(t.loc[t.role=='test','action'])=={'retain'}
 keep=t[t.action=='retain'].set_index('row_id');roles=d.row_id.map(keep.role)
 p={r:d[roles.eq(r)].copy() for r in ['train','calibration','test']}
 assert all(len(x)>0 for x in p.values())
 assert len(p['test'])==int((d.region==region).sum())
 return p
def role_record(p,protocol,seed,modelseed,region):
 v={'protocol':protocol,'split_seed':seed,'model_seed':modelseed,'region':region,'ordering':'original CSV row order','roles':{k:list(x.row_id) for k,x in p.items()}}
 path=R/'roles'/protocol/('split_'+str(seed))/('model_'+str(modelseed))/(safe(region)+'.json')
 if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==v
 else:dump(path,v)
 return path.relative_to(R).as_posix(),digest(v)
def metadata(p,protocol,seed,modelseed,region,method,config,driver,scope):
 rolefile,rolehash=role_record(p,protocol,seed,modelseed,region)
 v={'scope':scope,'protocol':protocol,'split_seed':seed,'model_seed':modelseed,'region':region,'method':method,'config':config,'data_sha256':sha(R/'inputs/data.csv'),'manifest_sha256':sha(R/'inputs'/('original_manifest.csv' if protocol=='original' else 'purged_manifest.csv')),'roles_file':rolefile,'roles_sha256':rolehash,'features':FEATURES,'feature_definition':'four original inputs plus API=141.5/max(oil_sg,0.2)-131.5; no additional measurements','prediction_floor':1.0,'execution_code':source_identity(driver),'environment':environment()}
 v['cache_key']=digest(v)
 folder=R/'runs'/scope/protocol/('split_'+str(seed))/('model_'+str(modelseed))/('config_'+digest(config)[:12])/safe(region)/safe(method)
 return v,folder
def cache(meta,folder):
 p=folder/'record.json'
 if not p.exists():return None
 old=json.loads(p.read_text(encoding='utf-8'))
 if old['cache_key']!=meta['cache_key']:raise RuntimeError('CACHE_INVALIDATED: identity mismatch; no silent reuse: '+str(folder))
 assert sha(folder/'predictions.npz')==old['prediction_sha256']
 return old
def save(meta,folder,arrays,origin,actual_fits,seconds=0,extra=None):
 folder.mkdir(parents=True,exist_ok=True)
 assert not (folder/'record.json').exists(),'Do not overwrite a completed cache'
 np.savez_compressed(folder/'predictions.npz',**arrays)
 rec={**meta,'origin':origin,'actual_fits':actual_fits,'seconds':seconds,'prediction_sha256':sha(folder/'predictions.npz'),**(extra or {})}
 dump(folder/'record.json',rec);return rec
def base(ns,d,method):
 if method in ['Standing','Standing residual HGB']:return ns['standing'](d)
 if method in ['Vasquez-Beggs','Vasquez-Beggs residual HGB']:return ns['vazquez_beggs'](d)
 if method in ['Glaso','Glaso residual HGB']:return ns['glaso'](d)
 if method in ['Formula-mean','Formula-mean residual HGB']:return ns['formula_matrix'](d).mean(axis=1)
 return np.zeros(len(d))
def fit_hgb(ns,train,frames,method,params,seed):
 y=train.bo_rb_stb.to_numpy()-base(ns,train,method)
 model=HistGradientBoostingRegressor(**params,random_state=seed)
 with threadpool_limits(limits=1):
  model.fit(ns['model_features'](train),y)
  preds={k:np.maximum(1,model.predict(ns['model_features'](x))+base(ns,x,method)) for k,x in frames.items()}
 return preds,model.get_params()
def point_worker(job):
 protocol,seed,modelseed,region,method,driver=job
 d,cfg,ns,m=load();p=parts(d,m[protocol],seed,region,modelseed)
 meta,folder=metadata(p,protocol,seed,modelseed,region,method,cfg['hgb'],driver,'fixed_point')
 old=cache(meta,folder)
 if old:return {'task':folder.relative_to(R).as_posix(),'status':'existing_cache','fits':0}
 start=time.perf_counter();pred,params=fit_hgb(ns,p['train'],{r:p[r] for r in ['calibration','test']},method,cfg['hgb'],modelseed)
 save(meta,folder,{r+'_prediction':x for r,x in pred.items()},'EXEC03_new_fit',1,time.perf_counter()-start,{'resolved_parameters':params})
 return {'task':folder.relative_to(R).as_posix(),'status':'new_fit','fits':1}
def quantile(v,nominal,rule):
 v=np.asarray(v);assert np.isfinite(v).all() and len(v)>0
 k=int(np.ceil((len(v)+1)*nominal))
 return float('inf') if rule=='standard_infinity' and k>len(v) else float(np.sort(v)[min(k,len(v))-1])
def cqr_worker(job):
 protocol,seed,modelseed,region,nominal,driver=job
 d,cfg,ns,m=load();p=parts(d,m[protocol],seed,region,modelseed)
 config={**cfg['hgb'],'nominal':nominal,'quantiles':[(1-nominal)/2,1-(1-nominal)/2],'upper_seed_offset':7919,'correction':'max(0,legacy_quantile)'}
 meta,folder=metadata(p,protocol,seed,modelseed,region,'CQR_'+str(nominal),config,driver,'cqr')
 old=cache(meta,folder)
 if old:return {'task':folder.relative_to(R).as_posix(),'status':'existing_cache','fits':0}
 start=time.perf_counter();a={};actual=[]
 with threadpool_limits(limits=1):
  for label,q,offset in [('lo',(1-nominal)/2,0),('hi',1-(1-nominal)/2,7919)]:
   model=HistGradientBoostingRegressor(**cfg['hgb'],loss='quantile',quantile=q,random_state=modelseed+offset)
   model.fit(ns['model_features'](p['train']),p['train'].bo_rb_stb);actual.append(model.get_params())
   for role in ['calibration','test']:a[role+'_'+label]=model.predict(ns['model_features'](p[role]))
 cal_lo=np.minimum(a['calibration_lo'],a['calibration_hi']);cal_hi=np.maximum(a['calibration_lo'],a['calibration_hi'])
 sc=np.maximum(cal_lo-p['calibration'].bo_rb_stb.to_numpy(),p['calibration'].bo_rb_stb.to_numpy()-cal_hi)
 q=max(0,quantile(sc,nominal,'legacy_cap'))
 lo=np.minimum(a['test_lo'],a['test_hi'])-q;hi=np.maximum(a['test_lo'],a['test_hi'])+q
 a.update(lower=lo,upper=hi,correction=np.array(q))
 save(meta,folder,a,'EXEC03_new_fit',2,time.perf_counter()-start,{'resolved_parameters':actual,'calibration_raw_predictions_available':True})
 return {'task':folder.relative_to(R).as_posix(),'status':'new_fit','fits':2}
