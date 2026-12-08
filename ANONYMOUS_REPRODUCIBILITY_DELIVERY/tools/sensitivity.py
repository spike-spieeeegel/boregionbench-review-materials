"""Frozen-before-run API representation and physical-support sensitivities."""
import argparse,ast,concurrent.futures,time
from core import *
def declaration():
 return {'date':'2026-12-07','api_ablation':{'protocol':'purged_exact_v1','seeds':20,'regions':8,'models':METHODS,'changed':'drop derived API from learned predictor matrix only; keep empirical references and groups unchanged','max_new_fits':800},'physical':{'nominal':.9,'tau':20,'rules':['legacy_cap','small_local_global_fallback'],'fallback':'nonempty local required rank exceeds n -> same-task global normalized quantile before unchanged shrinkage; absent test group -> global','scenarios':[{'name':'default','api':[30,40],'temperature':[180,240],'min_n':20,'ood_quantile':.01},{'name':'api_lower','api':[28,38],'temperature':[180,240],'min_n':20,'ood_quantile':.01},{'name':'api_upper','api':[32,42],'temperature':[180,240],'min_n':20,'ood_quantile':.01},{'name':'temperature_lower','api':[30,40],'temperature':[170,230],'min_n':20,'ood_quantile':.01},{'name':'temperature_upper','api':[30,40],'temperature':[190,250],'min_n':20,'ood_quantile':.01},{'name':'minimum_10','api':[30,40],'temperature':[180,240],'min_n':10,'ood_quantile':.01},{'name':'minimum_30','api':[30,40],'temperature':[180,240],'min_n':30,'ood_quantile':.01},{'name':'support_005','api':[30,40],'temperature':[180,240],'min_n':20,'ood_quantile':.005},{'name':'support_05','api':[30,40],'temperature':[180,240],'min_n':20,'ood_quantile':.05}]},'source_code_sha256':sha(__file__)}
def physical():
 d,cfg,ns,m=load();spaces=declaration()['physical']['scenarios'];out=[];event=[];counts=[];new=0;source=R/'inputs/physical_exp018_tau20_compat.py'
 env={'np':np,'pd':pd,'HistGradientBoostingRegressor':HistGradientBoostingRegressor}
 names={'api_gravity','standing_style_bo','vazquez_beggs_style_bo','glaso_style_bo','formula_matrix','features','split_model_cal','fit_model','predict','ood_distance','scale'}
 for n in ast.parse(source.read_text(encoding='utf-8-sig')).body:
  if isinstance(n,ast.FunctionDef) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),'frozen_physical','exec'),env)
 api=env['api_gravity'](d.oil_relative_density)
 for scenario in spaces:
  frame=d.copy();frame['api_group']=np.select([api<=scenario['api'][0],api>scenario['api'][1]],['Heavy','Light'],default='Medium')
  frame['temp_group']=pd.cut(frame.temperature_f,[-np.inf,*scenario['temperature'],np.inf],labels=['Cool','Warm','Hot']).astype(str);frame['cell']=frame.api_group+'/'+frame.temp_group
  # Fit identity excludes eligibility and OOD threshold, which do not affect this predictor.
  for cell,te in frame.groupby('cell'):
   counts.append({'scenario':scenario['name'],'cell':cell,'rows':len(te),'eligible':len(te)>=scenario['min_n'],'regions':te.region.nunique(),'row_ids':'|'.join(te.row_id)})
   if len(te)<scenario['min_n']:continue
   tr,ca=env['split_model_cal'](frame[frame.cell!=cell].copy());roles={k:list(x.row_id) for k,x in [('train',tr),('calibration',ca),('test',te)]}
   ident={'data':sha(R/'inputs/data.csv'),'code':sha(source),'predictor':'original eight-input physical Standing residual HGB','roles':roles,'environment':environment()};key=digest(ident);folder=R/'physical_predictions'/key
   if not (folder/'record.json').exists():
    with threadpool_limits(limits=1):model=env['fit_model'](tr);cp=env['predict'](model,ca);tp=env['predict'](model,te)
    folder.mkdir(parents=True);np.savez_compressed(folder/'predictions.npz',calibration_prediction=cp,test_prediction=tp);dump(folder/'record.json',{'identity':ident,'cache_key':key,'actual_fits':1,'prediction_sha256':sha(folder/'predictions.npz')});new+=1
   else:
    rec=json.loads((folder/'record.json').read_text());assert rec['cache_key']==key and rec['prediction_sha256']==sha(folder/'predictions.npz')
    with np.load(folder/'predictions.npz') as z:cp=z['calibration_prediction'];tp=z['test_prediction']
   def scale(x):
    dist=np.zeros(len(x));q=scenario['ood_quantile']
    for col in FEATURES[:4]:
     lo,hi=tr[col].quantile([q,1-q]);iq=max(float(tr[col].quantile(.75)-tr[col].quantile(.25)),1e-6);dist+=np.maximum(0,lo-x[col].to_numpy())/iq+np.maximum(0,x[col].to_numpy()-hi)/iq
    return .02+np.std(env['formula_matrix'](x),axis=1)+.05*dist
   sc,st=scale(ca),scale(te);score=abs(ca.bo_rb_stb.to_numpy()-cp)/np.maximum(sc,1e-9);gq=quantile(score,.9,'legacy_cap');y=te.bo_rb_stb.to_numpy()
   for rule in ['legacy_cap','small_local_global_fallback']:
    for method,col in [('Global spread/OOD',None),('API shrinkage','api_group'),('Temperature shrinkage','temp_group'),('Joint shrinkage','cell')]:
     width=np.full(len(te),gq)
     if col:
      for group in te[col].unique():
       v=score[ca[col].to_numpy()==group];n=len(v);k=int(np.ceil((n+1)*.9));fallback=(n==0)or(rule=='small_local_global_fallback' and k>n);raw=gq if fallback else quantile(v,.9,'legacy_cap');q=(n*raw+20*gq)/(n+20) if n else gq;width[te[col].to_numpy()==group]=q
       event.append({'scenario':scenario['name'],'cell':cell,'rule':rule,'method':method,'group':group,'n':n,'rank':k,'empty':n==0,'rank_insufficient_nonempty':bool(n and k>n),'global_fallback':fallback})
     h=st*width;lo,hi=tp-h,tp+h;cov=(lo<=y)&(y<=hi);iscore=2*h+20*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
     out.append({'scenario':scenario['name'],'rule':rule,'cell':cell,'method':method,'rows':len(te),'mae':float(abs(tp-y).mean()),'coverage':float(cov.mean()),'mean_width':float((2*h).mean()),'interval_score':float(iscore.mean()),'prediction_cache':folder.relative_to(R).as_posix()})
     dest=R/'physical_intervals'/scenario['name']/rule/safe(cell);dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/(safe(method)+'.npz'),lower=lo,upper=hi)
 result=pd.DataFrame(out);result.to_csv(R/'results/PHYSICAL_ALL_SCENARIOS.csv',index=False);pd.DataFrame(event).to_csv(R/'results/PHYSICAL_RANK_EVENTS.csv',index=False);pd.DataFrame(counts).to_csv(R/'results/PHYSICAL_COMPOSITIONS.csv',index=False)
 agg=result.groupby(['scenario','rule','method']).agg(cells=('cell','nunique'),rows=('rows','sum'),equal_cell_coverage=('coverage','mean'),worst_cell_coverage=('coverage','min'),equal_cell_width=('mean_width','mean'),equal_cell_score=('interval_score','mean')).reset_index();agg.to_csv(R/'results/PHYSICAL_SUMMARIES.csv',index=False)
 dump(R/'records/PHYSICAL_RUN.json',{'actual_new_fits':new,'scenarios':len(spaces),'score':'absolute residual / (0.02+formula spread+0.05 OOD distance)','tau':20,'nominal':.9,'point_predictions_reused_across_rule_and_eligibility_changes':True,'physical_not_LORO':True});print('PHYSICAL_COMPLETE',new,'new fits',flush=True)
def ablation_worker(job):
 seed,ms,rg=job;d,cfg,ns,m=load();p=parts(d,m['purged_exact_v1'],seed,rg,ms);rows=[]
 for method in METHODS:
  roles={k:list(v.row_id) for k,v in p.items()};ident={'data':sha(R/'inputs/data.csv'),'manifest':sha(R/'inputs/purged_manifest.csv'),'roles':roles,'method':method,'seed':ms,'config':cfg['hgb'],'features':FEATURES[:4],'core':sha(R/'tools/core.py'),'driver':sha(__file__),'environment':environment()}
  folder=R/'api_ablation'/str(seed)/safe(rg)/safe(method);key=digest(ident);new=0
  if not (folder/'record.json').exists():
   model=HistGradientBoostingRegressor(**cfg['hgb'],random_state=ms)
   with threadpool_limits(limits=1):
    model.fit(p['train'][FEATURES[:4]],p['train'].bo_rb_stb.to_numpy()-base(ns,p['train'],method));arr={role+'_prediction':np.maximum(1,model.predict(p[role][FEATURES[:4]])+base(ns,p[role],method)) for role in ['calibration','test']}
   folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'predictions.npz',**arr);dump(folder/'record.json',{'identity':ident,'cache_key':key,'actual_fits':1,'prediction_sha256':sha(folder/'predictions.npz')});new=1
  else:
   rec=json.loads((folder/'record.json').read_text());assert rec['cache_key']==key and rec['prediction_sha256']==sha(folder/'predictions.npz')
   with np.load(folder/'predictions.npz') as z:arr={k:z[k] for k in z.files}
  rows.append({'split_seed':seed,'region':rg,'method':method,'rows':len(p['test']),'four_input_mae':float(abs(arr['test_prediction']-p['test'].bo_rb_stb.to_numpy()).mean()),'new_fits':new})
 return rows
def main():
 a=argparse.ArgumentParser();a.add_argument('--register',action='store_true');a.add_argument('--phase',choices=['physical','ablation']);a.add_argument('--workers',type=int,default=2);x=a.parse_args();f=R/'configs/sensitivity.json'
 if x.register:assert not f.exists();dump(f,declaration());print('SENSITIVITY_REGISTERED');return
 assert json.loads(f.read_text())==declaration()
 if x.phase=='physical':physical();return
 d,cfg,ns,m=load();out=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:
  for rows in pool.map(ablation_worker,[(s,ms,rg) for s,ms in zip(cfg['split_seeds'],cfg['model_seeds']) for rg in sorted(d.region.unique())]):out+=rows
 pd.DataFrame(out).to_csv(R/'results/API_ABLATION_REGION.csv',index=False);dump(R/'records/ABLATION_RUN.json',{'actual_new_fits':sum(q['new_fits'] for q in out),'logical_fits':800,'protocol':'purged_exact_v1','only_change':'remove derived API from learned matrix'});print('ABLATION_COMPLETE',sum(q['new_fits'] for q in out),flush=True)
if __name__=='__main__':main()
