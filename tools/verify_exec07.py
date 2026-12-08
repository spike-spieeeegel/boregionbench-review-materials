"""Recheck delivered source correspondences and sensitivity arrays; zero fits."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
M = R / 'ANONYMOUS_REPRODUCIBILITY_DELIVERY'
sys.path.insert(0, str(M / 'tools'))
import core

def main():
    data, cfg, ns, manifests = core.load()
    variant = pd.read_csv(R / 'results/AFRICA75/data_gas0676.csv')
    variant['row_id'] = variant.region + ':' + variant.local_id.astype(str)
    assert list(data.columns) == list(variant.columns)
    changes = []
    for col in data.columns:
        for i in np.flatnonzero(~(data[col].eq(variant[col]) | (data[col].isna() & variant[col].isna()))):
            changes.append((str(data.iloc[i].row_id), col, data.iloc[i][col], variant.iloc[i][col]))
    assert changes == [('Africa:75', 'gas_relative_density', .876, .676)], changes
    run = json.loads((R / 'records/AFRICA75_RUN.json').read_text())
    assert run['fits'] == run['actual_fits_across_invocations'] == 40
    assert core.sha(M / 'inputs/data.csv') == run['main_data_sha256_after'] == 'A565D42ECC03F071AB67FB43CC97DB2A1654C7CF699AD7723C307A4E7C0FBF65'
    point = pd.read_csv(R / 'results/AFRICA75/REGIONAL_POINT_BY_REGION.csv')
    maximum = 0.
    for rec in run['tasks']:
        directory = R / rec['output']
        assert core.sha(directory / 'predictions.npz') == rec['prediction_sha256']
        assert json.loads((directory / 'roles.json').read_text()) == rec['roles']
        for a, b in [('train','test'),('train','calibration'),('calibration','test')]:
            assert set(rec['roles'][a]).isdisjoint(rec['roles'][b])
        if rec['scope'] != 'regional': continue
        frames = [core.parts(d, manifests['purged_exact_v1'], 2026080700, rec['region'], 2026081700) for d in [data, variant]]
        assert rec['roles'] == {k:list(x.row_id) for k,x in frames[0].items()}
        with np.load(directory / 'predictions.npz', allow_pickle=False) as arr:
            for label, prefix, f in zip(['compilation','source_value_variant'], ['baseline_','variant_'], frames):
                error = np.mean(abs(arr[prefix+'test_prediction'] - f['test'].bo_rb_stb.to_numpy()))
                saved = point[(point.variant==label)&(point.region==rec['region'])&(point.method==rec['method'])]
                assert len(saved) == 1
                maximum = max(maximum,abs(error - saved.mae.iloc[0]))
    for label, d in [('compilation',data),('source_value_variant',variant)]:
        for region in d.region.unique():
            target = d[d.region.eq(region)]
            for method in core.EMPIRICAL:
                error=np.mean(abs(core.base(ns,target,method)-target.bo_rb_stb))
                saved=point[(point.variant==label)&(point.region==region)&(point.method==method)]
                maximum=max(maximum,abs(error-saved.mae.iloc[0]))
    assert maximum < 2e-12
    endpoints = pd.read_csv(R / 'results/AFRICA75/INTERVAL_ENDPOINTS.csv.gz')
    intervals = {name:pd.read_csv(R / ('results/AFRICA75/'+file)) for name,file in [('regional','REGIONAL_INTERVAL_BY_REGION.csv'),('physical','PHYSICAL_DEFAULT_BY_CELL.csv')]}
    endpoint_error = 0.; cases=0
    for keys,g in endpoints.groupby(['scope','variant','group','method','nominal']):
        scope,label,group,method,nominal=keys
        assert g.row_id.is_unique and (g.lower<=g.upper).all()
        lo,hi,y=g.lower.to_numpy(),g.upper.to_numpy(),g.truth.to_numpy()
        score=(hi-lo+2/(1-nominal)*(np.maximum(lo-y,0)+np.maximum(y-hi,0))).mean()
        saved=intervals[scope]
        saved=saved[(saved.variant==label)&(saved['region' if scope=='regional' else 'cell']==group)&(saved.method==method)]
        if scope=='regional': saved=saved[saved.nominal==nominal]
        assert len(saved)==1 and len(g)==saved.rows.iloc[0]
        for key,value in [('coverage',((lo<=y)&(y<=hi)).mean()),('mean_width',(hi-lo).mean()),('interval_score',score)]:
            endpoint_error=max(endpoint_error,abs(saved[key].iloc[0]-value))
        cases+=1
    assert endpoint_error < 2e-12 and cases == 320
    c3=pd.read_csv(R/'source_evidence/C3_VERIFIED_CORRESPONDENCE.csv')
    assert len(c3)==92 and (c3.local_id==c3.source_obs+247).all()
    assert c3.GOR_difference.abs().max()<1e-12 and c3.temperature_difference.abs().max()<1e-12
    assert c3.observed_Bo_difference.abs().max()<1e-12 and c3.API_difference.abs().max()<1.2e-7
    assert c3.loc[c3.total_gas_gravity.isna(),'row_id'].tolist()==['Africa:298','Africa:324']
    index=pd.read_csv(R/'source_evidence/LABEDI_AFRICA_339_SOURCE_INDEX.csv')
    assert len(index)==339 and index.row_id.is_unique
    region = pd.read_csv(R/'results/AFRICA75/REGIONAL_POINT_SUMMARY.csv')
    for x in region.itertuples():
        g=point[(point.variant==x.variant)&(point.method==x.method)]
        assert len(g)==8
        assert abs(np.average(g.mae,weights=g.rows)-x.pooled_mae)<2e-12
        assert abs(g.mae.mean()-x.region_equal_mae)<2e-12
    physical=pd.read_csv(R/'results/AFRICA75/PHYSICAL_DEFAULT_SUMMARY.csv')
    regional_delta=region.pivot(index='method',columns='variant',values=['pooled_mae','region_equal_mae'])
    for metric in ['pooled_mae','region_equal_mae']:
        regional_delta[metric,'change']=regional_delta[metric,'source_value_variant']-regional_delta[metric,'compilation']
    regional_delta.columns=['/'.join(x) for x in regional_delta.columns]
    regional_delta.to_csv(R/'results/AFRICA75/REGIONAL_POINT_PAIRED_DELTA.csv')
    pdlt=physical.pivot(index='method',columns='variant',values=['equal_cell_coverage','worst_cell_coverage','equal_cell_width','equal_cell_score'])
    for metric in ['equal_cell_coverage','worst_cell_coverage','equal_cell_width','equal_cell_score']:
        pdlt[metric,'change']=pdlt[metric,'source_value_variant']-pdlt[metric,'compilation']
    pdlt.columns=['/'.join(x) for x in pdlt.columns];pdlt.to_csv(R/'results/AFRICA75/PHYSICAL_PAIRED_DELTA.csv')
    report={'data_changes':changes,'point_task_metric_max_error':maximum,'interval_cases':cases,'interval_metric_max_error':endpoint_error,
            'new_fits':0,'source_C3_records':len(c3),'source_Africa_records':len(index),'C3_ambiguities':['Africa:298','Africa:324'],
            'main_compilation_sha256':core.sha(M/'inputs/data.csv'),'regional_scope':'first split 2026080700; model2026081700;8regions',
            'physical_scope':'8default cells;4methods;.90;finiteglobalfallback;tau20','status':'PASS'}
    (R/'records/EXEC07_ZERO_FIT_CHECK.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
