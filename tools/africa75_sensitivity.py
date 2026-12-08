"""Prespecified one-record gas-gravity sensitivity with fixed recorded roles."""
import hashlib
import json
import os
import pathlib
import sys
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
R = pathlib.Path(__file__).resolve().parents[1]
M = R / 'ANONYMOUS_REPRODUCIBILITY_DELIVERY'
sys.path.insert(0, str(M / 'tools'))
import core
import physical_purge
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

SEED, MS = 2026080700, 2026081700
METHODS = core.METHODS
IM = ['Global split conformal', 'Local-support adaptive', 'Normalized conformal', 'Region-balanced conformal']
OUT = R / 'results/AFRICA75'
RUN = R / 'runs/AFRICA75'


def intervals(ns, tr, ca, te, cp, tp, nom):
    residual = abs(ca.bo_rb_stb.to_numpy() - cp)
    sc, st = ns['normalized_scale'](tr, ca), ns['normalized_scale'](tr, te)
    z = residual / np.maximum(sc, 1e-9)
    qa, qn = core.quantile(residual, nom, 'legacy_cap'), core.quantile(z, nom, 'legacy_cap')
    oc, ot = ns['ood_mask'](tr, ca), ns['ood_mask'](tr, te)
    cg, tg = ns['_api_groups'](ca), ns['_api_groups'](te)
    h = {IM[0]: np.full(len(te), qa), IM[2]: st * qn}
    local = np.full(len(te), np.nan)
    for label in [False, True]:
        v = residual[oc == label]
        q = qa if len(v) == 0 or np.ceil((len(v) + 1) * nom) > len(v) else core.quantile(v, nom, 'legacy_cap')
        local[ot == label] = q
    h[IM[1]] = local
    rb = np.full(len(te), np.nan)
    for api in ['heavy', 'medium', 'light']:
        values = []
        for region in ca.region.unique():
            v = z[(ca.region.to_numpy() == region) & (cg == api)]
            n = len(v)
            if n:
                q = qn if np.ceil((n + 1) * nom) > n else core.quantile(v, nom, 'legacy_cap')
                values.append((n * q + 20 * qn) / (n + 20))
        rb[tg == api] = st[tg == api] * (max(values) if values else qn)
    h[IM[3]] = rb
    return {k: (tp - v, tp + v) for k, v in h.items()}


def metric(y, lo, hi, nominal):
    w = hi - lo
    score = w + 2 / (1 - nominal) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return dict(rows=len(y), coverage=float(np.mean((lo <= y) & (y <= hi))), mean_width=float(w.mean()), interval_score=float(score.mean()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    d, cfg, ns, manifests = core.load()
    variant = d.copy()
    mask = variant.row_id.eq('Africa:75')
    assert mask.sum() == 1 and variant.loc[mask, 'gas_relative_density'].iloc[0] == .876
    variant.loc[mask, 'gas_relative_density'] = .676
    variant.drop(columns='row_id').to_csv(OUT / 'data_gas0676.csv', index=False)
    plan = {'record': 'Africa:75', 'old_gas_gravity': .876, 'source_value_variant': .676,
            'split_seed': SEED, 'model_seed': MS, 'roles': 'purged_exact_v1 retained order',
            'regional_methods': METHODS, 'regional_interval_methods': IM, 'nominals': cfg['nominal_levels'],
            'physical': 'eight default cells, four rules, nominal .90, finite global fallback, tau20',
            'fit_budget': 40, 'fit_dependency': {'changed_regional_training': 25, 'Africa_target_reconstruction': 5,
            'Standing_calibration_reconstruction': 2, 'changed_physical_training': 7, 'physical_target_reconstruction': 1},
            'budget_reason': 'Two calibration-role tasks require their unchanged Standing estimator reconstructed to evaluate the changed calibration record; these add two fits to the earlier 38-count point/physical outline.',
            'main_analysis': 'published compilation retained; source-value variant separately labelled',
            'environment': core.environment(), 'script_sha256': core.sha(__file__), 'data_sha256': core.sha(M / 'inputs/data.csv')}
    core.dump(R / 'configs/AFRICA75_PLAN.json', plan)
    rows, records, endpoints, regional = [], [], [], []
    fits = 0
    original_root = R / 'baseline_regional'
    if not original_root.exists():
        original_root = R.parent / 'BoRegionBench_IJOGCT_EXEC03_20261207'
    for rg in sorted(d.region.unique()):
        old = core.parts(d, manifests['purged_exact_v1'], SEED, rg, MS)
        new = core.parts(variant, manifests['purged_exact_v1'], SEED, rg, MS)
        role = next(k for k, v in old.items() if v.row_id.eq('Africa:75').any())
        for method in METHODS:
            matches = list((original_root / 'runs/fixed_point/purged_exact_v1' / f'split_{SEED}' / f'model_{MS}').glob('config_*/' + core.safe(rg) + '/' + core.safe(method) + '/record.json'))
            assert len(matches) == 1
            path = matches[0]
            rec = json.loads(path.read_text())
            assert core.sha(path.with_name('predictions.npz')) == rec['prediction_sha256']
            assert rec['config'] == cfg['hgb'] and rec['split_seed'] == SEED and rec['model_seed'] == MS
            roles = json.loads((original_root / rec['roles_file']).read_text())['roles']
            assert roles == {k: list(v.row_id) for k, v in old.items()}
            with np.load(path.with_name('predictions.npz')) as a:
                baseline = {k: a[k].copy() for k in ['calibration_prediction', 'test_prediction']}
            destination = RUN / 'regional' / core.safe(rg) / core.safe(method)
            destination.mkdir(parents=True, exist_ok=True)
            needed = role in {'train', 'test'} or method == 'Standing residual HGB'
            # Calibration-only changes leave the other point-model test outputs reusable.
            params = {**cfg['hgb'], 'random_state': MS}
            replication_delta = None
            start = time.perf_counter()
            cached = destination / 'predictions.npz'
            if cached.exists():
                assert json.loads((destination / 'roles.json').read_text()) == roles
                with np.load(cached) as saved:
                    assert all(np.array_equal(saved['baseline_' + k], v) for k, v in baseline.items())
                    changed = {k[len('variant_'):]: saved[k].copy() for k in saved.files if k.startswith('variant_')}
                if needed:
                    fits += 1
                replication_delta = None
            elif needed:
                train = new['train'] if role == 'train' else old['train']
                with threadpool_limits(limits=1):
                    model = HistGradientBoostingRegressor(**params)
                    model.fit(ns['model_features'](train), train.bo_rb_stb.to_numpy() - core.base(ns, train, method))
                    changed = {k + '_prediction': np.maximum(1, model.predict(ns['model_features'](new[k])) + core.base(ns, new[k], method)) for k in ['calibration', 'test']}
                    if role != 'train':
                        replication_delta = max(float(np.max(abs(np.maximum(1, model.predict(ns['model_features'](old[k])) + core.base(ns, old[k], method)) - baseline[k + '_prediction']))) for k in ['calibration', 'test'])
                        assert replication_delta < 2e-12, (rg, method, replication_delta)
                fits += 1
            else:
                changed = {'test_prediction': baseline['test_prediction'].copy()}
            np.savez_compressed(destination / 'predictions.npz', **{'baseline_' + k: v for k, v in baseline.items()}, **{'variant_' + k: v for k, v in changed.items()})
            core.dump(destination / 'roles.json', roles)
            records.append({'scope': 'regional', 'region': rg, 'method': method, 'record_role': role,
                            'fit': int(needed), 'origin': 'changed_training' if role == 'train' else 'same_training_reconstruction' if needed else 'unchanged_test_prediction_reuse',
                            'baseline_prediction_sha256': rec['prediction_sha256'], 'replication_max_abs_delta': replication_delta,
                            'same_training_check': 'prior invocation passed <2e-12' if cached.exists() and needed and role != 'train' else 'current invocation or changed training',
                            'seconds': time.perf_counter() - start, 'roles': roles,
                            'output': destination.relative_to(R).as_posix(), 'prediction_sha256': core.sha(destination / 'predictions.npz')})
            for name, frame, arr in [('compilation', old['test'], baseline['test_prediction']), ('source_value_variant', new['test'], changed['test_prediction'])]:
                y = frame.bo_rb_stb.to_numpy()
                rows.append(dict(variant=name, region=rg, method=method, rows=len(y), mae=float(np.mean(abs(arr - y)))))
            if method == 'Standing residual HGB':
                for name, frames, arr in [('compilation', old, baseline), ('source_value_variant', new, changed)]:
                    tr, ca, te = [frames[k] for k in ['train', 'calibration', 'test']]
                    for nominal in cfg['nominal_levels']:
                        for im, (lo, hi) in intervals(ns, tr, ca, te, arr['calibration_prediction'], arr['test_prediction'], nominal).items():
                            regional.append(dict(variant=name, region=rg, method=im, nominal=nominal, **metric(te.bo_rb_stb.to_numpy(), lo, hi, nominal)))
                            endpoints.append(pd.DataFrame({'scope': 'regional', 'variant': name, 'group': rg, 'method': im, 'nominal': nominal, 'row_id': te.row_id.to_numpy(), 'truth': te.bo_rb_stb.to_numpy(), 'lower': lo, 'upper': hi}))
        for method in core.EMPIRICAL:
            for name, frame in [('compilation', old['test']), ('source_value_variant', new['test'])]:
                rows.append(dict(variant=name, region=rg, method=method, rows=len(frame), mae=float(np.mean(abs(core.base(ns, frame, method) - frame.bo_rb_stb.to_numpy())))))
        print('regional', rg, 'cumulative fits', fits, flush=True)
    point = pd.DataFrame(rows)
    point.to_csv(OUT / 'REGIONAL_POINT_BY_REGION.csv', index=False)
    summary = []
    for (name, method), g in point.groupby(['variant', 'method']):
        summary.append(dict(variant=name, method=method, pooled_mae=np.average(g.mae, weights=g.rows), region_equal_mae=g.mae.mean()))
    pd.DataFrame(summary).to_csv(OUT / 'REGIONAL_POINT_SUMMARY.csv', index=False)
    regional = pd.DataFrame(regional)
    frozen = pd.read_csv(original_root / 'results/INTERVAL_REGION_METRICS.csv')
    frozen = frozen[(frozen.protocol == 'purged_exact_v1') & (frozen.split_seed == SEED) & (frozen.rule == 'small_local_global_fallback')]
    comparison = regional[regional.variant.eq('compilation')].merge(frozen, left_on=['region', 'method', 'nominal'], right_on=['target_region', 'method', 'nominal'], validate='one_to_one', suffixes=('_replay', '_saved'))
    maximum = max(float(np.max(abs(comparison[k + '_replay'] - comparison[k + '_saved']))) for k in ['coverage', 'mean_width', 'interval_score'])
    assert maximum < 2e-12
    regional.to_csv(OUT / 'REGIONAL_INTERVAL_BY_REGION.csv', index=False)
    grouped = regional.groupby(['variant', 'method', 'nominal']).agg(region_equal_coverage=('coverage', 'mean'), worst_region_coverage=('coverage', 'min'), region_equal_width=('mean_width', 'mean'), region_equal_score=('interval_score', 'mean')).reset_index()
    grouped.to_csv(OUT / 'REGIONAL_INTERVAL_SUMMARY.csv', index=False)
    env = physical_purge.functions()
    source = pd.read_csv(M / 'results/PHYSICAL_ALL_SCENARIOS.csv')
    tasks = source[source.scenario.eq('default')].drop_duplicates('prediction_cache')
    phys = []
    for row in tasks.itertuples():
        folder = M / row.prediction_cache
        rec = json.loads((folder / 'record.json').read_text())
        roles = rec['identity']['roles']
        b0, b1 = d.set_index('row_id', drop=False), variant.set_index('row_id', drop=False)
        old, new = [{k: b.loc[ids].copy() for k, ids in roles.items()} for b in [b0, b1]]
        with np.load(folder / 'predictions.npz') as a:
            baseline = {k: a[k].copy() for k in ['calibration_prediction', 'test_prediction']}
        role = next(k for k, v in roles.items() if 'Africa:75' in v)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            model = env['fit_model'](new['train'])
            changed = {k + '_prediction': np.maximum(1, env['standing_style_bo'](new[k]).to_numpy() + model.predict(env['features'](new[k]))) for k in ['calibration', 'test']}
            delta = None
            if role != 'train':
                delta = max(float(np.max(abs(np.maximum(1, env['standing_style_bo'](old[k]).to_numpy() + model.predict(env['features'](old[k]))) - baseline[k + '_prediction']))) for k in ['calibration', 'test'])
                assert delta < 2e-12
        fits += 1
        destination = RUN / 'physical' / core.safe(row.cell)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / 'predictions.npz', **{'baseline_' + k: v for k, v in baseline.items()}, **{'variant_' + k: v for k, v in changed.items()})
        core.dump(destination / 'roles.json', roles)
        records.append({'scope': 'physical', 'cell': row.cell, 'record_role': role, 'fit': 1, 'replication_max_abs_delta': delta, 'roles': roles,
                        'output': destination.relative_to(R).as_posix(), 'prediction_sha256': core.sha(destination / 'predictions.npz'), 'seconds': time.perf_counter() - start})
        for name, frames, arr in [('compilation', old, baseline), ('source_value_variant', new, changed)]:
            for f in frames.values():
                api = env['api_gravity'](f.oil_relative_density)
                f['api_group'] = np.select([api <= 30, api > 40], ['Heavy', 'Light'], default='Medium')
                f['temp_group'] = pd.cut(f.temperature_f, [-np.inf, 180, 240, np.inf], labels=['Cool', 'Warm', 'Hot']).astype(str)
                f['cell'] = f.api_group + '/' + f.temp_group
            tr, ca, te = [frames[k] for k in ['train', 'calibration', 'test']]
            def scale(frame):
                distance = np.zeros(len(frame))
                for col in core.FEATURES[:4]:
                    low, high = tr[col].quantile([.01, .99])
                    iqr = max(float(tr[col].quantile(.75) - tr[col].quantile(.25)), 1e-6)
                    distance += np.maximum(0, low - frame[col].to_numpy()) / iqr + np.maximum(0, frame[col].to_numpy() - high) / iqr
                return .02 + np.std(env['formula_matrix'](frame), axis=1) + .05 * distance
            sc, st = scale(ca), scale(te)
            scores = abs(ca.bo_rb_stb.to_numpy() - arr['calibration_prediction']) / np.maximum(sc, 1e-9)
            gq = core.quantile(scores, .9, 'legacy_cap')
            for method, col in [('Global spread/OOD', None), ('API shrinkage', 'api_group'), ('Temperature shrinkage', 'temp_group'), ('Joint shrinkage', 'cell')]:
                mult = np.full(len(te), gq)
                if col:
                    for group in te[col].unique():
                        values = scores[ca[col].to_numpy() == group]
                        n = len(values)
                        raw = gq if n == 0 or np.ceil((n + 1) * .9) > n else core.quantile(values, .9, 'legacy_cap')
                        mult[te[col].to_numpy() == group] = (n * raw + 20 * gq) / (n + 20) if n else gq
                lo, hi = arr['test_prediction'] - st * mult, arr['test_prediction'] + st * mult
                phys.append(dict(variant=name, cell=row.cell, method=method, point_mae=float(np.mean(abs(arr['test_prediction'] - te.bo_rb_stb.to_numpy()))), **metric(te.bo_rb_stb.to_numpy(), lo, hi, .9)))
                endpoints.append(pd.DataFrame({'scope': 'physical', 'variant': name, 'group': row.cell, 'method': method, 'nominal': .9, 'row_id': te.row_id.to_numpy(), 'truth': te.bo_rb_stb.to_numpy(), 'lower': lo, 'upper': hi}))
        print('physical', row.cell, 'cumulative fits', fits, flush=True)
    phys = pd.DataFrame(phys)
    phys.to_csv(OUT / 'PHYSICAL_DEFAULT_BY_CELL.csv', index=False)
    phys.groupby(['variant', 'method']).agg(equal_cell_coverage=('coverage', 'mean'), worst_cell_coverage=('coverage', 'min'), equal_cell_width=('mean_width', 'mean'), equal_cell_score=('interval_score', 'mean'), equal_cell_mae=('point_mae', 'mean')).reset_index().to_csv(OUT / 'PHYSICAL_DEFAULT_SUMMARY.csv', index=False)
    frozen = source[(source.scenario == 'default') & (source.rule == 'small_local_global_fallback')]
    compare = phys[phys.variant.eq('compilation')].merge(frozen, on=['cell', 'method'], suffixes=('_replay', '_saved'), validate='one_to_one')
    max_physical_delta = max(float(np.max(abs(compare[k + '_replay'] - compare[k + '_saved']))) for k in ['coverage', 'mean_width', 'interval_score'])
    assert max_physical_delta < 2e-12
    pd.concat(endpoints, ignore_index=True).to_csv(OUT / 'INTERVAL_ENDPOINTS.csv.gz', index=False, compression='gzip')
    assert fits == 40
    core.dump(R / 'records/AFRICA75_RUN.json', {'fits': fits, 'regional_fits': 32, 'physical_fits': 8,
        'reused_original_regional_tasks': 40, 'unchanged_regional_test_task_reuse': 8,
        'same_training_reconstruction_fits': 8, 'changed_training_fits': 32,
        'regional_baseline_interval_max_abs_delta': maximum, 'physical_baseline_interval_max_abs_delta': max_physical_delta,
        'plan_sha256': core.sha(R / 'configs/AFRICA75_PLAN.json'), 'variant_data_sha256': core.sha(OUT / 'data_gas0676.csv'),
        'main_data_sha256_after': core.sha(M / 'inputs/data.csv'), 'tasks': records})
    print('COMPLETE: 40 fits; compilation preserved.', flush=True)


if __name__ == '__main__':
    main()
