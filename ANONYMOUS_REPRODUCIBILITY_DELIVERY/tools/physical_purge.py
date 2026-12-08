"""Bounded physical exact-group separation, preserving calibration and target roles."""
import argparse
import ast
import time

from core import *

PARENT = R.parents[1] / 'BoRegionBench_IJOGCT_EXEC04_20261207' / 'experiments'
KEYS = FEATURES[:4] + ['bo_rb_stb']


def diagnose():
    d, cfg, ns, manifests = load()
    groups = dict(zip(d.row_id, d.groupby(KEYS, sort=False).ngroup()))
    tasks = []
    for path in sorted((PARENT / 'physical_predictions').glob('*/record.json')):
        record = json.loads(path.read_text())
        assert record['prediction_sha256'] == sha(path.with_name('predictions.npz'))
        old = record['identity']['roles']
        test_groups = {groups[x] for x in old['test']}
        calibration = [x for x in old['calibration'] if groups[x] not in test_groups]
        cal_groups = {groups[x] for x in calibration}
        train = [x for x in old['train'] if groups[x] not in test_groups | cal_groups]
        new = {'train': train, 'calibration': calibration, 'test': old['test']}
        exclusions = {role: [x for x in old[role] if x not in new[role]] for role in old}
        for a, b in [('train', 'calibration'), ('train', 'test'), ('calibration', 'test')]:
            assert {groups[x] for x in new[a]}.isdisjoint({groups[x] for x in new[b]})
        tasks.append({'parent_key': path.parent.name, 'parent_record_sha256': sha(path),
                      'parent_prediction_sha256': record['prediction_sha256'],
                      'old_roles': old, 'roles': new, 'excluded': exclusions,
                      'affected': old != new, 'parent_identity': record['identity']})
    assert len(tasks) == 37 and sum(t['affected'] for t in tasks) == 32
    old_results = pd.read_csv(PARENT / 'results/PHYSICAL_ALL_SCENARIOS.csv')
    default = old_results[old_results.scenario.eq('default')].drop_duplicates('prediction_cache')
    affected = {x['parent_key'] for x in tasks if x['affected']}
    assert len(default) == 8
    assert sum(pathlib.PurePosixPath(x).name in affected for x in default.prediction_cache) == 7
    assert all(not t['excluded']['calibration'] and not t['excluded']['test'] for t in tasks)
    assert all(t['excluded']['train'] == ['North Sea:8'] for t in tasks if t['affected'])
    plan = {'protocol': 'physical_purged_exact_v1', 'precedence': 'target > calibration > fitting',
            'definition': KEYS, 'no_reassignment_or_resampling': True, 'unique_tasks': 37,
            'affected_tasks': 32, 'unaffected_reuse': 5, 'default_affected': 7,
            'fit_budget': 32, 'data_sha256': sha(R / 'inputs/data.csv'),
            'frozen_code_sha256': sha(R / 'inputs/physical_exp018_tau20_compat.py'),
            'driver_sha256': sha(__file__), 'tasks': tasks}
    dest = R / 'configs/PHYSICAL_EXACT_PLAN.json'
    if dest.exists():
        assert json.loads(dest.read_text()) == plan, 'Frozen plan changed'
    else:
        dump(dest, plan)
    summary = [{**{k: t[k] for k in ['parent_key', 'affected']},
                **{role + '_before': len(t['old_roles'][role]) for role in ['train', 'calibration', 'test']},
                **{role + '_after': len(t['roles'][role]) for role in ['train', 'calibration', 'test']},
                'excluded_train': '|'.join(t['excluded']['train']), 'exact_cross_role_after': 0}
               for t in tasks]
    (R / 'results').mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(R / 'results/PHYSICAL_EXACT_TASK_DIAGNOSTIC.csv', index=False)
    print('PHYSICAL_PLAN_FROZEN 32 affected / 5 unchanged; default 7 / 8', flush=True)
    return d, plan


def functions():
    source = R / 'inputs/physical_exp018_tau20_compat.py'
    env = {'np': np, 'pd': pd, 'HistGradientBoostingRegressor': HistGradientBoostingRegressor}
    names = {'api_gravity', 'standing_style_bo', 'vazquez_beggs_style_bo', 'glaso_style_bo',
             'formula_matrix', 'features', 'fit_model', 'predict'}
    for node in ast.parse(source.read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'frozen_physical', 'exec'), env)
    return env


def run():
    d, plan = diagnose()
    byid, env = d.set_index('row_id', drop=False), functions()
    new_fits = 0
    task_map = {}
    for task in plan['tasks']:
        roles = task['roles']
        identity = {'protocol': plan['protocol'], 'data': plan['data_sha256'],
                    'frozen_code': plan['frozen_code_sha256'], 'driver': sha(__file__),
                    'parent_key': task['parent_key'], 'roles': roles,
                    'environment': environment(), 'point_model': task['parent_identity']['predictor']}
        key = digest(identity)
        dest = R / 'physical_predictions' / key
        record_path = dest / 'record.json'
        if record_path.exists():
            rec = json.loads(record_path.read_text())
            assert rec['cache_key'] == key and rec['prediction_sha256'] == sha(dest / 'predictions.npz')
            task_map[task['parent_key']] = dest
            continue
        dest.mkdir(parents=True, exist_ok=True)
        if task['affected']:
            tr, ca, te = [byid.loc[roles[r]].copy() for r in ['train', 'calibration', 'test']]
            start = time.perf_counter()
            with threadpool_limits(limits=1):
                model = env['fit_model'](tr)
                fit_seconds = time.perf_counter() - start
                tick = time.perf_counter()
                raw_ca = env['standing_style_bo'](ca).to_numpy() + model.predict(env['features'](ca))
                raw_te = env['standing_style_bo'](te).to_numpy() + model.predict(env['features'](te))
                prediction_seconds = time.perf_counter() - tick
            arr = {'calibration_prediction': np.maximum(1., raw_ca),
                   'test_prediction': np.maximum(1., raw_te),
                   'calibration_raw_prediction': raw_ca, 'test_raw_prediction': raw_te}
            np.savez_compressed(dest / 'predictions.npz', **arr)
            new_fits += 1
            assert new_fits <= 32
            origin = 'EXEC05_new_fit'
        else:
            import shutil
            shutil.copy2(PARENT / 'physical_predictions' / task['parent_key'] / 'predictions.npz', dest / 'predictions.npz')
            fit_seconds, prediction_seconds, origin = 0., 0., 'EXEC04_unchanged_roles_reused'
        dump(record_path, {'identity': identity, 'cache_key': key, 'actual_fits': int(task['affected']),
                           'prediction_sha256': sha(dest / 'predictions.npz'), 'origin': origin,
                           'fit_seconds': fit_seconds, 'prediction_seconds': prediction_seconds,
                           'parent_prediction_sha256': task['parent_prediction_sha256'],
                           'excluded': task['excluded']})
        task_map[task['parent_key']] = dest
        print(origin, len(task_map), '/37', flush=True)
    calculate_intervals(d, env, task_map)
    dump(R / 'records/PHYSICAL_EXEC05_RUN.json', {'new_fits_this_invocation': new_fits,
        'unique_authorized_new_fits': 32, 'unchanged_parent_prediction_reuse': 5,
        'tasks': 37, 'protocol': plan['protocol'], 'regional_or_api_fits': 0,
        'no_resampling_or_role_movement': True, 'driver_sha256': sha(__file__), 'environment': environment()})


def calculate_intervals(d, env, task_map):
    old = pd.read_csv(PARENT / 'results/PHYSICAL_ALL_SCENARIOS.csv')
    scenarios = json.loads((R / 'configs/sensitivity.json').read_text())['physical']['scenarios']
    api = env['api_gravity'](d.oil_relative_density)
    out, events, compositions = [], [], []
    byid = d.set_index('row_id', drop=False)
    for scenario in scenarios:
        frame = d.copy()
        frame['api_group'] = np.select([api <= scenario['api'][0], api > scenario['api'][1]], ['Heavy', 'Light'], default='Medium')
        frame['temp_group'] = pd.cut(frame.temperature_f, [-np.inf, *scenario['temperature'], np.inf], labels=['Cool', 'Warm', 'Hot']).astype(str)
        frame['cell'] = frame.api_group + '/' + frame.temp_group
        grouped = frame.set_index('row_id', drop=False)
        for cell, te0 in frame.groupby('cell'):
            compositions.append({'scenario': scenario['name'], 'cell': cell, 'rows': len(te0),
                                 'eligible': len(te0) >= scenario['min_n'], 'regions': te0.region.nunique(),
                                 'row_ids': '|'.join(te0.row_id)})
            if len(te0) < scenario['min_n']:
                continue
            source = old[(old.scenario == scenario['name']) & (old.cell == cell)].prediction_cache.unique()
            assert len(source) == 1
            dest = task_map[pathlib.PurePosixPath(source[0]).name]
            rec = json.loads((dest / 'record.json').read_text())
            roles = rec['identity']['roles']
            tr, ca, te = [grouped.loc[roles[r]].copy() for r in ['train', 'calibration', 'test']]
            assert list(te.row_id) == list(te0.row_id)
            with np.load(dest / 'predictions.npz') as a:
                cp, tp = a['calibration_prediction'], a['test_prediction']
            def scale(x):
                distance = np.zeros(len(x))
                for col in FEATURES[:4]:
                    lo, hi = tr[col].quantile([scenario['ood_quantile'], 1 - scenario['ood_quantile']])
                    iqr = max(float(tr[col].quantile(.75) - tr[col].quantile(.25)), 1e-6)
                    distance += np.maximum(0, lo - x[col].to_numpy()) / iqr + np.maximum(0, x[col].to_numpy() - hi) / iqr
                return .02 + np.std(env['formula_matrix'](x), axis=1) + .05 * distance
            sc, st = scale(ca), scale(te)
            scores = abs(ca.bo_rb_stb.to_numpy() - cp) / np.maximum(sc, 1e-9)
            gq = quantile(scores, .9, 'legacy_cap')
            assert int(np.ceil((len(scores) + 1) * .9)) <= len(scores)
            y = te.bo_rb_stb.to_numpy()
            for rule in ['legacy_cap', 'small_local_global_fallback']:
                for method, col in [('Global spread/OOD', None), ('API shrinkage', 'api_group'),
                                    ('Temperature shrinkage', 'temp_group'), ('Joint shrinkage', 'cell')]:
                    multiplier = np.full(len(te), gq)
                    if col:
                        for group in te[col].unique():
                            values = scores[ca[col].to_numpy() == group]
                            n = len(values)
                            k = int(np.ceil((n + 1) * .9))
                            fallback = n == 0 or (rule == 'small_local_global_fallback' and k > n)
                            raw = gq if fallback else quantile(values, .9, 'legacy_cap')
                            q = (n * raw + 20 * gq) / (n + 20) if n else gq
                            multiplier[te[col].to_numpy() == group] = q
                            events.append({'scenario': scenario['name'], 'cell': cell, 'rule': rule,
                                           'method': method, 'group': group, 'n': n, 'rank': k,
                                           'empty': n == 0, 'rank_insufficient_nonempty': bool(n and k > n),
                                           'global_fallback': fallback})
                    half = st * multiplier
                    lo, hi = tp - half, tp + half
                    cover = (lo <= y) & (y <= hi)
                    score = 2 * half + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                    out.append({'protocol': 'physical_purged_exact_v1', 'scenario': scenario['name'],
                                'rule': rule, 'cell': cell, 'method': method, 'rows': len(te),
                                'covered': int(cover.sum()), 'mae': float(abs(tp - y).mean()),
                                'coverage': float(cover.mean()), 'mean_width': float((2 * half).mean()),
                                'interval_score': float(score.mean()), 'prediction_cache': dest.relative_to(R).as_posix()})
                    path = R / 'physical_intervals' / scenario['name'] / rule / safe(cell)
                    path.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path / (safe(method) + '.npz'), lower=lo, upper=hi)
    result = pd.DataFrame(out)
    assert len(result) == len(old) == 552
    result.to_csv(R / 'results/PHYSICAL_ALL_SCENARIOS.csv', index=False)
    pd.DataFrame(events).to_csv(R / 'results/PHYSICAL_RANK_EVENTS.csv', index=False)
    pd.DataFrame(compositions).to_csv(R / 'results/PHYSICAL_COMPOSITIONS.csv', index=False)
    summary = result.groupby(['scenario', 'rule', 'method']).agg(cells=('cell', 'nunique'), rows=('rows', 'sum'),
        equal_cell_coverage=('coverage', 'mean'), worst_cell_coverage=('coverage', 'min'),
        equal_cell_width=('mean_width', 'mean'), equal_cell_score=('interval_score', 'mean')).reset_index()
    summary.to_csv(R / 'results/PHYSICAL_SUMMARIES.csv', index=False)
    delta = result.merge(old, on=['scenario', 'rule', 'cell', 'method'], suffixes=('_new', '_old'), validate='one_to_one')
    for col in ['mae', 'coverage', 'mean_width', 'interval_score']:
        delta[col + '_change'] = delta[col + '_new'] - delta[col + '_old']
    delta.to_csv(R / 'results/PHYSICAL_PAIRED_CHANGE.csv', index=False)
    print(summary[(summary.scenario == 'default') & (summary.rule == 'small_local_global_fallback')].to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['diagnose', 'run'], required=True)
    args = parser.parse_args()
    diagnose() if args.phase == 'diagnose' else run()
