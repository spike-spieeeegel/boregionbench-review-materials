"""Verify stored physical roles and endpoints without fitting or rendering."""
from core import *


def main():
    d, cfg, ns, manifests = load()
    data = d.set_index('row_id', drop=False)
    exact = dict(zip(d.row_id, d.groupby(FEATURES[:4] + ['bo_rb_stb'], sort=False).ngroup()))
    plan = json.loads((R / 'configs/PHYSICAL_EXACT_PLAN.json').read_text())
    count_new, count_reused = 0, 0
    records = {}
    for path in sorted((R / 'physical_predictions').glob('*/record.json')):
        rec = json.loads(path.read_text())
        assert digest(rec['identity']) == rec['cache_key']
        assert sha(path.with_name('predictions.npz')) == rec['prediction_sha256']
        roles = rec['identity']['roles']
        for a, b in [('train', 'calibration'), ('train', 'test'), ('calibration', 'test')]:
            assert set(roles[a]).isdisjoint(roles[b])
            assert {exact[x] for x in roles[a]}.isdisjoint({exact[x] for x in roles[b]})
        source = next(t for t in plan['tasks'] if t['parent_key'] == rec['identity']['parent_key'])
        assert roles == source['roles']
        if rec['actual_fits']:
            count_new += 1
            assert rec['excluded']['train'] == ['North Sea:8']
        else:
            count_reused += 1
            assert rec['prediction_sha256'] == rec['parent_prediction_sha256']
        with np.load(path.with_name('predictions.npz')) as a:
            for role in ['calibration', 'test']:
                assert len(a[role + '_prediction']) == len(roles[role])
        records[path.parent.name] = rec
    assert count_new == 32 and count_reused == 5
    result = pd.read_csv(R / 'results/PHYSICAL_ALL_SCENARIOS.csv')
    assert len(result) == 552
    max_error = 0.
    for row in result.itertuples():
        key = pathlib.PurePosixPath(row.prediction_cache).name
        rec = records[key]
        truth = data.loc[rec['identity']['roles']['test'], 'bo_rb_stb'].to_numpy()
        folder = R / 'physical_intervals' / row.scenario / row.rule / safe(row.cell)
        with np.load(folder / (safe(row.method) + '.npz')) as a:
            lo, hi = a['lower'], a['upper']
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()
        coverage = (lo <= truth) & (truth <= hi)
        values = [coverage.mean(), (hi - lo).mean(),
                  (hi - lo + 20 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))).mean()]
        error = max(abs(a - b) for a, b in zip(values, [row.coverage, row.mean_width, row.interval_score]))
        assert error < 1e-12 and int(coverage.sum()) == row.covered
        max_error = max(error, max_error)
        if row.method == 'Joint shrinkage':
            with np.load(folder / 'Global_spread_OOD.npz') as a:
                assert np.array_equal(lo, a['lower']) and np.array_equal(hi, a['upper'])
    report = {'unique_new_fits_verified': count_new, 'parent_predictions_reused': count_reused,
              'cross_role_record_or_exact_group_overlap_after': 0,
              'interval_cases_recomputed': len(result), 'maximum_metric_difference': max_error,
              'Joint_equals_Global_all_cases': True, 'verification_new_fits': 0,
              'new_compile_or_render': 0}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
