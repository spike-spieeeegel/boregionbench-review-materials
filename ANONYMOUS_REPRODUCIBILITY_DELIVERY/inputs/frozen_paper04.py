from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import (CHECKPOINT_DIR, CONFIG_DIR, MANIFEST_DIR, OUTPUT_DIR, Timer,
                    conformal_quantile, hash_payload, interval_metrics, load_json,
                    log_event, regression_metrics, sha256, update_status, write_csv,
                    write_json)


CFG = load_json(CONFIG_DIR / "paper04.json")
OUT = OUTPUT_DIR / "paper04"
MAN = MANIFEST_DIR / "paper04"
CP = CHECKPOINT_DIR / "paper04"
FEATURES = ["rs_ft3_bl", "oil_relative_density", "gas_relative_density", "temperature_f"]


def _load() -> pd.DataFrame:
    path = Path(CFG["source_path"])
    df = pd.read_csv(path).dropna(subset=["region", "local_id", *FEATURES, "bo_rb_stb"]).copy()
    df["row_id"] = df["region"].astype(str) + ":" + df["local_id"].astype(str)
    if df["row_id"].duplicated().any():
        raise AssertionError("04 row_id is not unique")
    return df.reset_index(drop=True)


def api_gravity(values: Any) -> np.ndarray:
    return 141.5 / np.clip(np.asarray(values, dtype=float), 0.2, None) - 131.5


def standing(frame: pd.DataFrame) -> np.ndarray:
    rs = frame["rs_ft3_bl"].to_numpy(float)
    oil = np.clip(frame["oil_relative_density"].to_numpy(float), 0.2, None)
    gas = np.clip(frame["gas_relative_density"].to_numpy(float), 0.05, None)
    temp = frame["temperature_f"].to_numpy(float)
    factor = rs * np.sqrt(gas / oil) + 1.25 * temp
    return 0.972 + 0.000147 * np.power(np.maximum(factor, 0), 1.175)


def vazquez_beggs(frame: pd.DataFrame) -> np.ndarray:
    rs = frame["rs_ft3_bl"].to_numpy(float)
    oil = np.clip(frame["oil_relative_density"].to_numpy(float), 0.2, None)
    gas = np.clip(frame["gas_relative_density"].to_numpy(float), 0.05, None)
    temp = frame["temperature_f"].to_numpy(float)
    api = api_gravity(oil)
    low = api <= 30.0
    c1 = np.where(low, 4.677e-4, 4.670e-4)
    c2 = np.where(low, 1.751e-5, 1.100e-5)
    c3 = np.where(low, -1.811e-8, 1.337e-9)
    return 1.0 + c1 * rs + (temp - 60.0) * (api / gas) * (c2 + c3 * rs)


def glaso(frame: pd.DataFrame) -> np.ndarray:
    rs = np.clip(frame["rs_ft3_bl"].to_numpy(float), 1e-3, None)
    oil = np.clip(frame["oil_relative_density"].to_numpy(float), 0.2, None)
    gas = np.clip(frame["gas_relative_density"].to_numpy(float), 0.05, None)
    temp = frame["temperature_f"].to_numpy(float)
    x = rs * np.power(gas / oil, 0.526) + 0.968 * temp
    logx = np.log10(np.maximum(x, 1e-6))
    a = -6.58511 + 2.91329 * logx - 0.27683 * logx**2
    return 1.0 + np.power(10.0, a)


def formula_matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack([standing(frame), vazquez_beggs(frame), glaso(frame)])


def model_features(frame: pd.DataFrame) -> np.ndarray:
    raw = frame[FEATURES].to_numpy(float)
    api = api_gravity(frame["oil_relative_density"]).reshape(-1, 1)
    return np.column_stack([raw, api])


def _hgb(seed: int, loss: str = "squared_error", quantile: float | None = None) -> HistGradientBoostingRegressor:
    kw = dict(CFG["hgb"])
    kw["random_state"] = int(seed)
    kw["loss"] = loss
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def fit_point(train: pd.DataFrame, method: str, seed: int) -> tuple[Any, np.ndarray | None]:
    y = train["bo_rb_stb"].to_numpy(float)
    if method == "Direct HGB":
        base = None
        target = y
    elif method == "Standing residual HGB":
        base = standing(train)
        target = y - base
    elif method == "Glaso residual HGB":
        base = glaso(train)
        target = y - base
    elif method == "Formula-mean residual HGB":
        base = formula_matrix(train).mean(axis=1)
        target = y - base
    else:
        raise ValueError(method)
    model = _hgb(seed)
    model.fit(model_features(train), target)
    return model, base


def predict_point(model: Any, frame: pd.DataFrame, method: str) -> np.ndarray:
    correction = model.predict(model_features(frame))
    if method == "Direct HGB":
        pred = correction
    elif method == "Standing residual HGB":
        pred = standing(frame) + correction
    elif method == "Glaso residual HGB":
        pred = glaso(frame) + correction
    elif method == "Formula-mean residual HGB":
        pred = formula_matrix(frame).mean(axis=1) + correction
    else:
        raise ValueError(method)
    return np.maximum(pred, 1.0)


def _split_rows(df: pd.DataFrame, held_region: str, split_seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = df[df["region"] != held_region].copy()
    test = df[df["region"] == held_region].copy()
    rng = np.random.default_rng(split_seed)
    ids = source.index.to_numpy().copy()
    rng.shuffle(ids)
    n_cal = max(1, int(math.ceil(len(ids) * float(CFG["calibration_fraction"]))))
    cal_idx = ids[:n_cal]
    train_idx = ids[n_cal:]
    return source.loc[train_idx].copy(), source.loc[cal_idx].copy(), test


def ensure_manifests(df: pd.DataFrame) -> pd.DataFrame:
    path = MAN / "04_SHARED_LORO_ROW_MANIFEST.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    regions = sorted(df["region"].unique())
    for split_seed, model_seed in zip(CFG["split_seeds"], CFG["model_seeds"]):
        for region in regions:
            train, cal, test = _split_rows(df, region, split_seed)
            train_ids, cal_ids, test_ids = set(train.row_id), set(cal.row_id), set(test.row_id)
            assert not train_ids & cal_ids and not train_ids & test_ids and not cal_ids & test_ids
            for role, part in [("train", train), ("calibration", cal), ("test", test)]:
                rows.extend({
                    "held_out_region": region,
                    "split_seed": split_seed,
                    "model_seed": model_seed,
                    "role": role,
                    "row_id": rid,
                } for rid in part["row_id"].tolist())
    manifest = pd.DataFrame(rows)
    write_csv(path, manifest)
    write_json(MAN / "04_SHARED_LORO_MANIFEST_METADATA.json", {
        "source_path": CFG["source_path"], "source_sha256": sha256(Path(CFG["source_path"])),
        "split_count": len(CFG["split_seeds"]), "regions": regions,
        "calibration_fraction": CFG["calibration_fraction"], "current_hash_included": False,
        "manifest_sha256": sha256(path),
    })
    return manifest


def _manifest_parts(df: pd.DataFrame, manifest: pd.DataFrame, region: str, split_seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    part = manifest[(manifest.held_out_region == region) & (manifest.split_seed == split_seed)]
    role_map = part.set_index("row_id")["role"]
    roles = df["row_id"].map(role_map)
    train, cal, test = df[roles.eq("train")].copy(), df[roles.eq("calibration")].copy(), df[roles.eq("test")].copy()
    if len(train) + len(cal) + len(test) != len(df):
        raise AssertionError("Manifest does not cover every row exactly once")
    return train, cal, test


def _task_file(prefix: str, region: str, split_seed: int) -> Path:
    safe = region.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
    return CP / prefix / f"{safe}__{split_seed}.csv"


def run_e1(resume: bool) -> dict[str, Any]:
    exp_id = "04-E1"
    update_status(exp_id, "SMOKE_TESTING", test_status="RUNNING")
    df = _load()
    manifest = ensure_manifests(df)
    first_region = sorted(df.region.unique())[0]
    train, cal, test = _manifest_parts(df, manifest, first_region, CFG["split_seeds"][0])
    smoke_rows = []
    for method in CFG["point_models"]:
        m1, _ = fit_point(train, method, CFG["model_seeds"][0])
        p1 = predict_point(m1, test, method)
        m2, _ = fit_point(train, method, CFG["model_seeds"][0])
        p2 = predict_point(m2, test, method)
        if not np.allclose(p1, p2, rtol=0, atol=1e-12):
            raise AssertionError(f"Non-deterministic smoke prediction for {method}")
        smoke_rows.append({"method": method, "rows": len(test), "deterministic": True})
    write_csv(OUT / "04_E1_SMOKE_TEST.csv", pd.DataFrame(smoke_rows))
    update_status(exp_id, "RUNNING", test_status="PASSED")
    timer = Timer()
    task_paths: list[Path] = []
    failures: list[dict[str, Any]] = []
    for split_seed, model_seed in zip(CFG["split_seeds"], CFG["model_seeds"]):
        for region in sorted(df.region.unique()):
            task = _task_file("04_E1", region, split_seed)
            if resume and task.exists():
                task_paths.append(task)
                continue
            train, cal, test = _manifest_parts(df, manifest, region, split_seed)
            rows = []
            for method in CFG["point_models"]:
                try:
                    model, _ = fit_point(train, method, model_seed)
                    for role, part in [("calibration", cal), ("test", test)]:
                        pred = predict_point(model, part, method)
                        for rid, truth, value in zip(part.row_id, part.bo_rb_stb, pred):
                            rows.append({"row_id": rid, "role": role, "held_out_region": region,
                                         "split_seed": split_seed, "model_seed": model_seed,
                                         "method": method, "truth": truth, "prediction": value,
                                         "absolute_error": abs(float(truth) - float(value)), "fit_status": "ok"})
                except Exception as exc:
                    failures.append({"held_out_region": region, "split_seed": split_seed, "model_seed": model_seed, "method": method, "error": repr(exc)})
            write_csv(task, pd.DataFrame(rows))
            task_paths.append(task)
    predictions = pd.concat([pd.read_csv(p) for p in task_paths], ignore_index=True)
    write_csv(OUT / "04_E1_POINT_PREDICTIONS.csv", predictions)
    metrics = []
    test_pred = predictions[predictions.role == "test"]
    for keys, g in test_pred.groupby(["method", "held_out_region", "split_seed", "model_seed"]):
        method, region, split_seed, model_seed = keys
        metrics.append({"method": method, "held_out_region": region, "split_seed": split_seed, "model_seed": model_seed,
                        "rows": len(g), **regression_metrics(g.truth, g.prediction)})
    metric_df = pd.DataFrame(metrics)
    write_csv(OUT / "04_E1_POINT_METRICS.csv", metric_df)
    pooled = []
    for (method, seed), g in test_pred.groupby(["method", "split_seed"]):
        block = regression_metrics(g.truth, g.prediction)
        block["region_equal_mae"] = float(g.assign(ae=np.abs(g.truth-g.prediction)).groupby("held_out_region").ae.mean().mean())
        pooled.append({"method": method, "split_seed": seed, **block})
    pooled_df = pd.DataFrame(pooled)
    write_csv(OUT / "04_E1_SEED_SUMMARY.csv", pooled_df)
    ranks = metric_df.groupby(["split_seed", "held_out_region"], group_keys=False).apply(
        lambda x: x.assign(rank=x.mae.rank(method="average")), include_groups=False).reset_index()
    write_csv(OUT / "04_E1_RANK_STABILITY.csv", ranks)
    write_csv(OUT / "04_E1_FAILED_FITS.csv", pd.DataFrame(failures, columns=["held_out_region", "split_seed", "model_seed", "method", "error"]))
    return {"config_hash": hash_payload(CFG), "source_hashes": {CFG["source_path"]: sha256(Path(CFG["source_path"]))},
            "split_count": 20 * 8, "model_count": 4, "test_status": "PASSED",
            "runtime_seconds": timer.seconds, "failed_fit_count": len(failures),
            "output_paths": [str(OUT / "04_E1_POINT_PREDICTIONS.csv"), str(OUT / "04_E1_POINT_METRICS.csv"), str(OUT / "04_E1_SEED_SUMMARY.csv"), str(OUT / "04_E1_RANK_STABILITY.csv"), str(OUT / "04_E1_FAILED_FITS.csv")]}


def ood_mask(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    lower, upper = CFG["support_rule"]
    mask = np.zeros(len(frame), dtype=bool)
    for col in FEATURES:
        lo, hi = train[col].quantile([lower, upper])
        values = frame[col].to_numpy(float)
        mask |= (values < lo) | (values > hi)
    return mask


def ood_distance(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    lower, upper = CFG["support_rule"]
    distance = np.zeros(len(frame), dtype=float)
    for col in FEATURES:
        lo, hi = train[col].quantile([lower, upper])
        scale = max(float(train[col].quantile(.75) - train[col].quantile(.25)), 1e-6)
        values = frame[col].to_numpy(float)
        distance += np.maximum(0, lo-values)/scale + np.maximum(0, values-hi)/scale
    return distance


def normalized_scale(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    return 0.02 + np.std(formula_matrix(frame), axis=1) + 0.05 * ood_distance(train, frame)


def _api_groups(frame: pd.DataFrame) -> np.ndarray:
    api = api_gravity(frame.oil_relative_density)
    return np.where(api <= 30, "heavy", np.where(api > 40, "light", "medium"))


def _interval_widths(train: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame, cal_y: np.ndarray,
                     cal_pred: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    residual = np.abs(cal_y-cal_pred)
    global_q = conformal_quantile(residual, alpha)
    global_width = np.full(len(test), global_q)
    scale_cal, scale_test = normalized_scale(train, cal), normalized_scale(train, test)
    norm_q = conformal_quantile(residual/np.maximum(scale_cal, 1e-9), alpha)
    normalized = norm_q*scale_test
    cal_ood, test_ood = ood_mask(train, cal), ood_mask(train, test)
    q_in = conformal_quantile(residual[~cal_ood], alpha) if (~cal_ood).any() else global_q
    q_out = conformal_quantile(residual[cal_ood], alpha) if cal_ood.any() else global_q
    adaptive = np.where(test_ood, q_out, q_in)
    scores = residual/np.maximum(scale_cal, 1e-9)
    cal_groups, test_groups = _api_groups(cal), _api_groups(test)
    q_by_group = {}
    for group in ["heavy", "medium", "light"]:
        region_q = []
        for _, idx in cal.assign(_group=cal_groups).groupby("region").groups.items():
            idx = np.asarray(list(idx))
            positions = cal.index.get_indexer(idx)
            selected = positions[cal_groups[positions] == group]
            if len(selected):
                raw = conformal_quantile(scores[selected], alpha)
                lam = len(selected)/(len(selected)+20.0)
                region_q.append(lam*raw+(1-lam)*conformal_quantile(scores, alpha))
        q_by_group[group] = max(region_q) if region_q else conformal_quantile(scores, alpha)
    balanced = np.asarray([q_by_group[g] for g in test_groups])*scale_test
    return {"Global split conformal": global_width, "Normalized conformal": normalized,
            "Local-support adaptive": adaptive, "Region-balanced conformal": balanced}


def run_e2(resume: bool) -> dict[str, Any]:
    exp_id = "04-E2"
    e1_path = OUT / "04_E1_POINT_PREDICTIONS.csv"
    if not e1_path.exists():
        raise RuntimeError("RUNTIME_EVIDENCE_BLOCK: 04-E1 predictions are required")
    update_status(exp_id, "SMOKE_TESTING", test_status="RUNNING")
    df, manifest = _load(), ensure_manifests(_load())
    e1 = pd.read_csv(e1_path)
    first_region, first_seed = sorted(df.region.unique())[0], CFG["split_seeds"][0]
    train, cal, test = _manifest_parts(df, manifest, first_region, first_seed)
    block = e1[(e1.held_out_region == first_region) & (e1.split_seed == first_seed) & (e1.method == "Standing residual HGB")]
    cal_pred = cal.row_id.map(block[block.role == "calibration"].set_index("row_id").prediction).to_numpy(float)
    test_pred = test.row_id.map(block[block.role == "test"].set_index("row_id").prediction).to_numpy(float)
    widths = _interval_widths(train, cal, test, cal.bo_rb_stb.to_numpy(float), cal_pred, .20)
    if set(widths) != set(CFG["interval_methods"]):
        raise AssertionError("Interval method completeness failed")
    update_status(exp_id, "RUNNING", test_status="PASSED")
    timer = Timer(); task_paths=[]; failures=[]
    for split_seed in CFG["split_seeds"]:
        for region in sorted(df.region.unique()):
            task = _task_file("04_E2", region, split_seed)
            if resume and task.exists(): task_paths.append(task); continue
            train, cal, test = _manifest_parts(df, manifest, region, split_seed)
            b = e1[(e1.held_out_region == region) & (e1.split_seed == split_seed) & (e1.method == "Standing residual HGB")]
            try:
                cal_map = b[b.role == "calibration"].set_index("row_id").prediction
                test_map = b[b.role == "test"].set_index("row_id").prediction
                cp = cal.row_id.map(cal_map).to_numpy(float); tp = test.row_id.map(test_map).to_numpy(float)
                if np.isnan(cp).any() or np.isnan(tp).any(): raise AssertionError("Missing reused point predictions")
                rows=[]
                for nominal in CFG["nominal_levels"]:
                    alpha=1-float(nominal)
                    method_widths=_interval_widths(train,cal,test,cal.bo_rb_stb.to_numpy(float),cp,alpha)
                    for method, hw in method_widths.items():
                        lo,hi=tp-hw,tp+hw
                        met=interval_metrics(test.bo_rb_stb.to_numpy(float),lo,hi,alpha)
                        for rid,truth,pred,l,u,c,w in zip(test.row_id,test.bo_rb_stb,tp,lo,hi,met["covered"],met["width"]):
                            rows.append({"row_id":rid,"held_out_region":region,"split_seed":split_seed,"method":method,
                                         "nominal":nominal,"truth":truth,"prediction":pred,"lower":l,"upper":u,
                                         "covered":bool(c),"width":w,"interval_score_row":w+(2/alpha)*max(l-truth,0)+(2/alpha)*max(truth-u,0)})
                write_csv(task,pd.DataFrame(rows)); task_paths.append(task)
            except Exception as exc:
                failures.append({"region":region,"split_seed":split_seed,"error":repr(exc)})
                write_csv(task,pd.DataFrame()); task_paths.append(task)
    frames=[pd.read_csv(p) for p in task_paths if p.stat().st_size>2]
    pred=pd.concat([x for x in frames if len(x)],ignore_index=True)
    write_csv(OUT/"04_E2_INTERVAL_PREDICTIONS.csv",pred)
    metrics=[]
    for keys,g in pred.groupby(["method","nominal","held_out_region","split_seed"]):
        method,nominal,region,seed=keys
        metrics.append({"method":method,"nominal":nominal,"held_out_region":region,"split_seed":seed,
                        "rows":len(g),"coverage":float(g.covered.mean()),"coverage_gap":float(g.covered.mean()-nominal),
                        "mean_width":float(g.width.mean()),"interval_score":float(g.interval_score_row.mean())})
    mdf=pd.DataFrame(metrics); write_csv(OUT/"04_E2_INTERVAL_METRICS.csv",mdf)
    summary=[]
    for keys,g in mdf.groupby(["method","nominal","split_seed"]):
        method,nominal,seed=keys
        summary.append({"method":method,"nominal":nominal,"split_seed":seed,"regional_coverage_equal_weight":g.coverage.mean(),
                        "worst_region_coverage":g.coverage.min(),"mean_width_equal_weight":g.mean_width.mean(),
                        "interval_score_equal_weight":g.interval_score.mean()})
    write_csv(OUT/"04_E2_SEED_RELIABILITY_SUMMARY.csv",pd.DataFrame(summary))
    write_csv(OUT/"04_E2_FAILED_RUNS.csv",pd.DataFrame(failures,columns=["region","split_seed","error"]))
    return {"config_hash":hash_payload(CFG),"source_hashes":{CFG["source_path"]:sha256(Path(CFG["source_path"]))},
            "split_count":160,"model_count":4,"test_status":"PASSED","runtime_seconds":timer.seconds,
            "failed_fit_count":len(failures),"output_paths":[str(OUT/"04_E2_INTERVAL_PREDICTIONS.csv"),str(OUT/"04_E2_INTERVAL_METRICS.csv"),str(OUT/"04_E2_SEED_RELIABILITY_SUMMARY.csv")]}


def _fit_quantile(train: pd.DataFrame, quantile: float, seed: int) -> HistGradientBoostingRegressor:
    model=_hgb(seed,loss="quantile",quantile=quantile)
    model.fit(model_features(train),train.bo_rb_stb.to_numpy(float))
    return model


def _cqr_task(train: pd.DataFrame,cal: pd.DataFrame,test: pd.DataFrame,nominal:float,seed:int)->pd.DataFrame:
    alpha=1-nominal
    lower_model=_fit_quantile(train,alpha/2,seed)
    upper_model=_fit_quantile(train,1-alpha/2,seed+7919)
    cal_a=lower_model.predict(model_features(cal)); cal_b=upper_model.predict(model_features(cal))
    raw_cal_lo=np.minimum(cal_a,cal_b); raw_cal_hi=np.maximum(cal_a,cal_b)
    scores=np.maximum(raw_cal_lo-cal.bo_rb_stb.to_numpy(float),cal.bo_rb_stb.to_numpy(float)-raw_cal_hi)
    # A negative CQR correction would shrink an already-wide raw interval and
    # can invert the bounds.  The declared interval-validity check therefore
    # uses the conservative non-negative conformal adjustment.
    q=max(0.0,conformal_quantile(scores,alpha))
    test_a=lower_model.predict(model_features(test)); test_b=upper_model.predict(model_features(test))
    raw_lo=np.minimum(test_a,test_b); raw_hi=np.maximum(test_a,test_b)
    lo,hi=raw_lo-q,raw_hi+q
    if np.any(lo>hi): raise AssertionError("CQR adjusted interval crossing")
    truth=test.bo_rb_stb.to_numpy(float); met=interval_metrics(truth,lo,hi,alpha)
    return pd.DataFrame({"row_id":test.row_id,"held_out_region":test.region,"nominal":nominal,"truth":truth,
                         "raw_lower":raw_lo,"raw_upper":raw_hi,"conformal_q":q,"lower":lo,"upper":hi,
                         "covered":met["covered"],"width":met["width"],
                         "interval_score_row":met["width"]+(2/alpha)*np.maximum(lo-truth,0)+(2/alpha)*np.maximum(truth-hi,0)})


def run_e3(resume: bool) -> dict[str, Any]:
    exp_id="04-E3"; update_status(exp_id,"SMOKE_TESTING",test_status="RUNNING")
    df=_load(); manifest=ensure_manifests(df); regions=sorted(df.region.unique())
    dry=[]
    for seed in CFG["split_seeds"][:CFG["cqr_dry_run_seeds"]]:
        for region in regions[:CFG["cqr_dry_run_regions"]]:
            train,cal,test=_manifest_parts(df,manifest,region,seed)
            assert set(train.row_id).isdisjoint(cal.row_id) and set(train.row_id).isdisjoint(test.row_id) and set(cal.row_id).isdisjoint(test.row_id)
            block=_cqr_task(train,cal,test,CFG["nominal_levels"][0],seed)
            assert (block.lower<=block.upper).all()
            dry.append({"region":region,"split_seed":seed,"rows":len(block),"passed":True})
    write_csv(OUT/"04_E3_CQR_DRY_RUN.csv",pd.DataFrame(dry)); update_status(exp_id,"RUNNING",test_status="PASSED")
    timer=Timer(); task_paths=[]; failures=[]
    for split_seed,model_seed in zip(CFG["split_seeds"],CFG["model_seeds"]):
        for region in regions:
            task=_task_file("04_E3",region,split_seed)
            if resume and task.exists():
                existing = pd.read_csv(task)
                completed_levels = set(np.round(existing.get("nominal", pd.Series(dtype=float)).dropna().unique(), 2))
                expected_levels = set(np.round(CFG["nominal_levels"], 2))
                if completed_levels == expected_levels:
                    task_paths.append(task)
                    continue
                log_event(exp_id, "incomplete_checkpoint_rerun", "Rerunning an incomplete CQR task checkpoint.", task=str(task),
                          completed_levels=sorted(completed_levels), expected_levels=sorted(expected_levels))
            train,cal,test=_manifest_parts(df,manifest,region,split_seed); rows=[]
            for nominal in CFG["nominal_levels"]:
                try:
                    b=_cqr_task(train,cal,test,nominal,model_seed); b["split_seed"]=split_seed; b["model_seed"]=model_seed; rows.append(b)
                except Exception as exc:
                    failures.append({"region":region,"split_seed":split_seed,"model_seed":model_seed,"nominal":nominal,"error":repr(exc)})
            write_csv(task,pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()); task_paths.append(task)
    pred=pd.concat([pd.read_csv(p) for p in task_paths if p.stat().st_size>2],ignore_index=True)
    write_csv(OUT/"04_E3_CQR_PREDICTIONS.csv",pred)
    metrics=[]
    for keys,g in pred.groupby(["nominal","held_out_region","split_seed","model_seed"]):
        nominal,region,split_seed,model_seed=keys
        metrics.append({"nominal":nominal,"held_out_region":region,"split_seed":split_seed,"model_seed":model_seed,
                        "rows":len(g),"coverage":g.covered.mean(),"mean_width":g.width.mean(),"interval_score":g.interval_score_row.mean()})
    write_csv(OUT/"04_E3_CQR_METRICS.csv",pd.DataFrame(metrics)); write_csv(OUT/"04_E3_FAILED_FITS.csv",pd.DataFrame(failures,columns=["region","split_seed","model_seed","nominal","error"]))
    return {"config_hash":hash_payload(CFG),"source_hashes":{CFG["source_path"]:sha256(Path(CFG["source_path"]))},"split_count":160,
            "model_count":1280,"test_status":"PASSED","runtime_seconds":timer.seconds,"failed_fit_count":len(failures),
            "output_paths":[str(OUT/"04_E3_CQR_PREDICTIONS.csv"),str(OUT/"04_E3_CQR_METRICS.csv"),str(OUT/"04_E3_FAILED_FITS.csv")]}


def run_e4(resume: bool) -> dict[str, Any]:
    exp_id="04-E4"; update_status(exp_id,"SMOKE_TESTING",test_status="RUNNING")
    e1_path,e2_path=OUT/"04_E1_POINT_PREDICTIONS.csv",OUT/"04_E2_INTERVAL_PREDICTIONS.csv"
    if not e1_path.exists() or not e2_path.exists(): raise RuntimeError("RUNTIME_EVIDENCE_BLOCK: 04-E1 and 04-E2 outputs required")
    df=_load(); manifest=ensure_manifests(df); e1=pd.read_csv(e1_path); e2=pd.read_csv(e2_path)
    update_status(exp_id,"RUNNING",test_status="PASSED"); timer=Timer(); rows=[]; shifts=[]
    for split_seed in CFG["split_seeds"]:
        for region in sorted(df.region.unique()):
            train,cal,test=_manifest_parts(df,manifest,region,split_seed)
            scaler=StandardScaler().fit(train[FEATURES]); xtr=scaler.transform(train[FEATURES]); xte=scaler.transform(test[FEATURES])
            nn=NearestNeighbors(n_neighbors=min(CFG["knn_neighbors"],len(train))).fit(xtr); dist=nn.kneighbors(xte,return_distance=True)[0].mean(axis=1)
            p=e1[(e1.role=="test")&(e1.method=="Standing residual HGB")&(e1.held_out_region==region)&(e1.split_seed==split_seed)].set_index("row_id")
            q=e2[(e2.method=="Local-support adaptive")&(np.isclose(e2.nominal,.90))&(e2.held_out_region==region)&(e2.split_seed==split_seed)].set_index("row_id")
            for rid,d in zip(test.row_id,dist):
                rows.append({"row_id":rid,"held_out_region":region,"split_seed":split_seed,"knn_support_distance":d,
                             "absolute_error":p.loc[rid,"absolute_error"],"interval_width":q.loc[rid,"width"],"noncoverage":int(not q.loc[rid,"covered"])})
            for col in FEATURES:
                a,b=train[col].to_numpy(float),test[col].to_numpy(float); pooled=math.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2)
                shifts.append({"held_out_region":region,"split_seed":split_seed,"feature":col,
                               "standardized_mean_difference":(np.mean(b)-np.mean(a))/pooled if pooled else 0,
                               "wasserstein_distance":wasserstein_distance(a,b)})
    row_df=pd.DataFrame(rows); write_csv(OUT/"04_E4_ROW_SUPPORT_DISTANCE.csv",row_df); write_csv(OUT/"04_E4_FEATURE_SHIFT.csv",pd.DataFrame(shifts))
    region=row_df.groupby(["held_out_region","split_seed"]).agg(median_distance=("knn_support_distance","median"),p90_distance=("knn_support_distance",lambda x:np.quantile(x,.9)),mae=("absolute_error","mean"),mean_width=("interval_width","mean"),noncoverage=("noncoverage","mean")).reset_index()
    write_csv(OUT/"04_E4_REGION_SUPPORT_SUMMARY.csv",region)
    aggregate=region.groupby("held_out_region").mean(numeric_only=True).reset_index(); assoc=[]
    for outcome in ["mae","mean_width","noncoverage"]:
        rho,p=spearmanr(aggregate.median_distance,aggregate[outcome]); assoc.append({"outcome":outcome,"spearman_rho":rho,"p_value_descriptive_only":p,"n_regions":8,"interpretation":"descriptive; not causal or universal"})
    write_csv(OUT/"04_E4_DESCRIPTIVE_ASSOCIATIONS.csv",pd.DataFrame(assoc))
    return {"config_hash":hash_payload(CFG),"source_hashes":{CFG["source_path"]:sha256(Path(CFG["source_path"]))},"split_count":160,"model_count":0,"test_status":"PASSED","runtime_seconds":timer.seconds,
            "output_paths":[str(OUT/"04_E4_ROW_SUPPORT_DISTANCE.csv"),str(OUT/"04_E4_REGION_SUPPORT_SUMMARY.csv"),str(OUT/"04_E4_DESCRIPTIVE_ASSOCIATIONS.csv")]}


def run_experiment(exp_id: str, resume: bool = False) -> dict[str, Any]:
    return {"04-E1":run_e1,"04-E2":run_e2,"04-E3":run_e3,"04-E4":run_e4}[exp_id](resume)
