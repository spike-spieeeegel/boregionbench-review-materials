import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score


EXP_DIR = Path(__file__).resolve().parent
TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = TASK_ROOT / "data" / "processed" / "mendeley_pvt_table_20260628" / "mendeley_pvt_standard.csv"


def checkpoint(start, stage, status, rows, error=None, timed_out=False):
    payload = {
        "experiment": "exp_018_api_temperature_holdout_pvt",
        "stage": stage,
        "status": status,
        "rows": int(rows),
        "error": error,
        "timed_out": bool(timed_out),
        "elapsed_seconds": round(time.time() - start, 3),
    }
    (EXP_DIR / "CHECKPOINT.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def assert_time(start, limit, stage, rows):
    if time.time() - start > limit:
        checkpoint(start, stage, "timed_out", rows, timed_out=True)
        raise TimeoutError(f"wall-time limit exceeded at {stage}")


def api_gravity(oil_sg):
    return 141.5 / np.clip(np.asarray(oil_sg, dtype=float), 0.2, None) - 131.5


def api_group(values):
    api = api_gravity(values)
    labels = np.full(len(api), "medium_api_30_40", dtype=object)
    labels[api <= 30.0] = "heavy_api_le_30"
    labels[api > 40.0] = "light_api_gt_40"
    return labels


def temp_group(values):
    return np.asarray(pd.cut(values, bins=[-np.inf, 180, 240, np.inf], labels=["cool_le_180f", "warm_180_240f", "hot_gt_240f"]).astype(str), dtype=object)


def standing_style_bo(frame):
    rs = frame["rs_ft3_bl"].astype(float)
    oil = frame["oil_relative_density"].astype(float).clip(lower=0.2)
    gas = frame["gas_relative_density"].astype(float).clip(lower=0.05)
    temp = frame["temperature_f"].astype(float)
    factor = rs * np.sqrt(gas / oil) + 1.25 * temp
    return 0.972 + 0.000147 * np.power(np.maximum(factor, 0.0), 1.175)


def vazquez_beggs_style_bo(frame):
    rs = frame["rs_ft3_bl"].astype(float).to_numpy()
    oil = frame["oil_relative_density"].astype(float).clip(lower=0.2).to_numpy()
    gas = frame["gas_relative_density"].astype(float).clip(lower=0.05).to_numpy()
    temp = frame["temperature_f"].astype(float).to_numpy()
    api = api_gravity(oil)
    low = api <= 30.0
    c1 = np.where(low, 4.677e-4, 4.670e-4)
    c2 = np.where(low, 1.751e-5, 1.100e-5)
    c3 = np.where(low, -1.811e-8, 1.337e-9)
    return 1.0 + c1 * rs + (temp - 60.0) * (api / gas) * (c2 + c3 * rs)


def glaso_style_bo(frame):
    rs = frame["rs_ft3_bl"].astype(float).clip(lower=1e-3)
    oil = frame["oil_relative_density"].astype(float).clip(lower=0.2)
    gas = frame["gas_relative_density"].astype(float).clip(lower=0.05)
    temp = frame["temperature_f"].astype(float)
    x = rs * np.power(gas / oil, 0.526) + 0.968 * temp
    logx = np.log10(np.maximum(x, 1e-6))
    a = -6.58511 + 2.91329 * logx - 0.27683 * (logx ** 2)
    return 1.0 + np.power(10.0, a)


def formula_matrix(frame):
    return np.column_stack([standing_style_bo(frame), vazquez_beggs_style_bo(frame), glaso_style_bo(frame)]).astype(float)


def features(frame):
    out = frame[["rs_ft3_bl", "oil_relative_density", "gas_relative_density", "temperature_f"]].astype(float).copy()
    out["api_gravity"] = api_gravity(out["oil_relative_density"])
    formulas = formula_matrix(frame)
    out["formula_spread"] = np.std(formulas, axis=1)
    out["standing_style_bo"] = formulas[:, 0]
    out["rs_gas_oil_factor"] = out["rs_ft3_bl"] * np.sqrt(out["gas_relative_density"].clip(lower=0.05) / out["oil_relative_density"].clip(lower=0.2))
    return out


def split_model_cal(frame):
    key = frame["region"].astype(str) + "_" + frame["local_id"].astype(str)
    fold = (pd.util.hash_pandas_object(key, index=False).astype("uint64") % 5).astype(int)
    return frame[fold < 4].copy(), frame[fold == 4].copy()


def fit_model(train):
    base = standing_style_bo(train).to_numpy(dtype=float)
    y = train["bo_rb_stb"].to_numpy(dtype=float)
    model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.045, max_leaf_nodes=11, l2_regularization=0.12, random_state=20260718)
    model.fit(features(train), y - base)
    return model


def predict(model, frame):
    base = standing_style_bo(frame).to_numpy(dtype=float)
    return np.maximum(base + model.predict(features(frame)), 1.0)


def ood_distance(train, frame):
    scores = np.zeros(len(frame), dtype=float)
    for col in ["rs_ft3_bl", "oil_relative_density", "gas_relative_density", "temperature_f"]:
        lo, hi = train[col].quantile([0.01, 0.99])
        iqr = max(float(train[col].quantile(0.75) - train[col].quantile(0.25)), 1e-6)
        vals = frame[col].to_numpy(dtype=float)
        scores += np.maximum(0.0, lo - vals) / iqr + np.maximum(0.0, vals - hi) / iqr
    return scores


def scale(train, frame):
    return 0.02 + np.std(formula_matrix(frame), axis=1) + 0.05 * ood_distance(train, frame)


def conformal_q(scores, alpha):
    vals = np.sort(np.asarray(scores, dtype=float))
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None
    k = int(np.ceil((len(vals) + 1) * (1.0 - alpha))) - 1
    return float(vals[min(max(k, 0), len(vals) - 1)])


def grouped_q(scores, groups, global_q, alpha, tau):
    groups = np.asarray(groups, dtype=object)
    out = {}
    for group in sorted(set(groups.tolist())):
        local = scores[groups == group]
        raw = conformal_q(local, alpha)
        if raw is None:
            out[str(group)] = float(global_q)
        else:
            lam = len(local) / (len(local) + tau)
            out[str(group)] = float(lam * raw + (1.0 - lam) * global_q)
    return out


def width_from_group(groups, q_map, global_q, test_scale):
    q = np.asarray([q_map.get(str(group), global_q) for group in groups], dtype=float)
    return q * test_scale


def interval_metrics(y, pred, width):
    covered = (y >= pred - width) & (y <= pred + width)
    return {
        "rows": int(len(y)),
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(2.0 * width)),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "p90_abs_error": float(np.quantile(np.abs(pred - y), 0.90)),
    }


def add_groups(df):
    out = df.copy()
    out["api_group"] = api_group(out["oil_relative_density"].to_numpy(dtype=float))
    out["temp_group"] = temp_group(out["temperature_f"].to_numpy(dtype=float))
    out["api_temp_group"] = out["api_group"].astype(str) + "|" + out["temp_group"].astype(str)
    return out


def group_distribution(df):
    rows = []
    for group, sub in df.groupby("api_temp_group"):
        rows.append({
            "api_temp_group": group,
            "rows": int(len(sub)),
            "regions": int(sub["region"].nunique()),
            "bo_median": float(sub["bo_rb_stb"].median()),
            "rs_median": float(sub["rs_ft3_bl"].median()),
            "temperature_median": float(sub["temperature_f"].median()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wall-time-sec", type=float, default=300.0)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--min-holdout-rows", type=int, default=20)
    args = parser.parse_args()
    start = time.time()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint(start, "start", "running", 0)
    try:
        df = add_groups(pd.read_csv(DATA_PATH).dropna().copy())
        pd.DataFrame(group_distribution(df)).to_csv(EXP_DIR / "api_temperature_group_distribution.csv", index=False)
        rows = []
        for holdout_group, test in df.groupby("api_temp_group"):
            if len(test) < args.min_holdout_rows:
                continue
            source = df[df["api_temp_group"] != holdout_group].copy()
            model_train, cal = split_model_cal(source)
            model = fit_model(model_train)
            cal_pred = predict(model, cal)
            test_pred = predict(model, test)
            cal_y = cal["bo_rb_stb"].to_numpy(dtype=float)
            test_y = test["bo_rb_stb"].to_numpy(dtype=float)
            cal_scale = scale(model_train, cal)
            test_scale = scale(model_train, test)
            scores = np.abs(cal_y - cal_pred) / np.maximum(cal_scale, 1e-9)
            global_q = conformal_q(scores, args.alpha)
            api_q = grouped_q(scores, cal["api_group"].to_numpy(dtype=object), global_q, args.alpha, args.tau)
            temp_q = grouped_q(scores, cal["temp_group"].to_numpy(dtype=object), global_q, args.alpha, args.tau)
            api_temp_q = grouped_q(scores, cal["api_temp_group"].to_numpy(dtype=object), global_q, args.alpha, args.tau)
            methods = {
                "global_spread_ood": np.full(len(test), global_q) * test_scale,
                "api_shrink": width_from_group(test["api_group"].to_numpy(dtype=object), api_q, global_q, test_scale),
                "temp_shrink": width_from_group(test["temp_group"].to_numpy(dtype=object), temp_q, global_q, test_scale),
                "api_temp_shrink": width_from_group(test["api_temp_group"].to_numpy(dtype=object), api_temp_q, global_q, test_scale),
            }
            for method, width in methods.items():
                rows.append({
                    "holdout_api_temp_group": holdout_group,
                    "method": method,
                    "train_rows": int(len(model_train)),
                    "cal_rows": int(len(cal)),
                    "test_regions": int(test["region"].nunique()),
                    "test_ood_mean": float(np.mean(ood_distance(model_train, test))),
                    **interval_metrics(test_y, test_pred, width),
                })
            checkpoint(start, f"group_{holdout_group}", "running", len(rows))
            assert_time(start, args.wall_time_sec, f"group_{holdout_group}", len(rows))
        table = pd.DataFrame(rows)
        table.to_csv(EXP_DIR / "api_temperature_holdout_metrics.csv", index=False)
        aggregate = []
        for method, sub in table.groupby("method"):
            aggregate.append({
                "method": method,
                "groups": int(sub["holdout_api_temp_group"].nunique()),
                "mean_coverage": float(sub["coverage"].mean()),
                "mean_width": float(sub["mean_width"].mean()),
                "mean_mae": float(sub["mae"].mean()),
                "worst_group_coverage": float(sub["coverage"].min()),
                "coverage_std": float(sub["coverage"].std(ddof=0)),
            })
        result = {
            "data": {
                "source": str(DATA_PATH),
                "rows": int(len(df)),
                "protocol": "Leave-API-temperature-physical-group-out PVT Bo conformal evaluation.",
                "alpha": float(args.alpha),
                "min_holdout_rows": int(args.min_holdout_rows),
            },
            "aggregate": aggregate,
            "metrics": rows,
        }
        (EXP_DIR / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        checkpoint(start, "completed", "completed", len(df))
    except Exception as exc:
        checkpoint(start, "failed", "failed", 0, error=repr(exc))
        raise


if __name__ == "__main__":
    main()
