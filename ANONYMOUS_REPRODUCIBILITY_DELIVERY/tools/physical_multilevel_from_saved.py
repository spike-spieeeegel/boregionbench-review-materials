"""Compute default physical-cell calibration curves from EXEC05 saved predictions.

No fitting, parameter selection, new split, or manuscript modification occurs.
The nominal-0.90 results and endpoints must reproduce the supplied EXEC05 files.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


RAW = ["rs_ft3_bl", "oil_relative_density", "gas_relative_density", "temperature_f"]
LEVELS = [0.80, 0.85, 0.90, 0.95]
METHODS = [("Global spread/OOD", None), ("API shrinkage", "api_group"),
           ("Temperature shrinkage", "temp_group"), ("Joint shrinkage", "cell")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(value):
    return value.replace(" ", "_").replace("/", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, output = args.material_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = root / "inputs/physical_exp018_tau20_compat.py"
    required = {"api_gravity", "standing_style_bo", "vazquez_beggs_style_bo",
                "glaso_style_bo", "formula_matrix"}
    env = {"np": np, "pd": pd}
    for node in ast.parse(source.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.FunctionDef) and node.name in required:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), env)
    assert required.issubset(env)
    config = json.loads((root / "configs/sensitivity.json").read_text())
    setting = next(x for x in config["physical"]["scenarios"] if x["name"] == "default")
    tau = config["physical"]["tau"]
    frame = pd.read_csv(root / "inputs/data.csv")
    frame["row_id"] = frame.region + ":" + frame.local_id.astype(str)
    api = env["api_gravity"](frame.oil_relative_density)
    frame["api_group"] = np.select([api <= setting["api"][0], api > setting["api"][1]],
                                   ["Heavy", "Light"], default="Medium")
    frame["temp_group"] = pd.cut(frame.temperature_f,
                                 [-np.inf, *setting["temperature"], np.inf],
                                 labels=["Cool", "Warm", "Hot"]).astype(str)
    frame["cell"] = frame.api_group + "/" + frame.temp_group
    frame = frame.set_index("row_id", drop=False)
    supplied = pd.read_csv(root / "results/PHYSICAL_ALL_SCENARIOS.csv")
    supplied = supplied[(supplied.scenario == "default") &
                        (supplied.rule == "small_local_global_fallback")].copy()
    assert len(supplied) == 32
    rows, rank_rows, input_identity = [], [], []
    endpoint_max_difference = 0.0
    for cell, selected in supplied.groupby("cell"):
        cache = selected.prediction_cache.unique()
        assert len(cache) == 1
        directory = root / cache[0]
        record = json.loads((directory / "record.json").read_text())
        roles = record["identity"]["roles"]
        train, calibration, test = [frame.loc[roles[k]].copy() for k in ["train", "calibration", "test"]]
        assert test.cell.eq(cell).all()
        with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
            cp, tp = arrays["calibration_prediction"], arrays["test_prediction"]
        def scale(part):
            distance = np.zeros(len(part))
            for name in RAW:
                lo, hi = train[name].quantile([setting["ood_quantile"], 1 - setting["ood_quantile"]])
                iqr = max(float(train[name].quantile(.75) - train[name].quantile(.25)), 1e-6)
                distance += np.maximum(0, lo - part[name].to_numpy()) / iqr
                distance += np.maximum(0, part[name].to_numpy() - hi) / iqr
            return .02 + np.std(env["formula_matrix"](part), axis=1) + .05 * distance
        sc, st = scale(calibration), scale(test)
        scores = abs(calibration.bo_rb_stb.to_numpy() - cp) / np.maximum(sc, 1e-9)
        truth = test.bo_rb_stb.to_numpy()
        input_identity.append({"cell": cell, "prediction_cache": cache[0],
                               "record_sha256": sha(directory / "record.json"),
                               "prediction_sha256": sha(directory / "predictions.npz")})
        for nominal in LEVELS:
            alpha = 1 - nominal
            global_rank = int(np.ceil((len(scores) + 1) * nominal))
            assert 1 <= global_rank <= len(scores)
            global_q = np.sort(scores)[global_rank - 1]
            for method, column in METHODS:
                multiplier = np.full(len(test), global_q)
                if column:
                    for group in test[column].unique():
                        local_scores = scores[calibration[column].to_numpy() == group]
                        n = len(local_scores)
                        k = int(np.ceil((n + 1) * nominal))
                        fallback = n == 0 or k > n
                        raw_q = global_q if fallback else np.sort(local_scores)[k - 1]
                        local_q = (n * raw_q + tau * global_q) / (n + tau) if n else global_q
                        multiplier[test[column].to_numpy() == group] = local_q
                        rank_rows.append({"cell": cell, "method": method, "nominal": nominal,
                                          "group": group, "local_n": n, "required_rank": k,
                                          "empty": n == 0, "global_fallback": fallback})
                half = st * multiplier
                lower, upper = tp - half, tp + half
                covered = (lower <= truth) & (truth <= upper)
                score = 2 * half + 2 / alpha * (np.maximum(lower - truth, 0) + np.maximum(truth - upper, 0))
                item = {"protocol": "physical_purged_exact_v1", "scenario": "default",
                        "rule": "small_local_global_fallback", "cell": cell, "method": method,
                        "nominal": nominal, "rows": len(test), "covered": int(covered.sum()),
                        "coverage": float(covered.mean()), "mean_width": float((2 * half).mean()),
                        "interval_score": float(score.mean()), "point_mae": float(abs(tp - truth).mean()),
                        "prediction_cache": cache[0]}
                if nominal == .90:
                    before = selected[selected.method == method].iloc[0]
                    for name in ["coverage", "mean_width", "interval_score"]:
                        assert abs(item[name] - before[name]) < 1e-12
                    endpoint_file = root / "physical_intervals/default/small_local_global_fallback" / safe(cell) / (safe(method) + ".npz")
                    with np.load(endpoint_file, allow_pickle=False) as old:
                        endpoint_max_difference = max(endpoint_max_difference,
                            float(np.max(abs(lower - old["lower"]))), float(np.max(abs(upper - old["upper"]))))
                        assert np.allclose(lower, old["lower"], atol=1e-12, rtol=0)
                        assert np.allclose(upper, old["upper"], atol=1e-12, rtol=0)
                rows.append(item)
    result = pd.DataFrame(rows)
    assert len(result) == 128
    for (cell, nominal), subset in result.groupby(["cell", "nominal"]):
        left = subset[subset.method == "Global spread/OOD"].iloc[0]
        right = subset[subset.method == "Joint shrinkage"].iloc[0]
        assert all(left[k] == right[k] for k in ["coverage", "mean_width", "interval_score"])
    decreases = []
    for (cell, method), subset in result.groupby(["cell", "method"]):
        subset = subset.sort_values("nominal")
        values = subset.to_dict("records")
        for a, b in zip(values[:-1], values[1:]):
            if b["mean_width"] + 1e-12 < a["mean_width"]:
                decreases.append({"cell": cell, "method": method, "from_nominal": a["nominal"],
                                  "to_nominal": b["nominal"], "from_width": a["mean_width"],
                                  "to_width": b["mean_width"]})
    result.to_csv(output / "PHYSICAL_DEFAULT_MULTI_NOMINAL_BY_CELL.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(output / "PHYSICAL_DEFAULT_MULTI_NOMINAL_RANKS.csv", index=False)
    summary = result.groupby(["nominal", "method"]).agg(
        cells=("cell", "nunique"), rows=("rows", "sum"),
        equal_cell_coverage=("coverage", "mean"), worst_cell_coverage=("coverage", "min"),
        equal_cell_width=("mean_width", "mean"), equal_cell_score=("interval_score", "mean")).reset_index()
    summary.to_csv(output / "PHYSICAL_DEFAULT_MULTI_NOMINAL_SUMMARY.csv", index=False)
    report = {"new_fits": 0, "reused_point_models": 8, "new_split_or_selection": False,
              "nominal_levels": LEVELS, "cell_method_level_cases": len(result),
              "existing_nominal_090_cases_reproduced": 32,
              "nominal_090_endpoint_maximum_difference": endpoint_max_difference,
              "unchanged_default_setting": setting, "tau": tau,
              "frozen_formula_source_sha256": sha(source), "data_sha256": sha(root / "inputs/data.csv"),
              "source_predictions": input_identity, "width_decreases_between_levels": decreases,
              "scope": "Within-compilation calibration diagnostics, not independent external validation"}
    (output / "PHYSICAL_MULTI_NOMINAL_VERIFICATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps({k: v for k, v in report.items() if k != "source_predictions"}, indent=2))


if __name__ == "__main__":
    main()
