# EXEC05 figure caption and protocol bindings

Figures 1 and 2 remain unchanged. Existing Figures 3, 4 and 5 in manuscript source remain explicitly labelled original-protocol references. The replacement captions below are prepared for exports from the new CSV data.

Figure 3. Exact-separated fixed-configuration regional point prediction. (a) Paired pooled-MAE difference between Direct HGB and Standing, Glaso and Formula-mean residual HGB over twenty repetitions. (b) Regional mean MAE on the same held-out records. Bars describe fitting/calibration split and model-seed variation on the fixed dataset. Binding uses purged_exact_v1 fixed results.

Figure 4. Exact-separated regional prediction-interval reliability. Four residual-conformal rules use the fixed Standing-residual HGB and finite-global fallback; CQR uses matching outer assignments. (a) Region-equal coverage. (b) Mean worst-region coverage. (c) Width, worst-region coverage and interval score at nominal 0.90. All summaries average the same twenty regional repetitions. Bind to purged_exact_v1 and small_local_global_fallback/CQR_global only.

Figure 5. Exact-separated physical-support transfer under joint API--temperature holdout. (a) MAE in the eight eligible cells; Heavy/Hot marks the one-record support gap. (b) Cell-specific coverage and width at nominal 0.90 with finite-global fallback, equal-cell means and worst-cell markers. Global and Joint coincide. Bind to physical_purged_exact_v1, default, small_local_global_fallback only. Global/Joint are closest to mean nominal coverage in this default result.

The current figure environments retain the original assets. Export of the new CSV bindings is scheduled for the content-stability stage.

## Current source environments and export work

|Environment label|Currently included asset|Current caption scope|Required content export|
|---|---|---|---|
|fig:point-results|P04_Fig3_PointPrediction_v2.1.pdf|Original fixed-configuration evaluation|Export the exact-separated fixed-family Figure 3 from the new CSVs; then replace asset and caption together.|
|fig:reliability|P04_Fig4_RegionalReliability_FINAL_terminology.pdf|Original fixed-configuration regional reliability|Export the exact-separated finite-global-fallback and matched-CQR Figure 4; then replace asset and caption together.|
|fig:physical-support-transfer|Figure5_PhysicalSupportTransfer.pdf|Original-assignment physical-support transfer|Export Figure 5 from the default physical_purged_exact_v1 finite-global-fallback CSVs; then replace asset and caption together.|

The current environments retain their existing float, size and placement commands. Their assets display the original-protocol reference results. The new main-table results have separate CSV bindings and await figure export. Figures 1 and 2 retain their existing assets and captions. Content export and visual review follow the agreed content-stability stage.
