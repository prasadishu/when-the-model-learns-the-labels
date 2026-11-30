"""Compare the numbers reported in the manuscript with the regenerated outputs in results/. Exits non-zero on any mismatch."""
import json, sys, pandas as pd, numpy as np
R = "results"; bad = []
def chk(name, val, exp, nd=3):
    ok = round(float(val), nd) == round(float(exp), nd)
    print(("OK   " if ok else "FAIL ") + f"{name}: output {round(float(val), nd)} manuscript {exp}")
    if not ok: bad.append(name)
t1 = pd.read_csv(f"{R}/table1_discrimination.csv").set_index(["feature_set", "model"])
exp1 = {("Full panel","Gradient Boosting"):(0.989,0.958),("Broad non-renal panel","Gradient Boosting"):(0.584,0.916),("eGFR alone","Logistic Regression"):(0.990,0.670),
        ("Curated metabolic/hepatic panel","Gradient Boosting"):(0.586,0.876),("Curated panel (logistic regression)","Logistic Regression"):(0.626,0.873),("Age + sex only","Logistic Regression"):(0.634,0.646)}
for k,(a,b) in exp1.items():
    chk(f"Table 1 {k[0]} CKD", t1.loc[k,"CKD_auc"], a); chk(f"Table 1 {k[0]} CVD", t1.loc[k,"CVD_auc"], b)
t2 = pd.read_csv(f"{R}/table2_overlap_audit.csv")
for v,e in zip(t2.auc,[0.876,0.878,0.519,0.861,0.586,0.819,0.655]): chk("Table 2 row", v, e)
s6 = pd.read_csv(f"{R}/tableS6_calibration.csv"); f=s6[s6.panel=="full"].set_index("outcome")
for o,(b,sl,ic) in {"CKD":(0.042,0.83,-0.018),"CVD":(0.088,1.79,0.009)}.items():
    chk(f"S6 {o} Brier", f.loc[o,"brier"], b); chk(f"S6 {o} slope", f.loc[o,"slope"], sl, 2); chk(f"S6 {o} intercept", f.loc[o,"intercept"], ic)
# Deep-learning rows are seed-averaged (5 seeds) and are NOT bit-reproducible across hardware/library builds:
# checked within max(0.005, 1.5 x seed-to-seed SD) of the manuscript value. Everything else above/below is checked exactly.
def chk_tol(name, val, exp, seed_sd, nd=3):
    tol = max(0.005, 1.5 * seed_sd); ok = abs(float(val) - exp) <= tol
    print(("OK   " if ok else "FAIL ") + f"{name}: output {round(float(val), nd)} manuscript {exp} (tolerance +/-{tol:.3f})")
    if not ok: bad.append(name)
dl = pd.read_csv(f"{R}/04_deep_learning.csv").set_index("model")
exp_dl = {"DT-XTabNet lambda=0.50": (0.988, 0.729, 0.0020, 0.0080), "DT-XTabNet lambda=0.00": (0.987, 0.744, 0.0018, 0.0109),
          "Two independent TabNets": (0.988, 0.753, 0.0006, 0.0231), "Shared-Trunk TabNet": (0.989, 0.743, 0.0004, 0.0139),
          "Shared-Bottom MLP": (0.984, 0.945, 0.0008, 0.0011)}
assert (dl.n_seeds == 5).all(), "deep-learning results must be the five-seed averages (DL_SEEDS=5)"
for m, (a, b, sa, sb) in exp_dl.items():
    chk_tol(f"DL {m} CKD", dl.loc[m, "ckd_auc"], a, sa); chk_tol(f"DL {m} CVD", dl.loc[m, "cvd_auc"], b, sb)
chk_tol("DL attention cosine lambda=0", dl.loc["DT-XTabNet lambda=0.00", "attention_cosine"], 0.162, 0.02)
chk_tol("DL attention cosine lambda=0.50", dl.loc["DT-XTabNet lambda=0.50", "attention_cosine"], 0.021, 0.01)
sv = json.load(open(f"{R}/04_attention_vs_shap.json"))
# Attention-vs-SHAP rho is single-fold, 50 patients, 9-15 features: its size is NOT reproducible across machines (manuscript reports ranges
# of 0.26-0.95 CKD and 0.64-0.94 CVD from two environments). Only the reproducible property is checked: positive in every seed, mean in 0.20-0.98.
for lab in ("CKD", "CVD"):
    rr = [r["rho"] for r in sv[lab]["per_seed"]]; ok = all(x > 0 for x in rr) and 0.20 <= np.mean(rr) <= 0.98
    print(("OK   " if ok else "FAIL ") + f"Attention-vs-SHAP rho {lab}: per-seed {[round(x, 2) for x in rr]}, mean {np.mean(rr):.2f} (positive in all seeds, mean within 0.20-0.98)")
    if not ok: bad.append(f"rho {lab}")
imp = json.load(open(f"{R}/figure3_importances.json"))["CVD"]
chk("Fig 3 non-overlap importance share", sum(imp[k] for k in ["HOMA_IR","ALT_UL","AST_UL","GGT_UL"]), 0.048)
chk("Fig 3 waist importance", imp["Waist_Circ_cm"], 0.010); chk("Fig 3 sex importance", imp["Sex=Female"]+imp["Sex=Male"], 0.004)
s1 = json.load(open(f"{R}/01_staging_and_cohort.json"))
chk("Reconstruction exact", s1["cvd_reconstruction_in_sample"]["exact"], 0.444); chk("Reconstruction within one", s1["cvd_reconstruction_in_sample"]["within_one"], 0.817)
sc = pd.read_csv(f"{R}/cvd_score_per_patient.csv")
chk("Reconstruction Stage>=3 agreement", ((sc.recorded_stage>=3)==(sc.reconstructed_stage>=3)).mean(), 0.755)
print("\nALL MATCH" if not bad else f"\n{len(bad)} MISMATCH(ES): {bad}"); sys.exit(1 if bad else 0)
