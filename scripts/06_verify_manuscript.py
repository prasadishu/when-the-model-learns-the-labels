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
dl = pd.read_csv(f"{R}/04_deep_learning.csv").set_index("model")
for m,(a,b) in {"DT-XTabNet lambda=0.50":(0.989,0.729),"DT-XTabNet lambda=0.00":(0.988,0.747),"Two independent TabNets":(0.989,0.718),"Shared-Trunk TabNet":(0.989,0.754),"Shared-Bottom MLP":(0.984,0.946)}.items():
    chk(f"DL {m} CKD", dl.loc[m,"ckd_auc"], a); chk(f"DL {m} CVD", dl.loc[m,"cvd_auc"], b)
imp = json.load(open(f"{R}/figure3_importances.json"))["CVD"]
chk("Fig 3 non-overlap importance share", sum(imp[k] for k in ["HOMA_IR","ALT_UL","AST_UL","GGT_UL"]), 0.048)
chk("Fig 3 waist importance", imp["Waist_Circ_cm"], 0.010); chk("Fig 3 sex importance", imp["Sex=Female"]+imp["Sex=Male"], 0.004)
s1 = json.load(open(f"{R}/01_staging_and_cohort.json"))
chk("Reconstruction exact", s1["cvd_reconstruction_in_sample"]["exact"], 0.444); chk("Reconstruction within one", s1["cvd_reconstruction_in_sample"]["within_one"], 0.817)
sc = pd.read_csv(f"{R}/cvd_score_per_patient.csv")
chk("Reconstruction Stage>=3 agreement", ((sc.recorded_stage>=3)==(sc.reconstructed_stage>=3)).mean(), 0.755)
print("\nALL MATCH" if not bad else f"\n{len(bad)} MISMATCH(ES): {bad}"); sys.exit(1 if bad else 0)
