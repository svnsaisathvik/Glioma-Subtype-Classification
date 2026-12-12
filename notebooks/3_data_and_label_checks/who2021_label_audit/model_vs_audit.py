"""Match iteration-2 MIL predictions to the WHO-2021 label audit.

Run on the server (needs pandas):
    python model_vs_audit.py <mil dir> <label_audit_per_patient.csv> <out dir>
Patient prediction = cv scheme, slide probabilities averaged over the 3 repeats, then over the patient's slides
(same as the "ensemble" view of 11_iteration2_metrics), argmax.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

mil_dir, audit_csv, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
CLASSES = ["Glioblastoma", "Astrocytoma", "Oligodendroglioma"]
SHORT = {"Glioblastoma": "GBM", "Astrocytoma": "Astro", "Oligodendroglioma": "Oligo"}
P_COLS = [f"p_{c}" for c in CLASSES]

audit = pd.read_csv(audit_csv)[["patient_id", "label", "who2021", "agree", "reason"]]


def patient_predictions(pred_csv):
    p = pd.read_csv(pred_csv)
    p = p[p.scheme == "cv"]
    slide = p.groupby(["slide_id", "patient_id", "label_name"], as_index=False)[P_COLS].mean()
    pat = slide.groupby(["patient_id", "label_name"], as_index=False)[P_COLS].mean()
    pat["pred"] = np.array(CLASSES)[pat[P_COLS].to_numpy().argmax(1)]
    return pat


def confusion(df, truth):
    return pd.crosstab(df[truth].map(SHORT), df.pred.map(SHORT)).reindex(
        index=["GBM", "Astro", "Oligo"], columns=["GBM", "Astro", "Oligo"], fill_value=0)


def balanced_acc(cm):
    return float(np.mean(np.diag(cm.to_numpy()) / cm.to_numpy().sum(1)))


summary, per_patient = [], []
lines = []
for fs_dir in sorted(d for d in mil_dir.iterdir() if d.is_dir() and not d.name.endswith("_quick")):
    for model in ["clam", "gated_abmil", "abmil", "transmil"]:
        f = fs_dir / model / "predictions.csv"
        if not f.exists():
            continue
        pat = patient_predictions(f).merge(audit, on="patient_id", how="left", validate="1:1")
        assert (pat.label_name == pat.label).all(), "label in predictions differs from label_audit"
        pat.insert(0, "model", model)
        pat.insert(0, "feature_set", fs_dir.name)
        per_patient.append(pat)

        dec = pat[pat.agree.isin(["yes", "NO"])]
        cm_label_all = confusion(pat, "label")
        cm_label_dec = confusion(dec, "label")
        cm_who_dec = confusion(dec, "who2021")
        wrong = pat[pat.agree == "NO"]
        row = dict(
            feature_set=fs_dir.name, model=model, n_patients=len(pat), n_decidable=len(dec),
            bal_acc_label_all=balanced_acc(cm_label_all),
            bal_acc_label_decidable=balanced_acc(cm_label_dec),
            bal_acc_who2021_decidable=balanced_acc(cm_who_dec),
            acc_on_agreeing=float((pat[pat.agree == "yes"].pred == pat[pat.agree == "yes"].label).mean()),
            n_mislabelled=len(wrong),
            mislabelled_pred_label=int((wrong.pred == wrong.label).sum()),
            mislabelled_pred_who2021=int((wrong.pred == wrong.who2021).sum()),
        )
        summary.append(row)

        lines.append(f"\n######## {fs_dir.name} / {model}  (n = {len(pat)} patients)")
        lines.append("Confusion vs OUR label, all patients (should equal the iteration-2 metrics figure):")
        lines.append(cm_label_all.to_string())
        lines.append(f"\nDecidable patients only (n = {len(dec)}): vs OUR label  |  vs WHO 2021")
        lines.append(pd.concat({"our label": cm_label_dec, "WHO 2021": cm_who_dec}, axis=1).to_string())
        lines.append(f"balanced acc: our label {row['bal_acc_label_decidable']:.3f} | WHO 2021 "
                     f"{row['bal_acc_who2021_decidable']:.3f} (all patients, our label {row['bal_acc_label_all']:.3f})")
        lines.append(f"accuracy on the {int((pat.agree == 'yes').sum())} patients whose label agrees with WHO 2021: "
                     f"{row['acc_on_agreeing']:.3f}")
        lines.append("\nMislabelled patients: what did the model predict?")
        g = wrong.assign(group=wrong.label.map(SHORT) + " labelled, WHO " + wrong.who2021.map(SHORT))
        tab = g.groupby("group").apply(lambda d: pd.Series({
            "n": len(d), "pred = our label": int((d.pred == d.label).sum()),
            "pred = WHO 2021": int((d.pred == d.who2021).sum()),
            "pred = other": int(((d.pred != d.label) & (d.pred != d.who2021)).sum())}))
        lines.append(tab.to_string())
        und = pat[pat.agree.isin(["unclear", "unknown"])]
        lines.append(f"\nUndecidable patients (n = {len(und)}): predicted "
                     + ", ".join(f"{SHORT[k]} {v}" for k, v in und.pred.value_counts().items())
                     + f"; our label matched {int((und.pred == und.label).sum())}")

pd.DataFrame(summary).to_csv(out_dir / "model_vs_audit_summary.csv", index=False)
pd.concat(per_patient).to_csv(out_dir / "model_vs_audit_per_patient.csv", index=False)
(out_dir / "model_vs_audit_report.txt").write_text("\n".join(lines))
print("\n".join(lines))
print("\n\nSUMMARY")
print(pd.DataFrame(summary).round(3).to_string(index=False))
