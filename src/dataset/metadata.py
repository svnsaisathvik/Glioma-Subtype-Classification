"""Slide table: links labels, NAS files and TCGA patient/case IDs.

TCGA barcode, e.g. TCGA-02-0026-01Z-00-DX1.<uuid>
  patient_id = TCGA-02-0026        (first 12 chars)
  case_id    = TCGA-02-0026-01     (patient + sample type; 01 = primary tumour)
  slide_type = DX (FFPE diagnostic) | BS / TS (frozen, bottom / top slide)
"""
import re
import pandas as pd

BARCODE = re.compile(r"^(TCGA-\w\w-\w{4})-(\d\d)[A-Z]-\d\d-([A-Z]{2})[0-9A-Z]+")


def parse_barcode(slide_id):
    m = BARCODE.match(slide_id)
    if not m:
        raise ValueError(f"unexpected slide id: {slide_id}")
    return m.group(1), f"{m.group(1)}-{m.group(2)}", m.group(3)


def build_slide_table(labels_csv, nas_files, slide_types=None, label_names=None):
    """nas_files: {filename: size_bytes}. Returns one row per labelled slide present on the NAS."""
    lab = pd.read_csv(labels_csv)
    nas = pd.DataFrame([(f[:-4], f, s) for f, s in nas_files.items() if f.lower().endswith(".svs")],
                       columns=["slide_id", "file", "bytes"])
    df = lab.merge(nas, on="slide_id", how="inner")
    parsed = df.slide_id.map(parse_barcode)
    df["patient_id"] = [p[0] for p in parsed]
    df["case_id"] = [p[1] for p in parsed]
    df["slide_type"] = [p[2] for p in parsed]
    if label_names:
        df["label_name"] = df.label.map(label_names)
    if slide_types:
        df = df[df.slide_type.isin(slide_types)]
    missing = set(lab.slide_id) - set(nas.slide_id)
    return df.sort_values("slide_id").reset_index(drop=True), sorted(missing)


def select_subset(df, max_gb):
    """Pick whole patients (all their slides together) under a size budget, round-robin across
    classes so patient counts stay balanced; within a class, smallest patients first."""
    pat = df.groupby("patient_id").agg(label=("label", "first"), bytes=("bytes", "sum")).reset_index()
    queues = {c: g.sort_values(["bytes", "patient_id"]).patient_id.tolist() for c, g in pat.groupby("label")}
    size = pat.set_index("patient_id").bytes
    budget, used, chosen = max_gb * 1024 ** 3, 0, []
    while any(queues.values()):
        for c in sorted(queues):
            while queues[c]:
                p = queues[c].pop(0)
                if used + size[p] <= budget:
                    chosen.append(p)
                    used += size[p]
                    break
    return df[df.patient_id.isin(chosen)].reset_index(drop=True)
