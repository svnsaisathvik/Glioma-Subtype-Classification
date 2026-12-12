# Glioma Subtype Classification from Whole-Slide Images

We classify H&E whole-slide images (WSIs) of adult diffuse gliomas into three subtypes, **Glioblastoma**,
**Astrocytoma** and **Oligodendroglioma**, and show which regions of the slide the model relied on.

```
WSI → tissue patches (224 × 224 px, 0.5 µm/px) → frozen pathology foundation model → one vector per patch
    → attention-based multiple-instance learning (MIL) → subtype of the slide
                                                    └→ attention per patch → heatmaps / top regions in QuPath
```

The foundation model (Virchow2 or Phikon-v2) is never trained. Only the small MIL model on top of it learns,
from slide-level labels. The attention maps show where the model looked; they are not pathology annotations.

---

## Data

| | |
|---|---|
| Training / test data | TCGA glioma H&E slides (Aperio `.svs`, 20x or 40x): 263 labelled slides from 152 patients and 32 hospitals, 145 FFPE diagnostic slides and 118 frozen sections, 2.12 million tissue patches |
| Labels used for the final models | WHO 2021 classes from the TCGA molecular data (IDH mutation, 1p/19q codeletion): 241 slides from 137 patients |
| Split | **by patient** (patient = first 12 characters of the TCGA barcode): a fixed test set of 28 patients (10 Glioblastoma / 11 Astrocytoma / 7 Oligodendroglioma) and 5-fold cross-validation on the other 109 patients |
| External test | slides from a second hospital (NIMHANS), Olympus VS200 scanner (`.vsi`); see [External test](#external-test-on-a-second-hospital) |

## How results are measured

- **Patient-level balanced accuracy** (the mean of the three class recalls). The patient's probabilities are the mean of
  their slides' probabilities. Balanced accuracy is used because the classes are not equally large.
- Every method is trained 5 times (one model per cross-validation fold) and reported in three ways:
  - **Test, ensemble**: the average of the 5 fold models on the fixed 28-patient test set (our main number);
  - **Test, mean of 5 folds**: each fold model alone on the test set, averaged;
  - **Validation, pooled**: every one of the 109 cross-validation patients predicted by the model that did not train on them.
- **The test set is small.** One patient changes the balanced accuracy by about 3–4 points and a class recall by 9–14
  points, so differences of a few points are noise. We trust a result only if it holds in more than one of the three views.

---

## What we tried and how it performed

All numbers in this section are patient-level balanced accuracy in %, on the same split, seeds and training recipe,
scored against the WHO-2021 labels, unless stated otherwise.

### Overview

| Approach | Test, ensemble | Test, mean of 5 folds | Validation, pooled |
|---|---|---|---|
| Slide-mean baseline (Virchow2) | 74.7 | 68.6 | 62.3 |
| **ABMIL (Virchow2)** | **81.4** | 71.6 | 71.8 |
| CLAM (Virchow2) | 74.9 | 67.6 | 72.8 |
| ABMIL (Phikon-v2) | 80.8 | 75.1 | 71.9 |
| CLAM (Phikon-v2) | 84.4 | 77.4 | 68.0 |
| Slide-mean baseline (Phikon-v2) | 68.1 | 65.2 | 71.5 |
| ABMIL, Macenko stain normalization | 71.6 | 64.0 | – |
| ABMIL, Vahadane stain normalization | 76.3 | 62.5 | – |
| ABMIL-GCN (neighbour graph step) | 74.7 | – | 68.4 |
| WHO-2021 decision-tree MIL | 73.3 | 69.9 | 69.6 |
| ACMIL (attention-challenging MIL) | 71.9 | 67.5 | 61.3 |
| ABMIL with a suspicion gate for neighbours | 81.4 | 69.3 | 73.2 |
| ABMIL with a 2D positional encoding | 71.7 | 67.0 | 67.4 |

"–" = not computed for that approach. **Plain ABMIL on Virchow2 features is the model we use**: it shares the best test
ensemble among the Virchow2 models (81.4), and no other idea beat it consistently in all three views.

### 1. Patch encoder: Virchow2 vs Phikon-v2

- **Virchow2** (Paige, ViT-H/14, 631 M parameters): 2560 numbers per patch (class token + mean of the patch tokens).
- **Phikon-v2** (Owkin, ViT-L/16, 303 M parameters): 1024 numbers per patch (class token), no stain normalization.
- Result: **about equal, no clear winner.** CLAM with Phikon-v2 has the best test numbers (84.4 / 77.4; it finds 5 of 7
  Oligodendroglioma test patients instead of 3) but is 4.9 points worse in validation. ABMIL is practically unchanged
  (80.8 vs 81.4 on test, 71.9 vs 71.8 in validation). The differences change direction between test and validation.
- Phikon-v2 is smaller and faster (1.3 GB of GPU memory during feature extraction), so it is a reasonable alternative.

### 2. Stain normalization: none vs Macenko vs Vahadane

TCGA slides come from 32 hospitals with different staining. We normalized the patch colours before the encoder.

| Test, ensemble | Original | Macenko | Vahadane |
|---|---|---|---|
| Slide-mean baseline | **74.7** | 71.7 | 66.6 |
| ABMIL | **81.4** | 71.6 | 76.3 |
| CLAM | **74.9** | 71.6 | 71.6 |

- **Neither normalization helped.** The original colours are best for every model; Vahadane vs Macenko is mixed.
- Macenko lowers the hospital signal in the embeddings but does not remove it (see [Confounders](#6-confounders-hospital-scanner-and-slide-type)).

### 3. MIL models

| Model | What it does | Kept? |
|---|---|---|
| **ABMIL** (Ilse et al. 2018) | one attention score per patch, attention-weighted average, linear classifier | yes, main model |
| **CLAM-SB** (Lu et al. 2021) | gated attention + an extra patch-level loss on the most / least attended patches | yes |
| Gated ABMIL | ABMIL with gated attention | dropped: CLAM uses the same gated attention, so at prediction time it is the same model |
| TransMIL (Shao et al. 2021) | transformer over the patches | dropped after the early experiments: clearly worse with Macenko features, and it gives no per-patch attention for heatmaps |
| Slide-mean baseline | mean of the patch vectors → PCA (16) → logistic regression | yes, the only baseline |
| Bag-size baseline | uses only the number of patches | dropped: used early as a sanity check |

- In most settings MIL beats the slide-mean baseline by only a few points, and in some (first 96-slide subset,
  hospital-grouped validation) not at all. The best clear gain is ABMIL on the final setup (81.4 vs 74.7 on test,
  71.8 vs 62.3 in validation).
- **Averaging the 5 fold models (ensemble) beats picking the "best" fold** for every MIL model. The best fold (chosen
  by validation score) was below the mean of the folds on the test set for every model; with only about 22 validation
  patients that choice is mostly luck. For ABMIL the ensemble finds 5 of 7 Oligodendroglioma test patients, the best fold 1.
- All models reach their best validation loss after 1–9 epochs and then start to memorise the ~87 training patients:
  the problem is limited by the amount of data.

### 4. New model ideas (all compared with plain ABMIL on the same split)

| Idea | Result |
|---|---|
| **ABMIL-GCN**: before the attention, each patch mixes with its 8 grid neighbours (2 GraphSAGE layers) | no gain: 74.7 vs 81.4 on test, 68.4 vs 71.8 in validation; better Astrocytoma recall, worse Oligodendroglioma |
| **WHO-2021 tree**: two attention branches that follow the WHO decision (IDH-mutant? then 1p/19q-codeleted?) | close to ABMIL, not better (73.3 / 69.9 / 69.6); lower validation loss in 3 of 5 folds |
| **ACMIL**: 5 attention heads, random masking of the top patches, diversity loss, against over-focusing | worse (71.9 / 67.5 / 61.3); weak on Oligodendroglioma |
| **Suspicion gate**: a learned gate decides for which patches the neighbours are added | equal to ABMIL on test (81.4) but the gate switched itself off (mean 0.009), so it behaved like ABMIL; the idea was not really tested |
| **2D positional encoding**: fixed sine/cosine encoding of the patch position added to the patch vector | worse in all three views (71.7 / 67.0 / 67.4); the model does use position (removing it changes 26 of 235 test-slide predictions) |

Ideas noted but not run: a suspicion gate with its own slide-level loss (so it cannot switch off), and a smaller,
scaled-down positional encoding. A related method, GABMIL (local / sparse-global mixing before the pooling), was
parked because it belongs to the same family as ABMIL-GCN, which did not help.

### 5. Labels: TCGA histology vs WHO 2021

- **Label audit.** The TCGA subtype labels are the old histology diagnoses. Checked against IDH and 1p/19q status
  (cBioPortal, TCGA LGG/GBM) under the WHO-2021 rules, **38 of 138 decidable patients (28 %) disagree** (15 undecidable):
  17 of 54 "Oligodendroglioma" patients are molecularly Astrocytoma, 10 "Astrocytoma" patients are IDH-wildtype
  (molecular Glioblastoma), 4 "Glioblastoma" patients are IDH-mutant grade-4 Astrocytoma.
- Wrong labels explain only about a quarter of the Astrocytoma ↔ Oligodendroglioma errors (12 of 45 for CLAM).
- **Retraining on WHO-2021 labels** (241 slides, 137 patients; patient cross-validation): ABMIL 75.1, CLAM 71.5,
  slide-mean baseline 66.9. Scored against WHO 2021, this is 9–15 points better than the models trained on histology
  labels (Astrocytoma recall 34–50 % → 66–70 %), but a baseline that uses only the number of patches gained 14 points
  too, so part of the gain is mechanical. All later models use the WHO-2021 labels.

### 6. Confounders: hospital, scanner and slide type

- In the first 96-slide subset, **all 32 slides scanned at 20x were Glioblastoma**, and Glioblastoma slides come from
  other hospitals than the lower-grade gliomas, so a model can separate Glioblastoma by scanner or hospital.
  The hospital can be read from the embeddings; Macenko normalization lowers this signal but does not remove it.
- **Hospital-grouped cross-validation** (test hospitals never seen in training), 263 slides, histology labels:
  every MIL model drops 3–12 points compared with patient-grouped cross-validation, and none is significantly better
  than the slide-mean baseline. With patient-grouped CV the best models reached 65.4 % (CLAM / Macenko, 95 % CI
  58.5–72.1) and 64.3 % (Gated ABMIL, 57.3–71.7) vs 56.7 % for the baseline.
- **t-SNE / PCA** of the slide embeddings: the two big clusters are **FFPE vs frozen sections**, not the subtypes.

### 7. More data: 96-slide subset vs all slides

- The first experiments used 96 FFPE slides (74 patients); there MIL did not beat the slide-mean baseline.
- Using all 263 slides (FFPE + frozen) helped: on the same 96 slides, models trained on all slides were better
  (e.g. Gated ABMIL 56.7 → 71.6 %; the confidence intervals overlap).

### 8. Where the errors are

- **Glioblastoma is the easy class** (recall 76–100 %, depending on the setting).
- **The main error is Astrocytoma ↔ Oligodendroglioma**, which in WHO 2021 is a molecular question (1p/19q
  codeletion) and is hard to see on H&E alone. Oligodendroglioma recall varies the most between models and folds.

### 9. Interpretability

- **Attention heatmaps and top-K patches** for every slide and model, exported to **QuPath** (GeoJSON: every patch
  coloured by attention, the 50 most-attended patches, and high-attention regions grouped with DBSCAN), with the three
  class probabilities stored once per slide.
- **Ablation:** removing the 10–25 % most-attended patches lowers the probability of the true class more than removing
  random patches (gap +2 to +6 points), so attention is partly faithful, mostly for Glioblastoma (0.75 → 0.61 vs 0.75
  when removing random patches). For Astrocytoma, removing the top patches slightly *raises* it. Keeping only the top
  10 / 50 patches is clearly worse than keeping random ones: the top patches are distinctive but not sufficient.
- With the original colours, 11–15 % of the top-25 patches of Astrocytoma / Oligodendroglioma slides lie on tissue
  borders (5 % of all patches), a likely artefact; Macenko normalization lowers this to about 6 %.

### External test on a second hospital

The final model (5-fold ABMIL ensemble on Virchow2 features) was applied unchanged to H&E slides from NIMHANS
(different hospital and scanner): the same patch rules, no retraining.

- **Every Glioblastoma patient (21 of 21) was predicted Glioblastoma** (59 of 63 slides).
- The **two cases thought to be Astrocytoma were both predicted Glioblastoma**; one of them may truly be an
  IDH-wildtype Glioblastoma. Astrocytoma was never the top class on any slide.
- The slides are less similar to TCGA than 95 % of TCGA slides are to each other (scanner and stain shift).
- **Limits:** the labels are not confirmed (no IDH / 1p/19q results yet) and there are no Oligodendroglioma cases,
  so this measures Glioblastoma recall plus two hints, not an accuracy.
- **Phikon-v2 ABMIL on the same slides: running, results pending.**

---

## Main lessons

1. A frozen foundation model plus a small attention-MIL model reaches about 81 % balanced accuracy on a held-out test
   set, but the margin over a simple slide-mean baseline is small and partly depends on how it is measured.
2. Hospital, scanner and slide type (FFPE vs frozen) are strong signals in the embeddings; stain normalization did not
   remove them and did not improve accuracy.
3. Correct labels matter: 28 % of the TCGA histology labels disagree with WHO 2021.
4. Astrocytoma vs Oligodendroglioma is the hard part. More complex MIL models (graphs, positional encoding, tree
   output, ACMIL) did not solve it with ~110 training patients.
5. Averaging the fold models is more reliable than picking the best fold.

---

## Repository layout

The notebooks keep the names they had when they were run (the number prefix is the order in which they were written).

```
notebooks/
├── 1_patch_extraction/        slides → tissue patches
├── 2_feature_extraction/      patches → Virchow2 / Phikon-v2 vectors (with and without stain normalization)
├── 3_data_and_label_checks/   hospital signal, t-SNE / PCA, WHO-2021 label audit
├── 4_model_training/          MIL training (ABMIL, CLAM, baselines) under the different evaluation designs
├── 5_model_variants/          the new model ideas
├── 6_evaluation/              metrics, confidence intervals, ensembles, comparisons
├── 7_interpretability/        heatmaps, ablation, top-50 patches, QuPath export, attention regions
└── 8_external_test_nimhans/   the second-hospital test
preprocessing/                 Python code for slide reading, tissue detection, patching, NAS access, Virchow2 features, and configs
```

| Folder | Notebook | What it does |
|---|---|---|
| 1 | `01_copy_patches_from_nas` | copies the patches of the first 96-slide subset from the lab NAS to the GPU server |
| 1 | `06_extract_patches_all` | patch extraction for all labelled slides (224 px at 0.5 µm/px, tissue mask, ≥ 50 % tissue, JPEG q90) |
| 1 | `preprocessing/scripts/extract_patches.py` | the original patch extraction of the 96-slide subset (script) |
| 2 | `02_virchow2_features` | Virchow2 vectors for the 96-slide subset (original and Macenko colours) |
| 2 | `03_verify_features` | checks every feature file (rows, coordinates, NaN / Inf, dead dimensions) |
| 2 | `02b_virchow2_features_all` | Virchow2 vectors for all 263 slides (original and Macenko) |
| 2 | `02c_virchow2_features_vahadane` | Virchow2 vectors with Vahadane stain normalization |
| 2 | `02d_phikon2_features` | Phikon-v2 vectors (class token, 1024-d) |
| 3 | `04_site_signal` | how much hospital / scanner signal the embeddings carry |
| 3 | `14_tsne` | t-SNE of the slide-mean embeddings, training and test data |
| 3 | `14b_tsne_mil` | t-SNE of the ABMIL / CLAM slide representations, PCA of the slide means |
| 3 | `who2021_label_audit/` | label audit against WHO 2021 (`label_audit.ps1`) and model errors vs audit (`model_vs_audit.py`) |
| 4 | `05_mil_training` | ABMIL, Gated ABMIL, CLAM, TransMIL + baselines, 5-fold patient CV, 96-slide subset |
| 4 | `05b_mil_training_all` | same models on all 263 slides: patient CV (3 repeats) and hospital-grouped CV |
| 4 | `05c_mil_training_who2021` | the same with WHO-2021 labels |
| 4 | `05d_fixed_test_kfold` | **final design**: fixed 20 % test set + 5-fold CV (Virchow2 original and Macenko) |
| 4 | `05e_fixed_test_kfold` | final design on the Vahadane features |
| 4 | `05i_fixed_test_kfold` | final design on the Phikon-v2 features |
| 5 | `05f_abmil_gcn`, `05g_who_tree`, `05h_acmil`, `05j_abmil_susp`, `05k_abmil_posenc` | the five model ideas of section 4 |
| 6 | `09_…`, `11_…`, `11c_…_metrics` | confusion matrices, bootstrap confidence intervals, paired tests for the cross-validation designs |
| 6 | `15_fold_ensemble` | average of the 5 fold models vs best fold |
| 6 | `16_stain_comparison`, `17_encoder_comparison` | original vs Macenko vs Vahadane; Virchow2 vs Phikon-v2 |
| 7 | `07_interpretability` | heatmaps, top-K patches, ablation |
| 7 | `10_top50_patches_png`, `12_qupath_export_v2`, `13_attention_regions` | top-50 patch images, QuPath GeoJSON export, DBSCAN attention regions |
| 8 | `17_…` to `21_…` | external test: trial, possible Astrocytoma cases, all Glioblastoma patients, QuPath files, Phikon-v2 |

## Running the notebooks

- The notebooks were run on a GPU server, unattended, with
  `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 <notebook>.ipynb`.
  Settings are passed as environment variables (for example `FEATURE_SET`, `GPU`, `QUICK=1` for a short test run);
  each notebook lists its settings in its first cell.
- **Paths are specific to our server**: every notebook sets `ROOT = "/mnt/prof-sushree/sathvik"` at the top and reads /
  writes the run folders under it. Change `ROOT` (and the NAS host in `preprocessing/configs/`) for another machine, and put
  `preprocessing/` on the Python path.
- **Secrets are never stored in the code**: the NAS password comes from the environment variable `NAS_PW`, the
  Hugging Face token from a `.env` file (`HF_TOKEN=...`) in `ROOT`.
- Python 3.12; package versions in `requirements.txt`. Virchow2 (`paige-ai/Virchow2`) and Phikon-v2
  (`owkin/phikon-v2`) are downloaded from Hugging Face; both are licensed for non-commercial research use only.
- **Not included:** slides, patches, feature files, model weights and result files (they are large, and the NIMHANS
  data is not public). The notebooks' saved outputs were removed.
