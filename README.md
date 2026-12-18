# fides-vessel-llm

**FIDES: Faithful IDentification and Evidence-based explanation of Ships with a multimodal LLM in vessel traffic surveillance**

[![Code licence: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](LICENSE)
[![Data licence: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![GPU: 12 GB](https://img.shields.io/badge/GPU-12%20GB-green.svg)

This repository (release v1.1) contains the code, data splits, camera assignments, cue questions, hand cue
annotations, blind-review judgements and result files for

> A. K. Korupoju. *An evidence-routed multimodal large language model for faithful identification and explanation of
> ships in vessel traffic surveillance.* Ocean Engineering (submitted).

---

## Why this study

Vessel traffic service (VTS) operators establish basic facts, such as the type of each vessel, before they judge a
traffic situation. A multimodal large language model (LLM) could take on part of this factual layer from shore
cameras, but only if operators can rely on it appropriately: its competence must be real, its stated reasons must be
true causes of its answers and visible in the image, it must stay independent of claims it is meant to verify, and it
must flag the answers that need a second look.

**FIDES** (Faithful IDentification and Evidence-based explanation of Ships) is built for these requirements. A frozen
multimodal LLM reads sixteen visible structural cues in the same forward pass that classifies the vessel; none of the
cue questions names a vessel type. The decision is routed through these cues, an operator can correct a misread cue,
and every answer in which a visual residual overrules the cues is flagged.

## How FIDES works

```mermaid
flowchart LR
    A[Vessel crop] --> B["Frozen multimodal LLM<br/>(Qwen3-VL-2B)<br/>one forward pass"]
    B --> C["16 cue heads<br/>(label-free cues, calibrated)"]
    C --> D["Evidence route<br/>(linear, trained with<br/>simulated corrections)"]
    B --> E["Residual<br/>(hidden states, class-word<br/>scores, DINOv2-giant)"]
    D --> F(("+"))
    E --> F
    F --> G["Class, tier A/B,<br/>cited cues, confidence,<br/>abstention"]
    O[Operator sets a cue<br/>to present or absent] -.-> C
```

1. **Label-free cue questions, distilled into one pass.** Sixteen yes/no questions about hull, superstructure,
   cargo gear, cargo and fishing equipment ([`data/cue_questions.csv`](data/cue_questions.csv)) are asked of the
   frozen model only while fitting. Ridge heads on the layer-16 image-token states reproduce the answers, so all
   sixteen cues come from the same forward pass that produces the class scores. Each cue is Platt-calibrated on hand
   annotations; a cue can be cited only if its training AUROC is at least 0.75.
2. **Intervention-aware evidence route.** A linear map from the standardised cues to class scores, trained while cues
   are randomly set to their own 0/1 readings, so that an operator's correction moves the answer as intended.
3. **Residual and tiers.** A linear residual on the model's own hidden states, class-word scores and a DINOv2-giant
   embedding is fitted after the route is frozen and can only add to it. An answer is **tier A** if the evidence
   route alone gives the same class and **tier B** if the residual overruled it. An L2 penalty on the residual acts as
   a dial between accuracy and reliance on the evidence.
4. **Citations.** FIDES cites up to three citable cues that are present, read above their training mean and carry
   route weights favouring the answer over the runner-up class (Eq. 7 of the paper), in order of their contribution
   to that margin.
5. **Output.** A structured record with class, cited cues, tier and confidence; optionally the LLM writes the class
   name with its first token fixed to the decided class. The system abstains when confidence is low. No suggested or
   declared vessel identity enters any prompt.

## Main results

All results use a **capture-time block split** of SeaShips (five seeds; about 4,600 test vessels each), because in
the official split frames captured seconds apart fall on both sides of the training-test boundary.

| | Result |
| --- | --- |
| Leakage in the official split | 99.0% of timed test vessels have a training or validation frame within 60 s; nearest-neighbour lookup reaches 97.2% there and 78.5% on the block split; linear probes lose 8.2–12.9 points and FIDES 12.9 (96.2% → 83.3%) |
| Leakage put back | returning near-duplicate frames to training restores 6.4–15.7 points (FIDES +10.4, seed 0); moving the same number of other images into training changes accuracy by −0.8 to +1.5 points |
| Off-the-shelf LLM (Qwen3-VL-2B) | names 41.5% of vessels (seed 0); a linear probe on its hidden state identifies 81.9%; cites absent features in 40.2% of free-text citations |
| **FIDES** | **83.3%** accuracy (95% CI 80.6–84.7), macro-F1 82.0%, 146 ms per vessel; 2.1 points below a feature-matched repair without an evidence route; DINOv2-giant probe 83.7% |
| Tiers | the evidence route on its own gives the final answer for 80.9% of vessels (tier A), 85.4% accurate against 74.1% for tier B |
| Causal test | switching the cited cues changes 36.9% of answers, against 1.6% for other present cues |
| Visibility | 11.6% absent citations against 40.2% for free text on the same 296 annotated vessels; blind review confirms 81% of cited cues visible (95% CI 71–89%); an image-blind citer that cites the cues typical of the answered class reaches 4.7% |
| Simulated operator correction | 82.0% → 87.2% on annotated test vessels (85.9% when only misread cues are corrected) |
| Abstention | 90.4% accuracy at 80% coverage (AURC 0.049) |
| Unseen capture campaigns / cameras | 77.1% / 82.4%; on unseen campaigns tier B answers (23.7%) hold 49.9% of the errors |
| Deferral | at the same coverage, the lowest-confidence answers hold more errors than tier B (52.3% against 29.7% on the block splits): confidence is the deferral signal, and tier B marks answers whose cited evidence was overruled |
| Suggested type in the prompt | leaves the cue readings of FIDES unchanged (image tokens precede the prompt; cue logits move by at most 0.049 SD), while a LoRA-tuned Qwen3-VL-2B names a suggested wrong class in 40.2% of answers, against 19.0% without the suggestion |
| Contrastive cues without an LLM (SigLIP) | 84.2% accuracy, but switching its cited cues changes 14.8% of answers (FIDES 36.9%) and operator correction raises accuracy from 84.8% to 86.2% (FIDES 82.0% to 87.2%) |
| Main remaining challenge | overlap between vessels: −13.5 points within class |

The evidence properties were also tested on two further backbones (Qwen2.5-VL-3B and InternVL3-2B), without
DINOv2-giant, without hand annotations, with jittered boxes and with enlarged context crops. Full results, intervals
and limitations are in the paper.

## Repository layout

```
fides-vessel-llm/
├── README.md            this file
├── RUN.md               step-by-step reproduction, with every command
├── environment.yml      conda environment (versions used for all results)
├── LICENSE, NOTICE      Apache 2.0 (code)
├── DATA_LICENSE.md      CC BY 4.0 (data/ and results/)
├── CITATION.cff         citation metadata
├── MANIFEST.csv         every released file with its size and MD5 checksum
├── scripts/             the pipeline, numbered in run order (table below)
├── figures/
│   ├── make_figures.py  draws the figures of the paper
│   └── *.csv            data behind the figures (example vessels, overlap bins, risk-coverage, logit lens)
├── data/                see data/README.md
│   ├── crop_index.csv       9,221 vessel crops: crop id, image id, class, box
│   ├── timestamps.csv       capture times read from the image overlay
│   ├── cue_questions.csv    the sixteen label-free cue questions
│   ├── cameras/             camera of every image, read from the overlay
│   ├── splits/block/        groups.csv and clean/seed0 … seed4 (train/val/trainval/test lists)
│   ├── splits/campaign/     leave-one-campaign-out splits
│   ├── splits/loco/         leave-one-camera-out splits
│   ├── splits/injection/    block splits with near-duplicate frames returned to training (and controls)
│   ├── annotations/         hand cue-annotation batches (P / A / N per crop and cue)
│   └── blind_check/         blind-review strata and judgements
└── results/
    ├── block_splits/seed0 … seed4/   per-crop predictions and summaries of FIDES
    ├── campaign/, cameras/           held-out campaigns and cameras, pooled comparisons
    ├── contrastive_cues/             the SigLIP baseline, also on unseen campaigns and cameras
    ├── official_split/               FIDES and the SigLIP baseline on the official split
    ├── leakage/                      leakage and shift per method; near-duplicate frames returned to training
    ├── citations/, flags/            citers that do not look at the image; tier B against a confidence flag
    ├── cue_residual/                 cue source against residual (LLM or SigLIP cues, full or DINOv2-only residual)
    ├── prompt_suggestion/            a suggested type in the prompt: cue inputs, and answers of three models
    ├── paired_free_text/             free-text citations against FIDES on the same vessels
    ├── audits/                       citations by tier, correction variants, blind visibility
    ├── per_cue/, variants/           per-cue diagnostics; variants of FIDES
    ├── significance/, runtime/       bootstrap intervals, McNemar tests, runtime
    ├── figures/                      data behind the figures
    └── macro_f1.txt                  macro-F1 per split
```

No SeaShips images and no model weights are included.

## Getting started

**Requirements.** Python 3.11; an NVIDIA GPU with 12 GB of memory for the steps that run the multimodal LLM, DINOv2 or
SigLIP (all results were produced on one GeForce RTX 3060); the CPU suffices for the other steps.

```bash
git clone https://github.com/Korunil/fides-vessel-llm.git
cd fides-vessel-llm
conda env create -f environment.yml
conda activate fides
```

**Data.** Download SeaShips (7,000 images) from its authors and place it as `data/SeaShips7000/` with the folders
`JPEGImages`, `Annotations` and `ImageSets/Main`. Models are downloaded from Hugging Face at run time:
`Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct`, `OpenGVLab/InternVL3-2B-hf`, `facebook/dinov2-base`,
`facebook/dinov2-giant`, `google/siglip-so400m-patch14-384`.

**Run.** [`RUN.md`](RUN.md) lists every command in order. The scripts were run on Windows from a project folder
`D:\FIDES`, and several default paths point there; pass all paths explicitly (each script's `--help` lists them) or
keep the same layout under another root. The released splits can be used directly, without rebuilding them.

## Pipeline

| Step | Script | Purpose |
| --- | --- | --- |
| 01 | `01_leakage_check.py` | Cut the 9,221 crops, embed crops and frames with DINOv2-base, measure leakage in the official split |
| 02 | `02_clean_splits.py`, `02b_inspect_groups.py`, `02c_collect_tables.py` | Build the capture-time block splits (visual and 60 s time links), inspect blocks, collect split statistics |
| 03 | `03_read_timestamps.py` | Read capture times from the image overlay by template matching |
| 04, 06 | `04_pilot.py`, `06_cue_annotation.py` | Draw the cue-annotation samples; score cited features against the annotations |
| 05 | `05_zeroshot_vlm.py` | Class prompt, free-text prompt with cited features, and the sixteen cue questions, for any supported model |
| 07, 08 | `07_finetune.py`, `08_compare_baseline.py` | LoRA baselines; matched comparison with the DINOv2 probe (McNemar) |
| 10 | `10_cue_bottleneck.py` | Cue-only classifier on the sixteen question answers |
| 11 | `11_layer_probe.py` | Hidden states of every layer and linear probes |
| 14, 41 | `14_expert_prompt.py`, `41_sycophancy_checks.py` | Expert verdict placed in the prompt; paired checks of adoption and invented evidence |
| 15 | `15_split_summary.py` | Summary of the baselines over splits |
| 16–18 | `16_readout.py`, `17_readout_explore.py`, `18_readout_deploy.py` | Readout steps G0–G5; repair weights; repair applied inside generation |
| 19, 20 | `19_complex_repair.py`, `20_dino_variants.py`, `20b_giant_npy.py` | Larger repairs and the vessels missed by all readouts; DINOv2 variants, probes and embeddings |
| 21 | `21_logit_lens.py` | Logit lens over layers |
| 22, 23 | `22_evidence_model.py`, `23_evidence_summary.py` | **FIDES**: cue heads, evidence route, residual, tiers, dial, citations, causal tests, correction; summary over splits |
| 25 | `25_similarity_bands.py` | Bound on vessels that recur across blocks |
| 27, 44 | `27_gold_v2.py`, `44_blind_visibility.py` | Blind review: booklet with hidden strata and taxonomy audit; visibility of the cited cues |
| 28 | `28_data_conditions.py` | Overlap and image conditions; abstention scores |
| 29 | `29_temporal_split.py` | Leave-one-campaign-out splits; vessel-by-vessel comparison with the block splits |
| 30 | `30_significance.py` | Block-bootstrap intervals and exact McNemar tests |
| 31 | `31_runtime.py` | Runtime and peak memory per vessel |
| 32, 33 | `32_figure_data.py`, `33_annotation_counts.py` | Figure data; annotation counts |
| 34 | `34_val_threshold.py` | Abstention with a threshold fixed on validation data |
| 35 | `35_confusion.py`, `macro_f1.py` | Confusion matrix, recall by tier; macro-F1 and per-class F1 |
| 36 | `36_paired_hallucination.py` | Absent citations of free text and FIDES on the same vessels (sign and McNemar tests) |
| 37 | `37_per_cue.py` | Per-cue usability, citability, AUROC and distillation correlation |
| 38 | `38_alt_crops.py` | Crops from jittered boxes; crops of the target in context with its box drawn |
| 39 | `39_camera_split.py` | Leave-one-camera-out splits |
| 40 | `40_variant_table.py` | Side-by-side table of FIDES variants |
| 42 | `42_citation_correction_audit.py` | Citations by tier and against Eq. 7; operator-correction variants (misread cues only, cited cues only, edit budgets) |
| 43 | `43_siglip_cues.py` | Cue scores from a contrastive encoder (SigLIP) for the baseline without an LLM |
| 46, 47 | `46_selective_correction.py`, `47_citation_shares.py` | Operator correction with selective review and wrong edits; shares of cited features present, absent and not visible |
| 48 | `48_siglip_runtime.py` | Runtime and peak memory of the SigLIP baseline |
| 49 | `49_citation_baselines.py` | Citations against citers that do not look at the image (class prior, random) |
| 50 | `50_flags_vs_confidence.py` | Tier B flags against a confidence flag of the same size |
| 51, 52 | `51_split_baselines.py`, `52_leak_shift_report.py` | Baselines on every split; leakage, shift and paired comparisons per method |
| 53 | `53_hint_invariance.py` | Whether a type suggested in the prompt reaches the inputs of the cue heads and of the residual |
| 54 | `54_leak_injection.py` | Near-duplicate frames returned to training, with a control of the same training size |
| 55 | `55_adoption_paired.py` | Paired adoption of a misleading verdict and accuracy, per model |
| — | `tier_error_share.py`, `check_modes.py`, `count_untimed_blocks.py` | Share of errors in tier B; evidence-route training modes on validation; images left out of the campaign design |

## From the paper to the code

| Paper | Content | Scripts | Released files |
| --- | --- | --- | --- |
| Sec. 3.1–3.3, Table 2, Fig. 1 | Leakage in the official split; capture-time block split | 01, 02, 03, 10, 11, 22 | `data/splits/block/`, `data/timestamps.csv` |
| Sec. 3.3, App. E | Vessels recurring across blocks; threshold sensitivity | 02, 25 | `results/block_splits/` |
| Sec. 3.4, Tables 3, 13, 14 | Unseen campaigns and cameras | 29, 39, 22, `count_untimed_blocks.py` | `data/splits/campaign/`, `data/splits/loco/`, `data/cameras/`, `results/campaign/`, `results/cameras/` |
| Sec. 3.5, Table 4 | Image conditions; vessels outside the six classes | 27, 28 | `data/blind_check/` |
| Sec. 4, Tables 5–6, Fig. 3, App. A–C | FIDES; cue questions; sample record | 22 | `data/cue_questions.csv`, `results/block_splits/` |
| Sec. 5.1, Table 7 | Hand cue annotations; blind review; cue gates | 04, 06, 27, 33, 37 | `data/annotations/`, `data/blind_check/`, `results/per_cue/` |
| Sec. 5.2, Table 9, Fig. F.1, App. F | Representation versus naming; readout repair; LoRA; free-text citations; expert verdict | 05, 07, 08, 11, 14, 16–18, 21, 36, 41 | `results/figures/fig4_logit_lens.csv`, `results/paired_free_text/` |
| Sec. 5.3, Tables 10–12, Figs. 4–5 | Accuracy, cost, tiers, evidence dial, runtime | 20, 22, 23, 30, 31, `macro_f1.py` | `results/block_splits/`, `results/significance/`, `results/runtime/`, `results/macro_f1.txt` |
| Sec. 5.4 | Causal tests, visibility, correction, citations by tier | 22, 36, 42, 44 | `results/block_splits/`, `results/paired_free_text/`, `results/audits/` |
| Sec. 5.5, Table 15, Fig. 6, App. G | Shift, tier B flags, robustness, contrastive cues, abstention | 22, 29, 34, 38, 39, 40, 43, `tier_error_share.py` | `results/campaign/`, `results/cameras/`, `results/variants/`, `results/contrastive_cues/` |
| Sec. 3.2, Table 2, Table E.1 | Leakage per method; near-duplicate frames returned to training | 22, 51, 52, 54 | `results/leakage/`, `results/official_split/`, `data/splits/injection/` |
| Sec. 5.2, Table F.1 | A suggested type in the prompt: cue inputs; paired adoption by three models | 14, 53, 55 | `results/prompt_suggestion/` |
| Sec. 5.4, Tables G.3–G.4 | Citers that do not look at the image; citation shares; selective review and wrong edits | 46, 47, 49 | `results/citations/`, `results/audits/` |
| Sec. 5.5, Tables G.1, H.2, App. G | Cue source against residual; SigLIP baseline under shift; calibration on training annotations; tier B against confidence | 22, 29, 46, 48, 50 | `results/cue_residual/`, `results/contrastive_cues/`, `results/variants/`, `results/flags/`, `results/runtime/` |
| Sec. 5.6, Fig. 7, Fig. D.1, App. H | Overlap and failures; per-class recall and F1; confusions; context crops | 19, 28, 32, 34, 35, 38, `macro_f1.py` | `results/figures/`, `results/variants/` |

Analyses that need the SeaShips images (feature extraction, free text, figures with image panels) are reproduced by
running the scripts; their image-derived intermediate files are not released.

## Notes on reproduction

- **Splits.** All results use the five block splits in `data/splits/block/`. The official split is used only to
  measure the inflation of accuracy.
- **Two test sets.** Analyses that need free-text generation use a balanced sample of 600 test crops (100 per class)
  of each split; all other results use the full test sets. The paper states which one each number refers to.
- **Selection.** Every design choice (cue layer, ridge strength, route training mode, residual features, residual
  penalty) is made on validation data or by block cross-validation within the training set.
- **Abstention.** Accuracy at a given coverage takes the threshold as a quantile of each test set's confidences.
  Step 34 instead fixes the threshold on validation data and applies it unchanged to test.
- **Seeds.** The LoRA, Qwen2.5-VL-3B, logit-lens and jittered-box results are reported for seed 0; InternVL3-2B, the
  contrastive-cue baseline and the other variants on all five block splits.
- **Annotations.** Cue presence was annotated by hand; see [`data/README.md`](data/README.md) for the batches and the
  blind review.

## Limitations

The study uses one coastal camera network, ground-truth boxes rather than a detector, compact models, a fixed
vocabulary of sixteen cues and six vessel classes; operator correction is simulated, not measured with operators.
Overlap between vessels remains the main source of error. Each limitation is discussed in the paper.

## Licence

Code: Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Data and results: CC BY 4.0
([`DATA_LICENSE.md`](DATA_LICENSE.md)); the SeaShips boxes and labels they contain remain subject to the SeaShips terms.

## Citation

If you use this code or data, please cite the paper (details will be updated on publication) and SeaShips:

```bibtex
@article{korupoju_fides,
  author  = {Korupoju, Anil Kumar},
  title   = {An evidence-routed multimodal large language model for faithful identification and explanation of
             ships in vessel traffic surveillance},
  journal = {Ocean Engineering},
  note    = {Submitted}
}

@article{shao2018seaships,
  author  = {Shao, Zhenfeng and Wu, Wenjing and Wang, Zhongyuan and Du, Wan and Li, Chengyuan},
  title   = {{SeaShips}: A large-scale precisely annotated dataset for ship detection},
  journal = {IEEE Transactions on Multimedia},
  volume  = {20}, number = {10}, pages = {2593--2604}, year = {2018},
  doi     = {10.1109/TMM.2018.2865686}
}
```

## Contact

Anil Kumar Korupoju, Research and Development, Indian Register of Shipping, Mumbai, India —
anil.korupoju@irclass.org
