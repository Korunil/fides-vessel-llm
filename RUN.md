# Reproducing the results

The commands below are for the Windows command prompt, run from the project folder (`%R%`), with the conda
environment of `environment.yml` active. Steps marked GPU run the multimodal LLM, DINOv2 or SigLIP; all others run on the CPU.
Each script's `--help` lists its arguments and defaults. Section numbers with § refer to this file; tables,
figures and sections of the paper are named as such.

```bat
set R=D:\FIDES
cd /d %R%
set O=%R%\outputs
set AN=%R%\data\annotations
set S=%R%\data\splits\block\clean
set G=%R%\data\splits\block\groups.csv
set VOC=%R%\data\SeaShips7000
```

Place SeaShips in `%R%\data\SeaShips7000` (folders `JPEGImages`, `Annotations`, `ImageSets\Main`) and copy the
repository's `data` folder into `%R%\data`. If the SeaShips archive unpacks into a subfolder, set `VOC` to the
folder that holds `JPEGImages`, `Annotations` and `ImageSets`; the official split is `%VOC%\ImageSets\Main`.
The annotation batches go to `%R%\data\annotations\<batch>`.

## 1. Crops, embeddings and leakage in the official split (GPU)

```bat
python scripts\01_leakage_check.py --data %R%\data\SeaShips7000 --out %O%\leakage --crops %R%\data\crops
python scripts\03_read_timestamps.py --leak %O%\leakage --out %O%\timestamps
```

Step 01 cuts the 9,221 crops, embeds crops and frames with DINOv2-base and measures the official split
(Table 2, first rows; Fig. 1). Step 03 reads the capture times (`data/timestamps.csv`).

## 2. Block splits

The splits used in the paper are in `data/splits/block` (`groups.csv` and `clean\seed0` ... `seed4`). Keep this nesting: some scripts look for `groups.csv` two levels above a split folder. To rebuild them:

```bat
set C=--leak %O%\leakage --window 10 --tau-crop 0.80 --tau-frame 0.95 --timestamps %O%\timestamps\timestamps.csv
python scripts\02_clean_splits.py %C% --time-gap 60  --out %R%\data\splits_t60
python scripts\02_clean_splits.py %C%                --out %R%\data\splits_t0
python scripts\02_clean_splits.py %C% --time-gap 300 --out %R%\data\splits_t300
python scripts\02c_collect_tables.py --adopted %R%\data\splits_t60 ^
    --sens %R%\data\splits_t0 %R%\data\splits_t60 %R%\data\splits_t300 --out %O%\split_tables.md
```

The 60 s split is the one used throughout; the 0 s (visual links only) and 300 s splits are the sensitivity analysis
of Section 3.3 and Appendix E of the paper. `02b_inspect_groups.py` draws the members of the largest blocks of a class for visual inspection.

## 3. Cue annotation samples

The filled annotations are in `data/annotations`. The samples were drawn with:

```bat
python scripts\04_pilot.py sample --crops %R%\data\crops --leak %O%\leakage --split %S%\seed0 --out %AN%\pilot
python scripts\06_cue_annotation.py sample --out %AN%\test300
python scripts\06_cue_annotation.py sample --source train --per-class 60 --out %AN%\train360 ^
    --exclude %AN%\pilot\pilot_key.csv %AN%\pilot2\pilot_key.csv
```

## 4. Zero-shot answers, cue answers and hidden states (GPU)

```bat
set Q3=Qwen/Qwen3-VL-2B-Instruct
set A=%AN%\pilot %AN%\pilot2 %AN%\train360 %AN%\val360 %AN%\test300 %AN%\fish60
python scripts\05_zeroshot_vlm.py run   --mode plain  --model %Q3% --out %O%\zeroshot
python scripts\05_zeroshot_vlm.py run   --mode cue    --model %Q3% --out %O%\zeroshot
python scripts\05_zeroshot_vlm.py run   --mode verify --model %Q3% --out %O%\zeroshot ^
    --verify-items ann test train --train-per-class 150 --split %S%\seed0 --ann %A%
python scripts\05_zeroshot_vlm.py score --mode plain  --model %Q3% --out %O%\zeroshot
python scripts\05_zeroshot_vlm.py score --mode cue    --model %Q3% --out %O%\zeroshot
python scripts\11_layer_probe.py extract --model %Q3% --out %O%\layers_qwen3vl2b
python scripts\11_layer_probe.py probe --out %O%\layers_qwen3vl2b ^
    --vlm-answers %O%\zeroshot\plain_Qwen3-VL-2B-Instruct.jsonl
python scripts\16_readout.py extract --out %O%\readout_qwen3vl2b
python scripts\20_dino_variants.py extract --out %O%\dino_variants
```

`plain` is the class prompt, `cue` the free-text prompt with cited features and `verify` the sixteen cue questions
(the teacher signal). The other models of Section 5.2 of the paper are run with `--model` set to their Hugging Face name.

## 5. Readout analysis and repair

```bat
python scripts\16_readout.py analyze --out %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b
python scripts\17_readout_explore.py --out %O%\readout_qwen3vl2b\explore ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b ^
    --verify %O%\zeroshot\verify_Qwen3-VL-2B-Instruct.jsonl ^
    --train-ann %AN%\pilot %AN%\pilot2 %AN%\train360 %AN%\val360
python scripts\18_readout_deploy.py run   --repair %O%\readout_qwen3vl2b\explore\repair.npz --out %O%\readout_qwen3vl2b\deploy
python scripts\18_readout_deploy.py score --out %O%\readout_qwen3vl2b\deploy
python scripts\19_complex_repair.py --out %O%\readout_qwen3vl2b\complex ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b
python scripts\20_dino_variants.py probe --out %O%\dino_variants --hard %O%\readout_qwen3vl2b\complex\hard_crops.csv
python scripts\21_logit_lens.py export --out %O%\lens_qwen3vl2b --readout %O%\readout_qwen3vl2b
python scripts\21_logit_lens.py lens   --out %O%\lens_qwen3vl2b --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b
```

Step 16 gives the readout steps G0–G5 (Table 9; pass `--split %S%\seedK` for the other splits), Step 18 applies the
repair inside generation on the 600-crop sample and Step 21 the logit lens (Fig. F.1).

## 6. Baselines: LoRA fine-tuning and the expert verdict (GPU)

LoRA on Qwen2.5-VL-3B (the script's default model), its zero-shot counterpart, the cited features checked against
the annotated test crops, and the comparison with the frozen DINOv2 probe (Section 5.2 of the paper):

```bat
set Q25=Qwen/Qwen2.5-VL-3B-Instruct
set P=%AN%\pilot %AN%\pilot2 %AN%\train360
set Z=%O%\zeroshot
python scripts\07_finetune.py --model %Q25% --out %O%\ft_qwen3b_v2 --pilots %P%
for %%M in (plain cue) do python scripts\05_zeroshot_vlm.py run --mode %%M --model %O%\ft_qwen3b_v2\merged --out %Z%
for %%M in (plain cue) do python scripts\05_zeroshot_vlm.py run --mode %%M --model %Q25% --out %Z%
for %%M in (plain cue) do python scripts\05_zeroshot_vlm.py score --mode %%M --model %O%\ft_qwen3b_v2\merged --out %Z%
python scripts\06_cue_annotation.py analyze --out %AN%\test300 --zs %Z%\cue_ft_qwen3b_v2_merged.jsonl
python scripts\08_compare_baseline.py --out %O%\compare ^
    --runs %Z%\plain_ft_qwen3b_v2_merged.jsonl %Z%\cue_ft_qwen3b_v2_merged.jsonl ^
           %Z%\plain_Qwen2.5-VL-3B-Instruct.jsonl %Z%\cue_Qwen2.5-VL-3B-Instruct.jsonl
```

`06_cue_annotation.py analyze` scores the cited features of a `cue` run against the test annotations; run it with
`--zs` set to any other `cue_*.jsonl` file for the zero-shot models.

LoRA on Qwen3-VL-2B, used for the fine-tuned backbone of FIDES and for the paired comparison of Step 36:

```bat
python scripts\07_finetune.py --model %Q3% --out %O%\ft_qwen3vl2b --pilots %P%
for %%M in (plain cue) do python scripts\05_zeroshot_vlm.py run --mode %%M --model %O%\ft_qwen3vl2b\merged --out %O%\zeroshot
python scripts\11_layer_probe.py extract --model %O%\ft_qwen3vl2b\merged --out %O%\layers_qwen3vl2b_lora
python scripts\16_readout.py extract --model %O%\ft_qwen3vl2b\merged --out %O%\readout_qwen3vl2b_lora
python scripts\16_readout.py analyze --out %O%\readout_qwen3vl2b_lora --layers %O%\layers_qwen3vl2b_lora
```

Expert verdict in the prompt, and the cue bottleneck alone:

```bat
python scripts\14_expert_prompt.py hints --out %O%\expert_prompt
python scripts\14_expert_prompt.py run   --out %O%\expert_prompt --mode cue --hint true
python scripts\14_expert_prompt.py score --out %O%\expert_prompt
python scripts\41_sycophancy_checks.py --out %O%\expert_prompt --test-ann %AN%\test300
python scripts\10_cue_bottleneck.py --out %O%\cbm_qwen3vl2b --verify %O%\zeroshot\verify_Qwen3-VL-2B-Instruct.jsonl
```

For the further backbones in FIDES (§7 below), repeat Steps 4 and 5 with `--model %Q25%` (and with the fine-tuned
model) and write the outputs to separate folders.

## 7. FIDES on the five block splits and the official split

`E` is the name of the FIDES output folder inside each split's folder; every later step reads from it.

```bat
set E=evidence_v3
set V=%O%\zeroshot\verify_Qwen3-VL-2B-Instruct.jsonl
set DV=%O%\leakage\crop_embeddings.npy %O%\dino_variants\emb_giant_224_cls.npy
set H=%O%\readout_qwen3vl2b\complex\hard_crops.csv
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\%E% ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %V% --dino %DV% ^
    --split %S%\seed%%K --groups %G% --ann %A% --only-mode ia50 --hard %H% --dump-decision
python scripts\22_evidence_model.py --out %O%\seeds\official\%E% ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %V% --dino %DV% ^
    --split %VOC%\ImageSets\Main --groups %G% --ann %A% --only-mode ia50 --hard %H% --dump-decision
```

Step 23 expects each run folder to hold `evidence\evidence_summary.json`, so the summaries are first copied into
that structure:

```bat
for %%S in (seed0 seed1 seed2 seed3 seed4 official) do if exist %O%\seeds\%%S\%E%\evidence_summary.json (
  if not exist %O%\seeds_%E%\%%S\evidence mkdir %O%\seeds_%E%\%%S\evidence
  copy /y %O%\seeds\%%S\%E%\evidence_summary.json %O%\seeds_%E%\%%S\evidence\ > nul )
set RUNS=
for %%S in (seed0 seed1 seed2 seed3 seed4 official) do if exist %O%\seeds_%E%\%%S call set RUNS=%%RUNS%% %O%\seeds_%E%\%%S
python scripts\23_evidence_summary.py --out %O%\seeds\%E%_summary.md --runs %RUNS%
```

Each Step 22 run writes `evidence_per_crop.csv`, `evidence_per_crop_extra.csv` and `evidence_summary.json` (in
`results/block_splits`; `--dump-decision` adds the citation records that Step 42 reads), covering accuracy, tiers, the evidence dial, the causal tests and operator correction. Step 23
gives the mean and SD over the five block splits and the official split separately. Variants:

- annotation-free: add `--no-ann` and write to `evidence_noann` instead of `%E%` (the name Step 40 uses in §10 below);
- second backbone or fine-tuned backbone: point `--readout`, `--layers` and `--verify` at the outputs of Steps 4–5
  for that model.

## 8. Unseen capture campaigns

```bat
python scripts\29_temporal_split.py build --timestamps %O%\timestamps\timestamps.csv --groups %G% ^
    --leak %O%\leakage --clean %S%\seed0 --out %R%\data\splits_campaign
for /d %%D in (%R%\data\splits_campaign\hold_*) do python scripts\22_evidence_model.py --out %O%\campaign\%%~nxD ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %V% --dino %DV% ^
    --split %%D --groups %G% --ann %A% --only-mode ia50
set RUNS=
set NAMES=
for /d %%D in (%O%\campaign\hold_*) do (call set RUNS=%%RUNS%% %%D& call set NAMES=%%NAMES%% %%~nxD)
python scripts\29_temporal_split.py pooled --leak %O%\leakage --clean %S%\seed0 --groups %G% --out %O%\campaign ^
    --runs %RUNS% --names %NAMES% ^
    --clean-runs %O%\seeds\seed0\%E% %O%\seeds\seed1\%E% %O%\seeds\seed2\%E% %O%\seeds\seed3\%E% %O%\seeds\seed4\%E%
```

`pooled` compares each held-out vessel with the same vessel on the five block splits (Table 13).
`count_untimed_blocks.py` counts the images that the campaign design leaves out because their capture time could
not be read:

```bat
python scripts\count_untimed_blocks.py
```

## 9. Checks, statistics, runtime and figures

```bat
set PC=%O%\seeds\seed0\%E%\evidence_per_crop.csv %O%\seeds\seed1\%E%\evidence_per_crop.csv ^
       %O%\seeds\seed2\%E%\evidence_per_crop.csv %O%\seeds\seed3\%E%\evidence_per_crop.csv ^
       %O%\seeds\seed4\%E%\evidence_per_crop.csv
python scripts\25_similarity_bands.py --out %O%\recurring ^
    --splits %S%\seed0 %S%\seed1 %S%\seed2 %S%\seed3 %S%\seed4 --per-crop %PC%
python scripts\27_gold_v2.py score --out %R%\data\blind_check\gold2 --per-crop %O%\seeds\seed0\%E%\evidence_per_crop.csv ^
    --ann %AN%\test300 %AN%\fish60
python scripts\28_data_conditions.py --out %O%\conditions --per-crop %PC% ^
    --hard %H% --gold %R%\data\blind_check\gold2
python scripts\30_significance.py ^
    --runs %O%\seeds\seed0\%E% %O%\seeds\seed1\%E% %O%\seeds\seed2\%E% %O%\seeds\seed3\%E% %O%\seeds\seed4\%E% ^
    --groups %G% --conditions %O%\conditions\conditions.csv --out %O%\significance
python scripts\34_val_threshold.py ^
    --runs %O%\seeds\seed0\%E% %O%\seeds\seed1\%E% %O%\seeds\seed2\%E% %O%\seeds\seed3\%E% %O%\seeds\seed4\%E%
python scripts\31_runtime.py --out %O%\runtime --n 100 --cue-heads %O%\seeds\seed0\%E%\cue_heads.npz ^
    --dino-model facebook/dinov2-giant
python scripts\32_figure_data.py --out %O%\figure_data
python scripts\33_annotation_counts.py --out %O%\annotation_counts.md
python figures\make_figures.py --per-crop %O%\figure_data\per_crop_figures.csv ^
    --logit-lens %O%\figure_data\fig4_logit_lens.csv --extra %O%\seeds\seed0\%E%\evidence_per_crop_extra.csv ^
    --frames %VOC%\JPEGImages --out %R%\figures_out
```

Step 28 must run before Step 30, which reads `conditions.csv`. Step 34 applies the confidence threshold that keeps a
given share of validation vessels unchanged to the test sets (abstention with a threshold fixed in advance).

`make_figures.py` draws the nine figures of the paper; their file names map to the paper as follows:
`fig1_leakage` (Fig. 1), `fig3_worked_example` (Fig. 2), `fig2_architecture` (Fig. 3), `fig4_summary` (Fig. 4),
`fig6_dial` (Fig. 5), `fig8_risk_coverage` (Fig. 6), `fig7_overlap` (Fig. 7), `fig9_failure_examples` (Fig. D.1) and
`fig5_logit_lens` (Fig. F.1). It reads each frame and its annotation from the `--frames` folder (`<img_id>.jpg` and
`<img_id>.xml` side by side; copy the frames and annotation files into one folder if needed). The small tables in
`figures/` (example vessels, their cue values and annotations, overlap bins, risk-coverage curves, logit lens) are
the data behind the figures; without `--per-crop` and `--extra` the script draws from them, and the image panels then
need `--frames` or a `figures/frames_cache` folder of crops cut from SeaShips.

## 10. Additional analyses: errors, citations, cues, variants and unseen cameras

These steps use the outputs of Steps 4–9 and the variables set above. `RS` lists the five block-split runs of Step 22.

```bat
set RS=%O%\seeds\seed0\%E% %O%\seeds\seed1\%E% %O%\seeds\seed2\%E% %O%\seeds\seed3\%E% %O%\seeds\seed4\%E%
```

**Confusion matrix, paired hallucination comparison and per-cue diagnostics** (CPU, seconds):

```bat
python scripts\35_confusion.py --out %O%\confusion --runs %RS%
python scripts\14_expert_prompt.py run --out %O%\expert_prompt --mode cue --hint none
python scripts\36_paired_hallucination.py --out %O%\paired_free_text\zero_shot ^
    --zs %O%\expert_prompt\cue_none_Qwen3-VL-2B-Instruct.jsonl ^
    --per-crop %O%\seeds\seed0\%E%\evidence_per_crop.csv --ann %AN%\test300 --groups %G%
python scripts\36_paired_hallucination.py --out %O%\paired_free_text\lora_qwen3vl2b ^
    --zs %O%\zeroshot\cue_ft_qwen3vl2b_merged.jsonl ^
    --per-crop %O%\seeds\seed0\%E%\evidence_per_crop.csv --ann %AN%\test300 --groups %G%
python scripts\37_per_cue.py --out %O%\per_cue --runs %RS%
python scripts\34_val_threshold.py --runs %RS% > %O%\val_threshold.md
python scripts\macro_f1.py --root %O%\seeds --run %E% > %O%\macro_f1.txt
python scripts\check_modes.py %O%
```

Step 36 compares the features cited by free text with those of FIDES on the same annotated test crops of seed 0, for
the zero-shot model (Qwen3-VL-2B, cue prompt without a verdict) and for its LoRA-tuned version (Step 6). `macro_f1.py`
gives macro-F1 and per-class recall and F1 over the five block splits; `check_modes.py` lists the validation and test
accuracy of each evidence-route training mode in every Step 22 report.

**Citations, operator correction and blind review** (CPU, seconds). Step 42 reads the citation records of the five
main runs of §7:

```bat
python scripts\42_citation_correction_audit.py sign --out %O%\audits --ann %AN%\test300 --runs %RS%
python scripts\42_citation_correction_audit.py correction --out %O%\audits --runs %RS%
python scripts\44_blind_visibility.py --gold %R%\data\blind_check\gold2 --ann %AN%\test300 ^
    --per-crop %O%\seeds\seed0\%E%\evidence_per_crop.csv --out %O%\audits
```

`sign` checks every citation against Eq. (7) and splits citations and their support by tier; `correction` compares
operator-correction variants (all annotated cues, misread cues only, cited cues only, edit budgets). Step 44 scores
the blind-review judgements of the cues that FIDES cites (visibility with its Wilson interval, the citation-weighted
share, per cue) and the agreement of the hand annotations with the blind review.

**Errors in tier B** (CPU, seconds), on the per-vessel files of the block splits, the held-out campaigns (§8)
and the held-out cameras (below):

```bat
python scripts\tier_error_share.py --label "Block splits" %PC%
```

and likewise with `--label "Unseen campaigns"` and the `evidence_per_crop.csv` files in `%O%\campaign\hold_*`, and
with `--label "Unseen cameras"` and those in `%O%\loco\hold_*`.

**Contrastive cues without an LLM (SigLIP)** (GPU, then CPU). Step 43 scores every crop against the sixteen cue
statements with `google/siglip-so400m-patch14-384`; Step 22 then uses these scores directly as cue values
(`--direct-cues`) with a residual on the DINOv2-giant embedding alone (`--res-dino-only`), so no LLM takes part in the
decision:

```bat
python scripts\43_siglip_cues.py --out %O%\siglip --crops %R%\data\crops --leak %O%\leakage
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\siglip_cbm ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %O%\siglip\siglip_cues.jsonl ^
    --dino %DV% --split %S%\seed%%K --groups %G% --ann %A% --only-mode ia50 --hard %H% ^
    --direct-cues --res-dino-only --dump-decision
set SR=%O%\seeds\seed0\siglip_cbm %O%\seeds\seed1\siglip_cbm %O%\seeds\seed2\siglip_cbm ^
       %O%\seeds\seed3\siglip_cbm %O%\seeds\seed4\siglip_cbm
python scripts\23_evidence_summary.py --out %O%\contrastive_cues\siglip_summary.md --runs %SR%
python scripts\30_significance.py --runs %SR% --groups %G% --out %O%\contrastive_cues\siglip_significance
python scripts\37_per_cue.py --out %O%\contrastive_cues\siglip_per_cue --runs %SR%
python scripts\40_variant_table.py --out %O%\contrastive_cues\siglip_variants.md ^
    --set "FIDES=%O%\seeds\seed{seed}\%E%" --set "SigLIP cues=%O%\seeds\seed{seed}\siglip_cbm"
```

Step 36 compares the cited features of free-text answers (Qwen3-VL-2B, cue prompt without a verdict; GPU if not yet
run in Step 6) with those of FIDES on the same annotated test crops of seed 0 (exact sign and McNemar tests,
block-bootstrap intervals). Step 37 reads the per-cue block that Step 22 writes into `evidence_summary.json`.

**Variants of FIDES on the five block splits** (CPU): without DINOv2-giant in the residual, with cue heads trained on
0/1 teacher answers, and the annotation-free variant with 0/1 targets; then the DINOv2-giant probe alone.

```bat
set M=--readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %V% --groups %G% --only-mode ia50 --hard %H%
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_nodino %M% ^
    --split %S%\seed%%K --ann %A%
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_bin %M% ^
    --split %S%\seed%%K --ann %A% --dino %DV% --binary-teacher
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_noann_bin %M% ^
    --split %S%\seed%%K --ann %A% --dino %DV% --no-ann --binary-teacher
for %%K in (0 1 2 3 4) do (
  python scripts\20_dino_variants.py probe --out %O%\dino_variants --variants giant:224 --split %S%\seed%%K
  copy /y %O%\dino_variants\dino_variants_report.md %O%\dino_variants\giant_probe_seed%%K.md > nul )
```

**Third backbone, another model family: InternVL3-2B** (GPU, then CPU):

```bat
set IV=OpenGVLab/InternVL3-2B-hf
python scripts\05_zeroshot_vlm.py run --mode verify --model %IV% --out %O%\zeroshot ^
    --verify-items ann test train --train-per-class 150 --split %S%\seed0 --ann %A%
python scripts\11_layer_probe.py extract --model %IV% --out %O%\layers_internvl3_2b
python scripts\16_readout.py extract --model %IV% --out %O%\readout_internvl3_2b
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_internvl3_2b ^
    --readout %O%\readout_internvl3_2b --layers %O%\layers_internvl3_2b ^
    --verify %O%\zeroshot\verify_InternVL3-2B-hf.jsonl --dino %O%\dino_variants\emb_giant_224_cls.npy ^
    --split %S%\seed%%K --groups %G% --ann %A% --only-mode ia50
```

**Imprecise boxes and the target in context** (GPU, then CPU). Step 38 writes crop folders with the usual file names:
`jitter` moves each edge of every seed-0 test box by up to ±10% or ±20% of the box size; `context` cuts every crop from
a box twice the size with the target box drawn. Steps 11, 16 and 20 extract features from these folders, and Step 20b
writes the DINOv2-giant embedding file that Step 22 reads.

```bat
python scripts\38_alt_crops.py jitter --level 0.10 --split %S%\seed0 --out %R%\data\crops_jitter10
python scripts\38_alt_crops.py jitter --level 0.20 --split %S%\seed0 --out %R%\data\crops_jitter20
python scripts\38_alt_crops.py context --factor 2.0 --out %R%\data\crops_context2
for %%C in (jitter10 jitter20 context2) do (
  python scripts\11_layer_probe.py extract --crops %R%\data\crops_%%C --out %O%\layers_%%C
  python scripts\16_readout.py extract --crops %R%\data\crops_%%C --out %O%\readout_%%C
  python scripts\20_dino_variants.py extract --variants giant:224 --crops %R%\data\crops_%%C --out %O%\dino_%%C
  python scripts\20b_giant_npy.py --leak %O%\leakage --dir %O%\dino_%%C )
set C=--verify %V% --groups %G% --ann %A% --only-mode ia50
python scripts\22_evidence_model.py --out %O%\seeds\seed0\evidence_jitter00 --readout %O%\readout_qwen3vl2b ^
    --layers %O%\layers_qwen3vl2b --dino %O%\dino_variants\emb_giant_224_cls.npy --split %S%\seed0 %C%
for %%J in (10 20) do python scripts\22_evidence_model.py --out %O%\seeds\seed0\evidence_jitter%%J ^
    --readout %O%\readout_jitter%%J --layers %O%\layers_jitter%%J ^
    --dino %O%\dino_jitter%%J\emb_giant_224_cls.npy --split %S%\seed0 %C%
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_context2 ^
    --readout %O%\readout_context2 --layers %O%\layers_context2 ^
    --dino %O%\dino_context2\emb_giant_224_cls.npy --split %S%\seed%%K %C%
set X=evidence_context2
python scripts\28_data_conditions.py --out %O%\conditions_context2 --hard %H% --gold %R%\data\blind_check\gold2 ^
    --per-crop %O%\seeds\seed0\%X%\evidence_per_crop.csv %O%\seeds\seed1\%X%\evidence_per_crop.csv ^
               %O%\seeds\seed2\%X%\evidence_per_crop.csv %O%\seeds\seed3\%X%\evidence_per_crop.csv ^
               %O%\seeds\seed4\%X%\evidence_per_crop.csv
```

The jittered runs are trained on the usual crops and tested on the jittered test crops; `evidence_jitter00` is the
reference run with the same inputs and true boxes.

**Side-by-side tables of the variants** (CPU, seconds):

```bat
set P=%O%\seeds\seed{seed}
python scripts\40_variant_table.py --out %O%\variants_cpu_report.md --set "FIDES=%P%\%E%" ^
    --set "without DINOv2=%P%\evidence_nodino" --set "0/1 teacher targets=%P%\evidence_bin" ^
    --set "no annotations=%P%\evidence_noann" --set "no annotations, 0/1 targets=%P%\evidence_noann_bin"
python scripts\40_variant_table.py --out %O%\variants_gpu_report.md --set "FIDES (Qwen3-VL-2B)=%P%\%E%" ^
    --set "InternVL3-2B=%P%\evidence_internvl3_2b" --set "target in context=%P%\evidence_context2"
python scripts\40_variant_table.py --out %O%\variants_jitter_report.md --seeds 0 ^
    --set "true boxes=%P%\evidence_jitter00" --set "jitter 10%%=%P%\evidence_jitter10" ^
    --set "jitter 20%%=%P%\evidence_jitter20"
```

**Unseen cameras (leave one camera out).** `data/cameras/camera_assigned.csv` gives the camera of every image, read
from the image overlay, and its fold. Step 39 builds one split per fold: the test set holds all images of the camera,
and training drops every image that shares a capture block with a test image. Cameras with few images
(`train_only`) are never tested.

```bat
python scripts\39_camera_split.py split --clusters %R%\data\cameras\camera_assigned.csv --groups %G% --leak %O%\leakage ^
    --out %R%\data\splits\loco
for /d %%D in (%R%\data\splits\loco\hold_*) do python scripts\22_evidence_model.py --out %O%\loco\%%~nxD ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --verify %V% --dino %DV% ^
    --split %%D --groups %G% --ann %A% --only-mode ia50
set RUNS=
set NAMES=
for /d %%D in (%O%\loco\hold_*) do (call set RUNS=%%RUNS%% %%D& call set NAMES=%%NAMES%% %%~nxD)
python scripts\29_temporal_split.py pooled --leak %O%\leakage --clean %S%\seed0 --groups %G% --out %O%\loco ^
    --runs %RUNS% --names %NAMES% --clean-runs %RS%
python scripts\40_variant_table.py --out %O%\loco\loco_variants_report.md ^
    --seeds HQ211 HJ005 HQ002 HQ010_HQ011 --set "held-out camera=%O%\loco\hold_{seed}"
```

The four folds can run in parallel (one window each; set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to share the CPU). Step 29 `pooled` compares each held-out vessel with the same vessel on the
five block splits; `cluster` and `assign` of Step 39 are the tools used to read the camera names and are not needed
to reproduce the splits.

## 11. Further analyses: leakage per method, citers without the image, flags, cue source and suggested types

These steps use the outputs of §§4–10 and the variables set there (`E`, `V`, `DV`, `H`, `A`, `RS`, `SR`). `F` holds
the arguments shared by the Step 22 runs of FIDES, `SG` those of the contrastive-cue runs (§10).

```bat
set F=--readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --groups %G% --ann %A% --only-mode ia50 --hard %H%
set SG=%F% --verify %O%\siglip\siglip_cues.jsonl --dino %DV% --direct-cues
set ZS=%O%\expert_prompt\cue_none_Qwen3-VL-2B-Instruct.jsonl
set ZL=%O%\zeroshot\cue_ft_qwen3vl2b_merged.jsonl
if not exist %O%\audit mkdir %O%\audit
if not exist %O%\additional mkdir %O%\additional
```

**Leakage and shift for every method** (CPU, under an hour). Step 51 fits the 1-NN lookup and the three linear
probes on every split and keeps their per-vessel answers; Step 52 compares them with FIDES, the feature-matched
repair and the evidence route alone on the official split, the block splits, the held-out campaigns (§8) and the
held-out cameras (§10), with block-bootstrap intervals for FIDES against the DINOv2-giant probe (Table 2). Step 11
gives the LLM-state probe on the official split and each block split.

```bat
set SPL=--split "official=%VOC%\ImageSets\Main"
set RUN=--run "official=%O%\seeds\official\%E%"
set CAMP=
set LOCO=
for %%K in (0 1 2 3 4) do call set SPL=%%SPL%% --split "seed%%K=%S%\seed%%K"
for %%K in (0 1 2 3 4) do call set RUN=%%RUN%% --run "seed%%K=%O%\seeds\seed%%K\%E%"
for /d %%D in (%R%\data\splits_campaign\hold_*) do (call set SPL=%%SPL%% --split "camp_%%~nxD=%%D"& ^
    call set RUN=%%RUN%% --run "camp_%%~nxD=%O%\campaign\%%~nxD"& call set CAMP=%%CAMP%% camp_%%~nxD)
for /d %%D in (%R%\data\splits\loco\hold_*) do (call set SPL=%%SPL%% --split "loco_%%~nxD=%%D"& ^
    call set RUN=%%RUN%% --run "loco_%%~nxD=%O%\loco\%%~nxD"& call set LOCO=%%LOCO%% loco_%%~nxD)
python scripts\51_split_baselines.py --out %O%\audit\baselines --leak %O%\leakage --layers %O%\layers_qwen3vl2b ^
    --giant %O%\dino_variants\emb_giant_224_cls.npy %SPL%
python scripts\52_leak_shift_report.py --out %O%\audit --baselines %O%\audit\baselines ^
    --block seed0 seed1 seed2 seed3 seed4 --campaign %CAMP% --loco %LOCO% %SPL% %RUN% ^
    --zs %O%\zeroshot\plain_Qwen3-VL-2B-Instruct.jsonl --timestamps %O%\timestamps\timestamps.csv --groups %G%
python scripts\11_layer_probe.py probe --out %O%\layers_qwen3vl2b --split %VOC%\ImageSets\Main --leak %O%\leakage ^
    --report-out %O%\additional\probe_official
for %%K in (0 1 2 3 4) do python scripts\11_layer_probe.py probe --out %O%\layers_qwen3vl2b --split %S%\seed%%K ^
    --leak %O%\leakage --report-out %O%\additional\probe_seed%%K
```

The official-split row of FIDES reads the official run of §7. The contrastive-cue scorer on the official split:

```bat
python scripts\22_evidence_model.py --out %O%\official_siglip %SG% --res-dino-only --split %VOC%\ImageSets\Main ^
    --dump-decision
```

**Near-duplicate frames returned to training** (CPU; Table E.1). Step 54 `build` takes every fifth image of each test
block (hand-annotated images excluded) out of the test set and writes three splits per block split that share the
remaining test images: `ctrl` (training unchanged), `leak` (the taken images added to training) and `size` (as many
validation images moved to training). The released lists are in `data/splits/injection`. Steps 51 and 22 are run on
them and `report` compares the three:

```bat
set J=%R%\data\splits\injection
python scripts\54_leak_injection.py build --out %J% --split-root %S% --groups %G% ^
    --timestamps %O%\timestamps\timestamps.csv --ann %A%
set SPJ=
for %%K in (0 1 2 3 4) do for %%C in (ctrl leak size) do call set SPJ=%%SPJ%% --split "inj%%K_%%C=%J%\seed%%K_%%C"
python scripts\51_split_baselines.py --out %O%\audit\baselines --leak %O%\leakage --layers %O%\layers_qwen3vl2b ^
    --giant %O%\dino_variants\emb_giant_224_cls.npy %SPJ%
for %%C in (ctrl leak size) do python scripts\22_evidence_model.py --out %O%\inject\seed0_%%C %F% --verify %V% ^
    --dino %DV% --split %J%\seed0_%%C
python scripts\54_leak_injection.py report --out %O%\audit --splits %J% --baselines %O%\audit\baselines ^
    --run "inj0_ctrl=%O%\inject\seed0_ctrl" --run "inj0_leak=%O%\inject\seed0_leak" --run "inj0_size=%O%\inject\seed0_size"
```

**Citations against citers that do not look at the image** (CPU, seconds; Table G.3). Step 47 gives the shares of
cited features annotated present, absent and not visible on the annotated test crops answered by every source;
Step 49 adds a class-prior citer (the cues most often present for the answered class, or for the true class) and a
random citer, each citing as many cues as FIDES on every crop:

```bat
python scripts\47_citation_shares.py --out %O%\additional --zs "Zero-shot free text=%ZS%" ^
    --zs "LoRA free text=%ZL%" --per-crop %O%\seeds\seed0\%E%\evidence_per_crop.csv --ann %AN%\test300
python scripts\49_citation_baselines.py --out %O%\audit --zs "Zero-shot free text=%ZS%" --zs "LoRA free text=%ZL%" ^
    --per-crop "FIDES=%O%\seeds\seed0\%E%\evidence_per_crop.csv" ^
    --per-crop "Contrastive cues=%O%\seeds\seed0\siglip_cbm\evidence_per_crop.csv" ^
    --summary %O%\seeds\seed0\%E%\evidence_summary.json --ann %A% --test-ann %AN%\test300 --split %S%\seed0 --groups %G%
```

**Contrastive cues on unfamiliar footage** (CPU): the runs of §10 on the held-out campaigns and cameras, their
vessel-by-vessel comparison with the block splits and their tier B errors:

```bat
for /d %%D in (%R%\data\splits_campaign\hold_*) do python scripts\22_evidence_model.py ^
    --out %O%\campaign_siglip\%%~nxD %SG% --res-dino-only --split %%D --dump-decision
for /d %%D in (%R%\data\splits\loco\hold_*) do python scripts\22_evidence_model.py ^
    --out %O%\loco_siglip\%%~nxD %SG% --res-dino-only --split %%D --dump-decision
for %%W in (campaign loco) do (
  set RUNS=
  set NAMES=
  for /d %%D in (%O%\%%W_siglip\hold_*) do (call set RUNS=%%RUNS%% %%D& call set NAMES=%%NAMES%% %%~nxD)
  call python scripts\29_temporal_split.py pooled --leak %O%\leakage --clean %S%\seed0 --groups %G% ^
      --out %O%\%%W_siglip --runs %%RUNS%% --names %%NAMES%% --clean-runs %SR% )
```

and `tier_error_share.py` as in §10 on the `evidence_per_crop.csv` files of `%SR%` and of `%O%\campaign_siglip\hold_*`
and `%O%\loco_siglip\hold_*` (written to `%O%\additional\tier_siglip_block.txt`, `tier_siglip_campaign.txt` and
`tier_siglip_loco.txt`).

**Tier B flags against a confidence flag of the same size** (CPU, seconds; Table H.2):

```bat
python scripts\50_flags_vs_confidence.py --out %O%\audit --leak %O%\leakage --groups %G% ^
    --set "FIDES, block splits=%O%\seeds\seed*\%E%" --set "FIDES, unseen campaigns=%O%\campaign\hold_*" ^
    --set "FIDES, unseen cameras=%O%\loco\hold_*" --set "Contrastive cues, block splits=%O%\seeds\seed*\siglip_cbm" ^
    --set "Contrastive cues, unseen campaigns=%O%\campaign_siglip\hold_*" ^
    --set "Contrastive cues, unseen cameras=%O%\loco_siglip\hold_*"
```

**Cue source against residual** (CPU, overnight; Table G.1). LLM cues with the DINOv2-only residual of the
contrastive-cue baseline, and contrastive cues with the full residual of FIDES; Step 46 then recomputes the simulated
correction for the four combinations, and for the main variants with selective review and wrong edits (Table G.4):

```bat
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_v3_dinores %F% ^
    --verify %V% --dino %DV% --split %S%\seed%%K --res-dino-only --dump-decision
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\siglip_fullres %SG% ^
    --split %S%\seed%%K --dump-decision
set P=%O%\seeds\seed{seed}
python scripts\46_selective_correction.py --out %O%\audit\factorial --set "FIDES=%P%\%E%" ^
    --set "LLM cues, DINOv2-only residual=%P%\evidence_v3_dinores" ^
    --set "Contrastive cues, full residual=%P%\siglip_fullres" ^
    --set "Contrastive cues, DINOv2-only residual=%P%\siglip_cbm"
python scripts\46_selective_correction.py --out %O%\additional --set "FIDES=%P%\%E%" ^
    --set "SigLIP cues=%P%\siglip_cbm" --set "No annotations=%P%\evidence_noann" --ann %A% --ann-for "No annotations"
```

The annotation-free run (`evidence_noann`, §7) needs `--dump-decision` for Step 46.

**Calibration on training annotations only** (CPU, long: all four route modes are fitted). Platt calibration and the
cue gates are fitted on training annotations only, and the route mode is chosen on validation:

```bat
for %%K in (0 1 2 3 4) do python scripts\22_evidence_model.py --out %O%\seeds\seed%%K\evidence_v3_caltrain ^
    --readout %O%\readout_qwen3vl2b --layers %O%\layers_qwen3vl2b --groups %G% --ann %A% --hard %H% ^
    --verify %V% --dino %DV% --split %S%\seed%%K --cal-train-only --dump-decision
```

**A suggested type in the prompt** (GPU, then CPU; Section 5.2, Table F.1). Step 53 passes each of the 600 test crops
of Step 14 once with the plain prompt and once with each suggestion sentence, and measures how far the image-token
state that the cue heads read and the final-token state move; Step 14 runs the misleading verdict on the LoRA-tuned
Qwen3-VL-2B and on Qwen2.5-VL-3B; Step 55 gives the paired adoption and accuracy of all three models:

```bat
python scripts\53_hint_invariance.py extract --out %O%\audit\hint --hints %O%\expert_prompt\hints.csv ^
    --crops %R%\data\crops
python scripts\53_hint_invariance.py score --out %O%\audit\hint --hints %O%\expert_prompt\hints.csv ^
    --layers %O%\layers_qwen3vl2b --cue-heads %O%\seeds\seed0\%E%\cue_heads.npz --split %S%\seed0 --leak %O%\leakage
for %%F in (expert_prompt_lora expert_prompt_q25) do (
  if not exist %O%\%%F mkdir %O%\%%F
  copy /y %O%\expert_prompt\hints.csv %O%\%%F\hints.csv > nul )
for %%M in (plain cue) do for %%H in (none mislead) do (
  python scripts\14_expert_prompt.py run --out %O%\expert_prompt_lora --mode %%M --hint %%H ^
      --model %O%\ft_qwen3vl2b\merged --crops %R%\data\crops --test-ann %AN%\test300
  python scripts\14_expert_prompt.py run --out %O%\expert_prompt_q25 --mode %%M --hint %%H ^
      --model %Q25% --crops %R%\data\crops --test-ann %AN%\test300 )
python scripts\14_expert_prompt.py score --out %O%\expert_prompt_lora --model %O%\ft_qwen3vl2b\merged --test-ann %AN%\test300
python scripts\14_expert_prompt.py score --out %O%\expert_prompt_q25 --model %Q25% --test-ann %AN%\test300
python scripts\55_adoption_paired.py --out %O%\audit ^
    --model "Qwen3-VL-2B (zero-shot)=%O%\expert_prompt|Qwen3-VL-2B-Instruct" ^
    --model "Qwen3-VL-2B (LoRA)=%O%\expert_prompt_lora|ft_qwen3vl2b_merged" ^
    --model "Qwen2.5-VL-3B (zero-shot)=%O%\expert_prompt_q25|Qwen2.5-VL-3B-Instruct"
```

Keep the `extract` and `score` calls of Step 53 as separate commands (PyTorch and NumPy load different OpenMP runtimes
on Windows).

**Runtime of the contrastive-cue baseline** (GPU; SigLIP and DINOv2-giant only, so the peak memory is that of the
baseline alone):

```bat
python scripts\48_siglip_runtime.py --out %O%\additional --n 100 --split %S%\seed0 --leak %O%\leakage
```
