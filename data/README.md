# Data files

All files are plain CSV, JSON or text and are released under CC BY 4.0 (see `../DATA_LICENSE.md`). Image identifiers
(`img_id`) are the six-digit SeaShips file names; a crop is identified as `<img_id>_<box index>`, where the box index is
the position of the `<object>` element in the SeaShips annotation file. Crops are cut from the ground-truth box with 5%
padding of the box width and height on each side.

## Files

| Path | Content |
| --- | --- |
| `crop_index.csv` | One row per vessel crop (9,221): crop id, image id, SeaShips class and box. |
| `timestamps.csv` | Capture date and time read from each image's overlay by template matching, with a read status. 6,831 images (97.6%) have a readable time. |
| `cue_questions.csv` | The sixteen label-free yes/no cue questions, exactly as put to the model. |
| `cameras/camera_assigned.csv` | Camera of every image, read from the image overlay, and its leave-one-camera-out fold. |
| `splits/block/groups.csv` | Block of each image and its assignment in each of the five block splits. |
| `splits/block/clean/seed0` ... `seed4` | Image-id lists `train.txt`, `val.txt`, `trainval.txt`, `test.txt` (VOC style). |
| `splits/campaign/` | Leave-one-campaign-out splits: one folder per held-out campaign with the same four lists, and `campaign_summary.json`. |
| `splits/loco/` | Leave-one-camera-out splits: one folder per held-out camera fold (`hold_HJ005`, `hold_HQ002`, `hold_HQ010_HQ011`, `hold_HQ211`) with the same lists. |
| `splits/injection/` | Near-duplicate frames returned to training (Step 54): for each block split, `seedK_ctrl` (training unchanged), `seedK_leak` (every fifth image of each test block moved into training) and `seedK_size` (as many validation images moved into training), with the same remaining test images; `inject_build.json` gives the counts. |
| `annotations/<batch>/` | Cue annotations of one batch: the key file (crop id and class) and the filled sheet. File names: `pilot/pilot_key.csv`, `pilot/pilot_cues_filled.csv`; `pilot2/pilot_key.csv`, `pilot2/pilot_cues.csv`; all other batches `key.csv`, `cues_filled.csv`. The scripts select batches by these names, so keep them unchanged. |
| `blind_check/gold2/` | Blind review: `gold2_key.csv` (crop, cue and hidden stratum of each item) and `gold2_filled.csv` (judgements). |

## Block splits

Images are joined by visual links (at most ten indices apart, full-frame DINOv2-base cosine similarity at least 0.95,
or most similar same-class crop pair at least 0.80) and by time links (consecutive in capture time and at most 60 s
apart, any camera). The connected components form 262 blocks, which are assigned to training, validation and test in
proportions of 25/25/50% of images with class balance, for five random seeds. Use the lists as given; they are the
splits on which all results are reported.

## Cue annotations

Each crop of a batch is marked, for each cue, as present (`P`), absent (`A`) or not visible (`N`). A crop counts as
annotated when at least one answer is `P` or `A`. Every batch was drawn on block split seed 0.

| Batch | Crops | Annotated | Used by |
| --- | --- | --- | --- |
| `pilot` | 22 | 21 | FIDES, cue bottleneck, LoRA baselines |
| `pilot2` (10 cues) | 141 | 137 | LoRA baselines only |
| `train360` | 104 | 103 | FIDES, cue bottleneck, LoRA baselines |
| `val360` | 119 | 116 | FIDES, cue bottleneck |
| `test300` | 300 | 296 | evaluation and simulated operator correction only |
| `fish60` | 54 | 54 | FIDES |

**Provenance.** The cues were annotated by hand. Only the present, absent and not-visible answers are used in the
study; free-text comments are not used and are not included here. The annotations are checked in two ways: an
annotation-free variant of FIDES uses no annotation at any step, and every claim about whether cited cues are visible,
and about vessels outside the six classes, rests on the separate blind review in `blind_check/`, which also measures
the agreement of the annotations with an independent judgement (Step 44).

## Unseen cameras

The camera of each image is read from the text overlay of the frame. Each leave-one-camera-out fold tests on all
images of one camera (`hold_HQ010_HQ011` holds two cameras together); training and validation
drop every image that shares a capture block with a test image. Cameras with few images are used for training only and
are never tested. `scripts/39_camera_split.py split` rebuilds the folds from `cameras/camera_assigned.csv`.

## Blind review

Each page of the blind-review booklet showed 24 numbered test crops and one cue question; the crops for which the
answer was yes and those that could not be judged were marked, and all others counted as no; labels and model outputs
were not consulted. For eight cues, crops were drawn in hidden strata from the seed-0 test predictions (10 with the
cue cited, 6 with the cue present but not cited, 8 with the cue absent). Four further pages showed 96 random test crops
(16 per class) with the question whether the vessel is clearly none of the six types. The strata are recorded in
`gold2_key.csv`; the booklet itself contains SeaShips images and is not included, but `scripts/27_gold_v2.py sample`
regenerates it from the images.
