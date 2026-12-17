# Data and results licence

The files under `data/` and `results/`, and the data tables (`*.csv`) under `figures/`, in this repository were produced for this study and are released under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

You may share and adapt them for any purpose, provided that you give appropriate credit (see `CITATION.cff`),
link to the licence and indicate if changes were made.

## What the licence covers

- the capture-time block splits, the leave-one-campaign-out splits and the leave-one-camera-out splits
  (`data/splits/`);
- the camera of each image read from the image overlays (`data/cameras/`);
- the capture times read from the image overlays (`data/timestamps.csv`);
- the sixteen cue questions (`data/cue_questions.csv`);
- the cue annotations and the blind-review judgements (`data/annotations/`, `data/blind_check/`);
- the per-crop predictions, summaries and figure data (`results/`, `figures/*.csv`).

## What it does not cover

- **SeaShips images and annotations.** No image is included. The bounding boxes and vessel-type labels that appear in
  `data/crop_index.csv`, in the per-crop results and in the figure data are taken from the SeaShips annotations
  (Shao et al., 2018, doi:10.1109/TMM.2018.2865686) and remain subject to the terms under which SeaShips is
  distributed by its authors.
- **Models.** No model weights are included. Qwen3-VL, Qwen2.5-VL, InternVL3, DINOv2 and SigLIP are obtained from
  their publishers
  and are governed by their own licences.

The code is licensed separately under the Apache License 2.0 (`LICENSE`).
