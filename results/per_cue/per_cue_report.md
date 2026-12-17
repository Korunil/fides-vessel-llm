# Per-cue diagnostics over splits

Splits: seed0, seed1, seed2, seed3, seed4. Usable: at least 5 present and 5 absent calibration annotations; citable: usable and non-test AUROC >= 0.75. AUROC against the annotations (non-test = calibration crops; test = annotated test crops); r = 5-fold block-CV correlation of the distilled head with the teacher. Values: mean (min–max) over splits.

| Cue | Usable (splits) | Citable (splits) | Calibration P/A (seed 0) | AUROC non-test | AUROC test | Distillation r |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 5/5 | 5/5 | 147P/124A | 0.95 (0.95–0.95) | 0.93 (0.92–0.93) | 0.89 (0.89–0.90) |
| H2 | 5/5 | 5/5 | 217P/54A | 0.88 (0.86–0.90) | 0.76 (0.73–0.78) | 0.86 (0.86–0.87) |
| H4 | 5/5 | 5/5 | 115P/177A | 0.89 (0.88–0.90) | 0.94 (0.92–0.95) | 0.90 (0.89–0.90) |
| S1 | 5/5 | 0/5 | 177P/65A | 0.43 (0.41–0.46) | 0.57 (0.55–0.59) | 0.75 (0.74–0.77) |
| S2 | 5/5 | 0/5 | 65P/223A | 0.69 (0.67–0.70) | 0.76 (0.74–0.77) | 0.72 (0.71–0.73) |
| S3 | 5/5 | 5/5 | 15P/258A | 0.99 (0.99–1.00) | 0.99 (0.98–0.99) | 0.88 (0.87–0.88) |
| S4 | 5/5 | 5/5 | 22P/251A | 1.00 (0.99–1.00) | 0.99 (0.99–1.00) | 0.87 (0.86–0.87) |
| G3 | 5/5 | 5/5 | 40P/221A | 0.93 (0.92–0.94) | 0.92 (0.91–0.94) | 0.90 (0.88–0.91) |
| G4 | 5/5 | 5/5 | 64P/177A | 0.86 (0.85–0.87) | 0.89 (0.87–0.90) | 0.85 (0.83–0.86) |
| C1 | 5/5 | 5/5 | 18P/266A | 0.99 (0.98–0.99) | 1.00 (1.00–1.00) | 0.92 (0.92–0.93) |
| C2 | 5/5 | 5/5 | 15P/266A | 0.96 (0.96–0.97) | 0.91 (0.90–0.92) | 0.90 (0.89–0.91) |
| C3 | 5/5 | 0/5 | 9P/218A | 0.52 (0.43–0.60) | 0.83 (0.80–0.86) | 0.78 (0.75–0.82) |
| C4 | 5/5 | 0/5 | 77P/150A | 0.71 (0.70–0.73) | 0.83 (0.82–0.85) | 0.86 (0.85–0.87) |
| L1 | 5/5 | 5/5 | 46P/233A | 1.00 (1.00–1.00) | 0.95 (0.95–0.96) | 0.93 (0.93–0.93) |
| F1 | 1/5 | 1/5 | 6P/277A | 0.97 (0.91–0.99) | 0.93 (0.90–0.95) | 0.90 (0.89–0.91) |
| F2 | 1/5 | 0/5 | 8P/276A | 0.86 (0.70–0.93) | 0.70 (0.69–0.71) | 0.70 (0.69–0.71) |

## Per split

| Split | Cue layer, ridge | Usable | Citable |
| --- | --- | --- | --- |
| seed0 | img_L16, 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 F1 F2 (16) | H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 F1 (11) |
| seed1 | img_L16, 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 (10) |
| seed2 | img_L16, 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 (10) |
| seed3 | img_L16, 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 (10) |
| seed4 | img_L16, 1000.0 | H1 H2 H4 S1 S2 S3 S4 G3 G4 C1 C2 C3 C4 L1 (14) | H1 H2 H4 S3 S4 G3 G4 C1 C2 L1 (10) |