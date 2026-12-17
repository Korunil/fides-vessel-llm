# Step 42 - operator-correction variants (annotated test vessels; residual held fixed as in Eq. 6)

full = protocol of the paper; misread = only cues on the wrong side of 0.5; cited = only cited cues; budget-k = at most k misread cues (cited first, then by margin contribution). 'route after edit' = evidence route alone on edited vessels (sensitivity only). Mean ± SD over runs.

Vessels with at least one misread cue: 79.0 ± 2.0%; misread cues per vessel 1.5 ± 0.0.

| Variant | accuracy after | cues edited / vessel | tier B after | residual overrules a right route | residual rescues a wrong route | route after edit |
| --- | --- | --- | --- | --- | --- | --- |
| before correction | 82.0 ± 2.5 | 0 | | | | |
| full | 87.2 ± 1.3 | 12.8 ± 0.8 | 18.0 ± 2.1 | 5.3 ± 2.1 | 12.2 ± 0.6 | 79.8 ± 3.0 |
| misread | 85.9 ± 1.2 | 1.5 ± 0.0 | 17.4 ± 1.9 | 5.4 ± 2.0 | 11.7 ± 1.2 | 79.6 ± 2.7 |
| cited | 83.6 ± 1.4 | 1.4 ± 0.0 | 18.3 ± 1.9 | 3.2 ± 1.5 | 13.2 ± 2.0 | 78.2 ± 1.3 |
| budget1 | 84.1 ± 1.2 | 0.8 ± 0.0 | 21.2 ± 3.3 | 5.1 ± 2.9 | 14.9 ± 1.4 | 74.3 ± 3.0 |
| budget2 | 85.4 ± 1.6 | 1.3 ± 0.0 | 17.6 ± 1.8 | 4.8 ± 2.2 | 12.3 ± 1.0 | 77.9 ± 3.2 |
| budget3 | 86.0 ± 1.4 | 1.4 ± 0.0 | 17.4 ± 1.9 | 5.1 ± 2.1 | 11.8 ± 1.3 | 79.3 ± 2.7 |

Vessels with no misread cue (full correction only snaps cues to 0/1): 336 vessel-runs; accuracy 88.2 ± 2.1 -> 89.2 ± 1.9.
Sanity check against evidence_summary.json: reproduced on every run.
