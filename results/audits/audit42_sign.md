# Step 42 - citation-sign audit (Eq. 7)

A *below-mean* citation is a cited present cue (c >= 0.5) whose value is below its training mean (c~ < 0); it is cited because its weight favours the runner-up, i.e. it supports the answer by being weaker than usual. Values within 0.005 of the mean cannot be decided at 2 decimals.

| run | test_vessels | citations | below_mean | below_share_% | undecided_2dp | vessels_with_below_% | tierA_vessels | tierB_vessels | tierA_cites_per_vessel | tierB_cites_per_vessel | tierA_no_citation_% | tierB_no_citation_% | below_annotated | below_supported_% | below_absent_% | other_annotated | other_supported_% | other_absent_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D:\FIDES\outputs\seeds\seed0\evidence_v3 | 4600 | 6954 | 0 | 0.0 | 18 | 0.0 | 3689 | 911 | 1.7 | 0.8 | 8.2 | 34.9 | 0 | nan | nan | 447 | 83.0 | 11.4 |
| D:\FIDES\outputs\seeds\seed1\evidence_v3 | 4599 | 7048 | 0 | 0.0 | 15 | 0.0 | 3684 | 915 | 1.7 | 0.8 | 8.4 | 35.4 | 0 | nan | nan | 461 | 82.0 | 12.1 |
| D:\FIDES\outputs\seeds\seed2\evidence_v3 | 4606 | 7001 | 0 | 0.0 | 7 | 0.0 | 3743 | 863 | 1.7 | 0.8 | 8.8 | 41.7 | 0 | nan | nan | 450 | 82.4 | 11.8 |
| D:\FIDES\outputs\seeds\seed3\evidence_v3 | 4606 | 7074 | 0 | 0.0 | 27 | 0.0 | 3734 | 872 | 1.7 | 0.7 | 7.0 | 45.5 | 0 | nan | nan | 434 | 83.2 | 10.6 |
| D:\FIDES\outputs\seeds\seed4\evidence_v3 | 4603 | 6954 | 0 | 0.0 | 12 | 0.0 | 3760 | 843 | 1.7 | 0.7 | 8.3 | 43.9 | 0 | nan | nan | 432 | 83.8 | 10.4 |

**Pooled over 5 runs:** 0 of 35031 citations below the training mean (0.0%); per run 0.0 ± 0.0%; undecided at 2 decimals 79.
Vessels with at least one below-mean citation: 0.0 ± 0.0% per run.
Citations per vessel: tier A 1.7 ± 0.0, tier B 0.8 ± 0.0; no citation: tier A 8.1 ± 0.7%, tier B 40.3 ± 4.9%.
Annotated test vessels: below-mean citations supported -% / absent -% (n = 0); other citations supported 82.9 ± 0.7% / absent 11.3 ± 0.7% (n = 2224).

| Cue | below-mean citations | all citations | share | training mean of c (per run) |
| --- | --- | --- | --- | --- |
| H1 | 0 | 4657 | 0.0% | 0.70-0.71 |
| H2 | 0 | 10728 | 0.0% | 0.82-0.83 |
| H4 | 0 | 5398 | 0.0% | 0.30-0.31 |
| S3 | 0 | 132 | 0.0% | 0.03-0.03 |
| S4 | 0 | 321 | 0.0% | 0.04-0.04 |
| G3 | 0 | 1685 | 0.0% | 0.14-0.16 |
| G4 | 0 | 4527 | 0.0% | 0.35-0.38 |
| C1 | 0 | 2109 | 0.0% | 0.10-0.11 |
| C2 | 0 | 430 | 0.0% | 0.14-0.15 |
| L1 | 0 | 5044 | 0.0% | 0.23-0.24 |
