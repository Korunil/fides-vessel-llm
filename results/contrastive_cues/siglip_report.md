# Step 43 - SigLIP cue scores

Model: `google/siglip-so400m-patch14-384` (torch.float16, cuda); 9221 crops x 16 cues.
Latency per vessel (batch 1, image load + preprocessing + forward, 100 crops after warm-up): median 51 ms, mean 52 ms; peak GPU memory 2.27 GB.

| Cue | Statement | median logit |
| --- | --- | --- |
| H1 | a photo of a vessel whose hull has a long parallel mid-body, box-like as on a cargo ship | -0.82 |
| H2 | a photo of a vessel with a low freeboard, the hull sitting low in the water | -1.72 |
| H4 | a photo of a small craft with a short hull | -4.74 |
| S1 | a photo of a vessel with its accommodation and bridge at the aft end | -2.35 |
| S2 | a photo of a vessel with its wheelhouse forward or midship on a short hull | -1.63 |
| S3 | a photo of a vessel with a long superstructure with several decks | -3.98 |
| S4 | a photo of a vessel with rows of passenger windows along the superstructure | -6.63 |
| G3 | a photo of a vessel with a self-unloading boom or conveyor | -2.46 |
| G4 | a photo of a vessel whose cargo area is visible and free of cranes, derricks or booms | -0.08 |
| C1 | a photo of a vessel with containers on board | -4.91 |
| C2 | a photo of a vessel with containers stowed in regular bays across the cargo area | -4.25 |
| C3 | a photo of a vessel with hatch covers fitted over the cargo holds | -2.27 |
| C4 | a photo of a vessel with an open cargo hold without hatch covers | -2.59 |
| L1 | a photo of a vessel with a heap of sand, coal or ore in or above the hold | -1.92 |
| F1 | a photo of a vessel with fishing gear such as a gantry, net drum, outriggers or trawl booms | -6.78 |
| F2 | a photo of a vessel with racks of large lamps on frames | -8.79 |
