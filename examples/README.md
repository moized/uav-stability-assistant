# Small runnable example

One synthetic UAV from the test split (never used in training): a hand-drawn-style top view and its text.

```bash
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)" --unet results/seg_v3/unet.pt
```

`--unet results/seg_v3/unet.pt` uses the pinned segmentation weights (10 epochs; training log in
`results/seg_v3/train_log.json`); they are also the default, and `--unet none` uses the classical silhouette method
instead (without the reading-quality gate). Runs on a CPU in a
few seconds (about 3 s on a 4-core CPU; the first run in a fresh clone took 22 s, most of it loading the libraries
from a cold disk cache); no dataset is needed.

Expected output (the first line; the full JSON answer follows it):

```
Static margin -5 % of the mean chord (unstable). Keep the centre of gravity between 65 and 72 cm from the nose
(ideal 71 cm; now 76 cm). For a 10 % margin, move the battery 33 cm forward (to 57 cm from the nose; inside the
fuselage). Note: the fuselage's centre of mass was taken at 45 % of its length (79 cm from the nose); ...
```

Against `uav_truth.json`: the true margin is -7.9 % (the assistant reads -4.6 %), and the battery position for a
10 % margin is 50 cm from the nose (the assistant says 57 cm). Both call the aircraft unstable and move the
battery forward from 90 cm.

The physics answer for this aircraft is in `uav_truth.json` (static margin, neutral point, centre of gravity, and
the battery position that gives a 10 % margin), so the assistant's output can be checked.

The assistant runs a reading-quality gate first (`results/gate_v1/thresholds.json`; `--gate none` switches it off):
a noisy or unreadable drawing is refused with the reason instead of a margin. It also says which assumption it
made when the text does not give a structural part's position (the fuselage at 45 % of its length), because that
assumption fails on pod-and-boom aircraft.

## Demo: seven scenes

```bash
python -m iha.demo
```

The same aircraft and the pinned U-Net, a few seconds on a CPU. Scenes 6 and 7 show the other inputs a team may send:
only the drawing, or only text with the planform typed in it, in English or Turkish sentences. For each full answer
the demo also draws the planform it used, with the centre of gravity, the neutral point, the allowed range and the
battery advice (`examples/demo_out/sceneN.png`; `--plot` in `iha.assistant`). The two altered drawings are written to
`examples/demo_out/` so they can be shown.

| Scene | Input | What the assistant does |
|---|---|---|
| 1 | As given | Margin -5 % (truth -7.9 %): unstable; move the battery from 90 to 57 cm from the nose |
| 2 | Battery at 57 cm, as advised | Margin 10 %, inside the 5-25 % band; on the true aircraft the same move gives 7.1 % |
| 3 | Text without the wingspan | Refuses: the text does not give the wingspan |
| 4 | Pixel noise (sigma 25/255) | The reading-quality gate refuses the drawing |
| 5 | Nose hidden under a white square | The gate lets it through and the margin is wrong (-76 %): a known failure |
| 6 | The drawing only, no text | Where to balance it: at 40 % of the fuselage length from the nose (37-41 % for a 5-25 % margin); asks for the wingspan and the parts list |
| 7 | The text only: parts list + planform typed in cm (`uav_planform.txt`), no drawing | Margin -8 % (truth -7.9 %): unstable; move the battery to 49 cm (truth 50 cm) |

## Demo with the CLIP reader

```bash
python -m iha.demo --reader clip --out examples/demo_out_clip
```

It needs the CLIP reader's weights (`weights/clip_reader_seed0.pt`, 352 MB, not in the repository; the main README
says how to make them) and takes about 35 s on a CPU, most of it loading CLIP. The fine-tuned CLIP reads the
drawings; the physics, the centre of gravity and the advice are the same as with the U-Net.

| Scene | Input | Who reads the drawing |
|---|---|---|
| 1 | As given | CLIP |
| 2 | The battery moved where CLIP's answer said; the true margin after the move is printed | CLIP |
| 3 | Text without the wingspan | CLIP |
| 4 | A new shape never seen in training (`ood/`, T-tail, true margin 21.0 %) | CLIP |
| 5 | The same new shape | U-Net |
| 6 | Pixel noise (sigma 25/255) | CLIP, which has no reading-quality gate |
| 7 | The same noisy drawing | U-Net, with its gate |

The new shape is record o00141_l1 of the out-of-distribution split, chosen by a rule fixed before looking at the
results: among the 600 records, its CLIP and U-Net errors are together the nearest to their medians (13.4 and
6.4 % MAC, against medians of 13.4 and 6.1), and the reading-quality gate passes it (`ood/uav_truth.json`).
