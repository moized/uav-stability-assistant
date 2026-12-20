# Small runnable example

One synthetic UAV from the test split (never used in training): a hand-drawn-style top view and its text.

```bash
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)"
```

The drawing is read by the dense CLIP reader (`weights/`; the first run joins its four parts and checks them, see the
main README). Runs on a CPU in about 6-8 s (8 s on the first run in a fresh copy, which joins the parts), most of
it building and loading CLIP; no dataset and no download are needed.

Expected output (the first line; the full JSON answer follows it):

```
Static margin -7 % of the mean chord (unstable). Keep the centre of gravity between 64 and 71 cm from the nose
(ideal 69 cm; now 75 cm). For a 10 % margin, move the battery 39 cm forward (to 51 cm from the nose; inside the
fuselage). Note: the drawing was read by the dense CLIP reader; the fuselage's centre of mass was taken at 45 % of
its length (79 cm from the nose); ...
```

Against `uav_truth.json`: the true margin is -7.9 %, and the battery position for a 10 % margin is 50 cm from the
nose (the assistant says 51 cm).

With `--unet results/seg_v3/unet.pt` the pinned U-Net reads the drawing instead (10 epochs; training log in
`results/seg_v3/train_log.json`; about 3 s): margin -5 % (it reads -4.6 %), battery to 57 cm. Both readers call the
aircraft unstable and move the battery forward from 90 cm. `--unet none` uses the classical silhouette method
(without the reading-quality gate).

The physics answer for this aircraft is in `uav_truth.json` (static margin, neutral point, centre of gravity, and
the battery position that gives a 10 % margin), so the assistant's output can be checked.

The assistant runs a reading-quality gate first (calibrated for each reader: `results/clip_path_v1/gate_thresholds.json`
for the dense CLIP reader, `results/gate_v1/thresholds.json` for the U-Net; `--gate none` switches it off):
a noisy or unreadable drawing is refused with the reason instead of a margin. It also says which assumption it
made when the text does not give a structural part's position (the fuselage at 45 % of its length), because that
assumption fails on pod-and-boom aircraft.

## Demo: eight scenes

```bash
python -m iha.demo
```

The same aircraft read by the dense CLIP reader, about 30 s on a CPU (`results/clip_path_v1/demo_scenes.json`).
Scenes 6 and 7 show the other inputs a team may send:
only the drawing, or only text with the planform typed in it, in English or Turkish sentences. For each full answer
the demo also draws the planform it used, with the centre of gravity, the neutral point, the allowed range and the
battery advice (`examples/demo_out/sceneN.png`; `--plot` in `iha.assistant`). The two altered drawings are written to
`examples/demo_out/` so they can be shown.

| Scene | Input | What the assistant does |
|---|---|---|
| 1 | As given | Margin -7 % (truth -7.9 %): unstable; move the battery from 90 to 51 cm from the nose (truth 50 cm) |
| 2 | Battery at 51 cm, as advised | Margin 10 %, inside the 5-25 % band; on the true aircraft the same move gives 9.7 % |
| 3 | Text without the wingspan | Refuses: the text does not give the wingspan |
| 4 | Pixel noise (sigma 25/255) | The reading-quality gate refuses the drawing |
| 5 | Nose hidden under a white square | The gate refuses it (the parts read are scattered) |
| 6 | The drawing only, no text | Where to balance it: at 40 % of the fuselage length from the nose (37-41 % for a 5-25 % margin); asks for the wingspan and the parts list |
| 7 | The text only: parts list + planform typed in cm (`uav_planform.txt`), no drawing | Margin -8 % (truth -7.9 %): unstable; move the battery to 49 cm (truth 50 cm) |
| 8 | A new shape never seen in training (`ood/`, T-tail) | Margin 17 % (truth 21.0 %): stable; move the battery aft to 22 cm (truth 27 cm) |

With `python -m iha.demo --reader unet` the pinned U-Net reads the first seven scenes, in a few seconds
(`results/demo_v1/scenes.json`): margin -5 % and the battery to 57 cm in scene 1 (7.1 % on the true aircraft after
the move), and in scene 5 its gate lets the hidden nose through and the margin is wrong (-76 %), a known failure.

## Demo with the earlier scalar CLIP reader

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
