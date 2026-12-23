# Small runnable example

One synthetic UAV from the test split (never used in training): a hand-drawn-style top view and its parts list.

```bash
python -m iha.assistant --image examples/uav_sketch.png --text-file examples/uav_text.txt
```

The assistant's model, a CLIP whose image and text towers were trained together, reads the drawing and the list (`weights/`; the first
run joins its four parts and checks them, see the main README). It takes about 10-25 s on a CPU, most of it building and loading the
model; no dataset and no download are needed.

Expected output (the first line; the full JSON answer follows it):

```
Static margin -5 % of the mean chord (unstable). Keep the centre of gravity between 66 and 73 cm from the nose (ideal 71 cm; now 76 cm). For a 10 % margin, move the battery 33 cm forward (to 57 cm from the nose; inside the fuselage). Note: the tail's height is not visible from above, so a typical one was assumed; write 'T-tail' or 'low tail' in the list for a better answer; the fuselage's centre of mass was taken at 45 % of its length (80 cm from the nose); for a short pod with a tail boom, write its position, e.g. 'fuselage 950 g at 43 cm from the nose'.
```

`uav_truth.json` holds the physics answer: the true margin is -7.9 %, and the battery position for a 10 % margin is 50 cm from the nose
(the assistant says 57 cm).

With `--unet results/seg_v3/unet.pt` a small U-Net reads the drawing and rules read the list instead: margin -5 % (it reads -4.6 %), battery
to 57 cm.

Before answering, a reading-quality gate scores the drawing (its limits were set for each reader on clean validation drawings:
`results/multimodal_v1/gate_thresholds.json` for the model, `results/gate_v1/thresholds.json` for the U-Net). A drawing it cannot trust is
refused with the reason instead of a margin. The answer also names every assumption it made, such as the fuselage's centre of mass at 45 %
of its length, which fails on pod-and-boom aircraft.

## Demo: twelve scenes

```bash
python -m iha.demo
```

The model reads one aircraft in nine ways, a new shape in two, and a real aircraft, in about 15-30 s on a CPU
(`results/multimodal_v1/demo_scenes.json`). For each full answer the demo also draws the planform it used, with the centre of gravity, the
neutral point, the allowed range and the battery advice (`examples/demo_out/sceneN.png`; `--plot` in `iha.assistant`). The two altered
drawings are written there too.

| Scene | Input | What the assistant does |
|---|---|---|
| 1 | As given: one drawing, one list | Margin -5 % (true: -7.9 %), unstable; battery from 90 to 57 cm (true answer: 50 cm) |
| 2 | Battery at 57 cm, as advised | Margin 10 %, inside the band; on the true aircraft this move gives 7.0 % |
| 3 | The same list in a student's own Turkish words (`uav_text_tr.txt`) | The same answer: margin -5 %, battery to 57 cm |
| 4 | A wrong wingspan in the list (173 instead of 288 cm) | Warns: the written 173 cm does not fit the masses and the drawing, which together imply about 272 cm (241-307 cm). Believed, it gives -48 %; the implied one gives about -9 % |
| 5 | The list without the wingspan | Asks for the wingspan; offers the estimate from both inputs (about 272 cm, margin about -9 %) and the balance point as a share of the fuselage length |
| 6 | Pixel noise (sigma 25/255) | Still reads it: margin -5 %, battery to 56 cm |
| 7 | Nose hidden under a white square | A failure: the gate passes the drawing and the margin is -77 %, because every distance is measured from the nose; the answer says that no sensible design has such a margin |
| 8 | The drawing only, no list | Says where to balance the aircraft (40 % of the fuselage length, 37-41 %) and asks for the list; it cannot say whether the aircraft is stable now |
| 9 | The list only, with the planform typed in cm (`uav_planform.txt`), no drawing | Margin -8 %, battery to 49 cm: typed numbers are more exact than a drawing |
| 10 | A new shape, unlike any in training (`ood/`, T-tail) | Margin 19 % (true: 21.0 %), battery to 24 cm (true answer: 27 cm) |
| 11 | The same new shape, and the list also says "T-tail" | Margin 21 %, battery to 27 cm: a word tells the height of the tail, which the drawing cannot show |
| 12 | A real aircraft (`real/`): UNSW's BRICK, its published sizes drawn by us, its team's own weight table | Margin 22 %, stable and inside the band; the team's own is 17.4 %. With "low tail" in the list: 19 %. One false alarm: the team weighs the wing with its motors, so the check doubts the right wingspan (183 cm; it says 310 cm) |

The answers above were made with ordinary 32-bit numbers (`IHA_NO_BF16=1`); a processor that computes in 16-bit bfloat is faster and can
differ by one in the last digit.

Scenes 4 and 5 need both inputs together: the drawing has no scale and the list has no shape, but the masses and the drawn proportions
together say how large the aircraft is. Scene 11 shows what a word can add: no top view shows how high the tail sits.

With `python -m iha.demo --reader unet` the U-Net reads seven scenes in a few seconds (`results/demo_v1/scenes.json`). It refuses the noisy
drawing, and its answer for the hidden nose is wrong too (-76 %).

The new shape is record o00141_l1 of the unseen-shape split. It was chosen before the model existed, by a rule fixed before looking at
the results: a typical record, on which the errors of two other methods are together the nearest to their medians (`ood/uav_truth.json`).

The real aircraft is BRICK of the University of New South Wales, one of the top three design reports of the AIAA Design/Build/Fly competition
2024-25. Its numbers were taken from the report after the models were finished. The team's drawing may not be redistributed, so we drew the aircraft from its published
sizes; the list is the team's weight table in grams and centimetres. It is the one with the middle error of the three real aircraft whose
lists place every part, by a rule written before any result (`real/uav_truth.json`; all eleven lists: `results/real_aircraft_v1/`).

## A photo of a drawing on paper

```bash
python -m iha.assistant --image examples/photo/uav_photo.jpg --text-file examples/photo/uav_text.txt
```

A phone's photo of a hand-drawn test aircraft: slanted, on a table, in uneven light. The photo is simulated; it is the first one of the photo test whose
aircraft is not another example here. The assistant lays the sheet flat, keeps only the lines, says so in its answer, and finds a margin of -5 % (true: -1.0 %,
`photo/uav_truth.json`). To try your own drawing: dark lines on plain paper, the whole sheet in view, nose up.

`studio_recording.mp4` is a captioned recording of the page in the browser (`python -m iha.studio`): a drawing, this photo, changes in words, a corrected
aircraft, one drawn from a sentence, and the hidden nose, a failure. Waiting times are cut.

## Drawing and correcting: five scenes

```bash
python -m iha.draw.demo
```

| Scene | Input | What the assistant does |
|---|---|---|
| 1 | A sentence with masses and a margin of 10 % | Draws a UAV of 180 cm; margin 10 % by physics, 8 % when the assistant reads its own drawing back |
| 2 | A Turkish sentence: long slender wing, T-tail, margin 12 % | Draws it: aspect ratio 11.3, a T-tail, margin 12 % (read back: 13 %) |
| 3 | A drawing and its list whose battery cannot be moved far enough (`nofit/`) | From -25 % to 10 %: the wing 13 cm aft and the battery 73 cm forward |
| 4 | The example aircraft and the wish "Give it a T-tail and a long slender wing." | Changed: wing aspect ratio 8.5 -> 10.1; tail: T-tail. Then balanced: from -5 % to 10 % |
| 5 | A flying wing without a tail | Outside what it knows: it draws an ordinary UAV with a tail and says that this is not what was asked for |

It takes about half a minute on a CPU and writes its pictures to `build/drawn/`; ours are in `drawn/`. `nofit/` is the first record of the test split whose battery has no place in the fuselage for a 10 % margin
(`nofit/uav_truth.json`); the rule was written before the drawer was trained.
