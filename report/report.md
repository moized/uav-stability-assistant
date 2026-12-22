# One model, two inputs: a multimodal CLIP that checks a student UAV's pitch stability from a drawing and a parts list

*Numbers come from the saved result files named next to them; `report/make_tables.py` rebuilds the tables from those files.
More tables of the earlier experiments are in `report/tables.md`.*

Repository: [the public repository's URL with its pinned commit, written in when the PDF is built]

**Abstract.** Student teams that build small unmanned aerial vehicles (UAVs) check pitch stability with tools that need the
whole geometry and every mass typed in by hand. We built an assistant that makes this check from what a team has: a top-view
drawing and a parts list in text. Its core is one multimodal model, the image tower and the text tower of CLIP trained together.
The image tower finds the parts of the aircraft and measures them below one pixel; the text tower decides what every number in the
list means; CLIP's similarity matches each mass with its part in the drawing. Physics then gives the static margin, how far the
centre of gravity lies ahead of the neutral point in % of the mean aerodynamic chord (MAC), and in training the margin's error
reaches both towers. On synthetic aircraft beyond the training ranges, with nothing similar in the training data, the median error
is 3.2 % MAC (mean of three seeds), against 6.1 for our best CLIP reader of the drawing alone, 5.7 for a U-Net and 12.2 or more for
CLIP used end to end; on familiar shapes it is 1.9. Newly generated aircraft, scored once after that test, confirm this
(3.3 and 1.9). Without the list, or without the drawing, the same model does worse than a constant answer. On synthetic lists the
two inputs together catch 100 % of wrong wingspans at 0.9 % false alarms, and one word in the list, the type of the tail, which no top view shows,
lowers the errors to 2.9 and 1.3 (a rule added after the final test). Of nine real technical drawings the model reads six within 15 % of
the chord, but its quality gate passes only two; for such drawings the supported route is to type a few planform numbers. Five real aircraft that we
drew from their published sizes, with their teams' own parts lists, get an answer for ten of eleven lists, in the median 4.4 points from the
team's margin; there the wingspan check raises false alarms for three of four aircraft.

## 1. Problem, intended use, and measurable success criteria

**Problem.** A small fixed-wing UAV is statically stable in pitch only if its centre of gravity (CG) lies ahead of its neutral
point (NP). The static margin SM = (x_NP - x_CG) / MAC, with positions measured aft from the nose, says by how much (Drela, MIT 16.01 Lab 8 notes,
2006, pp. 1-2); a margin that is too large is also undesirable (pp. 2-3). Every added or moved part, such as a larger battery or a
camera, moves the CG (US Federal Aviation Administration, *Pilot's Handbook of Aeronautical Knowledge*, FAA-H-8083-25C, pp. 10-10
to 10-11), so the check has to be repeated. The student teams whose design reports we use make it with XFLR5, Tornado, SURFACES
or DATCOM, which work from a geometry and masses typed in.

**Use.** A student team has a top-view drawing and a parts list (masses; the payload's distances from the nose), but no aerodynamic
model. The assistant returns the CG, the NP and the static margin; whether the aircraft is stable and inside a 5-25 % band; where
the CG may lie; where to put the battery for a 10 % margin, and whether it fits there; contradictions between the two inputs; and
a question or a refusal when an input is incomplete or unreadable. It automates one check, longitudinal static stability. Lift,
thrust, trim and structure are outside its scope, and the band is a design convention, not a certificate of flight safety.

**Success criteria.** (1) Static-margin error, % MAC; (2) accuracy of the "stable?" answer; (3) share of aircraft whose true margin
lies in the band after the battery advice; (4) contradictions caught, and false alarms; (5) time and memory per query.

**How the project got here.** First, two ways of joining drawing and text were compared: inside one network, or through an explicit
planform (the outline seen from above) that physics turns into the margin. The explicit planform won on unseen shapes (claim I2).
Second, CLIP readers were built for that path. They read the drawing only, and rules read the list. Third, the student decided
that the assistant must rest on a model trained on both inputs. That model is the subject of this report; the others are its
baselines.

## 2. Closest alternatives and justified novelty statement

| Alternative | What it does | Where it falls short here |
|---|---|---|
| XFLR5, AVL (Drela and Youngren) | Stability from a typed-in geometry and mass model | Every dimension and mass typed by hand; needs expertise |
| Surrogates on geometry parameters (Karali et al., AIAA SciTech 2020; *Mechanics & Industry* 27 (2026) 29; Lukyanov et al., *Drones* 8 (2024) 388) | Predict aerodynamic or stability quantities from numbers | No drawing, no list; our own surrogate degrades on unseen shapes (1.4-1.5 to 3.1-5.6 % MAC on the true planform) |
| Design generation and datasets (AGENT, arXiv:2504.08981; AircraftVerse, arXiv:2306.05562; AirfRANS, arXiv:2212.07564) | Generate, score or collect designs | Do not check a given drawing and list |
| Dense prediction from CLIP (DenseCLIP, Rao et al., CVPR 2022; CLIPSeg, Lüddecke and Ecker, CVPR 2022) | Label pixels with CLIP's features | Perception only: no measurement, no masses, no stability |
| Text-region matching (RegionCLIP, Zhong et al., CVPR 2022; GLIP, Li et al., CVPR 2022) | Find the region of a photograph that a phrase names | No numbers, no measurement, no physics; we use the idea for one step |
| General multimodal chat assistants | Accept both inputs in one prompt | Not evaluated: we use no external service, and nothing ties their number to a verified solver |
| Predicting NP or margin from an image | None found in our search of 10 December | We do not claim that none exists |
| **This project** | One trained model reads the drawing and the list together; physics gives the margin, the battery advice and the contradictions | Trained on synthetic drawings; refuses most real technical ones |

**Novelty statement.**
1. *Unresolved:* tools compute stability well but need typed numbers. A team that has a drawing and a parts list cannot use them quickly.
2. *What we develop:* one multimodal model for this task and an assistant around it. A differentiable physics layer turns the
   readings of both CLIP towers into the static margin, whose error trains both; measured on its own, this last signal brought no gain
   (Section 6). The two inputs also check each other: masses and
   drawn proportions together imply a wingspan. CLIP, segmentation, region-text matching and the vortex-lattice method are not
   ours; their combination into one trained model for this task, and its evaluation, are.
3. *Why multimodal:* the NP depends on the shape (drawing), the CG on the masses (text) and on where the structure sits (both),
   the scale is only in the text, and the height of the tail is in neither input unless a word in the list tells it.
4. *The test:* two claims, each written down before its first result.

**Claim I2 (design question).** On unseen synthetic shapes, the path through an explicit planform and physics has a median
static-margin error at least 30 % lower than CLIP used end to end.

**Criterion M (the multimodal model; 22 December).** Trained on aircraft of aspect ratio up to 10 and examined on training aircraft
of 10 to 12: (M1) its median error is lower than that of our best CLIP reader of the drawing alone in every seed, and at least 10 %
lower on average (at most 3.33 % MAC); (M2) it catches at least 90 % of wrong wingspans with at most 2 % false alarms; (M3) reading
the list costs at most 0.1 points. Only a design that passes is scored on the test splits, once.

**Not tested.** Lateral and dynamic stability; the pitching moment of the fuselage and of camber; flying wings, canards, V-tails
and twin booms; photographs; 3D flow computations and flexible structures.

## 3. Modalities, data, access conditions, and ethical considerations

- **Image:** a 256 x 256 top view, clean or hand-drawn in style (rotation up to 6 degrees, wobbly lines, paper noise). It carries the
  sizes and places of wing, tail, fin and fuselage, without a scale.
- **Text:** the wingspan (the scale), the masses of the structural parts, and each payload part's mass and distance from the nose. The
  test lists use one English template. The model is trained on many wordings, English and Turkish, with varied part names, units
  (g, kg, oz, lb; mm, cm, m, in) and order, and with numbers that do not matter (`iha/partslist.py`).
- **Synthetic data.** We found no open dataset that pairs drawings, mass lists and verified stability values. A seeded generator
  samples aircraft (span 1.2-3.0 m, aspect ratio 5-12, sweep 0-10 degrees, low tails and T-tails), draws them, writes the list and
  labels each with a vortex-lattice method (VLM; AeroSandbox, Sharpe, MIT master's thesis, 2021). The 2000 geometries, with 2 loadings
  each, are split by geometry into 2800 training, 600 validation and 600 test records ("familiar shapes"). 600 more records lie beyond
  the training ranges ("unseen shapes": aspect ratio 12-15, sweep 10-20 degrees, tail volume 0.75-0.95), and 900 contradict their
  drawing (`results/dataset_v1_summary.json`).
- **What the model's training adds, and what it must not.** The student's rule: nothing that resembles the unseen shapes. 85 % of its
  training drawings are made anew from the same training aircraft (new pen wobble, line and paper; 80 % hand-drawn, 12 % technical,
  8 % clean style), and its lists are rewritten at every step. No aircraft is added, and no drawing is stretched.
- **Label verification** (`results/aero_verification.json`): wing-alone NP within 0.35-1.69 % MAC of the quarter chord, wing-tail NP within
  0.6 % of the classical formula, panel convergence to 0.04 %; against AVL, a second solver, a median difference of 1.9 % MAC over
  the 2300 geometries.
- **Target band.** Design reports state 5-25 % (Cornell 2025-26, PDF p. 18), 5-20 % (2022-23, p. 27), 10-20 % (2023-24, p. 24) and 5-15 %
  (2021-22, p. 21; IJSRED glider paper, 2026, p. 7). We take the widest; 10 % lies in all of them.
- **Pretrained model.** OpenAI's public CLIP ViT-B/32, loaded through open_clip from the Hugging Face Hub for training (the `openai/CLIP`
  code is under the MIT licence; no separate terms are stated for the weights). Our trained model is in the repository with both
  towers, so the assistant downloads nothing.
- **Training and use.** True geometry and physics labels are used for training and evaluation only; in use there are the drawing and the
  text.
- **Real aircraft.** Design reports of AIAA Design/Build/Fly (DBF) teams and one glider paper, for evaluation only. The repository holds
  our extracted numbers with page references (`iha/real_examples.py`, `iha/eval_real_aircraft.py`), not the reports or drawings. No personal
  data is involved.

## 4. Architecture, learning method, and implementation decisions

![The assistant's model](figures/two_tower.png)

*Figure 1. The assistant's model. Solid arrows: from the two inputs to the answer. Dashed: the training signal. Bottom: median
static-margin errors with the whole model and with one input withheld (means of three seeds).*

The model (`iha/multimodal.py`) has both towers of CLIP ViT-B/32 (Radford et al., ICML 2021). The two inputs meet inside it at three
points: match, check, and the training signal.

- **1. See.** The patch tokens from four blocks of the image tower are decoded into a mask of fuselage, wing, horizontal tail and fin.
  CLIP sees the drawing in patches of 32 pixels, while on a thin wing one pixel is 5-6 % of the mean chord, so a small convolutional
  branch refines the edges on the drawing's own pixels. The planform is then measured from the class probabilities, without
  rounding (`iha/soft_measure.py`): on exact masks this costs 0.29 % MAC on familiar and 0.54 on unseen shapes, against 1.05 and
  1.98 when whole pixels are counted. One or four slightly moved copies of each drawing are measured and averaged (4, 1, 4 for seeds 0, 1, 2; chosen on held-out training aircraft).
- **2. Read.** CLIP's text tower stops at 77 tokens, and 98 % of our lists are longer. The list is therefore read piece by piece, and
  one added attention layer lets every number see the words on both sides. The digits are copied from the text. The model decides
  what each number means; it never writes one.
- **3. Match.** As CLIP compares images and texts, the embedding of every number is compared with the four regions of its own drawing and
  with eight learned words (battery, motor, avionics, camera, other part, wingspan, centre of gravity, irrelevant). A structural mass
  takes its place from the region it matches, a payload mass from the text.
- **4. Check.** A wing's mass over its drawn area grows with the square of the span. A small head estimates the wingspan from the masses
  and the drawn proportions, without looking at the written one; the threshold for a warning is set for 1 % false alarms on held-out
  training aircraft. If none is written, the estimate is offered with its range.
- **5. Compute.** The CG follows from the matched masses, the NP from the VLM on the measured planform. The tail's height is not visible
  from above, so the answer assumes the training median (0.157 of the tail arm). If the list says "T-tail" or "low tail", in English
  or Turkish, a rule takes the median of that type (0.352 or 0.073).
- **Training.** The text tower first learns alone what numbers mean (300 steps of 16 lists). Then both towers are trained together for 9
  epochs; the image tower starts from our dense CLIP reader. The loss adds the masks, the planform numbers, the meaning of every
  number, the wingspan estimate and the error of the static margin. For the last, the classical wing-tail formula, which is differentiable, is applied
  to what was read and to the truth, so its own bias cancels; a test confirms that its gradient
  reaches both towers. What learns: the last 8 blocks of the image tower, the last 4 of the text tower, and all added parts; the
  measurement, the physics and the rule for the tail do not. The epoch with the smallest
  margin error on 10 % of the training geometries, held out, is kept. Then the two small heads, for the wingspan and the tail's
  height, are fitted again on what the finished model reads from the training aircraft. A seed takes about 47 minutes on 4 cores.

**What it is compared with** (in all of them rules read the list): the *dense CLIP reader*, the image tower alone with the same kind of
mask and physics; a small *U-Net* (Ronneberger et al., MICCAI 2015) in the same role, without CLIP; *CLIP end to end*, whose image
embedding and 21 numbers from the text go into an MLP that predicts the margin without physics, frozen or with its last four blocks
fine-tuned; and *classical* image processing with the wing-tail formula, without learning.

**In use.** A drawing on a wide or tall sheet is first laid on a square one, so that its proportions stay. A *quality gate* then scores
pixel noise, scattered parts and asymmetry, and refuses a drawing beyond the 99.5th percentile of clean validation drawings; a shape without a
tail behind the wing (an upside-down drawing) is refused too. The model reads through noise, so its noise threshold is higher: the strongest
noise that costs at most 0.5 % MAC on validation drawings (sigma 50 of 255). A rule-based *second reader* of the list reports where it disagrees with the model; in a list of the README's form, which it reads exactly, its
numbers replace what the model misreads, and the answer says so (added after the test on real lists, Section 6).
With the drawing alone the assistant says where to balance the aircraft; with a typed planform it needs no drawing.

## 5. Experimental protocol, baselines, and controls

- **Same records, paired.** All methods run on the same test records with per-item predictions saved. Brackets give 95 % intervals from a
  bootstrap over whole geometries, because the two records of an aircraft share its drawing. Three training seeds; unless stated
  otherwise, values are means of the seeds' medians. Tests of the delivered assistant itself use its own
  model, seed 0.
- **Leakage** (`iha/eval_leakage.py`, `results/leakage_v1/`). No geometry, drawing or text appears in two splits. Every unseen shape lies beyond
  the training maxima of aspect ratio, sweep and tail volume. The training code stops if a geometry or drawing is on both sides.
- **Selection.** All choices use training aircraft: designs on the range exam (trained to aspect ratio 10, scored on 10-12),
  epochs and thresholds on held-out geometries; the gate and the U-Net's design used validation data. The test splits
  select nothing.
- **The multimodal model.** Its rules and two candidates were written down before the first result: trained on the dataset's own
  drawings, or with 85 % of them redrawn. The better one on the exam (seed 0) was run with three seeds, held against criterion M, then
  trained on all training geometries and scored once.
- **Controls.** Shuffled labels, a constant answer, another aircraft's list, one input withheld, and the true planform as an upper bound.
- **Confirmation on new aircraft.** The test splits had been used for earlier readers, and one finding there, chords read too wide on
  unseen shapes, was a reason for the sub-pixel measurement; the rule for the type of the tail was written after the final test. So 300
  familiar and 300 unseen aircraft were generated with a new seed, by a rule written before they existed. No training, threshold or choice used
  them, and they were scored once, after the compared models were finished (`iha/eval_fresh.py`). They share the generator with the training data, not
  the aircraft.

| Item of the course's minimum evaluation package | Where |
|---|---|
| Falsifiable claim and scope | Section 2: I2 and M, fixed before their results; what was not tested |
| Strong cheap baseline, blind control | Table of claim I2: single inputs, classical method, shuffled labels; another aircraft's list |
| Paired results with uncertainty | Section 6: same records, cluster bootstrap, three seeds |
| Stage-wise error decomposition | Section 6: "Where the remaining error comes from" |
| Resource accounting | Section 6: P50/P95 time, memory, tokens; no retries, no external service |
| One-command reproducibility | README: one command per result; pinned weights with checksum, versions, seeds, per-item predictions |

## 6. Results, resource measurements, and failure analysis

Errors are absolute differences between predicted and reference static margins in % MAC.

### The multimodal model

**Exam (criterion M).** 840 records of training aircraft with aspect ratios the model had not seen (`results/multimodal_v1/range_*.json`,
`image_parts.json`):

| Trained on aspect ratio up to 10 | Median error on 10-12, by seed | Mean |
|---|---|---|
| **Two-tower CLIP: drawing and list, trained together** | 2.00 / 1.90 / 2.22 | 2.04 |
| Trained without the margin's error | 1.85 / 1.87 / 2.16 | 1.96 |
| Trained on the dataset's own drawings only (seed 0; not chosen) | 2.26 | - |
| One look at the drawing | 2.06 / 1.98 / 2.22 | 2.08 |
| One look, without the edge branch | 4.00 / 4.91 / 6.89 | 5.27 |
| One look, measured in whole pixels | 4.24 / 3.66 / 4.06 | 3.99 |
| One look, without either | 6.18 / 4.70 / 8.59 | 6.49 |
| Dense CLIP reader: drawing only, list by rules (to beat) | 3.58 / 3.55 / 3.98 | 3.70 |

- *M1 is met:* the error is lower than the dense reader's in every seed, 45 % on average. *M2 is met:* 100 % of the wrong wingspans are
  caught, with 1.5 % false alarms on average (1.5 / 2.1 / 0.8 by seed). *M3 is met:* every list is read exactly.
- The gain comes from the image side: from the edge branch, the sub-pixel measurement and the redrawn training aircraft. Training with the margin's error, the signal that links both towers, did not help on this exam (2.04 against 1.96; the 95 % interval of the difference includes zero in every seed); the design had been fixed before this was measured. The "One look"
  rows take a part out of the trained model without retraining, which can cost more than training without it would.

**Final test.** Trained on all training geometries and scored once:

| Model and what reads the inputs | Familiar shapes (test) | Unseen shapes (by seed) | "Stable?" right, unseen shapes | New aircraft, familiar | New aircraft, unseen |
|---|---|---|---|---|---|
| Two-tower CLIP: drawing and list, trained together (the assistant's model) | 1.91 ± 0.11 | 3.18 ± 0.13 (3.33 / 3.11 / 3.09) | 93.7 % | 1.85 ± 0.05 | 3.27 ± 0.24 |
| Dense CLIP reader: drawing; list by rules | 3.54 ± 0.35 | 6.11 ± 1.60 (7.96 / 5.12 / 5.24) | 89.5 % | 3.57 ± 0.53 | 6.17 ± 1.21 |
| U-Net: drawing; list by rules | 2.76 ± 0.04 | 5.66 ± 0.41 (6.12 / 5.31 / 5.57) | 91.3 % | 2.76 ± 0.10 | 5.50 ± 0.19 |
| CLIP end to end, fine-tuned: drawing; numbers by rules; no physics | 4.49 ± 0.19 | 12.2 ± 1.3 (11.0 / 12.2 / 13.5) | 75.8 % | - | - |
| CLIP end to end, frozen: drawing; numbers by rules; no physics | 8.10 ± 0.20 | 13.1 ± 1.5 (12.0 / 14.8 / 12.4) | 70.9 % | - | - |

- On unseen shapes the median error is 39-58 % lower than the dense CLIP reader's by seed (lowest lower bound 27 %), 41-46 % lower than the
  U-Net's (lowest bound 33 %), and 70-79 % lower than that of CLIP used end to end.
- *The new aircraft confirm it* (`results/fresh_v1/`): the two-tower model's error is lower than both readers' in every seed, on unseen shapes by
  42-53 % against the dense CLIP reader and 38-43 % against the U-Net (lowest bounds 33 and 30 %). It catches 100 % of
  wrong wingspans there with 0.9 % false alarms.

**What each input contributes.** The same trained model, with one input withheld or replaced:

| What the two-tower model is given | Familiar shapes (test) | Unseen shapes | "Stable?" right, unseen shapes |
|---|---|---|---|
| Drawing and list | 1.91 ± 0.11 | 3.18 ± 0.13 | 93.7 % |
| Both, the list naming the tail's type (added after the final test) | 1.31 ± 0.11 | 2.94 ± 0.03 | 94.3 % |
| Both, the wingspan missing (inferred from both) | 3.37 ± 0.09 | 6.81 ± 0.22 | 84.1 % |
| Both, the tail height inferred, not assumed | 1.61 ± 0.15 | 3.13 ± 0.07 | 93.7 % |
| The drawing with another aircraft's list | 26.2 | 41.6 ± 0.8 | 58.3 % |
| The drawing alone (a typical centre of gravity) | 22.9 ± 0.1 | 44.2 ± 0.3 | 72.2 % |
| The list alone (a typical planform) | 20.2 | 30.3 | 43.0 % |
| Neither: always the training median margin | 11.6 | 13.4 | 79.7 % |

- *Both inputs are needed.* Without the list the masses are missing, without the drawing the neutral point and the places of the
  structure. Either way the answer is worse than a constant one.
- *The two inputs replace a missing scale.* Without a wingspan the one implied by masses and drawing gives 3.4 and 6.8 % MAC.
- *One word helps.* With the type of the tail in the list the same readings give 1.31 and 2.94, 32 and 7 %
  less; on the new aircraft 1.33 and 2.80 instead of 1.85 and 3.27.
- *Where the text did not help.* The model can also infer the tail's height from the drawing and the fin's mass. On the exam this changed little
  (2.04 to 2.01), so the answer does not use it. In the final test it would have helped on familiar shapes (1.61 instead of 1.91) and hardly
  on unseen ones (3.13 instead of 3.18). The drawing alone does it as well (1.59 and 3.14): the fin's mass adds nothing.

**The two inputs check each other.** 300 lists per split that contradict their drawing, and the correct lists:

| Lists that contradict the drawing | Two-tower CLIP, familiar shapes | Two-tower CLIP, unseen shapes | Earlier rules, familiar shapes |
|---|---|---|---|
| Wrong wingspan (x0.6 or x1.6) caught | 100.0 % | 100.0 % | 61.4 % |
| Battery outside the fuselage caught | 100.0 % | 100.0 % | 100.0 % |
| False alarms on correct lists | 0.2 % | 1.6 % | 1.0 % |
| Median error if the wrong wingspan is believed (% MAC) | 32.2 | 71.9 | - |
| Median error with the wingspan inferred instead (% MAC) | 3.4 | 6.3 | - |

- Neither input can show a wrong wingspan alone. The assistant does not correct the text silently: it names both wingspans and the
  margin each would give. The estimate rests on our generator's mass per area, so on a real aircraft it is a question to the team (false alarms: "Real aircraft" below).

**Reading the list** (seed 0; no drawing needed for this step; a value is right within 1 %, or 2 g and 0.5 cm):

| Parts lists (number) | CLIP's text tower: values right / whole lists right | Rules: values right / whole lists right |
|---|---|---|
| The test split's template (300) | 100.0 % / 100.0 % | 100.0 % / 100.0 % |
| Part names never used in training, English and Turkish (300) | 78.6 % / 12.3 % | 54.3 % / 2.7 % |
| Free texts written earlier for the rules, English and Turkish (32) | 95.0 % / 84.4 % | 100.0 % / 100.0 % |

- *New vocabulary is the weak point.* With part names never met in training ("hull", "powerplant", "taşıyıcı kanat") most lists contain at least one
  misread value. The assistant nearly always notices: of the 268 misread lists it asks for a missing value in 231 and warns that the second
  reader disagrees in 35; 2 would pass.

**Damaged drawings** (the error with every drawing answered; then the share that the reader's own gate refuses or that cannot be measured):

| Test drawings, seed 0: median error; no answer | Two-tower CLIP | Dense CLIP reader | U-Net |
|---|---|---|---|
| Clean | 1.8; 0.3 % | 3.6; 1.0 % | 2.8; 1.0 % |
| Down to 96 px and back | 2.0; 2.3 % | 4.8; 1.7 % | 7.2; 10.0 % |
| Rotation 15 degrees | 3.5; 22.0 % | 9.0; 19.3 % | 7.1; 26.3 % |
| Blur, radius 2 px | 2.4; 2.3 % | 6.0; 2.7 % | 10.6; 45.7 % |
| 15 % occluded | 53.8; 93.0 % | 13.2; 91.3 % | 12.5; 88.3 % |
| Gaussian noise, sigma 25 | 1.9; 2.0 % | 4.1; 100 % | 25.9; 100 % |
| Salt-and-pepper, 5 % of pixels | 2.6; 8.7 % | 6.1; 100 % | 24.7; 100 % |

- Noise no longer breaks the reading, and blur, low resolution and rotation cost less than for the earlier readers.
- *Hidden parts are where this model is worse.* With a white box over 15 % of the image its error is 54, against 13 for both earlier readers. In
  use 93 % of these drawings get no answer, and 1.3 % are answered more than 20 % MAC off without a warning.

**Real drawings.** Nine technical drawings from design reports (errors of the chord and, in % MAC, of the NP; a reading counts as good within
15 % of the chord; * played no part in designing the generator's technical style):

| Real drawing | Two-tower CLIP: MAC, NP error | Its gate | Dense CLIP reader: MAC, NP error | Its gate | U-Net: MAC, NP error |
|---|---|---|---|---|---|
| Prototype 1 | -4 %, -1.8 | passed | +36 %, -16.8 | refused | +105 %, -17.4 |
| Tritonado | -10 %, -1.0 | passed | -9 %, -13.7 | refused | -36 %, -2.7 |
| TLAR | -39 %, +88.1 | refused | +167 %, -23.0 | refused | +139 %, +13.1 |
| Duck Force One | -39 %, +13.1 | refused | -36 %, +30.3 | passed | +65 %, -5.2 |
| Ursa Major | -7 %, +5.2 | refused | -15 %, +12.2 | passed | +117 %, -18.5 |
| VIPER | -30 %, +19.1 | refused | +50 %, +2.8 | refused | +154 %, -21.0 |
| XE-23* | -7 %, +0.8 | refused | +7 %, +5.2 | refused | -11 %, +13.5 |
| AirHERCULES* | -13 %, -9.4 | refused | -13 %, -7.2 | passed | +29 %, -0.1 |
| Cornell 2021-22* | -7 %, +8.2 | refused | +66 %, -2.4 | refused | +14 %, +4.2 |

- Six of nine are read well, among them all three marked ones (dense reader three, U-Net two). Redrawing helps here: of the exam's two seed-0 models, the one trained on redrawn drawings reads six well, the other four.
- The gate passes two, both read well, and refuses all three misread ones, but also four good ones (the U-Net's gate refuses all nine). A team with a technical drawing should
  expect to be asked for planform numbers.

**Battery advice, time and memory** (test split, seed 0):

| Item (test split, seed 0) | Two-tower CLIP | Dense CLIP reader | U-Net |
|---|---|---|---|
| Clean validation drawings refused by the gate (its calibration) | 1.0 % | 1.0 % | 1.0 % |
| True margin in the 5-25 % band after the battery advice | 100.0 % [100.0, 100.0] | 97.5 % [95.7, 99.0] | 98.2 % [96.5, 99.5] |
| Distance to the 10 % target, median / P90 (% MAC) | 1.8 / 5.2 | 3.5 / 9.2 | 2.7 / 8.6 |
| "Fits in the fuselage" answer right | 99.8 % | 99.3 % | 99.7 % |
| Reader parameters (weights file) | 154.1 M (294 MiB) | 88.3 M (337 MiB) | 0.28 M (1.1 MiB) |
| Peak memory of the whole assistant (MiB) | 1949 | 1149 | 396 |
| Time per query, P50 / P95 (ms) | 529 / 686 | 423 / 508 | 380 / 426 |

- After the advice the true margin of all 600 records lies in the band, between 5.5 and 20.3 %. With no failure among 300 aircraft the true rate could
  still be about 1 %. With the battery also required to fit inside the fuselage, 530 of 600 qualify.
- A list has 101 text tokens (median), a look at the drawing 50 visual tokens; nothing is retried and no external service is called. For
  comparison, CLIP end to end answers in 36 ms at 1.6 GiB, the classical method in 13 ms at 0.3 GiB (`results/resources_v1/`).

**Where the remaining error comes from.** The final test's readings with one thing at a time put right:

| The final test's readings, one thing put right | Familiar shapes: all (low tails / T-tails) | Unseen shapes: all (low tails / T-tails) |
|---|---|---|
| As answered (a typical tail height) | 1.91 (1.38 / 2.89) | 3.18 (2.66 / 3.86) |
| The list names the type of the tail | 1.31 (0.97 / 1.80) | 2.94 (2.81 / 3.04) |
| The tail's true height | 1.09 (1.01 / 1.20) | 2.89 (2.80 / 3.01) |
| The wing's true numbers | 1.48 (0.93 / 2.59) | 1.50 (1.12 / 2.17) |
| The horizontal tail's true numbers | 1.74 (1.20 / 2.85) | 3.08 (2.37 / 4.11) |
| The whole planform true, the typical tail height | 1.16 (0.71 / 2.12) | 0.87 (0.58 / 1.26) |

- *Familiar shapes: the height of the tail.* The assumed value fits neither low tails nor T-tails.
- *Unseen shapes: the wing first.* On slender wings a pixel is a larger share of the chord; with the true wing the error would be 1.50.
- One unseen aircraft in ten is off by more than 8.0 % MAC (familiar: 5.2), and 6.3 % of the "stable?" answers are wrong (5.3 %).

![Two failures of the assistant's model](figures/two_tower_failures.png)

*Figure 2. Two failures (seed 0), chosen by rules written before the final test. A: the unseen shape nearest the 95th percentile of the error. The
mean chord of this slender wing (aspect ratio 13.8) is 16 pixels long, and the leading edge of its root is read 2.2 pixels too far forward; the neutral
point moves 10 % MAC. With the wing's true numbers the answer would be -14.5 %, with the whole planform true -12.2 % (true -11.3 %). B: of the familiar shapes with a wrong "stable?" answer, the one with the largest error. The reading is right; the
assumed tail height is 4 times too low for this tall T-tail. With the true height the answer would be -0.7 % (true 0.3 %).*

### Why drawing and text meet in an explicit planform (claim I2)

| Seed 0; the list read by rules | Familiar shapes: median error | "Stable?" right | Unseen shapes: median error | "Stable?" right |
|---|---|---|---|---|
| Always "stable" (base rate) | - | 65.2 % | - | 79.7 % |
| Shuffled labels (blind control) | 13.2 | 57.5 % | 15.2 | 65.5 % |
| Text only (boosted trees) | 12.0 | 66.2 % | 19.9 | 48.7 % |
| Drawing only (CLIP and ridge regression) | 12.0 | 66.5 % | 13.1 | 79.0 % |
| CLIP end to end, frozen | 8.0 | 81.7 % | 12.0 | 72.8 % |
| CLIP end to end, fine-tuned | 4.5 | 89.8 % | 11.0 | 78.5 % |
| Classical image processing and formula (reads 94 / 93 %) | 4.7 | 87.9 % | 7.2 | 87.2 % |
| Explicit planform (U-Net) and VLM | 2.8 | 92.0 % | 6.1 | 90.8 % |
| True planform and VLM (upper bound) | 0.2 | 99.5 % | 0.4 | 99.2 % |

- *I2 holds.* On unseen shapes the explicit planform's error is 49.0 % lower than that of CLIP end to end [40.7, 56.7] (seed 0), and 64.3 and 55.0 %
  lower with the other seeds (`results/seeds_v2/`). Against the fine-tuned end-to-end model it is 44-59 % lower (lowest bound 36.6 %). Scored
  against AVL, an independent solver that no method used, it is 54.8 % lower [48.0, 61.5] (`results/avl_labels_v2/`).
- *Why:* the physics carries over to new shapes. With the true planform the VLM's error goes from 0.2 to 0.4 % MAC, that of an MLP that learned
  the same step from 1.5 to 3.1 (`results/mapping_v2/`).
- Each input alone stays near the base rate. For a whole query CLIP end to end is ten times faster than the explicit path, but its error is two to
  three times larger.

**CLIP as the reader of that planform.** Before both towers were trained, CLIP's image tower was tried as the reader, with the same physics
after it. Regressing the planform numbers from its pooled embedding did not carry over to unseen shapes: 20.1 % MAC frozen and 16.2 with the
last eight blocks fine-tuned (8.1 and 4.1 on familiar shapes). Twice the training aircraft (13.2), LP-FT (Kumar et al., ICLR 2022;
16.5), WiSE-FT (Wortsman et al., CVPR 2022; 47.1) and attention pooling as in AstroCLIP (Parker et al., MNRAS 531, 2024; 16.9) did not change
that. Decoding the patch tokens into a mask and measuring it did (6.1); this dense reader became the starting point of the two-tower model.
Every design is in `report/tables.md`, with its seeds.

- Three more designs were rejected on the range exam: 14 corner points found by CLIP (mean 5.46), these combined with the dense reader (3.93), and
  training drawings compressed nose to tail (3.76), against 3.70 for the dense reader.
- A first two-tower model, on the student's branch (21 December), fed the list into the mask decoder and raised the error (4.67 against 4.22 on
  the same computer; three epochs, lists cut at 77 tokens).

### Real aircraft

*Neutral point from the published geometry* (% MAC from the leading edge of the MAC):

| Aircraft (team, DBF year) | Team's tool | Team | Ours, VLM | Ours, AVL |
|---|---|---|---|---|
| VIPER (Embry-Riddle, 2024-25) | SURFACES / DATCOM | 43.4 / 42.8 | 43.8 | 39.1 |
| AirHERCULES (FAMU-FSU, 2010-11) | Tornado (no fuselage) | 51 | 51.3 | 44.4 |
| Duck Force One (Cornell, 2025-26) | XFLR5 | 40.7 / 41.0 / 45.6 (M1 / M2 / M3) | 41.1 | 35.8 |
| Prototype 1 (UC San Diego, 2016-17) | XFLR5 | 39.8 | 40.7 | 28.8 |
| XE-23 (Cornell, 2022-23) | XFLR5 | 52.8 | 55.7 | 47.9 |
| Tritonado (UC San Diego, 2017-18) | XFLR5 | 54.3 | 47.4 | 41.2 |
| IJSRED glider (2026 paper) | XFLR5 (no fuselage) | 59.3 | 51.2 | 46.9 |
| Ursa Major (Cornell, 2023-24) | XFLR5 (no fuselage) | 57.8 | 49.3 (53.1 with the table's tail arm) | 48.8 |

- Four of eight agree with the team within 1 % MAC, one is 2.9 aft, and three are 6.8-8.6 forward, for reasons the reports do not let us separate.
  For BRICK and Bell-Air (below) ours is 1.4 and 0.3-1.8 aft of the team's XFLR5 value.
- *CG from the parts list.* With every part's position given, the CG is within 0.04-0.72 % MAC of the team's own table. Without the structural
  positions it fails on pod-and-boom aircraft (up to 46 % MAC), because the assistant places the fuselage's mass at 45 % of its length.
- *From text alone* (typed planform and parts list): VIPER 18.5 % against the team's 17.8-18.4 %; Duck Force One 22.6 against 21.8 % and 22.5 against
  20.0 % (missions 1 and 2). For three more aircraft with only a stated CG the answer is 0.2-7.2 points from the team's margin
  (`results/freetext_v1/real_text_only.json`). On the synthetic test aircraft the typed route has a median error of 0.26 % MAC.

*Drawing and list together* (`iha/eval_real_aircraft.py`, `results/real_aircraft_v1/`; rule written before any result). Five DBF aircraft whose
reports give the sizes and a weight table, eleven lists in all; the numbers of BRICK and Bell-Air were taken from their reports only after the assistant's
models were finished. The teams' drawings may not be redistributed, so we drew each aircraft once from its published sizes in the sketch style: this tests real shapes and lists, not real
drawings. Static margins in % MAC, seed 0:

| Real aircraft (missions) | Static margin, the team's | Our physics on the published sizes | The assistant | With "low tail" in the list | Wingspan check |
|---|---|---|---|---|---|
| VIPER (M2) | 17.8-18.4 | 18.5 | refused by the gate | refused by the gate | - |
| Duck Force One (M1 / M2) | 21.8 / 20.0 | 22.6 / 22.5 | 25.4 | 23.5 | false alarm (178 cm) |
| Cornell 2021-22 (M1 / M2) | - | 55.0 / 51.9 | 54.2 / 51.1 | 52.6 / 49.4 | agrees |
| UNSW BRICK (M1 / M2 / M3) | 17.4 / 22.4 / 17.0 | 18.9 / 24.1 / 18.5 | 21.8 / 26.9 / 21.4 | 19.2 / 24.3 / 18.8 | false alarm (310 cm) |
| UCLA Bell-Air (M1 / M2 / M3) | 15.0 | 19.4 / 12.6 / 18.9 | 22.2 / 15.7 / 21.8 | 21.4 / 14.9 / 21.0 | false alarm (263 cm) |

- *Shapes.* Ten lists get an answer, 0.8-3.0 points from our physics on the published sizes and in the median 4.4 from the team's margin
  (1.9 with "low tail" in the list). All say "stable", which is right. Bell-Air differs most (7.2): its report leaves 22 % of the mass without a position.
- *Names.* The text tower reads the wingspan and every structural mass and position of all eleven lists right and adds no number of its own, but in each it
  leaves out one or two parts whose names it has not met, such as "winglets" or "tail boom" (`list_reading.json`). In the first run the assistant
  asked for them and answered only five lists (`results_first_run.json`). Since then, in a list of the README's form, which the rules read exactly, their numbers
  replace what the model misreads. The other two seeds' models then answer nine and eight lists, in the median 5.8 and 4.5 points from the team's margin.
- *The wingspan check* doubts the right wingspan of three aircraft. Their wings or tails are heavier for their area than any the generator makes, and
  BRICK's wing is weighed with its motors.

### Demonstration

`python -m iha.demo` runs twelve scenes in 15-30 s on a CPU (`results/multimodal_v1/demo_scenes.json`). On a typical test aircraft (Figure 3) the model finds a
margin of -5 % (true -7.9 %) and moves the battery to a place that gives 7.0 % on the true aircraft; the same list in free Turkish gives the same answer.
A wingspan written as 173 instead of 288 cm is caught. Pixel noise does not change the answer. With the nose hidden the answer is -77 %, a failure
that the assistant calls implausible but does not refuse. On an unseen T-tail shape it finds 19 % (true 21.0 %), and with the word "T-tail" in the
list 21 %. The last scene is the real aircraft BRICK, chosen by rule as the middle one of three: 22 %, and 19 % with "low tail", against
the team's 17.4 %. A captioned recording of the run is in `examples/demo_recording.mp4`.

![The assistant's answer for the example aircraft](figures/demo/scene1.png)

*Figure 3. The answer for the example aircraft (scene 1). Left: the planform as read, with the CG (circle) and the NP (triangle). Right: the allowed
CG range, the CG now, the NP and the advised battery move, enlarged.*

## 7. Limitations and conclusions supported by the evidence

**Limitations.**
- *Synthetic evidence.* One generator made all training data and, except for the small checks on real aircraft and real drawings, all test data, the new
  aircraft included. The labels come from the solver the assistant uses. AVL supports the ranking of the methods, not their physical accuracy.
- *Real drawings.* Nine are few, and three are misread badly (chord 30-39 % off).
- *Hidden parts* defeat the reading, and the gate does not notice a clean white area.
- *The wingspan check* rests on our generator's mass per area. It doubts the right wingspan of three of the four real aircraft it checked, whose structures are heavier for their area. There it is a question to the team, no more.
- *Lists* were tested on generated texts, on 32 written by us and a second AI, and on eleven real weight tables that we typed in our form; not on
  a real team's own wording.
- *Physics.* Lifting surfaces only; the masses of the structure sit at fixed fractions unless the text gives their positions.

**Conclusions supported by the evidence.**
- *One model trained on both inputs does this task best on our synthetic data:* 3.2 % MAC on unseen shapes and 1.9 on familiar ones, against 6.1 and 3.5 for the
  best image-only CLIP reader and 5.7 and 2.8 for the U-Net. It met the criterion written before its first result, and new aircraft confirmed it.
- *What the combination contributes.* The drawing gives the neutral point and the places of the structure, the list the masses and the scale. Take one
  away and the answer is worse than a constant. Together they catch wrong wingspans, estimate missing ones, and use a word to tell what no top view shows.
- *Where the gain comes from.* The lower error against the image-only reader comes from the image side: finer edges, measurement below a pixel and
  redrawn training aircraft. Sending the margin's error back into both towers in training did not lower it. The text makes the list part of the model and makes the checks possible.
- *How to use CLIP here:* not end to end. Let it find parts and meanings, measure explicitly, and leave the last step to physics.
- *In use* the assistant is a pre-check on drawings like ours. For technical drawings of real aircraft, type the planform.

**Future work.** Test the model with sketches and lists from other teams; train on labelled real drawings; notice hidden parts; let
the list name the building method, so that the wingspan check compares like with like; ask for structural positions on pod-and-boom aircraft.

## AI-use statement

- **Claude** (Anthropic, through Claude Code) wrote most of the code, generated the data, ran the experiments, checked the references against their
  publishers' pages, and drafted most of this report and the README. It designed, trained and measured the two-tower model.
- **Gemini** (Google) worked as a second writer on a separate branch: independent test texts, reviews of code, report and README, an audit of the numbers,
  and the first version of the figure script.
- **An OpenAI model** (GPT-6.3 Astra) advised on the CLIP readers of 19-20 December and reviewed an earlier version of the report. It saw written
  summaries, never the data.
- **GitHub Copilot** wrote the first two-tower model on the student's branch, at the student's request; the student ran its training.
- **Another general-purpose AI chat assistant** gave independent opinions between 10 and 14 December.
- **The student** chose the problem and made the design and scope decisions, among them fine-tuning CLIP, the range exam, the data-amount curve, and at
  the end training one model on both inputs with nothing resembling the unseen shapes in its training data; predicted the outcome of key
  experiments before seeing it; and reviewed the results.
- Suggestions from other assistants were applied only after Claude had checked them against the code, the results and the sources. No language model or
  external service runs in the assistant.

## References

Bibliographic details as far as the sources used give them; design reports are cited by team, aircraft and competition year.

- AircraftVerse: a dataset of UAV designs with simulation results. arXiv:2306.05562.
- AirfRANS: a dataset of airfoil simulations. arXiv:2212.07564.
- Cornell University DBF team. AIAA Design/Build/Fly design reports: 2021-22 (p. 21); XE-23, 2022-23 (p. 27); Ursa Major, 2023-24 (p. 24); Duck
  Force One, 2025-26 (PDF p. 18).
- Drela. MIT 16.01 Lab 8 notes, 2006 (pp. 1-3).
- Drela and Youngren. AVL, a vortex-lattice analysis program (version 3.52 used here).
- Embry-Riddle Aeronautical University DBF team. VIPER, AIAA Design/Build/Fly design report, 2024-25.
- FAMU-FSU DBF team. AirHERCULES, AIAA Design/Build/Fly design report, 2010-11.
- IJSRED glider paper, 2026 (p. 7).
- Karali et al. A deep-learning aerodynamic surrogate for UAVs from geometry parameters. AIAA SciTech 2020.
- Kumar et al. LP-FT: fine-tuning after training the head on frozen features. ICLR 2022.
- Li, L. H. et al. Grounded Language-Image Pre-training (GLIP). CVPR 2022, pp. 10965-10975.
- Lukyanov et al. Neural-network conceptual design with a static-margin step. *Drones* 8 (2024) 388.
- Lüddecke, T. and Ecker, A. Image Segmentation Using Text and Image Prompts (CLIPSeg). CVPR 2022, pp. 7086-7096.
- Static-stability derivatives of tailless BWB mini-UAVs. *Mechanics & Industry* 27 (2026) 29, doi:10.1051/meca/2026024.
- Parker et al. AstroCLIP. *MNRAS* 531 (2024) 4990.
- Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021, PMLR 139, pp. 8748-8763.
- Rao, Y. et al. DenseCLIP: Language-Guided Dense Prediction with Context-Aware Prompting. CVPR 2022, pp. 18082-18091.
- Ronneberger, O., Fischer, P. and Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351, pp. 234-241.
- Samplawski et al. AGENT: language-model generation of UAV designs, trained on AircraftVerse. arXiv:2504.08981, 2025.
- Sharpe, P. D. AeroSandbox: A Differentiable Framework for Aircraft Design Optimization. Master's thesis, MIT, 2021.
- UC San Diego DBF team. AIAA Design/Build/Fly design reports: Prototype 1, 2016-17; Tritonado, 2017-18; TLAR, 2020-21.
- University of California, Los Angeles DBF team. Bell-Air, AIAA Design/Build/Fly design report, 2024-25.
- University of New South Wales DBF team. BRICK, AIAA Design/Build/Fly design report, 2024-25.
- US Federal Aviation Administration. *Pilot's Handbook of Aeronautical Knowledge*, FAA-H-8083-25C (pp. 10-10 to 10-11).
- Wortsman et al. WiSE-FT. CVPR 2022.
- Zhong, Y. et al. RegionCLIP: Region-based Language-Image Pretraining. CVPR 2022, pp. 16793-16803.
