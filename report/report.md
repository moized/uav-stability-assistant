# One model, two inputs: a multimodal CLIP that checks a student UAV's pitch stability from a drawing and a parts list

*Numbers come from the saved result files named next to them; `report/make_tables.py` rebuilds the tables from those files.*

Repository: <https://github.com/moized/uav-stability-assistant>

**Abstract.** Student teams that build small unmanned aerial vehicles (UAVs) check pitch stability with tools that need the
whole geometry and every mass typed in by hand. We built an assistant that makes this check from what a team has: a top-view
drawing and a parts list in text. Its core is one multimodal model, the image tower and the text tower of CLIP trained together.
The image tower finds the parts of the aircraft and measures them below one pixel; the text tower decides what every number in the
list means; CLIP's similarity matches each mass with its part in the drawing. Physics then gives the static margin, how far the
centre of gravity lies ahead of the neutral point in % of the mean aerodynamic chord (MAC), and in training the margin's error
reaches both towers. On synthetic aircraft beyond the training ranges, with nothing similar in the training data, the median error
is 3.2 % MAC (mean of three seeds), against 6.1 for CLIP reading the drawing alone, 5.7 for a U-Net, 7.2 for classical image
processing (on the 93 % it reads) and 12.2 or more for CLIP used end to end; on familiar shapes it is 1.9. Newly generated aircraft
confirm this (3.3 and 1.9). Without the list, or without the drawing, the same model does worse than a constant answer; together the
two inputs catch 100 % of wrong wingspans at 0.9 % false alarms. A phone's photo of a drawing on paper (simulated) is answered in 96 of
100 cases, with an error of 2.0 %. Of nine real technical drawings the model reads six within 15 % of the chord, but its quality gate
passes only two; for the others a team types a few numbers of the outline. Five real aircraft, drawn by us from their published sizes, get an
answer for ten of eleven parts lists, in the median 4.4 points from the team's margin, with false alarms about the wingspan for three of four.
The system also works in the other direction: it draws a balanced UAV from a request in ordinary words, corrects a drawing whose battery alone
cannot give the margin (69 of 69 test cases come into the safe band), and changes the aircraft when told to (95 of 100 messages done right).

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

## 2. Closest alternatives and justified novelty statement

| Alternative | What it does | Where it falls short here |
|---|---|---|
| XFLR5, AVL (Drela and Youngren) | Stability from a typed-in geometry and mass model | Every dimension and mass typed by hand; needs expertise |
| Surrogates on geometry parameters (Karali et al., AIAA SciTech 2020; *Mechanics & Industry* 27 (2026) 29; Lukyanov et al., *Drones* 8 (2024) 388) | Predict aerodynamic or stability quantities from numbers | No drawing, no list; a network we trained in this way degrades on unseen shapes (Section 6) |
| Design generation and datasets (AGENT, arXiv:2504.08981; AircraftVerse, arXiv:2306.05562; AirfRANS, arXiv:2212.07564) | Generate, score or collect designs | Do not check a given drawing and list |
| Segmentation networks (U-Net, Ronneberger et al., MICCAI 2015) and dense prediction from CLIP (DenseCLIP, Rao et al., CVPR 2022; CLIPSeg, Lüddecke and Ecker, CVPR 2022) | Label the pixels of an image | The drawing only: no measurement, no masses, no stability. Compared in Section 6, with our physics added |
| CLIP's embedding with a prediction head (Radford et al., ICML 2021) | The usual way to use CLIP for a new task | No measurement, no physics. Compared in Section 6 |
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

**Claim 1 (how to use CLIP).** On unseen synthetic shapes, going through an explicit planform and physics gives a median
static-margin error at least 30 % lower than CLIP used end to end.

**Claim 2 (one model for both inputs).** CLIP trained on drawings and lists together does this task better than CLIP reading the drawing alone.
The criterion: trained on aircraft of aspect ratio up to 10 and examined on training aircraft
of 10 to 12, (a) its median error is lower than that of the image-only CLIP in every seed, and at least 10 %
lower on average (at most 3.33 % MAC); (b) it catches at least 90 % of wrong wingspans with at most 2 % false alarms; (c) reading
the list costs at most 0.1 points. Only a design that passes is scored on the test splits, once.

**Not tested.** Lateral and dynamic stability; the pitching moment of the fuselage and of camber; flying wings, canards, V-tails
and twin booms; photographs of aircraft; 3D flow computations and flexible structures.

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
- **What the model's training adds, and what it must not.** One rule: nothing that resembles the unseen shapes. 85 % of its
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
  our extracted numbers with page references (`iha/real_examples.py`, `iha/eval_real_aircraft.py`), not the reports or drawings.
- **Ethics and safety.** A wrong "stable" can cost an aircraft or hurt someone, so the assistant names its assumptions, refuses drawings its
  gate flags, and is a pre-check, not a clearance to fly. No personal data is involved.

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
- **The other direction: draw.** The same text tower, now frozen, also drives a *drawer* (`iha/draw/`). Two small heads read a request in
  ordinary words: what every number means, and which of 12 kinds of words about the shape it contains. The drawer, a network of 15.8 M
  parameters trained with conditional flow matching (Lipman et al., ICLR 2023), then turns noise into 18 numbers that fit the request: 12 of
  the shape, the wingspan, the type of the tail, and the places of battery, motor, avionics and camera. Classifier-free guidance (Ho and
  Salimans, 2022; strength 2, chosen on validation lists) makes it lean on the request. Of 48 drafts, those whose tail touches the wing or has
  over half its area and those whose sizes do not suit the written masses drop out; physics puts the battery where the wanted margin needs it,
  and the most typical draft is kept. A tail of more than 0.45 of the wing's mass, as in 2 % of the training lists, does not steer the
  drawing; the answer calls it heavy. The assistant reads the finished drawing with its list as it would read a student's. Training: 38
  minutes on a CPU, 23,300 new aircraft from the familiar ranges, 68,969 requests in English and Turkish. The assistant's own model did not
  change.
- **Training.** Each tower first learns its own task: the image tower to label the parts of a drawing (at most 25 epochs, `iha/clip_dense.py`), the
  text tower what numbers mean (300 steps of 16 lists). Then both are trained together for 9
  epochs. The loss adds the masks, the planform numbers, the meaning of every
  number, the wingspan estimate and the error of the static margin. For the last, the classical wing-tail formula, which is differentiable, is applied
  to what was read and to the truth, so its own bias cancels; a test confirms that its gradient
  reaches both towers. What learns: the last 8 blocks of the image tower, the last 4 of the text tower, and all added parts; the
  measurement, the physics and the rule for the tail do not. The epoch with the smallest
  margin error on 10 % of the training geometries, held out, is kept. Then the two small heads, for the wingspan and the tail's
  height, are fitted again on what the finished model reads from the training aircraft. A seed takes about 76 minutes on 4 cores.

**The methods it is compared with**, each for one question (rules read their lists):
- *Is CLIP on the drawing alone enough?* Image-only CLIP: the image tower after its own first task (dense prediction, like DenseCLIP),
  whole pixels, the same physics.
- *Is a small network enough?* U-Net (0.28 M parameters) as the reader, the same physics.
- *Is no learning enough?* Classical image processing and the textbook wing-tail formula.
- *Is the usual way to use CLIP enough?* CLIP end to end, frozen or fine-tuned (last four blocks): an MLP on the image embedding and 21 numbers
  of the text, no physics.
- *Is one input enough?* The drawing (CLIP, ridge regression) or the list (boosted trees).

**In use.** A drawing on a wide or tall sheet is first laid on a square one, so that its proportions stay. A phone's photo of a drawing on paper is laid flat and
reduced to its lines by ordinary image processing (`iha/photo.py`; nothing is trained). A *quality gate* then scores
pixel noise, scattered parts and asymmetry, and refuses a drawing beyond the 99.5th percentile of clean validation drawings; a shape without a
tail behind the wing (an upside-down drawing) is refused too. The model reads through noise, so its noise threshold is higher: the strongest
noise that costs at most 0.5 % MAC on validation drawings (sigma 50 of 255). A rule-based *second reader* of the list reports where it disagrees with the model. Where it reads exactly (the README's form, or any text in which every
number finds its place), its numbers replace what the model misreads, and the answer says so (added after the tests, Section 6).
With the drawing alone the assistant says where to balance the aircraft; with a typed planform it needs no drawing.

## 5. Experimental protocol, baselines, and controls

- **Same records, paired.** All methods run on the same test records with per-item predictions saved. Brackets give 95 % intervals from a
  bootstrap over whole geometries, because the two records of an aircraft share its drawing. Three training seeds; unless stated
  otherwise, values are means of the seeds' medians. Tests of the delivered assistant itself use its own
  model, seed 0.
- **Leakage** (`iha/eval_leakage.py`, `results/leakage_v1/`). No geometry, drawing or text appears in two splits. Every unseen shape lies beyond
  the training maxima of aspect ratio, sweep and tail volume. The training code stops if a geometry or drawing is on both sides.
- **Selection.** All choices use training aircraft: designs on the range exam (`iha/exam.py`: trained to aspect ratio 10, scored on 10-12),
  epochs and thresholds on held-out geometries; the gate and the U-Net's design used validation data. The test splits
  select nothing. Two candidates were written down before the first result: the dataset's own drawings, or 85 % redrawn. The better
  on the exam (seed 0: 2.00 against 2.26) ran with three seeds, met claim 2, and was trained on all training geometries and scored once.
- **Controls.** Shuffled labels, a constant answer, another aircraft's list, one input withheld, and the true planform as an upper bound.
- **Confirmation on new aircraft.** The test splits had been scored before, during development, and one finding there, chords read too wide on
  unseen shapes, was a reason for the sub-pixel measurement; the rule for the type of the tail was written after the final test. So 300
  familiar and 300 unseen aircraft were generated with a new seed, by a rule written before they existed, and scored once, after the
  compared models were finished (`iha/eval_fresh.py`). No training, threshold or choice used them. They share the generator with the training data, not
  the aircraft.

| What the course asks for | Where |
|---|---|
| Falsifiable claim and scope | Section 2: two claims, fixed before their results; what was not tested |
| Simple reference, blind control | Section 6, table of methods: classical, U-Net, constant, shuffled labels |
| Unimodal alternatives | Section 6: image-only CLIP, drawing alone, list alone, one withheld |
| Ablation of the contribution | Section 6, first table: parts left out, one at a time |
| Missing, corrupt, conflicting inputs | Section 6: one input withheld, damaged drawings, contradicting lists |
| Quality and resource measurements | Section 6: P50/P95 time, memory, tokens; no external service |
| Failure analysis, stage-wise error | Section 6: "Where the remaining error comes from", "Real drawings" |
| Paired results, uncertainty, repeats | Section 6: same records, cluster bootstrap, three seeds |
| Demonstration, role of each input | Section 6: "Demonstration"; a page for the browser; recordings in `examples/` |
| One-command reproducibility | README: commands, pinned weights, versions, seeds, predictions |

## 6. Results, resource measurements, and failure analysis

Errors are absolute differences between predicted and reference static margins in % MAC.

### One model for both inputs (claim 2)

840 records of training aircraft with aspect ratios the model had not seen (`results/multimodal_v1/range_*.json`,
`image_parts.json`):

| Trained on aspect ratio up to 10 | Median error on 10-12, by seed | Mean |
|---|---|---|
| **Two-tower CLIP: drawing and list, trained together** | 2.00 / 1.90 / 2.22 | 2.04 |
| Trained without the margin's error | 1.85 / 1.87 / 2.16 | 1.96 |
| One look at the drawing | 2.06 / 1.98 / 2.22 | 2.08 |
| One look, without the edge branch | 4.00 / 4.91 / 6.89 | 5.27 |
| One look, measured in whole pixels | 4.24 / 3.66 / 4.06 | 3.99 |
| One look, without either | 6.18 / 4.70 / 8.59 | 6.49 |
| Image-only CLIP; rules read the list (to beat) | 3.58 / 3.55 / 3.98 | 3.70 |

- *Claim 2 holds.* (a) The error is lower than the image-only CLIP's in every seed, 45 % on average. (b) 100 % of the wrong wingspans are
  caught, with 1.5 % false alarms on average (1.5 / 2.1 / 0.8 by seed). (c) Every list is read exactly.
- The gain comes from the image side: from the edge branch, the sub-pixel measurement and the redrawn training aircraft (Section 5). Training with the margin's error, the signal that links both towers, did not help on this exam (2.04 against 1.96; the 95 % interval of the difference includes zero in every seed); the design had been fixed before this was measured. The "One look"
  rows take a part out of the trained model without retraining, which can cost more than training without it would.

### Against existing methods (claim 1)

The final test, scored once. Median errors, mean of three seeds ± standard deviation; last two columns: familiar / unseen shapes. Rules read
the list for all but ours.

| Method | Familiar shapes | Unseen shapes | "Stable?" right (%) | New aircraft |
|---|---|---|---|---|
| **Two-tower CLIP (ours)** | 1.91 ± 0.11 | 3.18 ± 0.13 | 94.7 / 93.7 | 1.85 / 3.27 |
| Image-only CLIP, same physics | 3.54 ± 0.35 | 6.11 ± 1.60 | 91.7 / 89.5 | 3.57 / 6.17 |
| U-Net, same physics | 2.76 ± 0.04 | 5.66 ± 0.41 | 93.4 / 91.3 | 2.76 / 5.50 |
| Classical method (reads 94 / 93 %) | 4.66 | 7.22 | 87.9 / 87.2 | - |
| CLIP end to end, fine-tuned | 4.49 ± 0.19 | 12.2 ± 1.3 | 89.6 / 75.8 | - |
| CLIP end to end, frozen | 8.10 ± 0.20 | 13.1 ± 1.5 | 82.2 / 70.9 | - |
| Drawing alone (CLIP, regression) | 12.0 | 13.1 | 66.5 / 79.0 | - |
| List alone (boosted trees) | 12.0 | 19.9 | 66.2 / 48.7 | - |
| Shuffled labels (blind control) | 12.8 ± 0.7 | 15.1 ± 0.2 | 60.5 / 67.2 | - |
| Always "stable" (base rate) | - | - | 65.2 / 79.7 | - |

- On unseen shapes the median error is 39-58 % lower than the image-only CLIP's by seed (lowest lower bound 27 %) and 41-46 % lower than the
  U-Net's (lowest bound 33 %). *The new aircraft confirm it* (`results/fresh_v1/`): there it is
  42-53 % lower than the image-only CLIP's and 38-43 % lower than the U-Net's (lowest bounds 33 and 30 %), and 100 % of
  the wrong wingspans are caught with 0.9 % false alarms.
- *Claim 1 holds.* Through an explicit planform and physics the error on unseen shapes is 70-79 % lower than that of CLIP end to end, frozen or
  fine-tuned (lowest bound 66 %). It holds with the U-Net as the reader too, its first test: 49.0 % lower than frozen CLIP [40.7, 56.7] in seed 0, 64.3 and 55.0 %
  in the others (`results/seeds_v2/`), and 54.8 % lower [48.0, 61.5] when scored against AVL, an independent solver that no method used
  (`results/avl_labels_v2/`).
- *Why physics:* it carries over to new shapes. With the true planform the VLM's error goes from 0.2 to 0.4 % MAC, that of a network that learned
  the same step from 1.5 to 3.1 (`results/mapping_v2/`).
- *Simple methods.* Each input alone stays near the base rate. Classical image processing is the best method without learning; its errors are for the drawings it reads.

### What each input contributes

The same trained model, with one input withheld or replaced (the table follows the findings):

- *Both inputs are needed.* Without the list the masses are missing, without the drawing the neutral point and the places of the
  structure. Either way the answer is worse than a constant one.
- *The two inputs replace a missing scale.* Without a wingspan the one implied by masses and drawing gives 3.4 and 6.8 % MAC.
- *One word helps.* With the type of the tail in the list the same readings give 1.31 and 2.94, 32 and 7 %
  less; on the new aircraft 1.33 and 2.80 instead of 1.85 and 3.27.
- *Where the text did not help.* The model can also infer the tail's height from the drawing and the fin's mass. On the exam this changed little
  (2.04 to 2.01), so the answer does not use it. In the final test it would have helped on familiar shapes (1.61 instead of 1.91) and hardly
  on unseen ones (3.13 instead of 3.18). The drawing alone does it as well (1.59 and 3.14): the fin's mass adds nothing.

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

**The two inputs check each other.** 300 lists per split that contradict their drawing, and the correct lists:

| Lists that contradict the drawing | Two-tower CLIP, familiar shapes | Two-tower CLIP, unseen shapes | A wing-loading rule, familiar shapes |
|---|---|---|---|
| Wrong wingspan (x0.6 or x1.6) caught | 100.0 % | 100.0 % | 61.4 % |
| Battery outside the fuselage caught | 100.0 % | 100.0 % | 100.0 % |
| False alarms on correct lists | 0.2 % | 1.6 % | 1.0 % |
| Median error if the wrong wingspan is believed (% MAC) | 32.2 | 71.9 | - |
| Median error with the wingspan inferred instead (% MAC) | 3.4 | 6.3 | - |

- Neither input can show a wrong wingspan alone. The assistant does not correct the text silently: it names both wingspans and the
  margin each would give. The estimate rests on our generator's mass per area, so on a real aircraft it is a question to the team (false alarms: "Real aircraft" below).

### Unfamiliar words, damaged drawings, real drawings

**Reading the list** (seed 0; no drawing needed for this step; a value is right within 1 %, or 2 g and 0.5 cm):

| Parts lists (number) | CLIP's text tower: values right / whole lists right | Rules: values right / whole lists right |
|---|---|---|
| The test split's template (300) | 100.0 % / 100.0 % | 100.0 % / 100.0 % |
| Part names never used in training, English and Turkish (300) | 78.6 % / 12.3 % | 54.3 % / 2.7 % |
| Everything in one sentence, with commas (300) | 73.9 % / 0.0 % | 100.0 % / 100.0 % |
| Free texts written for the rules, English and Turkish (32) | 95.0 % / 84.4 % | 100.0 % / 100.0 % |

- *New vocabulary is the weak point.* With part names never met in training ("hull", "powerplant", "taşıyıcı kanat") most lists contain at least one
  misread value. The assistant nearly always notices: of these 263 misread lists it asks for a missing value in 223, warns that the second
  reader disagrees in 35 and corrects 3; 2 would pass.
- *One long sentence* is misread every time, because the generator never writes one. The second reader finds a place for every number there; wherever it does,
  it was right (429 of 429 validation lists), so the assistant uses it and answers all 300 lists right.

**Damaged drawings** (the error with every drawing answered, and the share that the gate refuses or that cannot be measured):

| Test drawings, seed 0 | Clean | Down to 96 px and back | Rotation, 15 degrees | Blur, radius 2 px | Noise, sigma 25 | Salt and pepper, 5 % | 15 % hidden |
|---|---|---|---|---|---|---|---|
| Median error, % MAC | 1.8 | 2.0 | 3.5 | 2.4 | 1.9 | 2.6 | 53.8 |
| No answer | 0.3 % | 2.3 % | 22.0 % | 2.3 % | 2.0 % | 8.7 % | 93.0 % |

- *Photos of drawings on paper* are simulated: 100 test aircraft drawn by hand on a sheet and photographed by a phone, slanted, on a table, in uneven light, with
  shadows (`iha/eval_photo.py`). 96 get an answer, with a median error of 2.0 % MAC (unseen shapes: 92, 3.2). Without the photo step it was 4 (and 0).
- *Noise, blur, low resolution and rotation cost little:* the error stays between 1.9 and 3.5, against 4.1-9.0 for the image-only CLIP and 7.1-25.9 for the U-Net.
- *Hidden parts are where this model is worse.* With a white box over 15 % of the image its error is 54, against 13 for those two. In
  use 93 % of these drawings get no answer, and 1.3 % are answered more than 20 % MAC off without a warning.

**Real drawings.** Nine technical drawings from design reports (a reading counts as good within 15 % of the chord; * in the table played no part in designing the generator's technical style):

- Six of nine are read well, among them all three marked ones (image-only CLIP three, U-Net two). Redrawing helps here: of the exam's two seed-0 models, the one trained on redrawn drawings reads six well, the other four.
- The gate passes two, both read well, and refuses all three misread ones, but also four good ones. A team with a technical drawing should
  expect to be asked for planform numbers.

| Real drawing | Chord error | Neutral-point error, % MAC | Quality gate |
|---|---|---|---|
| Prototype 1 | -4 % | -1.8 | passed |
| Tritonado | -10 % | -1.0 | passed |
| TLAR | -39 % | +88.1 | refused |
| Duck Force One | -39 % | +13.1 | refused |
| Ursa Major | -7 % | +5.2 | refused |
| VIPER | -30 % | +19.1 | refused |
| XE-23* | -7 % | +0.8 | refused |
| AirHERCULES* | -13 % | -9.4 | refused |
| Cornell 2021-22* | -7 % | +8.2 | refused |

### Battery advice, time and memory

| The assistant (test split, seed 0) | Value |
|---|---|
| Clean validation drawings refused by the gate (its calibration) | 1.0 % |
| True margin in the 5-25 % band after the battery advice | 100.0 % [100.0, 100.0] |
| Distance to the 10 % target, median / P90 | 1.8 / 5.2 % MAC |
| "Fits in the fuselage" answer right | 99.8 % |
| Model parameters (weights file) | 154.1 M (294 MiB) |
| Peak memory of the whole assistant | 1949 MiB |
| Time per query on a CPU, P50 / P95 | 529 / 686 ms |

- After the advice the true margin of all 600 records lies in the band, between 5.5 and 20.3 %. With no failure among 300 aircraft the true rate could
  still be about 1 %. With the battery also required to fit inside the fuselage, 530 of 600 qualify.
- A list has 101 text tokens (median), a look at the drawing 50 visual tokens; nothing is retried and no external service is called.
- *What the lower error costs.* With the U-Net in the model's place the assistant needs 396 MiB and 380 ms. CLIP end to end answers in 36 ms at
  1.6 GiB, the classical method in 13 ms at 0.3 GiB (`results/resources_v1/`).

### Where the remaining error comes from

The final test's readings with one thing at a time put right:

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
  20.0 % (missions 1 and 2); three more aircraft with only a stated CG are 0.2-7.2 points off (`results/freetext_v1/real_text_only.json`). Median error on
  the synthetic test aircraft: 0.26 % MAC.

*Drawing and list together* (`iha/eval_real_aircraft.py`, `results/real_aircraft_v1/`; rule written before any result). Five DBF aircraft whose
reports give the sizes and a weight table, eleven lists in all (BRICK and Bell-Air were added after the models were finished). The teams' drawings may not be
redistributed, so we drew each aircraft once from its published sizes in the sketch style: this tests real shapes and lists, not real drawings. Static margins in % MAC, seed 0:

| Real aircraft (missions) | Static margin, the team's | Our physics on the published sizes | The assistant | With "low tail" in the list | Wingspan check |
|---|---|---|---|---|---|
| VIPER (M2) | 17.8-18.4 | 18.5 | refused by the gate | refused by the gate | - |
| Duck Force One (M1 / M2) | 21.8 / 20.0 | 22.6 / 22.5 | 25.4 | 23.5 | false alarm (178 cm) |
| Cornell 2021-22 (M1 / M2) | - | 55.0 / 51.9 | 54.2 / 51.1 | 52.6 / 49.4 | agrees |
| UNSW BRICK (M1 / M2 / M3) | 17.4 / 22.4 / 17.0 | 18.9 / 24.1 / 18.5 | 21.8 / 26.9 / 21.4 | 19.2 / 24.3 / 18.8 | false alarm (310 cm) |
| UCLA Bell-Air (M1 / M2 / M3) | 15.0 | 19.4 / 12.6 / 18.9 | 22.2 / 15.7 / 21.8 | 21.4 / 14.9 / 21.0 | false alarm (263 cm) |

- *Shapes.* Ten lists get an answer, 0.8-3.0 points from our physics on the published sizes and in the median 4.4 from the team's margin
  (1.9 with "low tail" in the list). All say "stable", which is right. Bell-Air differs most (7.2): its report leaves 22 % of the mass without a position.
- *Names.* The text tower reads the wingspan and every structural mass and position right and adds no number of its own, but in each list it leaves out one or
  two parts whose names it has not met, such as "winglets" or "tail boom". The first run therefore answered only five lists (`results_first_run.json`); the exact
  rule-based reader was added after it. The other two seeds' models then answer nine and eight lists, 5.8 and 4.5 points from the team's margin in the median.
- *The wingspan check* doubts the right wingspan of three aircraft. Their wings or tails are heavier for their area than any the generator makes, and
  BRICK's wing is weighed with its motors.

### Correcting a drawing, and drawing from words

This part (`iha/draw/`, `results/drawer_v1/`) was added after everything above; the two claims do not rest on it. Rules and predictions were
written before its first result, choices were made on validation aircraft, and the test splits were scored once (the table below twice, see "A
late rule"). In the nearest work we found, AGENT, a language model writes UAV designs as JSON trees; nothing balances them.

- *Correcting a drawing.* For 69 of the 600 test records the assistant says that the battery alone cannot give a 10 % margin. It then changes
  the drawing as little as possible: the battery goes to the end that helps, and the wing slides (median 6 cm). The same change made to the
  true aircraft brings all 69 into the 5-25 % band with the battery inside; 7 were there before, and 23 would be with the battery alone at the
  end of the fuselage.
- *A wish about one's own drawing* ("give it a T-tail"; 20 aircraft for each of 12 kinds of wish): with a wording met in training 100 % are
  fulfilled and nothing else changes; with one never met 55 %, and something else changes in 19 %.

- *Changing the aircraft by talking* ("cut the battery by 80 g", "marj da %12 olsun"; one message for each of 100 drawn test aircraft, in sentence patterns never tried
  before): 95 % are done right, that is, the asked value is there, nothing else changed and the margin is met. All five errors are the verb "cut", taken for an increase; the
  assistant now asks when the direction is unclear. The text tower alone reads 85 % right, with or without the aircraft's list before the message; the second reader does the rest.

![Drawn and corrected aircraft](figures/drawn.png)

*Figure 3. A-C: drawn from the sentences below; C is a failure: the drawer knows only aircraft with tails. D-F: the first test aircraft whose
battery has no place for a 10 % margin, the smallest change, and the result. Only the outline from above is the model's.*

*Drawing from a request.* A drawing from masses and "margin 10 %" is right when, by physics on the drawn aircraft, the margin is 10 ± 1 %, the
battery is inside the fuselage and every written mass is usual for the size of its part. The alternatives go through the same selection.

| Drafts from | Masses and "margin 10 %": right, best of 48 | right, first draft | Full list: overlap with the true aircraft, familiar shapes | unseen shapes |
|---|---|---|---|---|
| **The drawer** | 99.3 % | 95.7 % | 61 % | 54 % |
| The training aircraft with the nearest lists | 100.0 % | 82.7 % | 56 % | 48 % |
| Random training aircraft | 58.3 % | 5.7 % | 51 % | 39 % |
| The drawer's drafts for another request | 11.0 % | 5.3 % | 41 % | 37 % |

- *A late rule.* The selection's rule about tails (Section 4) came after a first scoring, from a request of our own that gave a tail as large
  as the wing. The table is the second scoring; in the first, the first row was 100.0, 95.7, 61 and 54 %.
- *Against a table of aircraft.* For masses alone, looking up the most similar training lists does as well once physics has selected. The
  drawer needs the selection less and follows fuller requests better. An unseen slender wing is drawn too wide. The assistant reads the 300
  finished drawings back 1.0 % MAC (median) from the physics.
- *Words* such as "long slender wing" or "T-tail" are followed by 100 % of the single drafts when the wording was met in training (mean over
  12 kinds of words); by chance it would be 40 %. With a wording never met, such as "glider-like wing", it is 66 %.
- *Five real aircraft,* drawn from their teams' lists and margins, overlap with the published shapes by 44-70 % (mean 55). The nearest
  training lists give 48-81 % (mean 60), random aircraft after the same selection 47-62 % (mean 52): here the drawer is no better than a
  look-up. Three lie outside the training ranges, and real structures are heavier.

### Demonstration

`python -m iha.demo` runs twelve scenes in 15-30 s on a CPU (`results/multimodal_v1/demo_scenes.json`); a captioned recording of the run is in
`examples/demo_recording.mp4`. For a live demonstration, `python -m iha.studio` opens the assistant as a page in the browser: a drawing or a photo of one,
or a sentence, goes in, and the aircraft that comes out can be changed by talking about it (recording: `examples/studio_recording.mp4`); `python -m iha.draw.demo` runs five scenes of the drawing part.

- *Typical.* On a test aircraft (Figure 4) the model finds a margin of -5 % (true -7.9 %) and moves the battery to a place that gives 7.0 % on the
  true aircraft; the same list in free Turkish gives the same answer. On an unseen T-tail shape it finds 19 % (true 21.0 %).
- *The role of each input.* With the drawing alone the assistant can only say where to balance the aircraft, as a share of its length; the masses and
  the scale come from the list. A wingspan written as 173 instead of 288 cm is caught, because the masses and the drawing together imply about 272 cm.
  The word "T-tail" in the list brings the unseen shape to 21 %.
- *Degraded and failing.* Pixel noise does not change the answer. With the nose hidden the answer is -77 %, a failure that the assistant calls
  implausible but does not refuse: the weak point measured above ("15 % hidden").
- *Real.* The last scene is the aircraft BRICK, chosen by rule as the middle one of three: 22 %, and 19 % with "low tail", against the team's 17.4 %.

![The assistant's answer for the example aircraft](figures/demo/scene1.png)

*Figure 4. The answer for the example aircraft (scene 1). Left: the planform as read, with the CG (circle) and the NP (triangle). Right: the allowed
CG range, the CG now, the NP and the advised battery move, enlarged.*

## 7. Limitations and conclusions supported by the evidence

**Limitations.**
- *Synthetic evidence.* One generator made all training data and, except for the small checks on real aircraft and real drawings, all test data, the new
  aircraft included; the phone photos are simulated too. The labels come from the solver the assistant uses. AVL supports the ranking of the methods, not their physical accuracy.
- *Real drawings.* Nine are few, and three are misread badly (chord 30-39 % off).
- *Hidden parts* defeat the reading, and the gate does not notice a clean white area.
- *The wingspan check* rests on our generator's mass per area. It doubts the right wingspan of three of the four real aircraft it checked, whose structures are heavier for their area. There it is a question to the team, no more.
- *Lists* were tested on generated texts, on 32 written by us and a second AI, and on eleven real weight tables that we typed in our form; not on
  a real team's own wording.
- *Drawing from words* knows one kind of aircraft, a wing with a tail behind it, in the training ranges, and the words it was trained on. Of
  the wordings it had never met it follows about half. Asked for a flying wing it draws an ordinary aircraft; only a list of key words, added last, makes it say so. Nobody has
  built one of its designs.
- *Physics.* Lifting surfaces only; the masses of the structure sit at fixed fractions unless the text gives their positions.

**Conclusions supported by the evidence.**
- *One model trained on both inputs does this task best on our synthetic data:* 3.2 % MAC on unseen shapes and 1.9 on familiar ones, against 6.1 and 3.5 for
  CLIP on the drawing alone, 5.7 and 2.8 for the U-Net, and 7.2 and 4.7 for the classical method where it reads the drawing. It met the criterion written before its first result, and new aircraft confirmed it.
- *What the combination contributes.* The drawing gives the neutral point and the places of the structure, the list the masses and the scale. Take one
  away and the answer is worse than a constant. Together they catch wrong wingspans, estimate missing ones, and use a word to tell what no top view shows.
- *Where the gain comes from.* The lower error against the image-only CLIP comes from the image side: finer edges, measurement below a pixel and
  redrawn training aircraft. Sending the margin's error back into both towers in training did not lower it. The text makes the list part of the model and makes the checks possible.
- *How to use CLIP here:* not end to end. Let it find parts and meanings, measure explicitly, and leave the last step to physics.
- *The other direction works inside the training ranges.* A frozen text tower is enough to steer a drawer, if small heads first say what the
  numbers and the words mean; physics, not the network, makes the balance right.
- *In use* the assistant is a pre-check on drawings like ours. For technical drawings of real aircraft, type the planform.

**Future work.** Test the model with sketches and lists from other teams; train on labelled real drawings; notice hidden parts; let
the list name the building method, so that the wingspan check compares like with like; ask for structural positions on pod-and-boom aircraft.

## AI-use statement

- **Claude** (Anthropic, through Claude Code) wrote most of the code, generated the data, ran the experiments, checked the references against their
  publishers' pages, and drafted most of this report and the README. It designed, trained and measured the two-tower model and the drawer.
- **Gemini** (Google) worked as a second writer on a separate branch: independent test texts, reviews of code, report and README, an audit of the numbers,
  and the first version of the figure script.
- **An OpenAI model** (GPT-6.3 Astra) advised on training CLIP's image tower, drafted the first version of that code, and reviewed an earlier version of the report. It saw written
  summaries, never the data.
- **GitHub Copilot** wrote an early trial of a two-tower model at the student's request, and the student ran its training; it is not part of this system.
- **Another general-purpose AI chat assistant** gave independent opinions between 10 and 14 December.
- **The student** chose the problem and made the design and scope decisions, among them fine-tuning CLIP, the range exam, and
  training one model on both inputs with nothing resembling the unseen shapes in its training data; asked for the other direction, a UAV drawn from masses and words; predicted the outcome of key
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
- Ho, J. and Salimans, T. Classifier-Free Diffusion Guidance. arXiv:2207.12598, 2022.
- IJSRED glider paper, 2026 (p. 7).
- Karali et al. A deep-learning aerodynamic surrogate for UAVs from geometry parameters. AIAA SciTech 2020.
- Li, L. H. et al. Grounded Language-Image Pre-training (GLIP). CVPR 2022, pp. 10965-10975.
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M. and Le, M. Flow Matching for Generative Modeling. ICLR 2023, arXiv:2210.02747.
- Lukyanov et al. Neural-network conceptual design with a static-margin step. *Drones* 8 (2024) 388.
- Lüddecke, T. and Ecker, A. Image Segmentation Using Text and Image Prompts (CLIPSeg). CVPR 2022, pp. 7086-7096.
- Static-stability derivatives of tailless BWB mini-UAVs. *Mechanics & Industry* 27 (2026) 29, doi:10.1051/meca/2026024.
- Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021, PMLR 139, pp. 8748-8763.
- Rao, Y. et al. DenseCLIP: Language-Guided Dense Prediction with Context-Aware Prompting. CVPR 2022, pp. 18082-18091.
- Ronneberger, O., Fischer, P. and Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351, pp. 234-241.
- Samplawski et al. AGENT: language-model generation of UAV designs, trained on AircraftVerse. arXiv:2504.08981, 2025.
- Sharpe, P. D. AeroSandbox: A Differentiable Framework for Aircraft Design Optimization. Master's thesis, MIT, 2021.
- UC San Diego DBF team. AIAA Design/Build/Fly design reports: Prototype 1, 2016-17; Tritonado, 2017-18; TLAR, 2020-21.
- University of California, Los Angeles DBF team. Bell-Air, AIAA Design/Build/Fly design report, 2024-25.
- University of New South Wales DBF team. BRICK, AIAA Design/Build/Fly design report, 2024-25.
- US Federal Aviation Administration. *Pilot's Handbook of Aeronautical Knowledge*, FAA-H-8083-25C (pp. 10-10 to 10-11).
- Zhong, Y. et al. RegionCLIP: Region-based Language-Image Pretraining. CVPR 2022, pp. 16793-16803.
