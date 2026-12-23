# One model, two inputs: a multimodal CLIP that checks a student UAV's pitch stability from a drawing and a parts list

*Every number comes from a saved result file; `report/make_tables.py` rebuilds the tables.*

Repository: <https://github.com/moized/uav-stability-assistant>

**Abstract.** Student teams that build small unmanned aircraft (UAVs) must ask one question again after every change: is the
aircraft still stable in pitch? Today's tools answer only after the whole geometry and every mass are typed in. Our
assistant works from what a team already has: a drawing from above and a parts list in text. Its core is one multimodal model, the
image tower and the text tower of CLIP, trained together. The image tower measures the aircraft in the drawing. The text tower finds
out what every number in the list means. CLIP's similarity connects each mass with its part in the drawing. Physics then computes the
static margin, the usual measure of stability, in % of the wing's mean chord.

On synthetic aircraft whose shapes lie beyond everything used in training, the typical (median) error is 3.2 %. If CLIP
reads only the drawing and simple rules read the list, it is 6.1 %; with a U-Net in CLIP's place, 5.7 %; and for CLIP used end to end, 12 % or
more. If the list or the drawing is missing completely, the same model is worse than a constant guess, so it needs both inputs. Together they also reveal a wrong wingspan in the list. With real
aircraft the picture is mixed. We drew five student aircraft from their published sizes: ten of their teams' eleven parts lists get an answer,
typically 4.4 points from the team's own value. But most technical drawings of real aircraft are refused. The system also works in the other direction: it draws a balanced UAV
from a sentence, corrects a drawing, and changes the aircraft when told to.

## 1. Problem, intended use, and measurable success criteria

**Problem.** A small fixed-wing UAV is statically stable in pitch only if its centre of gravity (CG) lies ahead of its neutral point (NP). The
distance between the two, divided by the wing's mean aerodynamic chord (MAC), is the static margin: SM = (x_NP - x_CG) / MAC, with
positions measured from the nose (Drela, MIT 16.01 Lab 8 notes, 2006, pp. 1-2). A margin that is too large is also undesirable
(pp. 2-3). Every new battery or camera moves the CG (US Federal Aviation Administration, *Pilot's Handbook of Aeronautical Knowledge*,
FAA-H-8083-25C, pp. 10-10 to 10-11), so the check has to be repeated. The student teams whose design reports we use make it with XFLR5,
Tornado, SURFACES or DATCOM. These tools need a geometry and masses typed in by hand.

**Use.** A team gives the assistant a drawing from above and a parts list: the masses, and how far the battery, the motor and the other
equipment sit from the nose. The assistant answers four questions:

- Is the aircraft stable, and what is its static margin?
- Where may the CG lie, and where should the battery go for a margin of 10 %?
- Do the drawing and the list contradict each other?
- If it cannot answer: what is missing?

It checks one thing only, static stability in pitch. It is a help in design, not a clearance to fly.

**Words used in this report.**

| Word | What it means here |
|---|---|
| Static margin | How far the CG lies ahead of the NP, in % of the mean chord (% MAC). Above zero: stable |
| Error | How far our margin is from the true one, in % MAC. With a 25 cm chord, 2 % is 5 mm |
| Median error | Half of the answers are better than this, half are worse. Lower is better |
| Familiar shapes | Test aircraft from the same range of shapes as in training, but other aircraft |
| Unseen shapes | Test aircraft with more slender and more swept wings, and larger tails, than any in training |
| Run | One training from start to end. We train three times (three seeds) and report the mean |
| CLIP + rules | A method we compare with: CLIP reads the drawing, simple rules read the list |
| Constant guess | Always the typical margin of the training aircraft. Error: 11.6 familiar, 13.4 unseen |
| Aspect ratio | Wingspan squared, divided by wing area: high for a long slender wing |

**Success criteria.** (1) The error of the static margin; (2) how often the answer "stable or not" is right; (3) how often the true margin
is good after the battery advice; (4) contradictions found, and false alarms; (5) time and memory per answer.

## 2. Closest alternatives and justified novelty statement

| Alternative | What it does | Where it falls short here |
|---|---|---|
| XFLR5, AVL (Drela and Youngren) | Stability from typed-in geometry and masses | Every size and mass is typed by hand |
| Surrogates on geometry parameters (Karali et al., AIAA SciTech 2020; *Mechanics & Industry* 27 (2026) 29; Lukyanov et al., *Drones* 8 (2024) 388) | Predict aerodynamic or stability quantities from numbers | No drawing, no list; a network we trained in this way degrades on unseen shapes (Section 6) |
| Design generation and datasets (AGENT, arXiv:2504.08981; AircraftVerse, arXiv:2306.05562; AirfRANS, arXiv:2212.07564) | Generate, score or collect designs | Do not check a given drawing and list |
| Segmentation networks (U-Net, Ronneberger et al., MICCAI 2015) and dense prediction from CLIP (DenseCLIP, Rao et al., CVPR 2022; CLIPSeg, Lüddecke and Ecker, CVPR 2022) | Label the pixels of an image | The drawing only: no measurement, no masses, no stability. Compared in Section 6, with our physics added |
| CLIP's embedding with a prediction head (Radford et al., ICML 2021) | The usual way to use CLIP for a new task | No measurement, no physics. Compared in Section 6 |
| Text-region matching (RegionCLIP, Zhong et al., CVPR 2022; GLIP, Li et al., CVPR 2022) | Find the region of a photograph that a phrase names | No numbers, no measurement, no physics; we use the idea for one step |
| General multimodal chat assistants | Accept both inputs in one prompt | Not evaluated: an external service, and no verified solver behind the number |
| Predicting NP or margin from an image | None found in our search of 10 December | We do not claim that none exists |
| **This project** | One trained model reads both; physics computes | Trained on synthetic drawings; refuses most real technical ones |

**Novelty statement.**

1. *What is missing today.* Tools compute stability well, but only from typed numbers. A team that has a drawing and a parts list cannot use
   them quickly.
2. *What is new here.* One trained model reads the drawing and the list together, and physics makes the last step. CLIP, segmentation,
   the matching of text with image regions, and the vortex-lattice method are not ours. Their combination for this task, and its
   evaluation, are. In training, the error of the final margin goes back into both towers; on its own this brought no gain (Section 6.1).
3. *Why it must be multimodal.* The NP comes from the shape, which only the drawing shows. The CG comes from the masses, which only the list
   gives, and from the places of the parts, which need both. The scale, the wingspan, is only in the list.
4. *What we claim.* Two claims, each written down before its first result.

**Claim 1: how to use CLIP.** Let CLIP measure the aircraft and let physics compute the margin. On unseen synthetic shapes this gives a median
error at least 30 % lower than CLIP used end to end, that is, CLIP that predicts the margin directly.

**Claim 2: one model for both inputs.** CLIP trained on drawings and lists together does this task better than CLIP that reads only the drawing while
simple rules read the list ("CLIP + rules"). We fixed the exam beforehand: train on wings with an aspect ratio up to 10, and test on wings of 10 to 12. The model passes if (a) its error is
lower in every run, and at least 10 % lower on average (at most 3.33 % MAC); (b) it finds at least 90 % of wrong wingspans with at most
2 % false alarms; (c) reading the list itself costs at most 0.1 points of error. Only a design that passes is scored on the test data, once.

**Not tested.** Lateral and dynamic stability; the pitching moment of the fuselage and of camber; flying wings, canards, V-tails
and twin booms; photographs of aircraft; 3D flow computations and flexible structures.

## 3. Modalities, data, access conditions, and ethical considerations

**The two inputs.** The *drawing* is an image of 256 x 256 pixels, seen from above, clean or hand-drawn in style. It shows the shape, but not
the scale. The *parts list* is text: the wingspan, the masses of wing, tail, fin and fuselage, and the mass and place of each piece of
equipment. The model learns from many wordings in English and Turkish, with different part names, units and orders (`iha/partslist.py`). The
test lists use one English template.

**Synthetic data.** We found no open dataset with drawings, parts lists and checked stability values, so we made one. A generator with a fixed
seed invents an aircraft, draws it and writes its list. A vortex-lattice method (VLM), a standard way to compute the lift of wings, gives the
true neutral point (AeroSandbox; Sharpe, MIT master's thesis, 2021). Each aircraft appears twice, with two different loadings.

| Part of the data | Records | Shapes |
|---|---|---|
| Training | 2800 | Span 1.2-3.0 m, aspect ratio 5-12, sweep 0-10 degrees, low tails and T-tails |
| Validation | 600 | The same ranges, other aircraft |
| Test, familiar shapes | 600 | The same ranges, other aircraft |
| Test, unseen shapes | 600 | Beyond these ranges: aspect ratio 12-15, sweep 10-20 degrees, larger tails |
| Contradictions | 900 | Lists with a mistake that does not fit the drawing |

**One rule for training.** Nothing that resembles the unseen shapes may enter it. We do make more training material, but only from the same
aircraft: 85 % of the training drawings are drawn anew, with new pen strokes, line and paper, and the lists are reworded at every step.

**Are the labels right?** For a wing alone the VLM agrees with theory within 0.35-1.69 % MAC, for wing and tail within 0.6 % of the classical
formula, and finer panels change it by only 0.04 %. A second solver, AVL, differs by 1.9 % MAC in the median over all 2300 shapes
(`results/aero_verification.json`).

**Which margin is good?** Student reports ask for 5-25 % (Cornell 2025-26, PDF p. 18), 5-20 % (2022-23, p. 27), 10-20 % (2023-24, p. 24) or 5-15 %
(2021-22, p. 21; IJSRED glider paper, 2026, p. 7). We use the widest band, 5-25 %, and aim at 10 %, which lies in all of them.

**Access.** We start from OpenAI's public CLIP ViT-B/32, loaded through open_clip from the Hugging Face Hub (the `openai/CLIP` code is under the
MIT licence; no separate terms are stated for the weights). Our trained model is in the repository, so the assistant downloads nothing. The
real aircraft come from design reports of AIAA Design/Build/Fly (DBF) teams and one glider paper. We use them only for evaluation, and the
repository holds our extracted numbers with page references, not the reports or drawings.

**Ethics and safety.** A wrong "stable" can cost an aircraft or hurt someone. So the assistant names its assumptions, refuses drawings it does not
trust, and says that it is no clearance to fly. No personal data is involved.

## 4. Architecture, learning method, and implementation decisions

The model (`iha/multimodal.py`) has both towers of CLIP ViT-B/32 (Radford et al., ICML 2021). An answer takes five steps (Figure 1).

1. **See (image tower).** The image tower marks which pixels belong to the fuselage, the wing, the horizontal tail and the fin. CLIP looks at
   the drawing in squares of 32 pixels. That is too coarse here: on a thin wing a single pixel is already 5-6 % of the mean chord. So a small
   added network sharpens the edges, and the sizes are measured from the pixels' probabilities instead of by counting whole pixels
   (`iha/soft_measure.py`). On perfect masks this measurement costs an error of 0.29 on familiar and 0.54 on unseen shapes; counting whole pixels
   costs 1.05 and 1.98. A drawing can be measured once, or four times slightly shifted and then averaged; training aircraft that were held
   out decided which (4, 1 and 4 times in the three runs).
2. **Read (text tower).** The text tower decides what every number in the list means, for example "mass of the wing" or "place of the battery". The
   digits themselves are copied from the text; the model never writes a number. CLIP's text tower takes at most 77 tokens, and 98 % of our
   lists are longer. So a list is read in pieces, and one added attention layer lets every number see the words around it.
3. **Match (CLIP's similarity).** CLIP was made to compare images with texts. We use this to connect each mass with its part: "wing 862 g" matches
   the region of the drawing that is the wing. So the drawing gives the place of the wing, the tail, the fin and the fuselage. The equipment takes its
   place from the list.
4. **Check (both inputs together).** Of two wings with the same shape, the heavier one is usually larger. So the masses and the drawn proportions together
   imply a wingspan. If the list says something very different, the assistant warns; if the list says nothing, it offers its estimate. The limit
   for a warning allows 1 % false alarms on held-out training aircraft.
5. **Compute (physics).** The masses and their places give the CG, the VLM gives the NP of the measured shape, and the two give the margin. One thing
   cannot be seen from above: how high the tail sits. The assistant assumes a typical height, or the typical height of the type if the list says
   "T-tail" or "low tail".

![The assistant's model](figures/two_tower.png)

*Figure 1. The assistant's model. Solid arrows: from the two inputs to the answer. Dashed: the training signal. Bottom: median
static-margin errors with the whole model and with one input withheld (means of three runs).*

**Training.** First each tower learns its own task: the image tower to mark the parts (at most 25 epochs, `iha/clip_dense.py`), the text tower what
numbers mean (300 steps of 16 lists). Then both are trained together for 9 epochs. The loss adds the errors of the parts, the sizes, the meanings and the
wingspan estimate, and the error of the static margin itself. For the last one a classical formula, which can be differentiated, stands in for the VLM; a test
confirms that this signal reaches both towers. The last 8 blocks of the image tower, the last 4 of the
text tower and all added parts are trained; the measurement and the physics are not. We keep the epoch with the smallest margin error on 10 % of the training aircraft, held out. At the end the two small heads for the
wingspan and the tail's height are fitted once more on the finished model's own readings. A run takes about 76 minutes on 4 CPU cores.

**In use.** Before the model sees a drawing, ordinary image processing prepares it: a wide or tall sheet is placed on a square one, and a phone's photo of a
drawing on paper is laid flat and reduced to its lines (`iha/photo.py`). Two safeguards surround the model:

- A *quality gate* refuses drawings that look unreliable: noise, scattered parts, a lopsided shape, no tail behind the wing. Its limits come from clean
  validation drawings.
- A rule-based *second reader* reads the list too, and the assistant reports where the two disagree. If the rules find a place for every number,
  their reading is used, and the answer says so (added after the tests, see Section 6).

With the drawing alone the assistant says where to balance the aircraft. With the sizes typed in as text it needs no drawing.

**The other direction: drawing from words.** The same text tower, now frozen, reads a request such as "wing 400 g, battery 500 g, long slender wing,
margin 10 %". A second network, the *drawer* (`iha/draw/`), turns it into an aircraft. The drawer does not paint pixels. It produces 18 numbers: 12 for the
shape, the wingspan, the type of the tail, and the places of battery, motor, avionics and camera. It was trained with conditional flow matching (Lipman et al.,
ICLR 2023), a relative of diffusion models: it starts from random numbers and moves them step by step towards an aircraft that fits the request.
Classifier-free guidance (Ho and Salimans, 2022; strength 2, chosen on validation lists) makes it follow the request more closely.

It makes 48 drafts. Physics removes those that do not look like an aircraft or whose sizes do not suit the written masses, puts the battery where the wanted
margin needs it, and keeps the most typical draft. A very heavy tail in the request (more than 0.45 of the wing's mass) does not make the drawn tail larger; the
answer calls it heavy. At the end the assistant reads the finished drawing as it would read a student's. The drawer has 15.8 M parameters. It was trained in 38
minutes on a CPU, with 23,300 new aircraft from the familiar ranges and 68,969 requests in English and Turkish. The assistant's own model did not change.

## 5. Experimental protocol, baselines, and controls

**What we compare with.** Each method answers one question. The first four get the same two inputs as our model, a drawing and a list. But only our model
reads both itself; for the others simple rules read the list. The rules make no mistakes here, because the test lists follow one template.

| Question | Method |
|---|---|
| Is it enough if CLIP reads only the drawing? | **CLIP + rules**: our image tower after its own first task (like DenseCLIP), counting whole pixels; the same physics |
| Is a small network enough? | **U-Net + rules**: a U-Net (0.28 M parameters) reads the drawing; the same physics |
| Is no learning enough? | **Classical image processing + rules**, and the textbook wing-tail formula |
| Is the usual way to use CLIP enough? | **CLIP end to end**, frozen or fine-tuned: a small network predicts the margin from CLIP's image embedding and 21 numbers of the text, without physics |
| Is one input enough? | **Only the drawing** (CLIP with ridge regression) or **only the list** (boosted trees); no physics |

**The same aircraft for all.** All methods answer the same test records, and every answer is saved. Unless stated otherwise, a number is the mean of the three
runs' medians. Brackets give 95 % intervals from a bootstrap over whole aircraft. Tests of the finished assistant use the model of the first run (seed 0).

**No leaks** (`iha/eval_leakage.py`). No shape, drawing or text appears in two parts of the data. Every unseen shape lies beyond the largest aspect ratio, sweep and
tail volume in training. The training code stops if an aircraft is on both sides.

**Choices were made on an exam, not on the test data** (`iha/exam.py`). The exam uses only training aircraft: train on aspect ratios up to 10, test on
aspect ratios from 10 to 12. This imitates the step to unseen shapes. We wrote down two candidates beforehand: train on the dataset's own drawings, or draw 85 % of them anew. The second was
better (2.00 against 2.26 in the first run), passed claim 2 in three runs, was then trained on all training aircraft, and was scored once on the test data.
Thresholds were set on held-out training aircraft; the gate and the U-Net's design used validation data.

**Controls.** Shuffled labels, a constant answer, another aircraft's list, one input taken away, and the true shape as the best possible case.

**A second, fresh test.** The test data had been used during development. One finding there, chords read too wide on unseen shapes, was a reason for the
finer measurement, and the rule for the type of the tail was written after the final test. So we generated 300 familiar and 300 unseen aircraft with a new
seed, by a rule written before they existed, and scored the finished models on them once (`iha/eval_fresh.py`). They share the generator with the training data,
not the aircraft.

## 6. Results, resource measurements, and failure analysis

Each part below asks one question, answers it in bold, and then shows the numbers. Unless stated otherwise, a number is the median error of the static
margin in % MAC: lower is better.

### 6.1 Is one model for both inputs worth it? (claim 2)

**Yes. Its error is 2.04, against 3.70 for "CLIP + rules".** Both get a drawing and a list. The difference is who reads the list: our model reads both
inputs itself; in "CLIP + rules" CLIP reads the drawing and simple rules read the list. This is the exam of Section 5: the models were trained on wings with an aspect
ratio up to 10 and tested on 840 records of aircraft with longer, more slender wings (10 to 12), which they had never seen. The first two rows answer the question. The other rows
change one thing in our model, to show what each part is worth.

| Exam: trained on shorter wings, tested on longer ones | Error in the three runs | Mean |
|---|---|---|
| **Our model: drawing and list, trained together** | 2.00 / 1.90 / 2.22 | 2.04 |
| CLIP + rules (the one to beat) | 3.58 / 3.55 / 3.98 | 3.70 |
| Our model, trained without the margin's error | 1.85 / 1.87 / 2.16 | 1.96 |
| Our model, measuring each drawing only once | 2.06 / 1.98 / 2.22 | 2.08 |
| ... only once, and without the network that sharpens the edges | 4.00 / 4.91 / 6.89 | 5.27 |
| ... only once, and counting whole pixels | 4.24 / 3.66 / 4.06 | 3.99 |
| ... only once, and without both | 6.18 / 4.70 / 8.59 | 6.49 |

- *Claim 2 holds.* The error is lower in every run, 45 % on average. All wrong wingspans are found, with 1.5 % false alarms. Every list is read exactly.
- *Where the gain comes from: the image side.* Without the network that sharpens the edges, and with whole pixels, the error triples. Drawing the
  training aircraft anew also helped (Section 5). These parts were taken out of the finished model without training it again, which can make them look more
  important than they are.
- *What did not help.* In training, the error of the margin is sent back into both towers. This signal links the two, but it brought no gain: 2.04 with it,
  1.96 without it, a difference within chance in every run. The design had been fixed before we measured this.

### 6.2 Is it better than existing methods? (claim 1)

**Yes, on familiar and on unseen shapes.** This is the final test, scored once; ± is the spread of the three runs. The last column is the second, fresh test.

| Method | Familiar shapes | Unseen shapes | "Stable?" right, familiar / unseen (%) | Fresh aircraft, familiar / unseen |
|---|---|---|---|---|
| **Our model: drawing and list** | 1.91 ± 0.11 | 3.18 ± 0.13 | 94.7 / 93.7 | 1.85 / 3.27 |
| CLIP + rules, same physics | 3.54 ± 0.35 | 6.11 ± 1.60 | 91.7 / 89.5 | 3.57 / 6.17 |
| U-Net + rules, same physics | 2.76 ± 0.04 | 5.66 ± 0.41 | 93.4 / 91.3 | 2.76 / 5.50 |
| Classical image processing + rules (reads 94 / 93 %) | 4.66 | 7.22 | 87.9 / 87.2 | - |
| CLIP end to end, fine-tuned | 4.49 ± 0.19 | 12.2 ± 1.3 | 89.6 / 75.8 | - |
| CLIP end to end, frozen | 8.10 ± 0.20 | 13.1 ± 1.5 | 82.2 / 70.9 | - |
| Only the drawing, no list (CLIP, regression) | 12.0 | 13.1 | 66.5 / 79.0 | - |
| Only the list, no drawing (boosted trees) | 12.0 | 19.9 | 66.2 / 48.7 | - |
| Trained on shuffled labels (blind control) | 12.8 ± 0.7 | 15.1 ± 0.2 | 60.5 / 67.2 | - |
| Always "stable" | - | - | 65.2 / 79.7 | - |

- *Against other readers of the drawing.* On unseen shapes our error is 39-58 % lower than that of CLIP + rules, and 41-46 % lower than that of
  U-Net + rules, depending on the run. The 95 % intervals leave at least 27 and 33 %. The fresh aircraft confirm it: 42-53 % and 38-43 % lower.
- *Claim 1 holds.* The error is 70-79 % lower than that of CLIP end to end (at least 66 % by the 95 % intervals; the claim asked for 30 %). It also holds when
  the U-Net reads the drawing, which was the claim's first test: 49.0 % lower [40.7, 56.7], and 64.3 and 55.0 % in the other two runs. Judged by AVL, a solver that no
  method used, it is 54.8 % lower [48.0, 61.5].
- *Why physics helps.* It works on new shapes as well as on old ones. Given the true shape, the VLM's error is 0.2 on familiar and 0.4 on unseen aircraft. A
  network that learned the same step has 1.5 and 3.1.
- *Simple methods.* With one input alone, the answer "stable or not" is hardly better than always saying "stable", or worse. Classical image processing is the best method without
  learning, but it cannot read every drawing.

### 6.3 Does it need both inputs?

**Yes. If the list or the drawing is missing completely, the same model is worse than a constant guess.** This is not the case of "CLIP + rules" above. There
the list was given, and rules read it; here nobody knows the masses. We took the finished model and gave it less. A typical value
stands in for what is missing:

| What the model gets | Familiar shapes | Unseen shapes | "Stable?" right, unseen shapes |
|---|---|---|---|
| **Drawing and list** | 1.91 ± 0.11 | 3.18 ± 0.13 | 93.7 % |
| Only the drawing, no list | 22.9 ± 0.1 | 44.2 ± 0.3 | 72.2 % |
| Only the list, no drawing | 20.2 | 30.3 | 43.0 % |
| The drawing and another aircraft's list | 26.2 | 41.6 ± 0.8 | 58.3 % |
| Nothing (constant guess) | 11.6 | 13.4 | 79.7 % |
| Drawing and list, but no wingspan in the list | 3.37 ± 0.09 | 6.81 ± 0.22 | 84.1 % |
| Drawing and list, and the list names the type of the tail | 1.31 ± 0.11 | 2.94 ± 0.03 | 94.3 % |

- *Why both.* The drawing has no masses, so the CG is unknown. The list has no shape, so the NP is unknown.
- *A missing wingspan is no disaster.* The model estimates it from the masses and the drawn proportions. The error grows to 3.4 and 6.8, still far below
  one input alone.
- *One word helps.* A drawing from above does not show how high the tail sits. If the list names the type of the tail, the error falls from 1.91 to 1.31 on familiar
  shapes and from 3.18 to 2.94 on unseen ones. This rule was added after the final test; on the fresh aircraft the errors fall from 1.85 and 3.27 to 1.33 and 2.80.

**The two inputs also check each other.** We put a mistake into 300 lists per test set, so that they no longer fit their drawing:

| Lists with a mistake | Our model, familiar shapes | Our model, unseen shapes | A simple rule (wing loading), familiar shapes |
|---|---|---|---|
| Wrong wingspan (0.6 or 1.6 times the true one) found | 100.0 % | 100.0 % | 61.4 % |
| Battery outside the fuselage found | 100.0 % | 100.0 % | 100.0 % |
| False alarms on correct lists | 0.2 % | 1.6 % | 1.0 % |
| Error of the margin if the wrong wingspan is believed | 32.2 | 71.9 | - |
| Error of the margin with the estimated wingspan instead | 3.4 | 6.3 | - |

Neither input can show a wrong wingspan alone. The assistant does not change the list silently: it names both wingspans, gives the margin for each, and asks.

### 6.4 What happens with other words, photos, and damaged or real drawings?

**Parts lists in other words: the model misreads many of them, but the assistant notices.** The rules are the second reader of Section 4.

| Parts lists (number) | Our model: values right / whole lists right | Rules: values right / whole lists right |
|---|---|---|
| The template of the test data (300) | 100.0 % / 100.0 % | 100.0 % / 100.0 % |
| Part names never used in training, English and Turkish (300) | 78.6 % / 12.3 % | 54.3 % / 2.7 % |
| Everything in one sentence, with commas (300) | 73.9 % / 0.0 % | 100.0 % / 100.0 % |
| Free texts, English and Turkish (32) | 95.0 % / 84.4 % | 100.0 % / 100.0 % |

- *Unknown part names* are the weak point ("hull", "powerplant", "taşıyıcı kanat"). In 263 of these 300 lists the model misreads at least one value. The assistant asks
  for a missing value in 223 of them, warns that the second reader disagrees in 35, and corrects 3; only 2 would pass unnoticed.
- *One long sentence* is misread every time, because no training list looks like that. The rules find a place for every number there. Whenever they do, they were right
  (429 of 429 validation lists), so the assistant uses their reading and answers all 300 lists correctly.

**Damaged drawings: noise, blur and rotation cost little, hidden parts cost a lot.** "No answer" means that the gate refuses the drawing or that it cannot be
measured; the error counts every drawing.

| Test drawings | Clean | Low resolution (96 px) | Turned by 15 degrees | Blurred (2 px) | Noise (sigma 25) | Salt and pepper (5 %) | 15 % hidden |
|---|---|---|---|---|---|---|---|
| Error | 1.8 | 2.0 | 3.5 | 2.4 | 1.9 | 2.6 | 53.8 |
| No answer | 0.3 % | 2.3 % | 22.0 % | 2.3 % | 2.0 % | 8.7 % | 93.0 % |

- *Visible damage.* The error stays between 1.9 and 3.5. It is 4.1-9.0 for CLIP + rules and 7.1-25.9 for U-Net + rules.
- *Hidden parts.* With a white box over 15 % of the image the error is 54, against 13 for the other two. In use, 93 % of these drawings get no answer, but 1.3 % get one
  that is more than 20 % MAC off, without a warning.

**Photos of drawings on paper: 96 of 100 get an answer, with an error of 2.0.** We had no real photos. We drew 100 test aircraft on a simulated sheet and
photographed it with a simulated phone: slanted, on a table, with shadows (`iha/eval_photo.py`). For unseen shapes it is 92 of 100, with an error of 3.2. Without the photo step
only 4 and 0 were answered.

**Technical drawings of real aircraft: most are refused.** We tried nine drawings from design reports. Those marked with * played no part in the design of our generator.

| Real drawing | Error of the chord | Error of the neutral point, % MAC | Quality gate |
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

The model reads six of the nine well (chord within 15 %); CLIP + rules reads three, U-Net + rules two. The gate passes only two of them. It
refuses all three that are misread, but also four good ones. With a technical drawing, a team has to type in a few sizes.

### 6.5 Is the battery advice right, and what does an answer cost?

**In the test the advice was always good: with the battery at the advised place, the true margin of all 600 records lies between 5.5 and 20.3 %.**

| The assistant on the test data | Value |
|---|---|
| True margin inside the 5-25 % band after the battery advice | 100.0 % [100.0, 100.0] |
| Distance from the wanted 10 %, median / 90th percentile | 1.8 / 5.2 % MAC |
| "Does the battery fit in the fuselage?" answered right | 99.8 % |
| Clean validation drawings refused by the quality gate | 1.0 % |
| Time per answer on a CPU, P50 / P95 | 529 / 686 ms |
| Peak memory of the whole assistant | 1949 MiB |
| Model parameters (weights file) | 154.1 M (294 MiB) |

- *How sure is this?* With no failure among 300 aircraft, the true rate of failures could still be about 1 %. In 530 of the 600 cases the battery also fits inside the
  fuselage at that place.
- *Tokens.* A list has 101 text tokens (median), and one look at the drawing 50 visual tokens. Nothing is retried, and no external service is called.
- *The cost of a lower error.* With the U-Net in the model's place the assistant needs 380 ms and 396 MiB. CLIP end to end needs 36 ms and 1.6 GiB, the classical method
  13 ms and 0.3 GiB.

### 6.6 Where does the remaining error come from?

**On familiar shapes from the height of the tail, on unseen shapes from the wing.** We replaced one reading at a time by the truth and looked at how far the error
falls:

| One thing replaced by the truth | Familiar shapes | Unseen shapes |
|---|---|---|
| Nothing (the assistant's answer) | 1.91 | 3.18 |
| The type of the tail, named in the list | 1.31 | 2.94 |
| The height of the tail | 1.09 | 2.89 |
| The wing | 1.48 | 1.50 |
| The horizontal tail | 1.74 | 3.08 |
| The whole shape seen from above | 1.16 | 0.87 |

- *Familiar shapes.* The assumed height fits neither kind of tail: the error is 1.38 with low tails and 2.89 with T-tails.
- *Unseen shapes.* Their wings are slender, so one pixel is a larger share of the chord. With the true wing the error would fall from 3.18 to 1.50.
- *Large errors.* One unseen aircraft in ten is off by more than 8.0 % MAC (familiar: 5.2). The answer "stable or not" is wrong for 6.3 % of them (familiar: 5.3 %).

![Two failures of the assistant's model](figures/two_tower_failures.png)

*Figure 2. Two failures, chosen by rules written before the final test. A: an unseen shape. Its wing is so slender that the mean chord is only 16 pixels long. The front
edge is read 2.2 pixels too far forward, and this moves the NP by 10 % MAC. B: a familiar shape with a wrong "stable?" answer. The drawing is read right, but the
true tail sits 4 times higher than the assumed one.*

### 6.7 Does it agree with real student teams?

**Mostly. Ten of eleven parts lists get an answer, typically 4.4 points from the team's own margin, and all ten are rightly called stable.** We checked three
steps, one after the other.

*Step 1: is our physics right?* We computed the neutral point of eight aircraft from their published sizes and compared it with the team's value (in % MAC, from the
front of the mean chord):

| Aircraft (team, year) | Team's tool | Team's value | Ours (VLM) | Ours (AVL) |
|---|---|---|---|---|
| VIPER (Embry-Riddle, 2024-25) | SURFACES / DATCOM | 43.4 / 42.8 | 43.8 | 39.1 |
| AirHERCULES (FAMU-FSU, 2010-11) | Tornado (no fuselage) | 51 | 51.3 | 44.4 |
| Duck Force One (Cornell, 2025-26) | XFLR5 | 40.7 / 41.0 / 45.6 (M1 / M2 / M3) | 41.1 | 35.8 |
| Prototype 1 (UC San Diego, 2016-17) | XFLR5 | 39.8 | 40.7 | 28.8 |
| XE-23 (Cornell, 2022-23) | XFLR5 | 52.8 | 55.7 | 47.9 |
| Tritonado (UC San Diego, 2017-18) | XFLR5 | 54.3 | 47.4 | 41.2 |
| IJSRED glider (2026 paper) | XFLR5 (no fuselage) | 59.3 | 51.2 | 46.9 |
| Ursa Major (Cornell, 2023-24) | XFLR5 (no fuselage) | 57.8 | 49.3 (53.1 with the table's tail arm) | 48.8 |

Four of the eight agree within 1 % MAC, and one lies 2.9 behind the team's value. Three lie 6.8-8.6 ahead of it, and the reports do not say enough to explain why.

*Step 2: is the CG right?* If the list gives the place of every part, our CG lies within 0.04-0.72 % MAC of the team's own table. If the places of the structure are missing,
it can be far off for an aircraft with a short pod and a thin tail boom (up to 46 % MAC), because the assistant puts the fuselage's mass at 45 % of its length.

*Step 3: does the whole assistant work?* The teams' drawings may not be redistributed. So we drew five aircraft ourselves from their published sizes and gave the
assistant the teams' own weight tables, eleven lists in all. This tests real shapes and real lists, not real drawings. Static margins in % MAC, first run:

| Real aircraft (missions) | Team's margin | Our physics, published sizes | The assistant | The same, "low tail" in the list | Wingspan check |
|---|---|---|---|---|---|
| VIPER (M2) | 17.8-18.4 | 18.5 | refused by the gate | refused by the gate | - |
| Duck Force One (M1 / M2) | 21.8 / 20.0 | 22.6 / 22.5 | 25.4 | 23.5 | false alarm (178 cm) |
| Cornell 2021-22 (M1 / M2) | - | 55.0 / 51.9 | 54.2 / 51.1 | 52.6 / 49.4 | agrees |
| UNSW BRICK (M1 / M2 / M3) | 17.4 / 22.4 / 17.0 | 18.9 / 24.1 / 18.5 | 21.8 / 26.9 / 21.4 | 19.2 / 24.3 / 18.8 | false alarm (310 cm) |
| UCLA Bell-Air (M1 / M2 / M3) | 15.0 | 19.4 / 12.6 / 18.9 | 22.2 / 15.7 / 21.8 | 21.4 / 14.9 / 21.0 | false alarm (263 cm) |

- *Margins.* The assistant lies 0.8-3.0 points from our physics and, in the median, 4.4 points from the team; 1.9 if the list says "low tail". The largest difference is
  Bell-Air's (7.2). Its report gives no place for 22 % of the mass.
- *Unknown names.* In each list the model misses one or two parts whose names it does not know, such as "winglets" or "tail boom". At first the assistant
  therefore answered only five lists. The exact second reader, which fills these gaps, was added after that. With the models of the other two runs, nine and eight lists get an answer, 5.8 and
  4.5 points from the team.
- *False alarms.* For three of four aircraft the assistant doubts a wingspan that is right, because real structures are heavier for their size than our generated ones. On a real aircraft
  this warning is only a question.

### 6.8 Can it draw and correct an aircraft?

**Yes, as long as the aircraft is of the kind it knows.** This part was added after everything above, and the two claims do not rest on it. In the nearest work we found,
AGENT, a language model writes UAV designs as text; nothing balances them.

- *Correcting a drawing.* In 69 of the 600 test records, moving the battery alone cannot give a margin of 10 %. Then the assistant also slides the wing, as
  little as possible (6 cm in the median). With these changes all 69 true aircraft come into the 5-25 % band. Before, 7 were in it; with the battery alone it would be 23.
- *Changing an aircraft by talking,* for example "cut the battery by 80 g" or "marj da %12 olsun". We tried 100 messages in sentence patterns never used before: 95 were carried out right, and
  nothing else changed. All five errors were the verb "cut", read as an increase. The assistant now asks when the direction is unclear.
- *A wish about the shape,* for example "give it a T-tail". All wishes are fulfilled if the wording was met in training, and 55 % if it was not;
  then something else changes too in 19 % of the cases.

![Drawn and corrected aircraft](figures/drawn.png)

*Figure 3. A-C: drawn from the sentences below them. C is a failure: the drawer knows only aircraft with tails. D-F: a drawing whose battery has no place for a margin
of 10 %, the smallest change, and the result. The model gives only the outline from above.*

*Drawing from a sentence.* We used the masses of 300 test lists as requests, each with "margin 10 %". A drawing is right if physics confirms the margin (10 ± 1 %), the battery is
inside the fuselage, and every part has a usual size for its mass. The overlap says how much of the true aircraft's shape is met when the whole list is given.

| Where the drafts come from | Right, best of 48 drafts | Right, first draft | Overlap with the true aircraft, familiar shapes | Overlap, unseen shapes |
|---|---|---|---|---|
| **The drawer** | 99.3 % | 95.7 % | 61 % | 54 % |
| The most similar training aircraft | 100.0 % | 82.7 % | 56 % | 48 % |
| Random training aircraft | 58.3 % | 5.7 % | 51 % | 39 % |
| The drawer, given another request | 11.0 % | 5.3 % | 41 % | 37 % |

- *Is the network needed?* For masses alone, no: looking up the most similar training aircraft does as well after physics has chosen. When the request says more, the drawer is better (61
  against 56 % overlap).
- *Words about the shape,* such as "long slender wing", are followed by every draft if the wording was met in training, and by 66 % of the drafts if it was not. By chance it would be 40 %.
- *Five real aircraft,* drawn from their teams' lists, overlap with the published shapes by 44-70 % (mean 55 %). Here the look-up is slightly better (mean 60 %).
- *A late rule.* The rule about heavy tails (Section 4) was added after a first scoring, because a request of our own gave a tail as large as the wing. The table is the
  second scoring; in the first, the drawer's row was 100.0, 95.7, 61 and 54 %.

### 6.9 Demonstration

`python -m iha.studio` opens the assistant as a page in the browser. A drawing, a photo of a drawing, or a sentence goes in, and the aircraft that comes out can be changed by talking about
it. `python -m iha.demo` runs twelve prepared scenes in 15-30 s, and `python -m iha.draw.demo` five scenes of drawing. Captioned recordings are in `examples/`.

- *A typical case.* For the test aircraft of Figure 4 the assistant finds a margin of -5 % (true: -7.9 %): unstable. With the battery at the place it advises, the true margin is 7.0 %.
- *What each input does.* With the drawing alone, the assistant can only say where to balance the aircraft. A wingspan written as 173 cm instead of 288 cm is noticed, because the
  masses and the drawing together imply about 272 cm.
- *A failure.* If the nose is hidden, the answer is -77 %. The assistant says that no sensible aircraft has such a margin, but it does not refuse the drawing.
- *A real aircraft.* For BRICK, chosen by a rule as the middle one of three, it finds 22 %, and 19 % with "low tail" in the list. The team's own value is 17.4 %.

![The assistant's answer for the example aircraft](figures/demo/scene1.png)

*Figure 4. The answer for the example aircraft (scene 1). Left: the shape as read, with the CG (circle) and the NP (triangle). Right, enlarged: the allowed range of the
CG, the CG now, the NP, and the advised move of the battery.*

## 7. Limitations and conclusions supported by the evidence

**Limitations.**

- *Synthetic evidence.* One generator made all training data and nearly all test data, the fresh aircraft and the phone photos included. The labels come from the same solver that the
  assistant uses. AVL confirms the order of the methods, not their accuracy in flight.
- *Real drawings.* Nine are few. Three of them are misread badly, and seven are refused.
- *Hidden parts.* If a part of the aircraft is covered, the reading fails, and the gate does not always notice.
- *The warning about the wingspan* was wrong for three of four real aircraft, because our generated structures are too light for their size.
- *Lists.* We tested generated texts, 32 texts written by us and a second AI, and eleven real weight tables that we typed in our form, but no real team's own wording.
- *Drawing from words.* The drawer knows one kind of aircraft, a wing with a tail behind it, and it follows only about half of the wordings it has never met. Asked for a flying wing, it draws
  an ordinary aircraft; a list of key words, added last, makes it say so. Nobody has built one of its designs.
- *Physics.* Only wings and tails are computed. The masses of the structure sit at fixed places unless the list says otherwise.

**Conclusions supported by the evidence.**

1. *One model for both inputs does this task best on our data.* The error is 3.2 on unseen and 1.9 on familiar shapes. For CLIP + rules it is 6.1 and 3.5, for U-Net + rules 5.7 and 2.8, for
   classical image processing 7.2 and 4.7. The model passed the exam written before its first result, and fresh aircraft confirmed it.
2. *Both inputs are needed.* The drawing gives the shape, the list the masses and the scale. Take one away completely, and the answer is worse than a constant guess. Together they also find a wrong wingspan and
   estimate a missing one.
3. *CLIP should read, and physics should compute.* CLIP that predicts the margin directly has an error of 12.2 or more on unseen shapes.
4. *The gain comes from reading the drawing more finely:* sharper edges, measurement below one pixel, and redrawn training aircraft. Sending the margin's error back into both towers did not help.
5. *The other direction works for the kind of aircraft it knows.* The text tower understands the request, a small network draws, and physics makes the balance right.
6. *In use* the assistant is a first check for drawings like ours. For technical drawings of real aircraft, the sizes have to be typed in.

**Future work.** Test it with sketches and lists from other teams; train on labelled real drawings; notice hidden parts; let the list say how the aircraft is built, so that the warning
about the wingspan compares like with like.

## AI-use statement

- **Claude** (Anthropic, through Claude Code), the main AI tool of this project, wrote most of the code, generated the data, ran the experiments, checked the
  references against their publishers' pages, and drafted most of this report and the README. It designed, trained and measured the two-tower model and the drawer.
- **The student** chose the problem and made the design and scope decisions, among them fine-tuning CLIP, the exam of Section 5, and
  training one model on both inputs with nothing resembling the unseen shapes in its training data; asked for the other direction, a UAV drawn from masses and words; predicted the outcome of key
  experiments before seeing it; and reviewed the results.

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
