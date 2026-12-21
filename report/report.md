# Can CLIP help check a student UAV's pitch stability? CLIP as the drawing reader of a multimodal, physics-based assistant

*Experimental results come from saved files of the repository, named next to them in Sections 3-6 and Appendix A;
the abstract and Sections 1 and 7 summarise them. Published aircraft values and design conventions are attributed
to their sources. The numeric result tables are rebuilt from the result files by `report/make_tables.py`.*

Repository: [the public repository's URL with its pinned tag, written in when the PDF is built]

**Abstract.** Student teams that build small unmanned aerial vehicles (UAVs) check pitch stability with tools
that need the whole geometry and every mass typed in by hand. We asked how CLIP, a pretrained vision-language
encoder, can be used to make this check from what a team has: a top-view drawing and a parts list in text. The
assistant returns the static margin (how far the centre of gravity lies ahead of the neutral point, in % of the mean
aerodynamic chord, MAC), whether it lies in a 5-25 % band, and where to put the battery. We used CLIP's image encoder
in three ways under one evaluation harness: end to end, its embedding joined with the text's numbers in a network
that predicts the margin (encoder frozen or fine-tuned); as a reader that regresses the planform (the outline of
wing, tail and fuselage seen from above) for a vortex-lattice method (VLM) that computes the neutral point; and as a
dense reader that decodes CLIP's patch features into a segmentation mask from which the planform is measured. A small
U-Net segmenter without CLIP is the reference reader. On 600 synthetic records of shapes beyond the training ranges,
the median error is 13.1 % MAC end to end (frozen; 12.2 fine-tuned), 16.2 with the regression reader and 6.1 with
the dense reader, against 5.7 with the U-Net (means of three seeds). Our main claim, fixed before the first
comparison, tested the design choice with the U-Net as the reader: reading an explicit planform for the physics
lowered the end-to-end error on unseen shapes by 49-64 %. With the dense CLIP reader, added after the experiment
freeze, the reduction is 34-66 %, and the claim's criterion is met in two of three seeds. The assistant now reads drawings with that dense CLIP reader, behind a
reading-quality gate recalibrated on its outputs. On familiar shapes, following its battery advice puts 97.5 % of
the test aircraft in the band (98.2 % with the U-Net); it reads noisy, blurred and low-resolution drawings better
than the U-Net, and rotated ones worse. On real technical drawings no reader we tried is reliable: the dense reader
reads three of nine within 15 % of the MAC, and its gate refuses six but lets two misread drawings through. For real
aircraft the supported route is to type the planform numbers: from those and the parts lists the assistant came within
0.1-2.5 points of two real teams' margins, and within 0.2-7.2 points for three more aircraft from their stated centre
of gravity. CLIP's text encoder is not used: the parts list is read
by rules, because the physics needs its numbers exactly.

## 1. Problem, intended use, and measurable success criteria

**Problem.** A small fixed-wing UAV is statically stable in pitch only if its centre of gravity (CG) lies ahead
of its neutral point (NP). The static margin SM = (x_NP - x_CG) / MAC, with x_NP and x_CG measured aft of the nose
and MAC the mean aerodynamic chord, measures by how much (Drela, MIT 16.01 Lab 8 notes, 2006, pp. 1-2); a margin that is too large is also
undesirable (pp. 2-3). Margins and errors are given in % of MAC (% MAC). We use 5-25 % as the target band, the widest target stated in the design reports we use,
and 10 % as the ideal point (sources in Section 3). Adding or moving a part (a larger battery, a camera) moves the CG (US Federal Aviation Administration, FAA, *Pilot's Handbook
of Aeronautical Knowledge*, FAA-H-8083-25C, pp. 10-10 - 10-11), and an aircraft that was stable can become
unstable. The teams whose design reports we use check this with a dedicated aerodynamic analysis tool (Section 6:
XFLR5, Tornado, SURFACES or DATCOM). These tools work from an explicit aircraft model, the geometry and the masses
or the CG typed in, rather than from a drawing and a parts list.

**Intended user and the information they have.** A student team that has a top-view drawing of its aircraft and a
parts list (masses; payload positions measured from the nose), but no aerodynamic model of it. The drawing route is
demonstrated on synthetic drawings; on the real technical drawings we tested, the supported route is to type a few
planform numbers instead (Section 6).

**What the system returns.** It gives the CG, the NP, the static margin, stable or not, inside the 5-25 % band or not, the allowed CG
range for that band with its ideal point (10 % margin), the battery position that gives a 10 % margin and whether
that position is inside the fuselage, conflicts between the text and the drawing, and an explicit refusal when the
text lacks the scale or a part's position.

**How the assistant was built.** This is an application project built around CLIP (Radford et al., 2021), the
vision-language model the student's research project for this course examined: the goal is an assistant whose
answer a team can act on, and the question is how CLIP's pretrained image features are best put to work for it. One
design predicts the margin directly, fusing the drawing and the text inside one network (end to end); the other first
recovers an explicit planform from the drawing and combines it with the text's masses in a physics model. Both were
built and compared under one harness, on familiar and on unseen synthetic shapes (Section 6), and our main claim (I2,
Section 2) tests this choice. The planform can be read by CLIP or by a small U-Net trained from scratch: CLIP readers
that regress the planform numbers failed on unseen shapes, and a reader that decodes CLIP's patch features into a
mask, built after the experiment freeze, came close to the U-Net (Appendix A). The assistant reads drawings with this
dense CLIP reader. The U-Net, slightly more accurate on our synthetic tests, is kept as the reference reader without
CLIP and reads the drawing when the CLIP reader's weights are not available.

**Where it sits in the design loop.** The assistant automates one check: longitudinal static stability. The CG
location strongly affects stability (FAA, *Pilot's Handbook of Aeronautical Knowledge*, p. 5-8), and moving a load
moves the CG (pp. 10-10 - 10-11), so the check has to be repeated whenever a part is added or moved. Moving the
battery leaves the total weight unchanged and moves the CG. Lift, thrust, trim and structure are outside the
scope.

**Success criteria.** (1) static-margin error, % MAC; (2) accuracy of the "stable?" decision; (3) share of
aircraft whose true margin lands in the 5-25 % band after following the battery advice; (4) time per query of
each path, the hybrid's with the physics solver (median and 95th percentile, P50/P95); (5) conflict detection and false-alarm rates.
They answer different questions: (1) measures numerical accuracy, (2) the decision a team acts on, and (3) whether
the advice achieves its purpose; whether the advised battery position fits inside the fuselage is reported with
(3). The band is a design convention taken from the teams' reports, not a certification of flight safety.

## 2. Closest alternatives and justified novelty statement

| Alternative | What it does | Where it falls short here |
|---|---|---|
| XFLR5, AVL (Drela and Youngren) | Vortex-lattice stability analysis from a typed-in geometry and mass model | Needs the full geometry and every mass entered by hand, and expertise to use |
| Parameter-based surrogates (deep-learning aerodynamic surrogate for UAVs from geometry parameters, Karali et al., AIAA SciTech 2020; static-stability derivatives of tailless BWB mini-UAVs, *Mechanics & Industry* 27 (2026) 29, doi:10.1051/meca/2026024; neural-network conceptual design with a static-margin step, Lukyanov et al., *Drones* 8 (2024) 388) | Predict aerodynamic or stability quantities from numeric geometry parameters | Need the geometry as numbers; no drawing, no masses from text; in our decomposition an MLP surrogate trained on our 1400 synthetic geometries degrades on unseen shapes (1.4-1.5 to 3.1-5.6 % MAC on the true planform) |
| Language-model design generation (AGENT, Samplawski et al., arXiv 2504.08981, 2025; trained on AircraftVerse) | Generate and score UAV designs written as JSON design trees | Do not read a drawing or check the static stability of a given aircraft |
| Design datasets with simulation (AircraftVerse, arXiv 2306.05562; AirfRANS, arXiv 2212.07564) | Many designs with physics results | Datasets, not an assistant; no drawing-plus-masses task |
| Dense prediction from CLIP's features (DenseCLIP, Rao et al., CVPR 2022, pp. 18082-18091; CLIPSeg, Lüddecke and Ecker, CVPR 2022, pp. 7086-7096) | Adapt a pretrained CLIP encoder to label pixels (segmentation) | Perception only: no planform measurement, no masses from text, no stability analysis; our dense CLIP reader (Appendix A) follows this idea |
| General multimodal chat assistants (vision-language models) | Accept a drawing and a parts list in one prompt and answer in text | Not evaluated here: the project uses no external service, and a hosted model's answers can change between versions; nothing ties its number to a verified solver |
| Predicting NP or static margin from an image | None found in our search of 10 December (the surrogate, design and vision-language work above); we do not claim that none exists | - |

**Novelty statement.**
1. *Unresolved problem:* existing tools compute stability well but need the geometry and masses as typed
   numbers; a team holding only a drawing and a parts list cannot use them quickly.
2. *What we develop:* an assistant that takes the drawing and a short text and returns the static margin, a
   battery position and input-conflict warnings. CLIP's image encoder, fine-tuned to decode the drawing into a class
   mask, reads the planform (trained and tested on synthetic drawings; a reading-quality gate refuses drawings it
   cannot read, and the planform can then be typed in), and a physics solver computes the neutral point (hybrid
   path). Under the same harness we compare it with CLIP used end to end (a learned model predicts the margin from
   the frozen or fine-tuned CLIP encoder and the text numbers), with CLIP readers that regress the planform numbers,
   and with a U-Net reader without CLIP. We do not claim to introduce segmentation, CLIP, dense prediction from CLIP's
   features or the vortex-lattice method: the contribution is their combination for this task, with the text's
   masses and scale, and its evaluation.
3. *Why multimodal:* the NP depends on the planform (image), the CG on the masses and their positions (text),
   and the scale comes only from the text. Neither modality alone determines stability (Section 6).
4. *Experiment that tests it:* paired comparison of all methods on the same hand-drawn-style test split (the
   classical method on the 93-94 % of drawings it can read), a synthetic out-of-distribution split for the main claim, ablations, blind controls, conflicting and corrupted inputs.

**Falsifiable main claim (I2).** On the synthetic out-of-distribution test split (shapes beyond the training
ranges), the hybrid path's median static-margin
error (% MAC) is at least 30 % lower than the end-to-end model's. The threshold was fixed before the first
comparison of the two paths was run; the readers tried later (Appendix A) are reported separately. Secondary questions: (I1) the hybrid system beats the best unimodal baseline in "stable?" accuracy by at
least 10 points on the hand-drawn test split; (I3) in whole-query time on a CPU (P50), the end-to-end model is at
least 10x faster than the hybrid with the vortex-lattice method (VLM), but its error is at least 1.5x larger. I1 follows almost from the structure of the problem (without the image the NP is
unknown, without the text the CG and the scale are unknown), so it is a precondition rather than the question.
The open multimodal design question is I2: should the two modalities be fused inside one neural network, or
through an explicit intermediate representation (measured geometry) and a physics model? I2 asks which of the
two generalises better to unseen shapes. It compares the two systems as built (a U-Net reading the planform for the
physics, against CLIP and an MLP), so it tests the design choice, not the fusion step alone. It was written when the
U-Net was our only accurate planform reader; the dense CLIP reader came later and is compared on the same records
(Section 6). Section 6 examines the two designs with component comparisons, and shows that the result also depends
on how the image is turned into a planform.

**Scope boundary (not tested).** Lateral and dynamic stability; the pitching moment of the fuselage and of wing
camber (2D planform, lifting surfaces only); configurations other than conventional and T-tails (flying wings,
canards, V-tails, twin booms); photographs; 3D CFD and flexible structures.

## 3. Modalities, data, access conditions, and ethical considerations

- **Image:** a 256 x 256 top view, clean drawing or hand-drawn style (rotation up to 6 degrees, wobbly lines,
  paper noise). It carries the planform: wing, horizontal tail, fin, fuselage, their sizes and positions.
- **Text:** a fixed English template with the wingspan (the scale), the masses of the structural parts (their
  positions come from the drawing) and each payload part's mass and distance from the nose. Training and the
  method comparison use this template; at deployment a rule-based reader (`iha/freetext.py`) also accepts ordinary
  English or Turkish sentences, structural parts' own positions, a stated centre of gravity, or a typed planform.
- **Why synthetic data.** We found no open dataset that pairs drawings, mass lists and verified stability values. A seeded
  generator (`python -m iha.dataset`) samples aircraft (span 1.2-3.0 m, aspect ratio 5-12, sweep 0-10 degrees,
  conventional and T-tails), draws them, places the payload, writes the text and labels each aircraft with the VLM
  (AeroSandbox; Sharpe, MIT master's thesis, 2021). Dataset v1 (seed 1): 2000 geometries x 2 payload layouts; splits by geometry: train 2800,
  validation 600, test 600; an out-of-distribution split of 600 (aspect ratio 12-15, sweep 10-20 degrees, tail
  volume 0.75-0.95); 900 conflicting variants (`results/dataset_v1_summary.json`).
- **Label verification** (`results/aero_verification.json`): wing-alone NP within 0.35-1.69 % MAC of the quarter
  chord; wing-tail NP within 0.0-0.6 % MAC of the classical formula with downwash; panel convergence to 0.04 %
  MAC; moment-transfer identity to 5e-5; second method AVL: median |difference| 1.9 % MAC over the 2300 geometries (4600 records;
  `results/dataset_v1_summary.json`).
- **Target band.** The design reports we use state their target margins: 5-25 % (Cornell 2025-26, PDF p. 18,
  citing Raymer's *Aircraft Design: A Conceptual Approach*; we did not check Raymer's text), 5-20 % (Cornell
  2022-23, p. 27, citing Lambie, *Designing and Building Composite R/C Model Aircraft*, 1987), 10-20 % (Cornell
  2023-24, p. 24) and 5-15 % (Cornell 2021-22, p. 21; IJSRED glider paper, 2026, p. 7). A flight-mechanics course
  text gives the lower bound: "adequate static stability is achieved if the static margin is at least 5 %"
  (W. G. Dettmer, EG-296 lecture notes, Swansea University, PDF p. 109). We take the widest stated range, 5-25 %,
  as the band; the 10 % ideal point lies inside every stated range.
- **Pretrained model.** CLIP ViT-B/32 is OpenAI's public release (the `openai/CLIP` repository's code is under the MIT
  licence; it states no separate terms for the weights), loaded through open_clip from the Hugging Face Hub for the
  end-to-end models. The assistant's dense CLIP reader, fine-tuned from it on our synthetic drawings, is distributed
  in the repository and holds the whole image tower, so the assistant runs without downloading CLIP.
- **Training vs deployment.** The synthetic true geometry and physics labels are used for training and evaluation,
  never as inputs to the drawing-based predictor; at deployment only the drawing and the text exist (the text-only
  route accepts a typed planform explicitly).
- **Real external test** (results in Section 6): aircraft from published AIAA Design/Build/Fly (DBF) design reports
  and one glider paper; geometry, masses and reported stability values were extracted by hand with page references
  (`iha/real_examples.py`). Used for evaluation only; the repository holds our extracted numbers and the links, not
  the reports or the drawings. No personal data is involved.
- **Safety.** Longitudinal static stability is only one condition for safe flight, so the assistant is a
  pre-analysis aid, not a substitute for full aerodynamic, structural and flight validation.

## 4. Architecture, learning method, and implementation decisions

- **The assistant's planform reader: dense CLIP** (`iha/clip_dense.py`, `iha/assistant.py`). The image encoder of
  CLIP ViT-B/32 (Radford et al., ICML 2021) with a decoder: the patch tokens after blocks 3, 6, 9 and 12 are projected
  to 48 channels each and upsampled (pixel shuffle to 112 px, then bilinear to 256 px) into five classes
  (background, fuselage, wing, horizontal tail, fin), the idea of DenseCLIP and CLIPSeg (Section 2). The last 8 of
  the 12 transformer blocks and the decoder are trained with class-weighted cross-entropy and a Dice loss on the
  training drawings, with early stopping on 10 % of the training geometries held out (the final test's seed-0 model:
  best epoch 16, 34 minutes on the CPU; `results/clip_dense_final_v1/summary_sketch_seed0.json`). The weights (353 MB)
  are in the repository in four parts that the assistant joins on first use (`iha/weights.py`). The design and its
  selection on held-out training geometries are in Appendix A.
- **Reference reader without CLIP: U-Net** (`iha/segment.py`). A U-Net (Ronneberger et al., MICCAI 2015; base width
  12, 256 px) segments the same five classes (10 epochs, validation part IoU 0.915; `results/seg_v3/train_log.json`,
  weights pinned in `results/seg_v3/unet.pt`). It is the reader of the main claim I2 and of most system-level
  results below, and the assistant's reader when the CLIP weights are absent.
- **Hybrid path** (`iha/segment.py`, `iha/baselines.py`, `iha/assistant.py`). Either reader's class mask goes
  through the same measurement: trapezoids fitted to the wing and tail masks, scaled by the wingspan, give the
  planform; the NP comes from the VLM or from the classical wing-tail formula. The tail height is not visible from
  above: the VLM uses the training median (0.157 x tail arm), which moves the NP by a median 1.05 % MAC on the true
  geometries of the validation split (`results/sensitivity_v1/tail_height.json`). The CG combines the text
  masses with the perceived structural positions.
- **End-to-end path** (`iha/end2end.py`). Frozen CLIP ViT-B/32 (Radford et al., ICML 2021) image embedding (512-d; 50 visual tokens) joined
  with 21 numbers parsed from the text, fed to an MLP (two hidden layers) that predicts the static margin.
  Regularisation (width, dropout, weight decay, optional PCA of the embedding; 16 configurations) is chosen on
  10 % of the training geometries held out; neither the validation nor the test split is used for this selection. CLIP is loaded with
  the QuickGELU activation its OpenAI weights were trained with (an earlier version of our code used the standard
  GELU by mistake; every CLIP result in this report was rerun with the correct activation).
- **Fine-tuned end-to-end path** (`iha/clip_finetune.py`). The same model, with the last four
  transformer blocks of the image encoder trained together with the MLP (28.9 M trainable parameters; learning rate
  1e-5 for the encoder and 1e-3 for the head; random rotations up to 5 degrees, shifts up to 3 % and scalings of
  0.9-1.05 of the drawing). Training stops when the error on the held-out 10 % of the training geometries has not
  improved for 5 epochs (at most 30). On this machine's CPU (no GPU) one seed took 28-45 minutes of training (`results/clip_ft_v2/`).
- **Classical reference** (`iha/classical.py`, no learning). The drawing's silhouette (threshold, closing, hole
  filling, largest connected piece) is deskewed along its principal axis; the wing and the tail are the rows much
  wider than the fuselage in the front and the rear part, each fitted with a trapezoid; the text's wingspan gives the
  scale and the classical wing-tail formula with downwash the neutral point. It cannot read every drawing (its
  coverage is given in Section 6).
- **Inputs**: drawing and text, drawing only, or text only with the planform typed in; the text may
  be the generated template or ordinary English or Turkish sentences (`iha/freetext.py`, rule-based; Section 6).
- **Picture of the answer**: the assistant can also draw the planform it used, nose up, with the CG,
  the NP, the allowed CG range for the 5-25 % band and the battery advice (`--plot`); a misread planform is then
  visible at a glance (the U-Net's demonstration, scene 5: `python -m iha.demo --reader unet`).
- **What learns:** the planform reader in the hybrid path (the last 8 blocks of CLIP's image encoder and the
  decoder; or the U-Net); the MLP in the end-to-end path, and in the fine-tuned variant also the last four encoder
  blocks. The physics and the text parser are fixed.
- **Where the modalities meet.** In the hybrid path, at two explicit points: the text's wingspan turns the
  drawing's pixels into centimetres, and the CG combines the text's masses and payload positions with the
  structural positions read from the drawing; the margin then compares that CG with the NP of the scaled planform.
  In the end-to-end path, at the input of the MLP: the image embedding and the 21 text numbers are joined into one
  vector, and the network has to learn how they interact. In neither path does the text pass through CLIP's text
  encoder: the parts list holds numbers (grams, centimetres) that the physics needs exactly, so a rule-based parser
  reads them.
- **Choice of planform reader.** The project's subject is CLIP, so after the experiment freeze the student made the
  dense CLIP reader the assistant's reader. On our synthetic tests it is slightly less accurate than the U-Net (6.1
  against 5.7 % MAC on unseen shapes and 3.5 against 2.8 on familiar ones, means of three seeds), far larger (88 M
  parameters against 0.28 M) and 11 % slower per query (Section 6). CLIP readers that regress the planform numbers from CLIP's pooled
  embedding read too coarsely for the physics, above all on unseen shapes (Appendix A).

![The two paths compared under one evaluation harness](figures/architecture.png)

*Figure 1. The two paths in the configuration of the main claim I2 (`python report/make_figures.py`, which reads
every number in the figure from the result files). Top: the hybrid path reads the planform with the U-Net, refuses
drawings it cannot read and asks for the planform as text instead, scales the planform by the text's wingspan, and
computes the neutral point with the VLM and the CG from the text's masses. The assistant now has the dense CLIP
reader in the U-Net's place (box 1), with its own gate; every step after it is the same. Bottom: the end-to-end
model joins the CLIP image embedding with 21 numbers from the text and predicts the margin with an MLP. The errors in
the two labels at the top right of each path are seed 0.*

## 5. Experimental protocol, baselines, and controls

All methods run under one harness (`iha/baselines.py`) on the same records, with per-item predictions saved:
text-only (gradient boosting), image-only (CLIP + ridge), the end-to-end model and two ablations (without image,
without text), classical image processing + formula (no learning), hybrid U-Net + formula, hybrid U-Net + VLM,
oracle geometry + VLM (upper bound), and a shuffled-label blind control. 95 % confidence intervals come from 2000
bootstrap resamples of whole geometries (5000 for the paired reductions of the main claim and of the dense CLIP
reader): the two records of a geometry share one drawing, so they are not
independent (cluster bootstrap). Three training seeds (0, 1, 2) retrain the U-Net, the end-to-end model and the
boosted trees; the tables report seed 0, and the spread over seeds follows the main claim
(`results/seeds_v2/seed_spread.json`). The fine-tuned end-to-end model is trained with the same three seeds, each
compared with the U-Net and the frozen model of its seed (`results/clip_ft_v2/`). The simple references are the
base rate of the "stable?" answer (always "stable") and the classical method, which uses both modalities without
learning; the unimodal models show what one modality alone can do.

**Leakage controls** (`iha/eval_leakage.py`, `results/leakage_v1/leakage.json`). The splits are made by
geometry, and on all 5500 records no geometry, no drawing (file or pixel content, in each of the three styles) and
no text appears in two splits. Test geometries are not near copies of training ones: their distance to the nearest
training geometry (median 1.30 training standard deviations, minimum 0.73, over 13 planform numbers) matches the
distance between training geometries (median 1.30, minimum 0.77). Every out-of-distribution geometry lies beyond
the training maxima of all three numbers that split shifts, as the generator sampled them: aspect ratio (at least
12.00 against at most 11.99), leading-edge sweep (at least 10.03 against at most 10.00 degrees) and tail volume (at
least 0.7503 against at most 0.7497). Model weights, the assumed tail height and the wing-loading range of
the conflict check are fitted on the training split only, and the learned models' hyperparameters and stopping points
are chosen on held-out training geometries. The U-Net's design and the gate's thresholds also used the validation
split, as follows. The validation drawings set the gate's thresholds and the U-Net's design: after the first U-Net's
validation errors, its input size went from 128 to 256 pixels and its training from 6 to 10 epochs, and its masks
are upsampled and deskewed (`results/perception_v1`-`v3`); each run trains a fixed number of epochs and keeps the
last. The gate's three scores were chosen after the robustness check on corrupted test drawings (six corruptions,
Section 6), where Gaussian noise broke the U-Net; two other noise levels and salt-and-pepper noise were scored only
after its design. The technical drawing style was designed after looking at six real drawings and is judged on
three others held out from that design (Section 6). One setting changed after a test result existed: the
fine-tuned end-to-end model's epoch cap went from 12 to 30 because its best held-out epoch was the last one, but
the 12-epoch run had already computed its errors (seed 0: 4.59 on the test split and 10.53 out of distribution,
`results/clip_ft_v1/`; the 30-epoch run reported here: 4.51 and 10.99). Against the 12-epoch model the hybrid's
median error out of distribution is still 41.9 % lower. The main-claim threshold was fixed before any result, the free-text reader's test texts were frozen before the reader was written, and CLIP's
pre-training could not include our drawings, which were generated for this project. If a method was changed after
its first result (the CLIP reader, Appendix A), each variant was chosen on held-out training geometries (the validation split is not
read), never on the test splits; Appendix A separates the selection runs, the measurements made after a selection,
and the readers tried after the experiment freeze.

**After the experiment freeze.** The experiments were frozen on 18 December. The student then allowed one exception:
CLIP planform readers suggested by an external AI adviser (AI-use statement). For each candidate the selection and
stopping rules were written down before its results. Selection used only the range-held-out split of the training
geometries (Appendix A); only the selected dense CLIP reader went on to the main synthetic test and
out-of-distribution splits, once. Earlier readers had already been measured on those splits, so this is not an
independent confirmation on unseen evaluation data: the main claim I2 is the primary evaluation, and the later
reader comparisons are exploratory.

**The assistant with the dense CLIP reader** (`iha/eval_clip_path.py`, `results/clip_path_v1/`). When the student
made the dense CLIP reader the assistant's reader (20 December), the items measured for the U-Net path but not yet for
this reader were measured with the final test's seed-0 weights, as a description: nothing was retrained, selected or
tuned, and the rules were written before the results. Its reading-quality gate was recalibrated with the U-Net's rule
on its own class maps of the clean validation drawings (both styles; no test drawing read). The corruption test, the
battery advice, the conflict rules and the time and memory per query then followed the U-Net path's protocols on the
same test records.

**Minimum defensible evaluation package** (the six evaluation items the course lecture specified; where each is
answered):

| # | Item | Where and how |
|---|---|---|
| 1 | Falsifiable claim + scope boundary | Section 2: claim I2 with its 30 % threshold fixed before any result; named baseline (the end-to-end CLIP model, frozen and fine-tuned); what was not tested |
| 2 | Strong cheap baseline + blind control | Sections 5-6: text-only, image-only, classical image processing without learning, a fine-tuned encoder; shuffled-label control; on real drawings, text and dimension lines removed before reading; all under one harness |
| 3 | Paired results + uncertainty | Section 6: every method on the same records with per-item predictions; 95 % cluster-bootstrap intervals over geometries; three training seeds |
| 4 | Stage-wise error decomposition | Section 6: perception (MAC, NP), CG and decision flips; oracle geometry; perception x last-step table; real aircraft stage by stage (physics, CG, perception) |
| 5 | Full resource accounting | Section 6, Resources: P50/P95 per query, memory per path, 50 visual tokens and no text tokens, no retries, no external service, CPU only |
| 6 | One-command reproducibility | README: one command per result, and the main claim's sequence (Quick start, then `python -m iha.eval_claim`); pinned U-Net weights (`results/seg_v3/unet.pt`; seeds 1 and 2 and the technical-style U-Net in `results/seg_v3_seed1/`, `seg_v3_seed2/`, `seg_tech_v1/`), library versions (`requirements.txt`), seeds and configurations inside every result file, the text parsers in `iha/text.py` (template) and `iha/freetext.py` (free text), per-item predictions in `results/*/predictions_*.csv`. CLIP's weights are the public OpenAI ViT-B/32 release; the assistant's dense CLIP reader (seed 0) is stored in four parts with its SHA-256 checked on joining (`iha/weights.py`); the end-to-end MLP is retrained by the harness, and the fine-tuned encoders and the other seeds of the dense reader are not stored (one command per seed rebuilds them) |

## 6. Results, resource measurements, and failure analysis

Unless stated otherwise, static-margin errors are absolute differences between predicted and reference margins,
in % MAC, and biases are signed. Brackets give 95 % bootstrap confidence intervals; ± gives the standard deviation
over training seeds, and three-seed values of a median error are means of the per-seed medians. Results use the
hand-drawn style and seed 0 unless three seeds are given. The full tables are in `report/tables.md`; `python report/make_tables.py --check
report/report.md` rebuilds the numeric tables of this report from the result files and confirms that they match.

**Test split, 600 records** (`results/baselines_v3/summary_test_sketch.json`; fine-tuned row from
`results/clip_ft_v2/summary_sketch_seed0.json`). Base rate of stable aircraft 65.2 %.

| Method | SM error, mean | SM error, median | "Stable?" accuracy | Latency P50 |
|---|---|---|---|---|
| Shuffled control | 15.7 | 13.2 | 57.5 % | - |
| Text only | 13.8 | 12.0 | 66.2 % | - |
| Image only | 14.3 | 12.0 | 66.5 % | 70 ms |
| End-to-end (image + text) | 9.5 [8.8, 10.3] | 8.0 | 81.7 % [78.3, 84.8] | 70 ms |
| End-to-end, fine-tuned encoder | 5.3 | 4.5 | 89.8 % | - |
| Classical + formula (coverage 93.7 %) | 6.2 | 4.7 | 87.9 % | 15 ms |
| Hybrid U-Net + formula | 3.5 [3.2, 3.8] | 2.9 | 92.0 % [89.7, 94.2] | 50 ms |
| Hybrid U-Net + VLM | 3.7 [3.4, 4.0] | 2.8 | 92.0 % [89.7, 94.2] | 229 ms |
| Oracle geometry + VLM | 0.3 | 0.2 | 99.5 % | 178 ms |

- **Each modality alone stays near the base rate** (66 %); combined, the end-to-end model reaches 81.7 %, and the
  ablations of the same model drop back to 66.8 % (no image) and 63.5 % (no text).
- **The hybrid path keeps about a third of the frozen end-to-end model's error** (median 2.8 vs 8.0 % MAC; 65.1 % lower
  [59.2, 69.8]; `results/baselines_v3/claim_I2.json`). Secondary question I1 holds on this split (92.0 % vs the best unimodal 66.8 %). The speed part of
  I3 depends on what is timed: for the prediction step in the harness the end-to-end model is about 3x faster than
  the hybrid with the VLM and no faster than the hybrid with the formula; for a whole query (Resources below) it is
  10.5x faster than the full assistant (36 against 380 ms, P50), which also runs the gate and the advice, while its
  median error is 2.9x larger on this split and 2.0x out of distribution. I3 therefore holds for a whole query, not
  for the prediction step alone. Harness timings vary with
  machine load: the hybrid with the VLM, whose code did not change, took 216 ms in version 2 (`results/baselines_v2/summary_test_sketch.json`) and 229 ms here.
- **Stage-wise decomposition** (`results/stages_v2/stages_predictions_test_sketch.json`, hybrid U-Net + VLM,
  median absolute errors): NP 4.2 % MAC with a forward bias of -3.6, CG 1.7, MAC 3.9 %; 8.0 % of the "stable?"
  answers flip. With the true planform the error falls to 0.2 % MAC, so under the synthetic assumptions most of the
  remaining error comes from reading the planform. On sketches
  the U-Net reads the MAC 3.9 % too long (median; it includes the pen stroke), which pulls the NP forward; on clean
  drawings the bias is absent (`results/perception_v3/perception_val_summary.json`: NP error 2.2 % MAC, bias 0.05).
- **Battery advice, checked on the true synthetic aircraft** (`results/system_v2/system_test_sketch_unet_vlm.json`;
  the reading-quality gate is not applied here, so every drawing is answered):
  after moving the battery where the assistant says, the true margin is inside 5-25 % for 98.2 % of the test
  aircraft [96.5, 99.5] (39.0 % were inside before); with the narrower targets other teams state, 94.8 % land
  inside 5-20 % and 70.3 % inside 5-15 % (before: 31.2 % and 20.7 %; `results/system_v2/band_shares.json`);
  median distance to the 10 % target 2.7 % MAC (P90 8.6); no
  aircraft is left unstable, 11 end slightly below 5 % (`results/system_v2/system_test_sketch_unet_vlm.csv`). With the
  battery also required to fit inside the fuselage, 521 of the 600 (86.8 %) end inside the band (the same file,
  `in_band_after` and `fits_true`). The "fits in the fuselage" answer agrees with the truth in
  99.7 %. The ideal CG point the assistant states is off by a median 4.3 % MAC (about 1 cm on a typical 25 cm
  chord). Assistant latency P50 349 ms.

**Resources** (rubric item 5; `results/resources_v1/resources_sketch.json`; each path in its own process, 30 test
drawings; a 4-core x86-64 Linux machine without a GPU, Python 3.13, PyTorch 2.15 CPU build, 4 threads). Python with the libraries takes 333 MiB. The hybrid assistant with the U-Net (0.28 M
parameters in a 1.1 MiB file, the gate, the VLM and the advice) peaks at 396 MiB and answers a query in 380 ms
(P50; P95 426 ms). The end-to-end path loads CLIP ViT-B/32 (151 M parameters; the 88 M of the image tower are
used, the text tower is loaded but not used; an image becomes 50 visual tokens), peaks at 1634 MiB while loading
and keeps 1081 MiB resident; it answers in 36 ms (P50; P95 46 ms); the fine-tuned variant has the same
architecture and was not timed separately. The classical path peaks at 337 MiB and answers
in 13 ms. The text is parsed into 21 numbers by a template parser, so there are no text tokens; nothing calls an
external service and nothing is retried. The latency column of the table above times the prediction step inside
the evaluation harness; these times are for a whole query. The dense CLIP reader, the assistant's reader, is measured
the same way below ("The assistant with the dense CLIP reader").

**Main claim I2 holds** (out-of-distribution split, 600 records: aspect ratio 12-15, sweep 10-20 degrees, tail
volume 0.75-0.95; `results/baselines_v3/summary_ood_sketch.json`, `results/baselines_v3/claim_I2.json`, paired
bootstrap with 5000 resamples over geometries; fine-tuned row from `results/clip_ft_v2/summary_sketch_seed0.json`).

| Method | SM error, median | "Stable?" accuracy |
|---|---|---|
| Base rate (always "stable") | - | 79.7 % |
| Text only | 19.9 | 48.7 % |
| Image only | 13.1 | 79.0 % |
| End-to-end | 12.0 | 72.8 % [68.8, 76.8] |
| End-to-end, fine-tuned encoder | 11.0 | 78.5 % |
| Hybrid U-Net + VLM | 6.1 | 90.8 % [88.2, 93.2] |
| Hybrid U-Net + formula | 4.9 | 92.3 % [90.2, 94.3] |
| Oracle geometry + VLM | 0.4 | 99.2 % |

- The hybrid path's median error is **49.0 % lower** than the end-to-end model's [40.7, 56.7], above the 30 %
  threshold fixed before any result (with the formula: 59.2 % [51.7, 66.1]).
- **Three seeds** (`results/seeds_v2/seed_spread.json`; the U-Net, the end-to-end model and the boosted trees
  retrained with seeds 1 and 2): the reduction is 49.0, 64.3 and 55.0 % (mean 56.1, standard deviation 7.7), and
  the lowest of the three lower confidence bounds is 40.7 %, so the claim holds for every seed; seed 0, reported
  above, is the least favourable. With the formula: 59.2-69.9 % (mean 64.8). On the test split: 65.1-66.8 %. Across
  seeds the median error moves by 0.8 % MAC for the hybrid (5.3-6.1) and by 2.9 for the end-to-end model
  (12.0-14.8). The classical reader and the oracle geometry have no seed and give identical errors in all three
  runs, which checks that the runs are comparable.
- **Against a fine-tuned encoder** (`results/clip_ft_v2/`, three seeds). Fine-tuning the last four
  encoder blocks nearly halves the end-to-end error on familiar shapes (median 4.49 ± 0.19 against 8.10 ± 0.20
  frozen; 44-46 % lower in every seed) but not on unseen ones (12.22 ± 1.26 against 13.07 ± 1.55; the relative reduction is
  +8.3, +18.1 and -9.1 % by seed, and two of the three confidence intervals include zero). Training ran 24, 16 and 25
  of at most 30 epochs and stopped because the held-out error had not improved for 5 epochs, so it was not cut
  short. The hybrid path's error
  is still 44.4, 56.4 and 58.8 % lower out of distribution (lowest lower bound 36.6 %) and 36.6-40.8 % lower on
  the test split: I2 also holds against this stronger end-to-end model. Its "stable?" accuracy out of
  distribution, 73.5-78.5 %, stays below the 79.7 % base rate.
- **With the dense CLIP reader in the U-Net's place** (after the experiment freeze;
  `results/clip_dense_final_v1/summary_sketch_seed*.json`, the same records and bootstrap). Against the frozen
  end-to-end model the reduction out of distribution is 33.7 % [24.1, 42.8], 65.5 % [60.4, 69.8] and 57.7 % [50.1,
  63.8] by seed, so the claim's criterion, a lower bound above 30 %, is met in two of the three seeds; against the
  fine-tuned model it is 27.6 % [18.9, 36.5], 57.9 % [52.8, 62.5] and 61.2 % [55.6, 66.5]. Reading an explicit
  planform for the physics also beats using CLIP end to end when CLIP itself reads the planform, though by a smaller
  and less certain margin in seed 0.
- The end-to-end model falls below the out-of-distribution base rate (72.8 % vs 79.7 %); the text-only model
  drops to 48.7 %, because larger tails move the NP aft and the text does not show the tail.
- Both paths degrade relative to the test split (median error x1.5 end-to-end, x2.2 hybrid). For the hybrid the
  loss is in perception (relative MAC error 3.9 % -> 12.1 %, NP error 4.2 -> 7.3 % MAC;
  `results/stages_v2/stages_predictions_test_sketch.json` and `..._ood_sketch.json`), not in the physics (oracle 0.4 % MAC). Keeping the
  physics preserved most, but not all, of the accuracy on unseen shapes.
- **Labels from an independent solver** (`results/avl_labels_v2/avl_labels_sketch.json`). The labels
  and the hybrid path both use the VLM, which could favour the hybrid. Scored instead against margins from the AVL
  neutral point of the true geometry (no method used AVL), the hybrid's error is still 54.8 % lower than the
  end-to-end model's on the out-of-distribution split [48.0, 61.5] (formula: 56.6 % [48.8, 63.6]); the claim holds.
  The two solvers differ by a median 1.5 % MAC on the test split and 3.3 % MAC out of distribution, always with
  the AVL neutral point further forward; 5.7 % and 9.7 % of the "stable?" labels flip between them. This
  measures how much a label depends on the choice of solver, not the physical error of either solver: against the
  AVL labels even the oracle (true geometry, VLM) is off by 1.6 and 3.6 % MAC.
  The hybrid's error against AVL is lower than against the VLM out of distribution (5.2 vs 6.1) only because its
  forward NP bias points the same way as the AVL offset, not because it is more accurate.

**Why does the hybrid path win?** (`results/mapping_v2/mapping_sketch.json`,
`results/learning_curve_v2/learning_curve_sketch.json`). Perception is held fixed (true planform, or the planform
the U-Net reads) and only the last step changes: VLM, analytic formula, an MLP that learns the neutral point from
dimensionless planform numbers (the CG formula is kept), or an MLP that learns the margin directly from the planform
and text numbers (no formula at all). Both MLPs use the end-to-end model's training procedure, see only numbers the
U-Net can also read (no tail height), are fitted on the true planforms of the training split, three seeds.
Median static-margin error, % MAC:

| Perception, split | VLM | Formula | Learned NP | Learned margin |
|---|---|---|---|---|
| True planform, test | 0.21 | 1.53 | 1.39 ± 0.12 | 1.52 ± 0.07 |
| True planform, out of distribution | 0.39 | 1.21 | 5.58 ± 0.48 | 3.11 ± 0.28 |
| U-Net planform, test | 2.80 | 2.93 | 4.71 ± 0.40 | 3.63 ± 0.32 |
| U-Net planform, out of distribution | 6.12 | 4.89 | 12.90 ± 0.31 | 8.19 ± 0.86 |

The CLIP end-to-end model reaches 8.03 (test) and 11.99 (out of distribution).
- With the true planform, a learned surrogate of the physics is as good as the formula on familiar shapes
  (1.39-1.52) but 8-14 times worse than the VLM on unseen ones (3.11-5.58 vs 0.39); the VLM itself degrades little (0.21 to 0.39).
- With the U-Net's planform, the out-of-distribution advantage has two parts. Reading an explicit planform helps:
  the learned margin on the U-Net planform reaches 8.19, against 11.99 for the CLIP end-to-end model. The physics
  step helps further: 6.12 with the VLM and 4.89 with the formula, against 8.19 (12.90 when only the neutral point
  is learned). On familiar shapes most of the gap to the CLIP model comes from perception (3.63 vs 8.03; the VLM
  adds 0.8). The perception backbones differ (U-Net vs frozen CLIP), so the system-level claim I2 compares two
  complete paths, and this decomposition shows what changes when one part is swapped and the others are held fixed.
- **CLIP as the planform reader** (Appendix A). To test whether CLIP, the student's first choice of model, could
  serve as the assistant's reader, CLIP's image encoder was also trained to read the planform the U-Net path measures, with the same physics after it. Regressing
  the planform numbers from CLIP's pooled embedding does not carry over to unseen shapes: 20.07 frozen, 16.16
  fine-tuned and 13.20 with twice the training aircraft, against 5.66 for the U-Net, although on familiar shapes the
  fine-tuned reader comes closer (4.11 and 3.17 against 2.76). Selecting the design on training geometries held
  out by aspect ratio, more aircraft and three fine-tuning techniques from the literature did not change this. After the
  experiment freeze (Section 5), a dense reader decoded CLIP's patch features into the U-Net's class mask instead, and
  the planform was measured from that mask as from the U-Net's. Its unseen-shape error is 6.11, 41-77 % below the
  pooled reader's in every seed; against the U-Net it is worse in one seed, and in the other two the paired confidence
  intervals of the relative reduction include zero. Measuring the planform from a mask carried over to unseen shapes, while regressing its numbers did not,
  in the configurations we tried. The dense reader's mean error stays above the U-Net's on both splits, it reads two
  of three held-out real drawings within 15 % of the MAC, and its result still needs confirmation on newly generated
  data (Appendix A).

The planform readers behind this conclusion (median static-margin error, % MAC, with the same physics after each;
every reader tried is in Appendix A):

| Planform reader, the same physics after it | Familiar shapes (test), 3 seeds | Unseen shapes, 3 seeds (by seed) |
|---|---|---|
| Frozen CLIP and an MLP | 8.09 ± 0.23 | 20.07 ± 1.70 (21.39 / 20.66 / 18.15) |
| CLIP, last 8 blocks fine-tuned (chosen) | 4.11 ± 0.53 | 16.16 ± 5.04 (13.44 / 21.98 / 13.07) |
| The same, twice the training aircraft | 3.17 ± 0.08 | 13.20 ± 5.10 (18.40 / 8.20 / 13.00) |
| Dense CLIP reader (the assistant's; after the experiment freeze) | 3.54 ± 0.35 | 6.11 ± 1.60 (7.96 / 5.12 / 5.24) |
| U-Net (reference reader without CLIP) | 2.76 ± 0.04 | 5.66 ± 0.41 (6.12 / 5.31 / 5.57) |

- The formula's better score with the U-Net (4.89 vs 6.12) is partly error cancellation: on the true planform the
  formula places the neutral point a median 0.8 % MAC aft out of distribution
  (`results/mapping_v2/formula_np_bias.json`), while the U-Net path pulls it 6.1 % MAC forward
  (`results/stages_v2/stages_predictions_ood_sketch.json`). On the true planform the VLM agrees more closely with the VLM-generated labels (0.39 vs 1.21).
- Within the training sizes tried, more data does not close the end-to-end gap. Trained on 25, 50, 75 and 100 % of the training geometries (three
  seeds), its test error is 11.48, 10.57, 9.95 and 9.48 % MAC (mean absolute), falling slowly, while its error on
  its own training records is 3.3-4.9: it fits the training aircraft but does not generalise from them. Its median
  error on unseen shapes stays between 11.9 and 13.8 at every size. A fine-tuned encoder (above) lowers the error
  on familiar shapes but not on unseen ones.

**The assistant with the dense CLIP reader** (Section 5; `results/clip_path_v1/`; test split, seed 0; measured
after the experiment freeze, as a description). Median static-margin error, % MAC, and "stable?" accuracy with every
drawing answered, and the share of drawings the assistant leaves without an answer: refused by the reader's gate, or
with a planform that cannot be measured. Each reader has its own gate, calibrated by the same rule on its own class
maps of clean validation drawings; the U-Net's values are those of the reading-quality gate further below.

| Test drawings, seed 0 | Dense CLIP reader: error ("stable?") | No answer | U-Net: error ("stable?") | No answer |
|---|---|---|---|---|
| Clean | 3.6 (91.2 %) | 1.0 % | 2.8 (92.0 %) | 1.0 % |
| JPEG quality 10 | 3.7 (91.3 %) | 0.0 % | 3.4 (92.0 %) | 1.3 % |
| Down to 96 px and back | 4.8 (88.7 %) | 1.7 % | 7.2 (81.8 %) | 10.0 % |
| Rotation 15 degrees | 9.0 (76.0 %) | 19.3 % | 7.1 (82.5 %) | 26.3 % |
| Blur, radius 2 px | 6.0 (87.5 %) | 2.7 % | 10.6 (72.3 %) | 45.7 % |
| 15 % occluded | 13.2 (73.0 %, 91 % read) | 91.3 % | 12.5 (69.6 %) | 88.3 % |
| Gaussian noise, sigma 15 | 3.9 (90.7 %) | 100 % | 26.7 (34.8 %) | 100 % |
| Gaussian noise, sigma 25 | 4.1 (91.7 %) | 100 % | 25.9 (35.3 %) | 100 % |
| Gaussian noise, sigma 40 | 4.0 (89.8 %) | 100 % | 22.4 (35.2 %) | 100 % |
| Salt-and-pepper, 5 % of pixels | 6.1 (85.0 %) | 100 % | 24.7 (35.7 %) | 100 % |

- *Clean drawings.* Each gate refuses 1.0 %; the dense reader's error is higher than the U-Net's (3.6 against 2.8),
  as in the final test.
- *Noise.* The dense reader reads noisy drawings almost as well as clean ones: 3.9-4.1 % MAC at the three Gaussian
  levels and 6.1 with salt-and-pepper noise, against 22.4-26.7 for the U-Net. Its gate still refuses every noisy
  drawing: the noise score measures the paper, not the reading, so its threshold is the same for both readers. For
  this reader the noise check refuses drawings it reads well; a gate rule chosen for this reader on validation data
  was not tried.
- *Blur and lower resolution* also hurt it less (6.0 and 4.8 against 10.6 and 7.2), and its gate refuses only 2.7 and
  1.7 % of these drawings, against 45.7 and 10.0 % with the U-Net.
- *Rotation and occlusion* hurt it more. Rotated by 15 degrees, its error is 9.0 against 7.1; its gate refuses 19.3 %
  and the answered drawings have a median error of 7.6 (U-Net 6.48). With 15 % of the drawing occluded, 8.7 % of the
  planforms cannot be measured and the gate refuses 85.3 %; the 8.7 % it answers have a median error of 54.2 % MAC
  (U-Net 25.49): as with the U-Net, a hidden nose shifts every position, and the gate does not see it.

The course's other evaluation items with the dense CLIP reader, beside the U-Net's (test split, seed 0; the
battery advice and the conflict rules without the gate, as for the U-Net; time and memory measured as in Resources
above, each path in its own process):

| Item (test split, seed 0) | Dense CLIP reader | U-Net |
|---|---|---|
| Clean validation drawings refused by the gate (its calibration) | 1.0 % | 1.0 % |
| True margin in the 5-25 % band after the battery advice | 97.5 % [95.7, 99.0] | 98.2 % [96.5, 99.5] |
| Distance to the 10 % target, median / P90 (% MAC) | 3.5 / 9.2 | 2.7 / 8.6 |
| "Fits in the fuselage" answer right | 99.3 % | 99.7 % |
| Battery outside the fuselage caught | 100.0 % | 100.0 % |
| Wrong wingspan caught | 61.4 % | 61.4 % |
| False alarms on clean records | 1.0 % | 1.0 % |
| Reader parameters (weights file) | 88.3 M (337 MiB) | 0.28 M (1.1 MiB) |
| Peak memory of the whole assistant (MiB) | 1149 | 396 |
| Time per query, P50 / P95 (ms) | 423 / 508 | 380 / 426 |

- *The advice* works almost as well with the CLIP reader: 97.5 % of the test aircraft end in the band against 98.2 %,
  with a slightly larger distance to the 10 % target.
- *The conflict rules* give the same rates with both readers; the classical reading and the true shape, scored again
  in the same run, reproduced the earlier values exactly.
- *The price of CLIP* is size, not speed: 88.3 M parameters against 0.28 M and about three times the peak memory,
  for 11 % more time per query. The reader needs no download: its weights hold the whole image tower.

![Two paired cases: where each path wins](figures/error_examples_comparison.png)

*Figure 2. Two cases chosen by fixed rules from the saved seed-0 predictions (`results/error_examples_v2/`): the
drawing, the U-Net's reading and the true parts; "oracle" is the physics on the true planform. A: of the unseen
shapes where the end-to-end model calls the stability wrong and the hybrid right, the one with the largest gap
between their errors: the hybrid gives 23.0 % (true 29.2 %), the end-to-end model -27.2 %. B: the test record with
the largest gap the other way: the U-Net's reading puts the neutral point 11.4 % MAC too far forward, so the
hybrid calls a stable aircraft unstable (-2.3 % against 6.8 %), while the end-to-end model gives 5.2 %.*

**Real aircraft, stage by stage**. We found no public dataset that holds drawings, parts lists and
verified stability values together, so each stage is checked on the real aircraft that have that stage's data
(`iha/real_examples.py`, `results/real_v2/`, `results/real_v3/`; geometry, masses and reported values extracted by
hand from the teams' design reports, positions measured on their three-views with the stated dimensions as the
scale; the reports and drawings are not redistributed). This is a stage-wise check of external validity, not a
statistical test set.

*Physics: neutral point from the published geometry* (% MAC from the MAC leading edge):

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

- Four of eight agree within 1 % MAC (Duck Force One against the team's mission 1 and 2 values; the team's mission 3
  value is 4.4 % MAC aft of ours), one is 2.9 % MAC aft, three are 6.8-8.6 % MAC forward of the team's value (`results/real_v3/physics_stage.json`).
  Panel refinement (12x6 to 40x14) moves our value by at most 2.4 % MAC (`results/real_v3/mesh_refinement.json`),
  so it does not explain the gaps; the
  reports leave inputs uncertain (Ursa Major gives two tail arms; the drawings and tables differ by up to 0.5 in in
  chords; the extracted inputs are in `iha/real_examples.py` with page references), and the teams' XFLR5 models
  are not published. A ninth report (TLAR, UC San Diego 2020-21) is left out:
  its tables and drawing disagree on the wing chord (12.0 vs 15.0 in) and its neutral point (10.5 in behind the leading edge, 87.5 % of the tabled
  12.0-in chord) is implausible.
- AVL, our second method, differs from the VLM by 4.3-11.9 % MAC on the seven aircraft whose tail sits close to the
  wing plane and by 0.2-0.5 % MAC on the two with a T-tail (nine aircraft: the eight of the table and TLAR; `results/real_v2/*_physics_check.json`,
  `results/real_v3/physics_stage.json`) and is very sensitive to the tail height there (median difference 1.9 % MAC
  on the synthetic aircraft).

*Centre of gravity from the parts list* (`results/real_v3/cg_stage.json`): the team's table written as a team would
(g, cm, rounded), with and without the structural parts' own positions. Error against the table's CG, % MAC:

| Aircraft, mission | Positions from the table | Structural positions estimated from the shape |
|---|---|---|
| VIPER, M2 | -0.72 | +2.9 |
| Duck Force One, M1 / M2 | +0.25 / +0.15 | +10.7 / +9.6 |
| Cornell 2021-22, M1 / M2 | -0.04 / -0.04 | +45.7 / +38.0 |

Given the positions, the CG is within 0.04-0.72 % MAC of the team's table, the size of the rounding in the inputs. Without them, the estimate fails on pod-and-boom aircraft: their
"fuselage" is a short pod (centre of mass 16.9 in from the nose on Cornell 2021-22, 14.7 in on Duck Force One)
while we place it at 45 % of the overall length (36.4 and 22.0 in). The synthetic labels use the same assumption,
so only real data can show this.

*Perception: the planform read from the real three-view* (`results/real_v3/perception_stage.json`; text and
dimension lines removed by keeping the largest connected drawing component):

| Drawing | U-Net: MAC error, NP error | Classical: MAC error, NP error | Gate on the U-Net reading |
|---|---|---|---|
| Prototype 1 (grey fill, no ribs) | +105 %, -17.4 | -21 %, -16.4 | rejected |
| Tritonado (grey fill, no ribs) | -36 %, -2.7 | -8 %, +1.2 | rejected |
| TLAR (outline, no ribs) | +139 %, +13.1 | failed | rejected |
| Duck Force One (ribs) | +65 %, -5.2 | -4 %, -1.3 | rejected |
| Ursa Major (ribs, dimension lines left) | +117 %, -18.5 | failed | rejected |
| VIPER (ribs) | +154 %, -21.0 | +14 %, +3.6 | rejected |

NP errors in % MAC with the same assumed tail height on both sides, so they measure perception only. The U-Net,
trained on synthetic drawings, does not transfer to real technical drawings (grey fills, motor mounts, ribs,
leftover dimension lines); the classical silhouette method works on three of six. The reading-quality gate rejects
all six U-Net readings, so the assistant answers "the drawing could not be read reliably" instead of a wrong
margin; on clean validation drawings it rejects 1 % (`results/gate_v1/thresholds.json`). The dense CLIP reader, the
assistant's reader, reads the same six drawings with a median MAC error of 36.1 % (one within 15 %: Tritonado, -9 %)
and two of the three held-out drawings below within 15 % (XE-23 +7 %, AirHERCULES -13 %; Cornell 2021-22 +66 %;
`results/clip_dense_final_v1/real_drawings_seed0.json`). Its own gate, recalibrated on synthetic drawings, refuses six
of these nine readings and accepts three (`results/clip_path_v1/real_drawings_gate.json`; measured after the
reader's choice, without a prediction): AirHERCULES, read well (MAC -13 %, neutral point -7.2 % MAC), but also Duck
Force One (MAC -36 %, neutral point +30.3 % MAC) and Ursa Major (MAC -15 %, neutral point +12.2 % MAC), while it
refuses two good readings (XE-23 and Tritonado; the asymmetry score fails on both). With the CLIP reader, then, the gate does not
keep every misread real drawing from being answered. Synthetic-to-real perception is the weak link of both readers.

*An attempt to close the gap: a technical-drawing style* (`iha/render.py`, style `technical`;
`results/seg_tech_v1/`, `results/real_v4/perception_dr.json`). We added to the generator the features of the real
drawings above: no fill, grey or hatched fills; ribs, spar and hinge lines; a propeller, dimension lines with text,
labels and leader lines, graph paper; small rotations and scalings. Everything outside the parts' outlines is
background in the mask. A U-Net retrained on all three styles reaches a validation part IoU of 0.920. It was judged
on three drawings used in no design decision (XE-23, AirHERCULES, Cornell 2021-22), with a good reading set in
advance as a MAC error below 15 % (before the gate). It read none of the three (MAC errors +98, -41 and +74 %),
while the original U-Net read two (-11 and +14 %; +29 % on the third; NP errors 13.5, -0.1 and 4.2 % MAC) and the
classical method two (+7 and +7 %; +52 % on the third). On the six drawings above its median MAC error fell from 111 % to 45 %, still with no good reading, and on
the synthetic splits it was slightly worse (hybrid with the VLM 2.89 and 6.25 % MAC, against 2.80 and 6.12;
`results/baselines_tech_v1/`). The original gate rejected all nine of the original U-Net's real-drawing
readings, and the gate recalibrated on the three styles (`results/gate_tech_v1/`) every reading of the
technical-style U-Net. The original U-Net stays the reference reader.

**Structural centre-of-mass assumption** (`results/sensitivity_v1/sensitivity_test.json`). Labels and
the hybrid path place the fuselage's centre of mass at 45 % of its length and the wing's and tails' at 42 % of
their MAC, so the synthetic evaluation cannot expose an error in these assumptions. Moving one assumption at a time
on the test aircraft changes the static margin by a median of 16.2 % MAC for the fuselage at 35 % or 55 % of its
length (26-34 % of the "stable?" answers flip), 1.7-1.9 % MAC for the wing at 35 % or 50 % MAC, and 0.3 % MAC for
the tails. The fuselage is therefore the assumption that matters; the text may now give any structural part's own
centre of mass, which then replaces the estimate. On the real aircraft of the CG stage above, the shape-based
positions put the CG 2.9-45.7 % MAC off, worst on the pod-and-boom aircraft.

**Conflicting and missing inputs** (test split, 300 conflicting and 300 clean records, rule-based;
`results/conflict_v2/conflict_test_sketch.json`). Two rules: a part placed outside the fuselage read from the
drawing, and a wing loading (total mass / wing area from the drawing and the text's wingspan) outside the 0.5-99.5 %
range of the training aircraft (2.45-13.54 kg/m2), since a wrong wingspan scales the area by its square. With the
U-Net's reading: a battery outside the fuselage is caught in 100 %; a wrong wingspan (x0.6 or x1.6) in 61.4 %
(8.9 % with the first rule alone); false alarms on clean records 1.0 % (classical reading: 59.0 % and 3.6 %; true
shape: 60.8 % and 1.3 %). The range reflects our generator: VIPER's heavy-lift mission-2 loading (about
26 kg/m2; `results/freetext_v1/real_text_only.json`) would trigger it, so the assistant gives it as a warning, not a refusal. A part whose mass or position
the parser cannot read is reported as missing, not dropped (until 17 December a part named with Turkish letters
was dropped without a word). Missing inputs are handled as described next.

**Inputs a team may actually send** (added on 16 December;
`iha/freetext.py`, `iha/assistant.py`, `results/freetext_v1/`, `results/demo_v1/scenes.json`). A team may send the
drawing and the text, only the drawing, or only text, written in ordinary English or Turkish sentences in any order,
with g, kg, oz or lb and mm, cm, m, in or ft.
- *Drawing only.* The neutral point as a share of the mean chord does not depend on the scale, so the assistant
  says where to balance the aircraft for a 10 % margin and the range for a 5-25 % margin, as a share of the fuselage
  length (in centimetres once the wingspan is given), and asks for the parts list. On the example aircraft: balance
  at 40 % of the fuselage length from the nose (37-41 %).
- *Text only.* A text that gives the planform (wing root and tip chord, leading-edge position, sweep; horizontal-tail
  span, chords, position and height) replaces the drawing. Without it, or when the reading-quality gate refuses the
  drawing, the assistant asks for exactly these numbers instead of only refusing. With the true planform typed in
  centimetres (0.1 cm) and each record's own parts list, the median static-margin error is 0.26 % MAC on the test
  split (P90 0.72; "stable?" accuracy 99.3 %) and 0.43 out of distribution (P90 1.24; 99.2 %), against 2.8 and 6.1
  when the U-Net reads the drawing (`typed_test.json`, `typed_ood.json`).
- *Real aircraft from text alone* (`real_text_only.json`): each team's planform typed from its report, with its
  parts list where the report has one. VIPER, mission 2: 18.5 % against the team's 17.8-18.4 %. Duck Force One:
  22.6 % against 21.8 % (mission 1) and 22.5 % against 20.0 % (mission 2; the team's own neutral point and CG give
  21.5 % and 20.9 %). Where the report gives only the CG, the check reduces to the neutral point: AirHERCULES 18.2 %
  against 18 %, XE-23 19.2 % against 15.6-16.4 %, Ursa Major 7.8 % against about 15 % (the neutral-point gaps of the
  physics stage above).
- *Free text.* A rule-based reader, not a learned one: the text is cut into chunks at part names, units are
  converted, and a length labelled "root chord", "leading edge", "span", "length" or "above the wing" is planform
  while an unlabelled one is a position from the nose. On 20 test texts (14 English, 6 Turkish) written and frozen
  before the reader, 239 of 240 fields are read correctly and 19 of 20 texts completely (`parse_first_run.json`;
  the one error is a convention: an unstated sweep is read as an unswept quarter-chord line, while the test expected
  a leading-edge sweep of 0 degrees). The same author wrote the reader and these texts, so a second AI assistant
  (Gemini) wrote 20 more texts (10 English, 10 Turkish) without reading the reader: all 228 fields were read
  correctly (`tests/freetext_cases_gemini.json`, `parse_gemini_first_run.json`). Those texts follow the same kinds
  of phrasing as ours (the format of our test file was shared), so unrestricted text from real users, and phrasings
  outside the rules (for example a datum other than the nose), remain untested.

**Corrupted drawings** (test split, every image corrupted, same harness and records as the clean run;
`results/robustness_v2/robustness_test_sketch.json`). Median static-margin error, % MAC ("stable?" accuracy):

| Corruption | Image only | End-to-end | Classical (coverage) | Hybrid U-Net + formula | Hybrid U-Net + VLM |
|---|---|---|---|---|---|
| None | 12.0 (66.5 %) | 8.0 (81.7 %) | 4.7 (87.9 %, 94 %) | 2.9 (92.0 %) | 2.8 (92.0 %) |
| Gaussian noise, sigma 25/255 | 12.4 (65.2 %) | 9.1 (75.0 %) | 11.6 (69.2 %, 82 %) | 26.9 (34.8 %) | 25.9 (35.3 %) |
| Blur, radius 2 px | 15.3 (40.5 %) | 14.5 (58.2 %) | 6.6 (82.6 %, 87 %) | 9.2 (75.2 %) | 10.6 (72.3 %) |
| Down to 96 px and back | 13.3 (55.5 %) | 9.8 (74.0 %) | 6.1 (85.7 %, 88 %) | 6.6 (84.7 %) | 7.2 (81.8 %) |
| Rotation 15 degrees | 12.7 (61.5 %) | 9.0 (76.2 %) | 5.2 (87.2 %, 87 %) | 5.7 (83.5 %) | 7.1 (82.5 %) |
| 15 % of the image occluded | 13.3 (58.8 %) | 12.9 (62.5 %) | 31.4 (75.6 %, 44 %) | 11.4 (71.4 %) | 12.5 (69.6 %) |
| JPEG quality 10 | 12.7 (63.2 %) | 9.3 (77.2 %) | 6.2 (85.1 %, 90 %) | 3.1 (91.8 %) | 3.4 (92.0 %) |

The text-only model is unaffected (12.0, 66.2 %). Against the end-to-end model, the hybrid path keeps a lower
median error under blur, low resolution, rotation and JPEG (the classical method is sometimes lower still, at
reduced coverage), has a similar median error under occlusion (12.5 against 12.9), and collapses under pixel noise: the U-Net,
trained on clean drawings and mildly noisy sketches, mis-segments a noisy image and the error reaches 26 % MAC,
with "stable?" accuracy falling to 35.3 %. The frozen CLIP encoder of the end-to-end model is barely affected by the same noise,
and neither is the dense CLIP reader (above, "The assistant with the dense CLIP reader"). Under corrupted drawings the
U-Net is the hybrid path's weak point.

**Reading-quality gate** (`iha/gate.py`, `results/gate_v1/`). Before answering, the assistant
scores the drawing: pixel noise on the paper (residual against a 3x3 median, away from the pen lines), the share of
the U-Net's body pixels outside its largest connected piece, and the asymmetry of the read planform about the
fuselage axis. Each threshold is the 99.5th percentile on clean validation drawings of both styles (a 0.5 % floor
for scattered pieces, which clean drawings never have); no corrupted image was used to set them. The gate was
designed after the corruption test above showed the failure under noise. Test split, share refused and median
static-margin error (% MAC) on the answered and the refused drawings:

| Drawing | Refused | Error, answered | Error, refused |
|---|---|---|---|
| Clean | 1.0 % [0.0, 2.3] | 2.79 | 4.62 |
| JPEG quality 10 | 1.3 % | 3.46 | 2.98 |
| Down to 96 px and back | 10.0 % | 7.00 | 8.93 |
| Rotation 15 degrees | 26.3 % | 6.48 | 10.61 |
| Blur, radius 2 px | 45.7 % | 10.24 | 11.57 |
| 15 % occluded | 88.3 % | 25.49 | 11.72 |
| Gaussian noise, sigma 15 / 25 / 40 | 100 % | - | 26.7 / 25.9 / 22.4 |
| Salt-and-pepper, 5 % of pixels (not seen in design) | 100 % | - | 24.7 |

Every noisy drawing of the corruption test is refused, at a cost of 1 % of clean ones, and all nine U-Net readings of real drawings (the
six in the perception table and the three held-out drawings) are refused (Section 6, perception stage). The gate does not help under blur, and under occlusion it lets through the
12 % of drawings whose missing part leaves a clean, symmetric mask, and these have a higher median error (25.49)
than the occluded drawings it refuses (11.72). In the worst of
them (`results/error_examples_v2/occlusion_passed.png`) the box hides the nose: every position measured from the
nose shifts, and the margin is read as -152 % instead of 12.8 %.

![Two perception failures](figures/error_examples_failures.png)

*Figure 3. Two perception failures (seed 0, chosen by fixed rules; `results/error_examples_v2/`). A: the unseen shape nearest the 95th
percentile of the hybrid's error among those where the physics on the true planform is right: the MAC is read
11.8 % too long and the neutral point lands 15.1 % MAC too far forward, so the margin is 1.8 % instead of 17.1 %
(oracle 16.8 %). B: the worst of the 35 occluded test drawings that pass the gate (of the 299 with a hybrid answer): the hidden nose shifts
every position.*

**Demonstration** (`python -m iha.demo`; output saved in `results/clip_path_v1/demo_scenes.json`). Eight scenes,
read by the dense CLIP reader, tie the evaluation to single cases. On one test aircraft: the typical answer (a margin
of -7 % against the true -7.9 %) and its battery advice (scenes 1-2; moving the battery to 51 cm, as advised, gives
9.7 % on the true aircraft), a text without the wingspan and a drawing without text (scenes 3 and 6: what each
modality contributes), a noisy drawing and a drawing with the nose hidden, both refused by the gate (scenes 4 and 5;
the U-Net's gate let this hidden nose through, with a margin of -76 %, `results/demo_v1/scenes.json`), and the
text-only route that replaces an unreadable drawing (scene 7; 0.26 % MAC median error on the test split). Scene 8 is
a shape beyond the training ranges (Figure 5). `python -m iha.demo --reader unet` runs the first seven scenes with
the U-Net.

**CLIP reader comparison mode** (`python -m iha.demo --reader clip`; saved in `results/demo_clip_v1/scenes.json`).
The same scenes with the fine-tuned scalar CLIP reader first and the U-Net beside it on an unseen shape and on a
noisy drawing. It shows CLIP as an evaluated candidate, not as the selected reader: on the full unseen-shape
evaluation this reader's median error is 16.2 % MAC against 5.7 for the U-Net.

![The assistant's answer for the example aircraft](figures/demo/scene1.png)

*Figure 4. The assistant's answer for the example test aircraft (scene 1; `python -m iha.demo --out
report/figures/demo`). Left: the planform the dense CLIP reader read from the drawing, nose up, with the CG (circle)
and the NP (triangle). Right: the same distances from the nose, zoomed in: the allowed CG range for a 5-25 % margin
and its ideal point, the CG now, the NP and the advised battery move (from 90 to 51 cm; on the true aircraft a 10 %
margin needs 50 cm, `examples/uav_truth.json`).*

![The answer for a shape beyond the training ranges](figures/demo/scene8.png)

*Figure 5. A shape beyond the training ranges (scene 8; record o00141_l1 of the out-of-distribution split, chosen
earlier by a rule fixed before looking at the results, for the scalar CLIP reader's demonstration; `examples/ood/`).
The dense CLIP reader's planform gives a margin of 17 % against the true 21.0 %, and the advice moves the battery aft
to 22 cm (27 cm on the true aircraft, `examples/ood/uav_truth.json`).*

## 7. Limitations and conclusions supported by the evidence

**Limitations.**
- The training data are synthetic, with a fixed text template.
- Three training seeds on one generated dataset (dataset seed 1); the data were not regenerated.
- The tail height is assumed.
- The VLM models lifting surfaces only.
- On real geometries the 12x6 panel mesh is up to 2.4 % MAC from a 40x14 mesh.
- On three of eight real aircraft our neutral point is 6.8-8.6 % MAC forward of the team's XFLR5 value, for reasons
  the reports do not let us separate.
- The structural centres of mass follow fixed fractions. This fails on pod-and-boom aircraft unless the text gives
  the positions (10-46 % MAC).
- A wrong wingspan (x0.6 or x1.6) is missed in about two cases out of five (61.4 % caught), and the wing-loading
  range behind the check reflects our generator, not a physical limit.
- The free-text reader follows fixed rules; it was tested on 40 texts in a few styles (20 by its author, 20 by a
  second AI), not on texts from real users; positions are taken from the nose.
- Neither learned reader transfers reliably to real technical drawings. The U-Net reads none of the six earlier
  ones within 15 % of the MAC, and training it with a synthetic technical-drawing style did not help on three held-out
  drawings; its gate turns these failures into refusals. The dense CLIP reader reads three of the nine within 15 %,
  and its gate, calibrated on synthetic drawings, does not separate good from bad readings there: it accepts one good
  and two misread drawings (Duck Force One, neutral point 30.3 % MAC off) and refuses two good ones.
- The assistant's reader was chosen after the experiment freeze, for the project's subject rather than for a
  measured advantage, and its system-level items (Section 6) were measured once, with the seed-0 weights, as a
  description. Its gate is the U-Net's rule recalibrated: the noise check refuses noisy drawings that this reader
  reads almost as well as clean ones, and it lets through occluded drawings whose answers are far off (54.2 % MAC).
- CLIP's text encoder is not used: the parts list is read by fixed rules, and CLIP contributes its image tower only.
  Whether a vision-language model can read the parts list itself was not tested.
- CLIP was fine-tuned on a CPU: in its last four blocks as the end-to-end model, and in its last four or eight
  blocks (or with a patch-token head) as the planform reader; a full fine-tune was not tried. Of the techniques
  found in the literature, LP-FT, WiSE-FT and attention pooling were tried on the reader (chosen on the range split,
  measured on the main synthetic test and out-of-distribution splits afterwards); ordinal binning (as in NumCLIP; Du et al., ECCV 2024) and contrastive alignment of drawings with
  planform numbers were not.
- The CLIP reader's design was chosen with one seed, and the range-held-out validation shifts only the aspect
  ratio, more mildly than the out-of-distribution split. With twice the training aircraft only the CLIP reader was
  retrained, not the U-Net.
- The dense CLIP reader was designed after the experiment freeze, and after earlier readers had been measured on the
  same synthetic splits; its result needs confirmation on newly generated data.
- The dense reader's static-margin accuracy may partly rest on errors that cancel: on the range split it reads the
  centre of gravity too far forward together with the neutral point (Appendix A). Other geometries, structural mass
  distributions or loadings may not keep that cancellation.

**Conclusions supported by the evidence.**
- Both modalities contribute for the drawing-and-parts-list input: alone, each stays near the base rate (66.2 and
  66.5 % "stable?" accuracy on the test split, against 65.2 % for always answering "stable").
- *How to use CLIP here: not end to end.* CLIP used end to end, frozen or fine-tuned, generalised poorly to unseen
  synthetic shapes (aspect ratio, sweep and tail size beyond the training ranges; median errors 13.1 and 12.2 % MAC,
  means of three seeds). Reading an explicit planform from the drawing and computing the margin with the physics cut
  that error by 49-64 % with the U-Net as the reader (the main claim, fixed in advance; 44-59 % against the
  fine-tuned model, and two thirds on familiar shapes), and by 34-66 % with the dense CLIP reader (after the freeze;
  the claim's criterion met in two of three seeds). The claim also holds against labels from an independent solver.
- *How CLIP reads the planform matters.* Regressing the planform numbers from CLIP's pooled embedding stayed at
  13.2 % MAC or more on unseen shapes in every design, data amount and fine-tuning technique we tried. Decoding
  CLIP's patch features into a mask and measuring the planform from it reached 6.1, against 5.7 for a U-Net trained
  from scratch, and 3.5 against 2.8 on familiar shapes. This came after the experiment freeze and needs confirmation
  on fresh data.
- *The assistant with the dense CLIP reader* (seed 0, a description): following its battery advice puts 97.5 % of
  the test aircraft in the 5-25 % band (98.2 % with the U-Net), and its conflict rules perform as with the U-Net. It
  reads noisy, blurred and low-resolution drawings far better than the U-Net (4.1 against 25.9 % MAC with noise of
  sigma 25), but rotation and a hidden nose hurt it more, and its gate, built on the U-Net's rule, refuses every
  noisy drawing. CLIP costs size, not speed: about three times the U-Net assistant's peak memory (1149 against 396
  MiB) for 11 % more time per query.
- For the intended use on real aircraft: neither learned reader yet reads real technical drawings reliably, and with
  the CLIP reader the gate lets two of nine misread drawings through, so a team should type a few planform numbers
  instead. From text alone the assistant matches the margins of two real teams
  within 0.1-0.8 points (VIPER, Duck Force One mission 1) and 2.5 points (Duck Force One mission 2). Where a report
  gives only the CG, the answer is 0.2-7.2 points from the team's margin, the gap of the two neutral points.
- On unseen shapes, in the configurations we tested, the advantage came from both parts: an accurate, explicit
  planform read from the drawing, and the physics step. On the true planform out of distribution the VLM path
  differs from the synthetic labels by 0.39 % MAC, 8-14 times less than a learned surrogate (3.11-5.58). This
  establishes an advantage of the complete hybrid system under this evaluation, not of its fusion step alone, nor a
  general superiority over end-to-end learning; the independent-solver check supports the ranking, but neither it
  nor the synthetic advice results establish physical accuracy on real aircraft.
- On synthetic data most of the remaining error comes from perception (0.2-0.4 % MAC with the true planform). On real
  aircraft, perception fails on technical drawings, and the CG estimate needs the structural positions of
  pod-and-boom aircraft (Section 6).

**Future work.** In order of priority:
- Perception on real technical drawings: train on labelled real drawings (our synthetic technical style did not
  transfer), and fall back to the classical reading, with its own plausibility check, when the gate rejects the
  learned reader.
- A reading-quality gate designed for the dense CLIP reader, chosen on validation data: its noise check refuses
  drawings this reader reads well, and occluded drawings it passes are far off.
- Ask for the structural positions when the drawing shows a pod and boom.
- Confirm the dense CLIP reader on a freshly generated dataset, and test whether its accuracy depends on neutral-point
  and centre-of-gravity errors that cancel; supervising the reader on those quantities as well as on the geometry,
  across several loadings, may reduce that dependence.
- Couple the stability check with the other conditions for flight (lift and stall speed from the weight and the
  perceived wing area, thrust, trim authority); a learned reader for unrestricted text; photographs as input.

## AI-use statement

- **Claude** (Anthropic, used through Claude Code) wrote most of the code, generated the synthetic data, ran the
  experiments, checked the references against their publishers' pages and drafted most of this report and the
  README. The numeric tables are rebuilt from the result files and compared with the report by a script
  (`python report/make_tables.py --check report/report.md`).
- **Gemini** (Google), from 17 December, worked as a second writer on a separate branch: independent free-text test
  cases, reviews of the report and of the README, a draft of the demonstration script, the script that draws
  Figures 1-3 (`report/make_figures.py`), an audit of the report's numbers against the result files, and a review of
  the CLIP reader and the leakage check. Claude checked each change and finding against the results, the code and
  the tests before applying it; findings that could not be verified were not applied.
- **An OpenAI model** (GPT-6.3 Astra), from 19 December, advised on the CLIP readers tried after the experiment
  freeze (the dense reader's design, the landmark reader and the combination of the two), reviewed their protocols,
  and reviewed this report before submission. It saw only written summaries, never the data; Claude implemented,
  ran and measured every suggestion and checked its edits against the result files.
- **Another general-purpose AI chat assistant** was consulted for independent opinions between 10 and 14 December;
  its suggestions, such as candidate design reports, were checked against the primary sources before use.
- **The student** chose the problem, made the design and scope decisions (among them the application framing,
  fine-tuning the encoder, the input modes, the range-held-out validation, the data-amount curve, consulting other AI
  assistants and, at the end, building the assistant around the dense CLIP reader), predicted the outcome of key
  experiments before seeing it, and reviewed the results.
- No language model or external AI service is used at run time; the assistant uses only the networks described in
  Section 4.

## References

Bibliographic details as far as the sources used here give them; the teams' design reports are cited by team, aircraft
and competition year.

- AircraftVerse: a dataset of UAV designs with simulation results. arXiv:2306.05562.
- AirfRANS: a dataset of airfoil simulations. arXiv:2212.07564.
- Cornell University DBF team. AIAA Design/Build/Fly design report, 2021-22 (p. 21).
- Cornell University DBF team. XE-23, AIAA Design/Build/Fly design report, 2022-23 (p. 27).
- Cornell University DBF team. Ursa Major, AIAA Design/Build/Fly design report, 2023-24 (p. 24).
- Cornell University DBF team. Duck Force One, AIAA Design/Build/Fly design report, 2025-26 (PDF p. 18).
- Dettmer, W. G. EG-296 lecture notes, Swansea University (PDF p. 109).
- Drela. MIT 16.01 Lab 8 notes, 2006 (pp. 1-3).
- Drela and Youngren. AVL, a vortex-lattice analysis program (version 3.52 used here).
- Du et al. NumCLIP. ECCV 2024.
- Embry-Riddle Aeronautical University DBF team. VIPER, AIAA Design/Build/Fly design report, 2024-25.
- FAMU-FSU DBF team. AirHERCULES, AIAA Design/Build/Fly design report, 2010-11.
- IJSRED glider paper, 2026 (p. 7).
- Karali et al. A deep-learning aerodynamic surrogate for UAVs from geometry parameters. AIAA SciTech 2020.
- Kumar et al. LP-FT: fine-tuning after training the head on frozen features. ICLR 2022.
- Lambie. *Designing and Building Composite R/C Model Aircraft*, 1987 (as cited by the Cornell 2022-23 report, p. 27).
- Lukyanov et al. Neural-network conceptual design with a static-margin step. *Drones* 8 (2024) 388.
- Lüddecke, T. and Ecker, A. Image Segmentation Using Text and Image Prompts (CLIPSeg). CVPR 2022, pp. 7086-7096.
- Static-stability derivatives of tailless BWB mini-UAVs. *Mechanics & Industry* 27 (2026) 29,
  doi:10.1051/meca/2026024.
- Parker et al. AstroCLIP. *MNRAS* 531 (2024) 4990.
- Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021, PMLR
  139, pp. 8748-8763.
- Rao, Y. et al. DenseCLIP: Language-Guided Dense Prediction with Context-Aware Prompting. CVPR 2022,
  pp. 18082-18091.
- Raymer. *Aircraft Design: A Conceptual Approach* (as cited by the Cornell 2025-26 report, PDF p. 18; not consulted
  directly).
- Ronneberger, O., Fischer, P. and Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI
  2015, LNCS 9351, pp. 234-241.
- Samplawski et al. AGENT: language-model generation of UAV designs, trained on AircraftVerse. arXiv:2504.08981,
  2025.
- Sharpe, P. D. AeroSandbox: A Differentiable Framework for Aircraft Design Optimization. Master's thesis, MIT, 2021.
- UC San Diego DBF team. Prototype 1, AIAA Design/Build/Fly design report, 2016-17.
- UC San Diego DBF team. Tritonado, AIAA Design/Build/Fly design report, 2017-18.
- UC San Diego DBF team. TLAR, AIAA Design/Build/Fly design report, 2020-21.
- US Federal Aviation Administration. *Pilot's Handbook of Aeronautical Knowledge*, FAA-H-8083-25C (pp. 5-8 and
  10-10 to 10-11).
- Wortsman et al. WiSE-FT. CVPR 2022.

## Appendix A. The CLIP planform reader in detail

The details behind "CLIP as the planform reader" in Section 6. The main readers and variants side by side (median
static-margin error, % MAC, with the same physics after each; the last column is the range check described below,
and for twice the training aircraft the data-amount curve); the readers tried only on the range split after the
freeze are further below:

| Planform reader of the hybrid path | Familiar shapes (test), 3 seeds | Unseen shapes, 3 seeds (by seed) | Aspect ratio 10-12, seed 0 |
|---|---|---|---|
| Frozen CLIP and an MLP | 8.09 ± 0.23 | 20.07 ± 1.70 (21.39 / 20.66 / 18.15) | - |
| CLIP, last 4 blocks fine-tuned | 4.93 ± 0.26 | 13.85 ± 5.50 (18.61 / 15.11 / 7.82) | 5.61 |
| CLIP, head on the patch tokens | - | - | 6.32 |
| CLIP, last 8 blocks fine-tuned (chosen) | 4.11 ± 0.53 | 16.16 ± 5.04 (13.44 / 21.98 / 13.07) | 5.38 |
| The same, twice the training aircraft | 3.17 ± 0.08 | 13.20 ± 5.10 (18.40 / 8.20 / 13.00) | 4.90 |
| LP-FT (measured after the selection) | 4.44 ± 0.56 | 16.48 ± 0.47 (16.55 / 15.99 / 16.92) | 5.89 |
| WiSE-FT, alpha 0.5 (measured after the selection) | 11.27 ± 0.50 | 47.07 ± 10.16 (42.03 / 58.77 / 40.41) | 12.94 |
| Attention pooling head (measured after the selection) | 4.29 ± 0.86 | 16.91 ± 1.30 (17.99 / 15.47 / 17.27) | 6.67 |
| Dense CLIP reader (the assistant's; after the experiment freeze) | 3.54 ± 0.35 | 6.11 ± 1.60 (7.96 / 5.12 / 5.24) | 3.58 |
| U-Net (reference reader without CLIP) | 2.76 ± 0.04 | 5.66 ± 0.41 (6.12 / 5.31 / 5.57) | 3.64 |

- **CLIP as the perception of the hybrid path** (`iha/clip_hybrid.py`,
  `results/clip_hybrid_v2/summary_sketch.json`; three seeds, each paired with the end-to-end model of the same seed).
  An MLP maps the frozen CLIP embedding to the planform numbers the U-Net path reads (targets read from the true
  masks), and the same physics and CG steps follow, so both CLIP paths share the image encoder. Here the physics
  does not help: median error 8.09 ± 0.23 on the test split (end-to-end 8.10 ± 0.20) and 20.07 ± 1.70 out of
  distribution (formula 19.03; end-to-end 13.07 ± 1.55), 39-78 % worse than the end-to-end model there. CLIP's
  planform is too coarse: the relative MAC error is about 6 % on the test split and 22-28 % out of distribution,
  where the neutral point lands 11-21 % MAC too far forward. Fed with the planform read from the true masks, the same
  chain gives 1.89 and 2.55, so the chain is not the cause. The physics step pays off only on top of an accurate,
  explicit planform, which here the U-Net provides.
- **Fine-tuned CLIP as the perception** (`iha/clip_ft_hybrid.py`, `results/clip_ft_hybrid_v1/`; three seeds,
  set before any result). The last four blocks of CLIP's image encoder and a head are trained to read the same
  planform numbers from the drawing; the physics and CG steps follow (23-30 minutes of training per seed on the
  CPU; the best epoch was 30, 20 and 29 of at most 30). On familiar shapes fine-tuning helps: median error
  4.93 ± 0.26, 36-41 % lower than the frozen-CLIP planform reader, and the MAC is read with a 4.4-5.2 %
  error (U-Net: 3.9 %). The U-Net path is still 41-45 % lower (2.76 ± 0.04; lowest lower bound 32.6 %). On
  unseen shapes the result depends on the seed: 18.61, 15.11 and 7.82 (mean 13.85 ± 5.50; U-Net 5.66 ± 0.41,
  29-67 % lower; lowest lower bound 18.4 %). In every seed the MAC is read 20-23 % off there, and in two
  seeds the neutral point lands 15-23 % MAC too far forward. A head that regresses the planform numbers appears to
  stay near the shapes it was trained on; the U-Net labels pixels and the planform is measured from them, which carries over
  to longer wings and larger tails.
- **Variants of the CLIP reader** (`results/clip_ft_hybrid_v1/variants/`). Chosen before any test
  record was read, by the standardised planform error on the 10 % of training geometries held out (seed 0): the
  base reader 0.248, a head on the 49 patch tokens 0.235, eight trainable blocks instead of four 0.192. The
  eight-block reader (57.3 M trainable parameters, 23-44 minutes of training per seed) was then run with three
  seeds: on familiar shapes it improves (3.64, 4.68 and 4.00; mean 4.11 ± 0.53; the U-Net path 23-41 % lower,
  lowest lower bound 11.5 %), on unseen shapes it does not (13.44, 21.98 and 13.07; mean 16.16 ± 5.04; U-Net
  54.5-75.9 % lower, lowest lower bound 48.9 %), and it still reads the MAC 19.5-20.4 % off there. A choice made on
  familiar shapes favours the design that fits familiar shapes; range-held-out validation (below) chooses
  instead on training geometries outside the range a design was trained on.
- **Range-held-out validation** (the student's idea; `iha/eval_range_split.py`, `results/range_split_v1/`;
  seed 0; rule and candidates fixed before any result). The training geometries are split by aspect ratio: each
  design is trained on the 980 with aspect ratio up to 10.0 (everything fitted, the tail-height ratio included,
  comes from them) and scored on the 420 between 10.0 and 12.0; no validation, test or out-of-distribution record
  is read. Median static-margin error there (VLM): eight blocks 5.38, four blocks 5.61, patch-token head 6.32 (MAC
  read 8.1, 10.6 and 13.1 % off); the U-Net, trained the same way as a reference, 3.64 (MAC 9.3 % off, every drawing
  read). The rule chooses the eight-block reader, the design above, so its three-seed
  result stands (16.16 ± 5.04 on unseen shapes). Of the two four-block designs, the patch-token head was the
  better one on the familiar held-out shapes (standardised planform error 0.224 against 0.251) and the worse one
  beyond them (6.32 against 5.61), so a choice on familiar shapes can mislead. For
  seed 0 the ranking also held on the unseen shapes of the test (eight blocks 13.44, four blocks 18.61), but over
  three seeds the spread from the seed (7.8-18.6 and 13.1-22.0) is larger than the difference between the designs:
  a mild shift in one number (aspect ratio 10-12) does not stand for the test's shift in three numbers at once.

- **More aircraft for the CLIP reader, the range fixed** (the student's idea; `--design curve` in
  `iha/eval_range_split.py`, `results/data_curve_v1/`; three seeds per size; rule fixed before any result). The
  exam and the training range are those of the range-held-out validation; only the number of training aircraft changes: 245 and 490
  (nested subsets of the 980), the 980, and 1960 (the 980 and 980 new aircraft of a second dataset, generated
  with another seed in the same ranges, of which only the training records are read). The error on the exam falls
  at each doubling, from 10.22 to 4.41 (table below; the U-Net trained on the 980: 3.64), and the MAC is read
  16.1 % off with 245 aircraft and 7.0 % with 1960. Each size assumes the median tail height of its own aircraft (0.230 to 0.184 of the tail arm); with the
  true planform the same physics gives 1.81 to 1.68 with these values (`tail_height_oracle.json`), so the fall
  comes from the reader. The fall passed the rule's threshold (25.5 % against 10 %), so its last step followed: the
  reader trained on the training records of both datasets (2800 aircraft over the whole training range, 49-65
  minutes of training per seed; the U-Net was not retrained) and scored once on the main synthetic test and out-of-distribution splits,
  three seeds (`results/clip_ft_hybrid_x2_v1/`; the row "twice the training aircraft" in the reader table above). On
  familiar shapes its error falls by 23 % (4.11 ± 0.53 to 3.17 ± 0.08), 0.4 points from the U-Net path, which is
  10.5-14.0 % lower (significant for one seed of three). On unseen shapes the mean falls by 18 % (16.16 to 13.20),
  less than the spread between seeds (8.20-18.40), and the U-Net path stays 35-67 % lower for every seed (lowest
  lower bound 22.5 %). The MAC is read better there (12.2 % off instead of 20.1 %), but the neutral point is still
  placed too far forward (by a median 13.9 % MAC, 5.9-22.3 by seed), and this sets the error. More aircraft from
  the same ranges help clearly within and near those ranges; beyond them in three numbers at once, the gain is
  smaller than the spread between seeds.

| Training aircraft, aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean ± SD | Chord (MAC) error, mean of seeds |
|---|---|---|---|
| 245 | 15.57 / 7.50 / 7.60 | 10.22 ± 4.63 | 16.1 % |
| 490 | 6.80 / 6.22 / 6.27 | 6.43 ± 0.32 | 14.3 % |
| 980 | 5.38 / 5.63 / 6.76 | 5.92 ± 0.73 | 8.9 % |
| 1960 (980 of them new, same range) | 4.90 / 4.28 / 4.06 | 4.41 ± 0.44 | 7.0 % |

- **Techniques from the literature** (the student's request after a survey of CLIP in science and
  engineering; `results/clip_methods_v1/`; rule and candidates fixed before any result). Three techniques were
  tried on the reader: two that made fine-tuned CLIP models more robust to distribution shift elsewhere, LP-FT,
  which trains the head on the frozen tower before fine-tuning (Kumar et al., ICLR 2022), and WiSE-FT, the weights
  halfway between that start and the fine-tuned end (Wortsman et al., CVPR 2022); and a head that pools the patch
  tokens with a learned attention query, as AstroCLIP's heads do (Parker et al., MNRAS 531 (2024) 4990). Each was chosen or rejected on the range split only,
  with three seeds, and only a technique lower than the chosen reader in every seed would have gone to the main
  synthetic test and out-of-distribution splits. None did (table below): LP-FT is lower in one seed of three (mean 5.81
  against 5.92), the attention head in one (6.23), WiSE-FT in none (15.49), so the rule called for no final test.
  At the student's request all three were then measured on the main synthetic test and out-of-distribution splits
  anyway, as a description and not a
  selection (rows "measured after the selection" in the reader table above): out of distribution none is lower in
  every seed either (LP-FT 16.48 ± 0.47, attention head 16.91 ± 1.30, WiSE-FT 47.07 ± 10.16, against 16.16 ±
  5.04); LP-FT varies less between seeds but is not more accurate, and it still reads the MAC 18.0 % off there. LP-FT and
  WiSE-FT keep the model close to its pre-trained features, which helps when those features suit the task (Kumar
  et al.); here the head alone on the frozen tower scores 11.50, and between the two ends the error is larger than
  at either (29.44 at a quarter of the way).

| CLIP reader, trained on aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean ± SD | Lower than the chosen reader in every seed? |
|---|---|---|---|
| CLIP, last 8 blocks fine-tuned (chosen) | 5.38 / 5.63 / 6.76 | 5.92 ± 0.73 | - |
| LP-FT: the head trained on the frozen tower first | 5.89 / 6.20 / 5.34 | 5.81 ± 0.44 | no (1 of 3) |
| WiSE-FT: halfway between that start and the end (alpha 0.5) | 12.94 / 18.27 / 15.24 | 15.49 ± 2.67 | no (0 of 3) |
| Attention pooling over the patch tokens (as in AstroCLIP) | 6.67 / 5.23 / 6.81 | 6.23 ± 0.88 | no (1 of 3) |
| For reference: the head alone on the frozen tower (alpha 0) | 11.72 / 11.65 / 11.13 | 11.50 ± 0.32 | - |

- **Dense CLIP reader, after the experiment freeze** (`iha/clip_dense.py`, `results/clip_dense_v1/`,
  `results/clip_dense_final_v1/`; Section 5). The pooled readers above pass the drawing through one embedding before
  regressing the planform. This reader keeps CLIP's spatial features: the patch tokens of ViT-B/32 after blocks 3,
  6, 9 and 12 are projected to 48 channels each and upsampled (pixel shuffle to 112 px, then bilinear to 256 px) into
  the U-Net's five classes. It is trained with class-weighted cross-entropy (weights 0.2, 1, 1, 1.5, 2) and a Dice
  loss, the last 8 blocks fine-tuned, and the class map then goes through the U-Net's measurement and the same VLM
  and CG steps. The design came from the external AI adviser (AI-use statement); its rules were written before its
  results. On the range split (second table below) it had to reach a mean of at most 4.5 % MAC over three seeds and
  be lower than the scalar reader in every seed. A variant that compresses half of the training drawings nose to
  tail also met both conditions, but the rule, written before either result, chose it only if it was also lower than
  the uncompressed reader in every seed, which it was not. The selected design was
  then trained on all training geometries and scored once on the main synthetic splits (first table below), where a
  third rule applied: on familiar shapes at most 0.5 points above the scalar reader's mean (3.54 against 4.11). On
  unseen shapes it is 40.8 % [34.5, 47.1], 76.7 % [74.2, 78.9] and 59.9 % [53.3, 66.1] below the scalar reader by
  seed (paired, geometry-clustered 95 % intervals), and against the U-Net -30.1 % [-47.7, -15.3], +3.5 % [-11.0, 16.6]
  and +5.9 % [-8.3, 20.4] (positive values favour the dense reader). There its neutral point is still read too far forward (median bias -10.4 % MAC in seed 0).
  On real drawings (the perception stage of Section 6) its median MAC error on the six earlier drawings is 36.1 %,
  against 111.2 % for the original U-Net, 44.7 % for the technical-style U-Net and 13.9 % for the classical reader
  (over the five of six it read in that run, `results/real_v4/perception_dr.json`),
  and it reads two of the three held-out drawings within 15 %; the gate stays necessary
  (`results/clip_dense_final_v1/real_drawings_seed0.json`).

| Reader, final synthetic test | Familiar shapes (test), by seed | Unseen shapes, by seed |
|---|---|---|
| Scalar CLIP reader (last 8 blocks) | 3.64 / 4.68 / 4.00 | 13.44 / 21.98 / 13.07 |
| Dense CLIP reader | 3.59 / 3.16 / 3.86 | 7.96 / 5.12 / 5.24 |
| U-Net | 2.80 / 2.76 / 2.72 | 6.12 / 5.31 / 5.57 |

| Reader, trained on aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean |
|---|---|---|
| Scalar CLIP reader, last 8 blocks (chosen before the freeze) | 5.38 / 5.63 / 6.76 | 5.92 |
| Dense CLIP reader (selected) | 3.58 / 3.55 / 3.98 | 3.70 |
| Dense, nose-to-tail compression of half the drawings | 3.58 / 3.95 / 3.75 | 3.76 |
| Landmark reader (14 corner points) | 4.14 / 3.58 / 8.66 | 5.46 |
| Dense and landmark readers combined, no training | 3.37 / 3.68 / 4.75 | 3.93 |
| U-Net (reference, seed 0 only) | 3.64 | - |

- **Two further readers, both rejected on the range split** (`results/clip_landmarks_v1/`,
  `results/clip_two_readers_v1/`, diagnoses in `results/clip_readers_diagnosis_v1/`; rules written before their
  results). A landmark reader predicts fourteen corner points as heatmaps (the nose, the fuselage end, and the root
  and tip corners of the wing and the tail), with exact targets re-rendered from each drawing's seed, and converts
  them analytically to the same planform numbers. It was lower than the dense reader in no seed (table above). With
  the true nose and the four root corners hidden under the fuselage in place of its predictions, its error falls to
  1.86 / 1.63 / 1.65: these five points carry most of its loss. A training-free combination then took the nose and
  the wing-root edges from the dense reader and the other points from the landmark reader. Against the true geometry
  it is closer than the dense reader on 10, 9 and 10 of the 11 planform numbers, yet its static-margin error is
  lower in one seed only. On the same records the dense reader places the centre of gravity 2.4-3.9 % MAC too far
  forward (the structural masses sit at its perceived positions), which offsets part of its forward neutral-point
  bias; the combination's centre of gravity is closer to the truth, but less of its neutral-point bias is offset.
  More accurate parts did not give a more accurate margin. Neither reader went on to a final test. A second
  range-split run of the dense reader with its weights saved, which the combination used, gave results identical to
  the first (`results/clip_dense_v1_rerun/`).
- **What this shows.** Dense prediction followed by explicit measurement improved the CLIP reader on the synthetic
  shape shift far more than any change to the pooled regression did. The comparison does not separate the spatial
  features from the other differences (the supervision and the head), and earlier results on the main splits had
  informed the direction, so a freshly generated evaluation set would give the cleaner confirmation.
