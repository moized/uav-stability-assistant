# A multimodal CLIP stability assistant for small UAVs (YZM5110 practical project)

**Input, read together by one model:** a top-view drawing of a small fixed-wing UAV (clean, hand-drawn, or a phone's photo of a drawing on paper) and its parts list in
text: the wingspan (the scale), the masses of the structural parts (their positions come from the drawing), and the mass and
position of each payload part (motor, battery, camera, avionics). The list may follow the generated template or be written in
English or Turkish sentences in any order, with g, kg, oz, lb and mm, cm, m, in, ft.

**Output:** centre of gravity, neutral point, static margin, stable or not, the allowed centre-of-gravity range for a 5-25 %
margin, the battery position for a 10 % margin and whether it fits, and contradictions between the list and the drawing. A
reading-quality gate refuses drawings it flags as unreliable and asks for a few planform numbers instead. With only the drawing the
assistant says where to balance the aircraft; with only text that gives the planform it needs no drawing.

**The other direction:** a request in ordinary words in, a balanced UAV out, as a design sheet; or your own drawing in, corrected. Either aircraft can then be
changed by talking about it: "battery 700 g", "marj %15 olsun", "make the wing longer" (`python -m iha.studio` opens a page for all this in your browser).

**The model** (`iha/multimodal.py`) has both towers of CLIP ViT-B/32, trained together on drawings and parts lists:

1. *See.* The image tower finds wing, tails and fuselage; the edges are refined on the drawing's own pixels and measured below one
   pixel (`iha/soft_measure.py`).
2. *Read.* The text tower reads the whole list piece by piece and decides what every number means. The digits are copied, never
   generated.
3. *Match.* CLIP's similarity connects each mass with the part of the drawing it belongs to, which gives its position.
4. *Check.* The masses and the drawn proportions together imply a wingspan. When the written one disagrees, the assistant says so;
   when it is missing, the assistant offers the estimate.
5. *Compute.* The centre of gravity from the matched masses, the neutral point from a vortex-lattice solver (AeroSandbox VLM). In
   training a differentiable formula stands in for the solver, and the static margin's error goes back into both towers.

| Median static-margin error, % of the mean chord (means of three seeds) | Familiar shapes | Unseen shapes |
|---|---|---|
| **This model: drawing and list** | **1.9** | **3.2** |
| This model on newly generated aircraft, scored once after the final test | 1.9 | 3.3 |
| The same model without the list | 22.9 | 44.2 |
| The same model without the drawing | 20.2 | 30.3 |
| CLIP reading the drawing alone; rules read the list | 3.5 | 6.1 |
| The same, reading the drawing as finely as this model | 1.9 | 3.4 |
| U-Net in CLIP's place | 2.8 | 5.7 |
| Classical image processing and the textbook formula (on the 94 / 93 % of the drawings it reads) | 4.7 | 7.2 |
| CLIP end to end without physics, fine-tuned / frozen | 4.5 / 8.1 | 12.2 / 13.1 |

"Unseen" means wings and tails beyond the training ranges; nothing similar was added to the training data.

**Where the lower error comes from:** from reading the drawing more finely (sharper edges, measurement below one pixel, training drawings drawn anew), not from
reading both inputs with one model. With the same fine reading, CLIP for the drawing plus rules for the list is just as good: 1.87 against 2.04 on the exam,
3.37 against 3.18 on the unseen shapes of the final test (`results/finer_clip_v1/`). What the one model adds is that it reads unknown part names better than the rules, and that its text tower drives the drawing from words.

**What to send it:** a plain top view of one aircraft, to scale, nose up, on a light background; the sheet may have any format. A hand
sketch in the style of `examples/`, outlines from a slide or a CAD program, and coloured or grey shapes all work. So does a photo of a drawing on
paper, taken with a phone (JPG or PNG): the whole sheet in view, dark lines on plain paper, no flash (`iha/photo.py` lays the sheet flat and keeps only
the lines; tested on simulated photos). Photos of real aircraft, light
lines on a dark background and drawings on their side are as a rule refused, not guessed. All training data are synthetic. Of nine real technical
drawings (CAD three-views with ribs, dimension lines and labels) the model read six within 15 % of the chord, but its gate passed only
two; for such a drawing, type the planform into the text (`examples/uav_planform.txt`).

Write the list in the form of `examples/uav_text.txt`: in that form every part is read, whatever its name. Ordinary sentences work too,
English or Turkish (`examples/uav_text_tr.txt`), but part names the model has never seen are often misread there, so check any warning
about the text. The check itself is no conversation: it needs the numbers, says which ones are missing, and answers in English. Say
"T-tail" or "low tail" in the list: a top view does not show it, and the answer gets better. The warning about the wingspan is a question,
not a verdict: it was wrong for three of four real aircraft (`results/real_aircraft_v1/`), whose structures are heavier for their area
than any in the training data.

**On real aircraft it was too optimistic.** For eight real parts lists the team's own margin is known; the assistant's was higher every time, by 0.7-7.2 % of the mean
chord (median 4.4). Plan for a few per cent more than you need, and write "low tail" in the list if the aircraft has one (median then 1.9).

**Scope:** first-order, 2D planform, longitudinal static stability. Not covered: lateral and dynamic stability, the pitching moment of
the fuselage and of camber, configurations other than conventional and T-tails, photographs of aircraft. It is a design aid, not a proof of flight
safety.

## Start here

After the setup below, run from the repository root:

```bash
python -m iha.assistant --image examples/uav_sketch.png --text-file examples/uav_text.txt
python -m iha.demo
python report/make_tables.py --check report/report.md
```

- **Example:** the assistant finds the aircraft unstable (margin -5 %; the true margin is -7.9 %) and advises moving the battery from
  90 to 57 cm from the nose (the true answer is 50 cm). The first run joins the model's weights from their four parts.
- **Demonstration:** twelve scenes in about 15-30 s on a CPU: the battery advice, the same list in free Turkish, a wrong and a missing
  wingspan, a noisy drawing, a hidden nose (a failure), one input only, a shape beyond the training ranges, and a real aircraft. Pictures go to
  `examples/demo_out/`; `examples/README.md` explains each scene, and `examples/demo_recording.mp4` is a captioned recording of the run. `--reader unet` runs seven scenes with the U-Net.
- **Check:** rebuilds the report's numeric tables from the saved results and compares them with the report.

None of the three needs the dataset, any training or a download. The report is `report/report.md`.

## Drawing a UAV, and correcting yours

The same model works in the other direction. Its text tower drives a *drawer* (`iha/draw/`): from a request in ordinary words, English or
Turkish, it draws an aircraft, physics balances it, and the assistant reads the finished drawing back.

```bash
# the whole assistant as a page in your browser (this computer only; stop it with Ctrl+C)
python -m iha.studio
# a sentence in, a UAV out: a design sheet with a picture, three views and the balance (build/drawn/sheet.png)
python -m iha.draw.design --text "Draw a UAV with a long slender wing and a T-tail. Wing 400 g, fuselage 700 g, tail 60 g, battery 500 g, motor 150 g. Static margin 10 %." --out build/drawn
# your drawing and list in, the corrected aircraft out (build/drawn/corrected.png)
python -m iha.draw.correct --image examples/nofit/uav_sketch.png --text-file examples/nofit/uav_text.txt --out build/drawn
# the same with a wish in words: only what the wish is about changes
python -m iha.draw.edit --image examples/uav_sketch.png --text-file examples/uav_text.txt --wish "a T-tail and a long slender wing" --out build/drawn
# a sentence, and then changes in your own words, English or Turkish (build/drawn/turn1.png, turn2.png, ...)
python -m iha.draw.talk --text "Wing 400 g, fuselage 700 g, tail 60 g, battery 500 g, motor 150 g. Margin 10 %." --then "battery 700 g" "marj %15 olsun" "make the wing longer" --out build/drawn
# five scenes of all this, one of them outside what it knows (ours: examples/drawn/)
python -m iha.draw.demo
```

![A UAV drawn from a sentence](examples/drawn/scene1.png)

What to write: masses with units, a static margin in per cent, a wingspan if you want one, and words about the shape: a long slender or a
short wide wing, tapered or rectangular, swept or not, a T-tail or a low tail, a large or a small tail, a long or a short fuselage. What you
leave out is chosen for you, and the sheet says so. A tail heavier than about half the wing is drawn in a usual size, with a note that it is heavy. The drawer knows one kind of aircraft, a wing with a tail behind it, in the sizes of the
training data (span 1.2-3.0 m). Asked for a flying wing, a V-tail or a quadcopter it still draws an ordinary UAV, and says that this is not what was asked for.

## Setup

Needs Python 3.12 or newer (the pinned NumPy, SciPy and scikit-learn require it); tested with Python 3.12 and 3.13 on Linux and 3.13 on
Windows, CPU only. The library versions are pinned in `requirements.txt`.

```bash
# without the history (about 370 MB, most of it the model)
git clone --depth 1 https://github.com/moized/uav-stability-assistant
cd uav-stability-assistant
# a virtual environment (system Python on e.g. Ubuntu 24.04 refuses pip installs; needs the python3-venv package)
python3 -m venv .venv && source .venv/bin/activate
# CPU-only PyTorch first (the default PyPI wheels pull in CUDA packages), then the rest
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

On Windows, in PowerShell (there the ordinary PyTorch wheels are CPU-only):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1          # if this is blocked, first: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r requirements.txt
```

## Using the assistant

```bash
python -m iha.assistant --image examples/uav_sketch.png --text-file examples/uav_text_tr.txt                     # the list in Turkish
python -m iha.assistant --image examples/uav_sketch.png                                                         # drawing only
python -m iha.assistant --text-file examples/uav_text.txt examples/uav_planform.txt --plot answer.png           # text only (read by rules), and a picture
python -m iha.assistant --image examples/uav_sketch.png --text-file examples/uav_text.txt --unet results/seg_v3/unet.pt   # the U-Net and rules
```

The answer is one line in plain words and the full result as JSON (`--brief`: the words only). Without the model's weights the assistant falls back to the U-Net for
the drawing and to rules for the list, and says so. `--solver analytic` replaces the VLM with the classical wing-tail formula, `--unet none`
the readers with a silhouette method, `--gate none` switches the reading-quality gate off.

## The model's weights

The model (the final test's seed-0 run) has a 308 MB weights file in half precision. GitHub takes files of at most 100 MB, so the
repository stores it in four parts, `weights/multimodal_final_seed0.pt.part1` to `.part4`. The first run joins them and checks the
SHA-256 (`5f3277f98198be095ff097e193a897db2729216f0b07478f5c89482918d23464`, the file the training run wrote); a damaged part is refused. `python -m iha.weights` does the same by hand. The file
holds both CLIP towers, trained from OpenAI's public CLIP ViT-B/32 release (the `openai/CLIP` repository's code is under the MIT licence;
it states no separate terms for the weights), so the assistant does not download CLIP. The drawer adds two files, `weights/drawer.pt`
(32 MB) and `weights/drawer_reader.pt` (2 MB), trained from scratch.

## Reproducing the results

**Without the dataset or training, about a minute in all:** the table check above; the final test against the other methods, from the
saved predictions; claim 1 with the U-Net as the reader, its first test (an explicit planform and physics against CLIP end to end, on
unseen shapes); and the assistant on five real aircraft with their teams' eleven parts lists:

```bash
python -m iha.eval_multimodal --what compare                   # means, spreads and paired intervals over three seeds
python -m iha.eval_claim --pred-dir results/baselines_v3       # 49.0 % lower [40.7, 56.7]; "holds: True"
python -m iha.eval_real_aircraft --out build/real_aircraft     # 10 of 11 lists answered, 4.4 points from the teams' margins (median)
```

**From scratch.** The commands below write to the original output paths and can overwrite the saved results and the pinned weights; use a
separate copy of the repository to compare. They are written for Bash and grouped by experiment, not one unattended script.

### Data and the model

```bash
# synthetic data with physics labels (about 3 min on 4 CPU cores; seeded)
python -m iha.dataset --out data/iha_v1 --n 2000 --n-ood 300 --layouts 2 --seed 1
# the range exam's split: training aircraft of aspect ratio up to 10 to learn from, 10-12 to be examined on
python -m iha.exam --data data/iha_v1 --out results/range_split_v1
# the image tower's first training stage: CLIP learns to read the drawing alone (25-35 min per run); also one of the methods compared
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v1 --seed $s \
  --model-out weights/clip_dense_range_seed$s.pt; done
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_final_v1 --seed $s --final; done
# the exam (claim 2): trained on aspect ratios up to 10, scored on 10-12, training aircraft only (45-50 min per run)
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part range --seed $s --redraw 0.85 --tag _redraw; done
python -m iha.multimodal --data data/iha_v1 --part range --seed 0                                 # the other candidate: the dataset's own drawings
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part range --seed $s --redraw 0.85 --no-margin-loss --tag _redraw_nomargin; done  # ablation
for s in 0 1 2; do python -m iha.eval_finer_clip --data data/iha_v1 --seed $s; done; python -m iha.eval_finer_clip --summary  # CLIP + rules, as fine
python -m iha.eval_one_input --data data/iha_v1                                                 # one input, read perfectly
python -m iha.eval_multimodal --data data/iha_v1 --what parts                                     # parts of the image side taken out
# the final test: trained on all training aircraft, the test and unseen-shape splits scored once
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part final --seed $s --redraw 0.85; done
for s in 0 1 2; do python -m iha.eval_finer_clip --data data/iha_v1 --part final --seed $s; done  # CLIP + rules, as fine
python -m iha.soft_measure --data data/iha_v1                                                     # the measurement alone, on exact masks
# the confirmation: new aircraft from another seed, the finished models (all seeds, with the image-only CLIP and the U-Net), scored once
python -m iha.dataset --out data/iha_fresh --n 2000 --n-ood 300 --layouts 2 --seed 3
python -m iha.eval_fresh --data data/iha_v1 --fresh data/iha_fresh --out results/fresh_v1
python -m iha.eval_finer_clip --data data/iha_v1 --fresh data/iha_fresh; python -m iha.eval_finer_clip --part final --summary
for w in tokens gate text robustness advice sources failures; do python -m iha.eval_multimodal --data data/iha_v1 --what $w; done
for sp in test ood; do python -m iha.eval_photo --data data/iha_v1 --split $sp --out results/photo_v1/$sp.json; done             # simulated phone photos
python -m iha.eval_multimodal --what real --real-drawings EARLIER_DIR DRAWINGS_DIR                # nine real drawings (not redistributed)
python -m iha.eval_resources --data data/iha_v1 --paths clip_multimodal --out results/multimodal_v1
python -m iha.eval_real_aircraft --models weights/multimodal_final_seed{0,1,2}.pt                  # five real aircraft, eleven parts lists
python -m iha.eval_real_aircraft --lists --models weights/multimodal_final_seed{0,1,2}.pt && python -m iha.eval_real_aircraft --example
python -m iha.demo --save results/multimodal_v1/demo_scenes.json --out report/figures/demo        # the scenes and Figure 3
python report/make_figures.py                                                                     # Figures 1 and 2
python -m iha.eval_leakage --data data/iha_v1 --out results/leakage_v1                            # nothing of the evaluation data in training
```

A run that stops goes on from its last finished epoch when the command is given again. A retrained model will be close to ours but not
identical: how parallel sums are rounded depends on the machine and its load, and such small differences grow during training.

### The drawer

```bash
# 24,000 new aircraft from the familiar ranges, three requests in words for each, and what the frozen text tower makes of them (about 30 min, 1.3 GB)
python -m iha.draw.data pool --out data/drawer --n 24000 --seed 101
python -m iha.draw.data text --out data/drawer --per 3
# two small heads say what every number and every word about the shape means (about 10 min)
python -m iha.draw.reader numbers --data data/drawer --out weights/drawer_reader.pt
python -m iha.draw.reader words --data data/drawer --out weights/drawer_reader.pt
# the drawer. The weights with the lowest loss on 600 aircraft kept back stay (step 4500, after 27 min; we stopped the run by hand at step 6500);
# then ten minutes with a small learning rate
python -m iha.draw.drawer train --data data/drawer --reader weights/drawer_reader.pt --out build/drawer_stage1.pt --steps 60000 --minutes 75 --threads 3
python -m iha.draw.drawer train --data data/drawer --reader weights/drawer_reader.pt --start build/drawer_stage1.pt --drop 0.15 --lr 2e-4 --seed 1 \
  --out weights/drawer.pt --steps 60000 --minutes 10 --threads 3
# its tests, scored once: masses and a margin, overlap with existing aircraft, words, five real aircraft, corrected drawings, wishes
D="--drawer weights/drawer.pt --reader weights/drawer_reader.pt"
python -m iha.draw.evaluate a1 $D --pool data/drawer --data data/iha_v1 --split test --read-back --out results/drawer_v1/a1_test.json
for sp in test ood; do python -m iha.draw.evaluate a2 $D --pool data/drawer --data data/iha_v1 --split $sp --out results/drawer_v1/a2_$sp.json; done
python -m iha.draw.evaluate a3 $D --pool data/drawer --data data/iha_v1 --split test --out results/drawer_v1/a3_test.json
python -m iha.draw.evaluate real $D --pool data/drawer --out results/drawer_v1/real.json
python -m iha.draw.evaluate_fix --data data/iha_v1 --split test --out results/drawer_v1/fix_test.json
python -m iha.draw.evaluate_edit $D --data data/iha_v1 --split test --out results/drawer_v1/edit_test.json
python -m iha.draw.evaluate_talk --data data/iha_v1 --split test --patterns new --out results/drawer_v1/talk_test.json                 # changes by talking
python -m iha.draw.demo --out examples/drawn --json results/drawer_v1/demo.json                   # the five scenes
python report/figure_drawn.py                                                                     # the report's figure of a drawn UAV
```

### The existing methods it is compared with

```bash
U=results/seg_v3/unet.pt
for s in 0 1 2; do python -m iha.clip_finetune --data data/iha_v1 --out results/clip_ft_v2 --seed $s --threads 4; done       # CLIP end to end, fine-tuned
python -m iha.segment --data data/iha_v1 --out results/seg_v3 --epochs 10 --seed 0 --size 256 --base 12                      # the U-Net, about 50 min
# the others on one split, paired: one input alone, CLIP end to end (frozen), classical, U-Net with the formula and with the VLM,
# true planform, shuffled labels; per-item predictions, bootstrap intervals, P50/P95
for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet $U --split $sp --style sketch --out results/baselines_v3; done
python -m iha.eval_claim --pred-dir results/baselines_v3                                                                     # claim 1
# three training seeds; seed 0 is the run above
for s in 1 2; do
  python -m iha.segment --data data/iha_v1 --out results/seg_v3_seed$s --epochs 10 --size 256 --base 12 --seed $s
  for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet results/seg_v3_seed$s/unet.pt \
    --split $sp --style sketch --seed $s --out results/baselines_v3_seed$s; done
  python -m iha.eval_claim --pred-dir results/baselines_v3_seed$s
done
python -m iha.eval_seeds --runs results/baselines_v3 results/baselines_v3_seed1 results/baselines_v3_seed2 \
  --out results/seeds_v2/seed_spread.json
python -m iha.eval_mapping --data data/iha_v1 --unet $U --pred results/baselines_v3 --out results/mapping_v2                  # why physics
# the image-only CLIP in the assistant's place: its gate, damaged drawings, battery advice, contradictions, resources, real drawings
for w in gate robustness advice conflicts; do python -m iha.eval_clip_path --data data/iha_v1 --what $w; done
python -m iha.eval_resources --data data/iha_v1 --paths clip_dense --out results/clip_path_v1
python -m iha.eval_clip_path --what real --real-drawings EARLIER_DIR DRAWINGS_DIR
python -m iha.clip_dense --out results/clip_dense_final_v1 --seed 0 --real-drawings EARLIER_DIR DRAWINGS_DIR
# the U-Net in the assistant's place (data/iha_v1_corrupt is written by iha.eval_robustness)
python -m iha.eval_system --data data/iha_v1 --unet $U --split test --out results/system_v2                                  # follow the battery advice
python -m iha.eval_conflict --data data/iha_v1 --split test --style sketch --unet $U --out results/conflict_v2
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --out results/robustness_v2
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --kinds noise15 noise40 saltpepper --out results/robustness_gate_v1
python -m iha.gate --data data/iha_v1 --unet $U --out results/gate_v1
python -m iha.eval_gate --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet $U --pred results/baselines_v3 \
  --pred-corrupt results/robustness_v2 --pred-extra results/robustness_gate_v1 --out results/gate_v1
python -m iha.eval_resources --data data/iha_v1 --unet $U --out results/resources_v1
python -m iha.demo --reader unet --save results/demo_v1/scenes.json
# the rule-based reader of the lists: 20 frozen texts by Claude, 20 by a second author, the typed planform, real aircraft
python -m iha.eval_freetext --part parse --label first_run
python -m iha.eval_freetext --part parse --cases tests/freetext_cases_gemini.json --label gemini_first_run
python -m iha.eval_freetext --part typed --data data/iha_v1
python -m iha.eval_freetext --part real
```

### Physics and real aircraft

```bash
python -m aero.verify       # analytic checks, panel convergence, moment transfer, second method -> results/aero_verification.json
# optional second solver, AVL 3.52 (needs gfortran, gcc, make, libx11-dev); export AVL_BIN before iha.dataset, in the same shell
bash aero/build_avl.sh /tmp/avl_build && export AVL_BIN=/tmp/avl_build/AVL3.52rel09032025/bin/avl
python -m iha.eval_avl_labels --data data/iha_v1 --pred-dir results/baselines_v3 --out results/avl_labels_v2
# neutral points and centres of gravity from the teams' published numbers (iha/real_examples.py, with page references)
python -m iha.real_examples --out results/real_v2
python -m iha.real_examples --out results/real_v3 --stage-a --stage-b
python -m iha.real_examples --out results/real_v3 --mesh-refinement
# the U-Net on nine real drawings, beside a second one trained on technical drawings too (PDF_DIR: the teams' reports, not redistributed)
python -m iha.dataset --out data/iha_v1 --add-style technical --seed 1
python -m iha.segment --data data/iha_v1 --out results/seg_tech_v1 --epochs 10 --seed 0 --size 256 --base 12 --styles drawing,sketch,technical
python -m iha.gate --data data/iha_v1 --unet results/seg_tech_v1/unet.pt --out results/gate_tech_v1 --styles sketch,drawing,technical
python -m iha.real_examples --out results/real_v4 --stage-c-dr PDF_DIR DRAWINGS_DIR EARLIER_DIR --unet results/seg_v3/unet.pt \
  --unet-new results/seg_tech_v1/unet.pt --gate-new results/gate_tech_v1/thresholds.json
```

### Tables and tests

```bash
python report/make_tables.py                            # the report's numeric tables, from the saved results
python report/make_tables.py --check report/report.md
python -m pytest -q         # all tests (the AVL test runs when AVL_BIN points to the AVL binary)
```

## Resources and limits of reproducibility

- **Hardware.** Everything ran on a 4-core CPU with AMX instructions and without a GPU; without AMX, training CLIP takes longer. The
  assistant with its model needs 1.9 GiB of memory at query time (`results/multimodal_v1/`), with the U-Net 0.4 GiB; the end-to-end model
  up to 1.6 GiB while CLIP loads (`results/resources_v1/`). The generated dataset with its caches takes about 0.2 GB.
- **Downloads.** Python packages. For training only: OpenAI's CLIP ViT-B/32 weights, fetched by open_clip 4.3.0 from the Hugging Face Hub
  (`timm/vit_base_patch32_clip_224.openai`, snapshot `a6f597a30f7b82c51704746581f9a4e41421e878`, file `open_clip_model.safetensors` with
  SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`; the code does not pin that revision), and the AVL source from
  web.mit.edu. Nothing calls an external service at run time: no API, no language model.
- **Not in the repository.** The synthetic dataset (`python -m iha.dataset` regenerates it from its seed; two runs gave byte-identical
  records and drawings on a small set), the weights of the other seeds and of the image-only CLIP, and the teams' design reports and
  drawings (the numbers taken from them are in `iha/real_examples.py` and `iha/eval_real_aircraft.py`; the drawings are identified by their
  SHA-256).

## Code

| Path | Content |
|---|---|
| `iha/` | the assistant (`assistant.py`), the demo (`demo.py`), the model (`multimodal.py`, `soft_measure.py`, `partslist.py`), geometry sampler, drawings, dataset, physics labels, the methods compared, evaluation scripts; the page (`studio.py`) |
| `iha/draw/` | the other direction: requests in words, the drawer, balance by physics, corrected drawings, wishes, design sheets, their training and evaluation |
| `weights/` | the model's weights in four parts (`iha/weights.py` joins and checks them), and the drawer's |
| `aero/` | verification of the stability physics (VLM against analytic results), AVL wrapper |
| `results/` | saved results (JSON, CSV), listed in `results/README.md`; the model's are in `results/multimodal_v1/` and `results/fresh_v1/`, the drawer's in `results/drawer_v1/` |
| `report/` | the report, its table and figure generators |
| `examples/` | the small runnable example and the demo's inputs |
| `tests/` | tests |
