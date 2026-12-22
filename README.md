# A multimodal CLIP stability assistant for small UAVs (YZM5110 practical project)

**Input, read together by one model:** a top-view drawing of a small fixed-wing UAV (clean or hand-drawn) and its parts list in
text: the wingspan (the scale), the masses of the structural parts (their positions come from the drawing), and the mass and
position of each payload part (motor, battery, camera, avionics). The list may follow the generated template or be written in
English or Turkish sentences in any order, with g, kg, oz, lb and mm, cm, m, in, ft.

**Output:** centre of gravity, neutral point, static margin, stable or not, the allowed centre-of-gravity range for a 5-25 %
margin, the battery position for a 10 % margin and whether it fits, and contradictions between the list and the drawing. A
reading-quality gate refuses drawings it flags as unreliable and asks for a few planform numbers instead. With only the drawing the
assistant says where to balance the aircraft; with only text that gives the planform it needs no drawing.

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
| Our earlier CLIP reader of the drawing alone; rules read the list | 3.5 | 6.1 |
| U-Net in its place | 2.8 | 5.7 |
| CLIP end to end without physics, fine-tuned / frozen | 4.5 / 8.1 | 12.2 / 13.1 |

"Unseen" means wings and tails beyond the training ranges; nothing similar was added to the training data.

**What to send it:** a plain top view of one aircraft, to scale, nose up, on a light background; the sheet may have any format. A hand
sketch in the style of `examples/`, outlines from a slide or a CAD program, and coloured or grey shapes all work. Photographs, light
lines on a dark background and drawings on their side are as a rule refused, not guessed. All training data are synthetic. Of nine real technical
drawings (CAD three-views with ribs, dimension lines and labels) the model read six within 15 % of the chord, but its gate passed only
two; for such a drawing, type the planform into the text (`examples/uav_planform.txt`).

Write the list in the form of `examples/uav_text.txt`: in that form every part is read, whatever its name. Ordinary sentences work too,
English or Turkish (`examples/uav_text_tr.txt`), but part names the model has never seen are often misread there, so check any warning
about the text. This is no chat assistant: it needs the numbers, says which ones are missing, and answers one question, in English. Say
"T-tail" or "low tail" in the list: a top view does not show it, and the answer gets better. The warning about the wingspan is a question,
not a verdict: it was wrong for three of four real aircraft (`results/real_aircraft_v1/`), whose structures are heavier for their area
than any in the training data.

**Scope:** first-order, 2D planform, longitudinal static stability. Not covered: lateral and dynamic stability, the pitching moment of
the fuselage and of camber, configurations other than conventional and T-tails, photographs. It is a design aid, not a proof of flight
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

None of the three needs the dataset, any training or a download. The report is `report/report.md`; more tables of the earlier
experiments are in `report/tables.md`.

## Setup

Needs Python 3.12 or newer (the pinned NumPy, SciPy and scikit-learn require it); tested with Python 3.12 and 3.13 on Linux and 3.13 on
Windows, CPU only. The library versions are pinned in `requirements.txt`.

```bash
# without the history, which also holds an earlier model's weights (about 350 MB, most of it the model)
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
it states no separate terms for the weights), so the assistant does not download CLIP.

## Reproducing the results

**Without the dataset or training, about a minute in all:** the table check above; the final test against the earlier readers, from the saved
predictions; the older main claim (the path through an explicit planform and physics against CLIP end to end, on unseen shapes); and
the assistant on five real aircraft with their teams' eleven parts lists:

```bash
python -m iha.eval_multimodal --what compare                   # means, spreads and paired intervals over three seeds
python -m iha.eval_claim --pred-dir results/baselines_v3       # 49.0 % lower [40.7, 56.7]; "holds: True"
python -m iha.eval_real_aircraft --out build/real_aircraft     # 10 of 11 lists answered, 4.4 points from the teams' margins (median)
```

**From scratch.** The commands below write to the original output paths and can overwrite the saved results and the pinned weights; use a
separate copy of the repository to compare. They are written for Bash and grouped by experiment, not one unattended script. Comments in the
code that say "decision N" refer to the project's internal decision log, which is not published.

### Data and the multimodal model

```bash
# synthetic data with physics labels (about 3 min on 4 CPU cores; seeded)
python -m iha.dataset --out data/iha_v1 --n 2000 --n-ood 300 --layouts 2 --seed 1
# the starting point of the image tower: the dense CLIP reader of the drawing alone (25-35 min per run)
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v1 --seed $s \
  --model-out weights/clip_dense_range_seed$s.pt; done
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_final_v1 --seed $s --final; done
# the exam (criterion M): trained on aspect ratios up to 10, scored on 10-12, training aircraft only (45-50 min per run)
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part range --seed $s --redraw 0.85 --tag _redraw; done
python -m iha.multimodal --data data/iha_v1 --part range --seed 0                                 # the other candidate: the dataset's own drawings
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part range --seed $s --redraw 0.85 --no-margin-loss --tag _redraw_nomargin; done  # ablation
python -m iha.eval_multimodal --data data/iha_v1 --what parts                                     # parts of the image side taken out
# the final test: trained on all training aircraft, the test and unseen-shape splits scored once
for s in 0 1 2; do python -m iha.multimodal --data data/iha_v1 --part final --seed $s --redraw 0.85; done
python -m iha.soft_measure --data data/iha_v1                                                     # the measurement alone, on exact masks
# the confirmation: new aircraft from another seed, the finished models (all seeds, with the dense reader and the U-Net), scored once
python -m iha.dataset --out data/iha_fresh --n 2000 --n-ood 300 --layouts 2 --seed 3
python -m iha.eval_fresh --data data/iha_v1 --fresh data/iha_fresh --out results/fresh_v1
for w in tokens gate text robustness advice sources failures; do python -m iha.eval_multimodal --data data/iha_v1 --what $w; done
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

### The comparison with CLIP end to end (claim I2), controls and the U-Net

```bash
U=results/seg_v3/unet.pt
python -m iha.segment --data data/iha_v1 --out results/seg_v3 --epochs 10 --seed 0 --size 256 --base 12      # the U-Net, about 50 min
# all methods on one split, paired: text only, image only, end to end (and ablations), classical, explicit planform with the formula
# and with the VLM, true planform, shuffled labels; per-item predictions, bootstrap intervals, P50/P95
for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet $U --split $sp --style sketch --out results/baselines_v3; done
python -m iha.eval_claim --pred-dir results/baselines_v3
# three training seeds; seed 0 is the run above
for s in 1 2; do
  python -m iha.segment --data data/iha_v1 --out results/seg_v3_seed$s --epochs 10 --size 256 --base 12 --seed $s
  for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet results/seg_v3_seed$s/unet.pt \
    --split $sp --style sketch --seed $s --out results/baselines_v3_seed$s; done
  python -m iha.eval_claim --pred-dir results/baselines_v3_seed$s
done
python -m iha.eval_seeds --runs results/baselines_v3 results/baselines_v3_seed1 results/baselines_v3_seed2 \
  --out results/seeds_v2/seed_spread.json
for s in 0 1 2; do python -m iha.clip_finetune --data data/iha_v1 --out results/clip_ft_v2 --seed $s --threads 4; done  # end to end, fine-tuned
python -m iha.eval_mapping --data data/iha_v1 --unet $U --pred results/baselines_v3 --out results/mapping_v2  # why physics carries over
python -m iha.eval_mapping --data data/iha_v1 --out results/mapping_v2 --formula-bias
python -m iha.eval_learning_curve --data data/iha_v1 --out results/learning_curve_v2           # more data for the end-to-end model?
python -m iha.eval_stages --pred results/baselines_v3/predictions_test_sketch.csv --out results/stages_v2
python -m iha.eval_perception --data data/iha_v1 --model $U --split val --out results/perception_v3
python -m iha.eval_system --data data/iha_v1 --unet $U --split test --out results/system_v2     # follow the battery advice
python -m iha.eval_conflict --data data/iha_v1 --split test --style sketch --unet $U --out results/conflict_v2
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --out results/robustness_v2
python -m iha.eval_resources --data data/iha_v1 --unet $U --out results/resources_v1
python -m iha.eval_sensitivity --data data/iha_v1 --split test --out results/sensitivity_v1
python -m iha.eval_sensitivity --data data/iha_v1 --split val --out results/sensitivity_v1 --tail-height
# the U-Net's reading-quality gate (data/iha_v1_corrupt is written by iha.eval_robustness)
python -m iha.gate --data data/iha_v1 --unet $U --out results/gate_v1
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --kinds noise15 noise40 saltpepper --out results/robustness_gate_v1
python -m iha.eval_gate --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet $U --pred results/baselines_v3 \
  --pred-corrupt results/robustness_v2 --pred-extra results/robustness_gate_v1 --out results/gate_v1
python -m iha.error_examples --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet $U --pred results/baselines_v3 \
  --pred-corrupt results/robustness_v2 --out results/error_examples_v2
python -m iha.demo --reader unet --save results/demo_v1/scenes.json
# the rule-based reader of the lists: 20 frozen texts by Claude, 20 by a second author, the typed planform, real aircraft
python -m iha.eval_freetext --part parse --label first_run
python -m iha.eval_freetext --part parse --cases tests/freetext_cases_gemini.json --label gemini_first_run
python -m iha.eval_freetext --part typed --data data/iha_v1
python -m iha.eval_freetext --part real
```

### Earlier CLIP readers of the drawing alone

```bash
python -m iha.clip_hybrid --data data/iha_v1 --out results/clip_hybrid_v2                       # frozen CLIP reads the planform
# fine-tuned, and its variants (23-45 min per run)
for s in 0 1 2; do python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed $s --threads 4; done
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --head tokens --select-only
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --blocks 8 --select-only --model-out b8_seed0.pt
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --blocks 8 --from-model b8_seed0.pt
for s in 1 2; do python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed $s --blocks 8 --threads 4; done
# the range exam (trained on aspect ratios up to 10, scored on 10-12, training aircraft only)
python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design split
for d in "--head pooled --blocks 4" "--head tokens --blocks 4" "--head pooled --blocks 8"; do
  python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design clip $d; done
python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design unet
# more training aircraft, the range fixed; then twice the aircraft on the final splits
python -m iha.dataset --out data/iha_s2 --n 2000 --n-ood 300 --layouts 2 --seed 2
python -m iha.eval_range_split --design combine --data data/iha_v1 --extra data/iha_s2 --out data/iha_curve
for n in 245 490 980 1960; do for s in 0 1 2; do python -m iha.eval_range_split --data data/iha_curve \
  --out results/data_curve_v1 --design curve --size $n --blocks 8 --seed $s; done; done
python -m iha.eval_range_split --data data/iha_curve --out results/data_curve_v1 --design oracle --blocks 8
for s in 0 1 2; do python -m iha.clip_ft_hybrid --data data/iha_curve --out results/clip_ft_hybrid_x2_v1 --seed $s --blocks 8 --threads 4; done
python -m iha.eval_leakage --data data/iha_curve --out results/leakage_x2_v1
# LP-FT, WiSE-FT and attention pooling: the range exam, then the final splits (a description, not a selection)
for s in 0 1 2; do
  python -m iha.eval_range_split --data data/iha_v1 --out results/clip_methods_v1 --design clip --head pooled --blocks 8 --lpft --seed $s
  python -m iha.eval_range_split --data data/iha_v1 --out results/clip_methods_v1 --design clip --head attn --blocks 8 --seed $s
  python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_methods_v1 --seed $s --blocks 8 --threads 4 --lpft --wise-extra 0.5
  python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_methods_v1 --seed $s --blocks 8 --threads 4 --head attn
done
# the dense reader's other candidate, two further readers (all rejected on the exam) and why they failed
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v2 --seed $s --compress 0.75; done
for s in 0 1 2; do python -m iha.clip_landmarks --data data/iha_v1 --out results/clip_landmarks_v1 --seed $s; done
python -m iha.clip_two_readers --data data/iha_v1 --check-true-inputs inner
for s in 0 1 2; do python -m iha.clip_two_readers --data data/iha_v1 --seed $s; done
python -m iha.eval_clip_readers --data data/iha_v1 --what components
for s in 0 1 2; do for w in np_cg oracle; do python -m iha.eval_clip_readers --data data/iha_v1 --what $w --seed $s; done; done
# the dense reader on the other items: its gate, damaged drawings, battery advice, contradictions, resources, real drawings
for w in gate robustness advice conflicts; do python -m iha.eval_clip_path --data data/iha_v1 --what $w; done
python -m iha.eval_resources --data data/iha_v1 --paths clip_dense --out results/clip_path_v1
python -m iha.eval_clip_path --what real --real-drawings EARLIER_DIR DRAWINGS_DIR
python -m iha.clip_dense --out results/clip_dense_final_v1 --seed 0 --real-drawings EARLIER_DIR DRAWINGS_DIR
# a first two-tower attempt (the student's branch): the list's embedding conditions the mask decoder; it raised the error
python -m iha.clip_multimodal --data data/iha_v1 --dense-checkpoint weights/clip_dense_range_seed0.pt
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
# a randomised technical-drawing style and real drawings (PDF_DIR: the teams' reports, which are not redistributed)
python -m iha.dataset --out data/iha_v1 --add-style technical --seed 1
python -m iha.segment --data data/iha_v1 --out results/seg_tech_v1 --epochs 10 --seed 0 --size 256 --base 12 --styles drawing,sketch,technical
python -m iha.gate --data data/iha_v1 --unet results/seg_tech_v1/unet.pt --out results/gate_tech_v1 --styles sketch,drawing,technical
python -m iha.real_examples --out results/real_v4 --stage-c-dr PDF_DIR DRAWINGS_DIR EARLIER_DIR --unet results/seg_v3/unet.pt \
  --unet-new results/seg_tech_v1/unet.pt --gate-new results/gate_tech_v1/thresholds.json
for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet results/seg_tech_v1/unet.pt \
  --split $sp --style sketch --seed 0 --out results/baselines_tech_v1; done
```

### Tables and tests

```bash
python report/make_tables.py --baselines results/baselines_v3/summary_test_sketch.json results/baselines_v3/summary_ood_sketch.json \
  --system results/system_v2/system_test_sketch_unet_vlm.json --clip-ft results/clip_ft_v2/summary_sketch_seed0.json --report-tables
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
  records and drawings on a small set), the weights of the other seeds and of the earlier CLIP readers, and the teams' design reports and
  drawings (the numbers taken from them are in `iha/real_examples.py` and `iha/eval_real_aircraft.py`; the drawings are identified by their
  SHA-256).

## Code

| Path | Content |
|---|---|
| `iha/` | the assistant (`assistant.py`), the demo (`demo.py`), the model (`multimodal.py`, `soft_measure.py`, `partslist.py`), geometry sampler, drawings, dataset, physics labels, baselines, earlier CLIP readers, evaluation scripts |
| `weights/` | the model's weights in four parts (`iha/weights.py` joins and checks them) |
| `aero/` | verification of the stability physics (VLM against analytic results), AVL wrapper |
| `results/` | saved results (JSON, CSV), listed in `results/README.md`; the model's are in `results/multimodal_v1/` and `results/fresh_v1/` |
| `report/` | the report, its table and figure generators |
| `examples/` | the small runnable example and the demo's inputs |
| `tests/` | tests |
