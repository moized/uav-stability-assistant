# A CLIP-based stability assistant for small UAVs (YZM5110 practical project)

**Input:** a top-view drawing of a small fixed-wing UAV (clean drawing or hand-drawn sketch) and a short text:
wingspan (the scale), the masses of the structural parts (their positions come from the drawing), and the mass and
position of each payload part (motor, battery, camera, avionics). The text may follow the generated template or be
English or Turkish sentences in any order, with the supported units (g, kg, oz, lb; mm, cm, m, in, ft), read by
fixed rules. With only the drawing, the assistant says where to
balance the aircraft; with only text that gives the planform (chords, positions, spans), it needs no drawing.
The drawing is read by CLIP's image encoder, fine-tuned to decode it into a mask of fuselage, wing and tails (the
dense CLIP reader); a small U-Net without CLIP is the reference reader. Both were trained on synthetic drawings: a CAD
three-view with ribs, dimension lines and labels is often misread or refused, and the reading-quality gate does not
catch every misreading of a real drawing (two of nine in our test), so for such a drawing, type the planform into the
text instead (`examples/uav_planform.txt`).

**Output:** centre of gravity, neutral point, static margin, stable or not, inside the 5-25 % band or not, the
allowed centre-of-gravity range for that band with its ideal point (10 % margin), the battery position for a 10 %
margin and whether it fits in the fuselage, and conflicts between the text and the drawing. A reading-quality gate
refuses drawings it flags as unreliable and asks for the planform numbers instead; some failures, such as a hidden
nose, can still pass it.

Two paths are compared on the same data and the same test split:

- **Hybrid (the assistant):** a planform reader turns the drawing into a mask and the planform is measured from it:
  the dense CLIP reader (CLIP ViT-B/32 patch features decoded into five classes; the assistant's reader), or the
  U-Net (the reference without CLIP, and the reader of the main claim). A vortex-lattice solver (AeroSandbox VLM)
  computes the neutral point; the centre of gravity comes from the text masses and the perceived part positions.
- **End-to-end:** a CLIP ViT-B/32 image embedding (frozen, or with its last four blocks fine-tuned on our drawings)
  and the numbers parsed from the text go into a small MLP that predicts the static margin directly (no physics at
  inference).

Scope: first-order, 2D planform, longitudinal static stability. Not covered: lateral and dynamic stability, the
fuselage's and the airfoil camber's contribution to the pitching moment, configurations other than conventional
and T-tails, photographs.

## Start here

This repository holds the assistant with its trained readers (the dense CLIP reader and the U-Net), a small runnable
example, the synthetic-data generator, the evaluation code, the saved results and the report. After the setup below,
run from the repository root:

```bash
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)"
python -m iha.demo
python report/make_tables.py --check report/report.md
```

- **Example:** the dense CLIP reader reads the drawing; the assistant finds the aircraft unstable (margin -7 %; the
  true margin is -7.9 %) and advises moving the battery from 90 to 51 cm from the nose (the true answer is 50 cm). The
  first run joins the CLIP reader's weights from their four parts (below). With `--unet results/seg_v3/unet.pt` the
  U-Net reads it instead: margin -5 %, battery to 57 cm.
- **Demonstration:** eight scenes in about 30 s on a CPU, including two drawings the reading-quality gate refuses;
  pictures go to `examples/demo_out/`.
- **Check:** rebuilds the report's numeric tables from the saved results and compares them with the report.

None of the three needs the dataset, any training or a download: the CLIP reader's weights are in the repository and hold its whole image tower, so CLIP's original weights are not fetched. The report is `report/report.md` (full tables in
`report/tables.md`); the example and the demonstration are explained in `examples/README.md`.

## Setup

Needs Python 3.12 or newer (the pinned NumPy, SciPy and scikit-learn require it); tested with Python 3.12 and 3.13
on Linux, CPU only. Run every command from the repository root in Bash; the
library versions are pinned in `requirements.txt`.

```bash
# a virtual environment (system Python on e.g. Ubuntu 24.04 refuses pip installs; needs the python3-venv package)
python3 -m venv .venv && source .venv/bin/activate
# CPU-only PyTorch first (the default PyPI wheels pull in CUDA packages), then the rest
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# optional, only for the independent-label check: AVL 3.52 (needs gfortran, gcc, make, libx11-dev). Export AVL_BIN
# before generating the dataset, in the same shell; the example, the demonstration and the main comparison skip it
bash aero/build_avl.sh /tmp/avl_build
export AVL_BIN=/tmp/avl_build/AVL3.52rel09032025/bin/avl
```

Comments in the code that say "decision N" refer to the project's internal decision log, which is not published.

## The CLIP reader's weights

The assistant's dense CLIP reader (the final test's seed-0 model, `iha/clip_dense.py`) has a 353 MB weights file.
GitHub takes files of at most 100 MB, so the repository stores it in four parts,
`weights/clip_dense_blocks8_final_seed0.pt.part1` to `.part4`. The assistant and the demo join them on first use into
`weights/clip_dense_blocks8_final_seed0.pt` and check its SHA-256
(`234c4d1661a6c120789745cb3db0370301042b80f9ed2ce923f337b73d3a5be2`, the file the training run wrote); a damaged part
is refused. To join and check them by hand:

```bash
python -m iha.weights
```

The file holds every weight of CLIP's image tower, fine-tuned from OpenAI's public CLIP ViT-B/32 release (the
`openai/CLIP` repository's code is under the MIT licence; it states no separate terms for the weights), and of the
decoder, so the reader does not download CLIP. Without the parts (for example after deleting `weights/`), the
assistant and the demo fall back to the U-Net and say so. Retraining the reader needs the dataset (below) and about
34 minutes on a 4-core CPU; a retrained reader may differ in the last digits:

```bash
python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_final_v1 --seed 0 --final
```

## Resources and limits of reproducibility

- **Hardware.** Everything ran on a CPU without a GPU, 4 threads. Measured there: the U-Net trains 10 epochs of
  279-343 s each, about 50 min in all (`results/seg_v3/train_log.json`); fine-tuning CLIP takes 23-45 min per seed, depending on the model; the geometry and label
  stage of dataset v1 took 126 s with 4 workers (`results/dataset_v1_summary.json`); `python -m iha.demo` runs in
  about 30 s with the dense CLIP reader (about 5 s with `--reader unet`). Memory at query time: 1.1 GiB for the
  assistant with the dense CLIP reader (`results/clip_path_v1/`), 0.4 GiB with the U-Net, up to 1.6 GiB while the
  end-to-end model loads CLIP (`results/resources_v1/`). Disk: about 0.2 GB for the generated dataset with its caches, 20 MB for the saved
  `results/`; the optional checkpoints, extra datasets and corrupted drawings of the full evaluation need more.
- **Downloads, once.** Python packages (PyPI and the PyTorch CPU index); OpenAI's CLIP ViT-B/32 weights, fetched by
  open_clip 4.3.0 from the Hugging Face Hub (`timm/vit_base_patch32_clip_224.openai`; the results here used snapshot
  `a6f597a30f7b82c51704746581f9a4e41421e878`, file `open_clip_model.safetensors` with SHA-256
  `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`) on first use and cached
  (afterwards `HF_HUB_OFFLINE=1` runs from the cache); the AVL 3.52 source for the optional second solver
  (`aero/build_avl.sh`, from web.mit.edu). Nothing calls an external service at run time: no API, no language model.
- **Limits.** The end-to-end results depend on CLIP weights hosted outside this repository; if those files change
  or disappear, these numbers cannot be reproduced exactly. The snapshot and SHA-256 above identify the weights we
  used; the code does not pin that revision, so check a fresh download against the SHA-256 before an exact
  reproduction. The assistant's dense CLIP reader does not need them: its weights in this repository hold the
  whole image tower (above). The U-Net's weights are in the repository too (`results/seg_v3/unet.pt`; seeds 1 and 2
  and the technical-style variant next to it). The earlier fine-tuned scalar CLIP reader (`--clip-reader`, and the
  demo's `--reader clip`) needs its own weights, 352 MB, which are not in the repository; see "Optional
  demonstration: the fine-tuned scalar CLIP reader" below. Retraining on another CPU or with other library builds can change results in the last digits; the experiment
  summaries record their seeds and configurations, and most also the library versions. The synthetic dataset is not in the repository;
  `python -m iha.dataset` regenerates it from its seed (two runs with the same seed gave byte-identical records and
  drawings on a small set; only the timings in `summary.json` differ). The real-aircraft checks use published design reports that
  are not redistributed: the numbers taken from them are in `iha/real_examples.py` with page references, and the
  drawings are identified by their SHA-256.

## Small runnable example (no data generation)

```bash
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)"   # the dense CLIP reader
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)" --unet results/seg_v3/unet.pt
```

See `examples/README.md`; the true answer is in `examples/uav_truth.json`.

## Demonstration

`python -m iha.demo` runs the scenes with the dense CLIP reader and its reading-quality gate, with no dataset:
the battery advice, a text without the wingspan, a noisy drawing, a hidden nose, the drawing-only and the text-only
routes, and an eighth scene with a shape beyond the training ranges (`examples/ood/`). `python -m iha.demo --reader
unet` runs the first seven with the pinned U-Net, in about 5 s. `examples/README.md` explains each scene; the
pictures go to `examples/demo_out/`.

### Optional demonstration: the fine-tuned scalar CLIP reader

This seven-scene presentation demonstrates the fine-tuned CLIP reader as an evaluated candidate. It performs worse
than the U-Net on unseen shapes: on unseen synthetic shapes its median static-margin error is 16.2 % MAC against 5.7 for the U-Net (means of three seeds). The U-Net appears
alongside CLIP on a rule-selected unseen shape and a noisy drawing to make those limitations visible. The
assistant reads drawings with the dense CLIP reader instead; the ordinary `python -m iha.demo` command runs that
demonstration.

```bash
# optional: the reader's weights (352 MB, not in the repository), the chosen variant, seed 0. They need the
# dataset (skip this line if data/iha_v1 exists; about 3 min), then about 23-44 min of training on a CPU
python -m iha.dataset --out data/iha_v1 --n 2000 --n-ood 300 --layouts 2 --seed 1
python -m iha.clip_ft_hybrid --data data/iha_v1 --out build/clip_reader --seed 0 --blocks 8 --select-only \
  --model-out weights/clip_reader_seed0.pt
python -m iha.demo --reader clip --out examples/demo_out_clip --save results/demo_clip_v1/scenes.json
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)" \
  --clip-reader weights/clip_reader_seed0.pt                        # one answer with the CLIP reader
```

The weights we used reproduce the saved predictions (`results/clip_ft_hybrid_v1/predictions_sketch_seed0_pooled_blocks8_epochs30.csv`;
checked by `tests/test_iha.py`, which skips that test when the file is absent); their target scaling is in
`results/clip_ft_hybrid_v1/variants/pooled_blocks8_epochs30_seed0_scaling.json`. We did not check whether a
retrained reader matches them bit for bit.

## Reproduce the main result (claim I2)

The report's main comparison is the U-Net + VLM hybrid against the frozen-CLIP end-to-end model on unseen synthetic
shapes. From the saved per-record predictions, without generating data or training anything:

```bash
python -m iha.eval_claim --pred-dir results/baselines_v3   # out of distribution: 49.0 % lower [40.7, 56.7]; "holds: True"
```

The three-seed summary is `results/seeds_v2/seed_spread.json` (49-64 %). To regenerate the predictions, run the
dataset command below, keep the pinned U-Net or retrain it, then the first two `iha.baselines` commands under
Evaluation.

## Quick start (full pipeline)

```bash
# synthetic data with physics labels (about 3 min on 4 CPU cores; seeded)
python -m iha.dataset --out data/iha_v1 --n 2000 --n-ood 300 --layouts 2 --seed 1
# segmentation network for the hybrid path (CPU, about 50 min; weights are written next to unet.json)
python -m iha.segment --data data/iha_v1 --out results/seg_v3 --epochs 10 --seed 0 --size 256 --base 12
# the assistant on one drawing + text
python -m iha.assistant --image data/iha_v1/img/g00006_sketch.png --unet results/seg_v3/unet.pt \
  --text "Wingspan 223 cm. Structure: wing 722 g, horizontal tail 302 g, fin 54 g, fuselage 663 g. Equipment: motor 176 g at 3 cm from the nose; battery 537 g at 99 cm from the nose; flight controller and receiver 44 g at 53 cm from the nose."
```

Without `--unet`, the dense CLIP reader reads the drawing when its weights are in `weights/` (above), else the pinned
U-Net (`results/seg_v3/unet.pt`); each reader has its own reading-quality gate (`results/clip_path_v1/` and
`results/gate_v1/`). `--unet results/seg_v3/unet.pt` chooses the U-Net, `--unet none` the classical silhouette method,
without a gate. `--solver analytic` replaces the VLM with the classical
wing-tail neutral-point formula.

It also answers with only the drawing (where to balance the aircraft) or with only text that gives the planform, and
the text may be ordinary English or Turkish sentences in any order (`iha/freetext.py`, rule-based):

```bash
python -m iha.assistant --image examples/uav_sketch.png --unet results/seg_v3/unet.pt               # drawing only
python -m iha.assistant --text "$(cat examples/uav_text.txt) $(cat examples/uav_planform.txt)"        # text only
python -m iha.assistant --text "$(cat examples/uav_text.txt) $(cat examples/uav_planform.txt)" --plot answer.png  # and a picture
python -m iha.assistant --text "Kanat açıklığı 183 cm. Kanat kök veteri 43 cm, uç veteri 30 cm, hücum kenarı burundan 48 cm. Yatay kuyruk açıklığı 61 cm, veteri 25 cm, hücum kenarı burundan 150 cm. Ağırlık merkezi burundan 59 cm."
```

## Evaluation

**Preserving the submitted results.** The commands below write to the original output paths and can overwrite the
saved results and the pinned weights. Run `python report/make_tables.py --check report/report.md` before regenerating
anything, and use a separate copy of the repository to compare your outputs with the submitted files.

The commands are grouped by experiment; they are not one unattended script. The main synthetic comparison needs
`data/iha_v1` and the pinned or retrained U-Net. AVL, the teams' design reports and the CLIP-reader training are
needed only for their own experiments. Unless a command gives another seed, the main comparison uses seed 0.

```bash
U=results/seg_v3/unet.pt
# all methods on one split, paired: text-only, image-only, end-to-end (+ ablations), classical,
# hybrid (formula and VLM), oracle geometry, shuffled control; per-item predictions, bootstrap CIs, P50/P95
python -m iha.baselines --data data/iha_v1 --unet $U --split test --style sketch --out results/baselines_v3
python -m iha.baselines --data data/iha_v1 --unet $U --split ood --style sketch --out results/baselines_v3
python -m iha.eval_claim --pred-dir results/baselines_v3            # main claim I2, paired cluster bootstrap
python -m iha.eval_system --data data/iha_v1 --unet $U --split test --out results/system_v2   # follow the battery advice
python -m iha.eval_stages --pred results/baselines_v3/predictions_test_sketch.csv --out results/stages_v2  # stage-wise errors of the hybrid
python -m iha.eval_perception --data data/iha_v1 --model $U --split val --out results/perception_v3
python -m iha.eval_conflict --data data/iha_v1 --split test --style sketch --unet $U --out results/conflict_v2
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --out results/robustness_v2
python -m iha.eval_avl_labels --data data/iha_v1 --pred-dir results/baselines_v3 --out results/avl_labels_v2  # independent labels (needs AVL_BIN set when iha.dataset ran)
python -m iha.eval_learning_curve --data data/iha_v1 --out results/learning_curve_v2    # more data for the end-to-end model?
python -m iha.eval_mapping --data data/iha_v1 --unet $U --pred results/baselines_v3 --out results/mapping_v2  # why the hybrid wins
# three training seeds (U-Net, end-to-end model, boosted trees); seed 0 is the run above
for s in 1 2; do
  python -m iha.segment --data data/iha_v1 --out results/seg_v3_seed$s --epochs 10 --size 256 --base 12 --seed $s
  for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet results/seg_v3_seed$s/unet.pt \
    --split $sp --style sketch --seed $s --out results/baselines_v3_seed$s; done
  python -m iha.eval_claim --pred-dir results/baselines_v3_seed$s
done
python -m iha.eval_seeds --runs results/baselines_v3 results/baselines_v3_seed1 results/baselines_v3_seed2 \
  --out results/seeds_v2/seed_spread.json
python -m iha.eval_resources --data data/iha_v1 --unet $U --out results/resources_v1   # memory and time per query, per path
# reading-quality gate: thresholds from clean validation drawings, then scored on corrupted test drawings
# (data/iha_v1_corrupt is written by iha.eval_robustness above)
python -m iha.gate --data data/iha_v1 --unet $U --out results/gate_v1
python -m iha.eval_robustness --data data/iha_v1 --unet $U --split test --kinds noise15 noise40 saltpepper --out results/robustness_gate_v1
python -m iha.eval_gate --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet $U --pred results/baselines_v3 \
  --pred-corrupt results/robustness_v2 --pred-extra results/robustness_gate_v1 --out results/gate_v1
python -m iha.error_examples --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet $U --pred results/baselines_v3 \
  --pred-corrupt results/robustness_v2 --out results/error_examples_v2  # five failure cases
python -m iha.clip_hybrid --data data/iha_v1 --out results/clip_hybrid_v2   # CLIP reads the planform, physics computes
python -m iha.eval_freetext --part parse --label first_run   # free text: 20 frozen test texts (Claude)
python -m iha.eval_leakage --data data/iha_v1 --out results/leakage_v1   # nothing of the evaluation data in training
python -m iha.eval_freetext --part parse --cases tests/freetext_cases_gemini.json --label gemini_first_run  # 20 texts by a second author
python -m iha.eval_freetext --part typed --data data/iha_v1  # the true planform typed in the text, no drawing
python -m iha.eval_freetext --part real                      # real aircraft from text alone
python -m iha.demo --reader unet --save results/demo_v1/scenes.json   # the U-Net's seven demo scenes
python -m iha.demo --save results/clip_path_v1/demo_scenes.json        # the dense CLIP reader's eight scenes
# a randomised technical-drawing style, a U-Net trained on it, its own gate, real drawings
# (PDF_DIR: the teams' reports, named as in iha/real_examples.py; the cut drawings go to DRAWINGS_DIR; EARLIER_DIR holds
#  the six earlier drawings; the reports and drawings are not redistributed)
python -m iha.dataset --out data/iha_v1 --add-style technical --seed 1
python -m iha.segment --data data/iha_v1 --out results/seg_tech_v1 --epochs 10 --seed 0 --size 256 --base 12 \
  --styles drawing,sketch,technical
python -m iha.gate --data data/iha_v1 --unet results/seg_tech_v1/unet.pt --out results/gate_tech_v1 \
  --styles sketch,drawing,technical
python -m iha.real_examples --out results/real_v4 --stage-c-dr PDF_DIR DRAWINGS_DIR EARLIER_DIR --unet $U \
  --unet-new results/seg_tech_v1/unet.pt --gate-new results/gate_tech_v1/thresholds.json
for sp in test ood; do python -m iha.baselines --data data/iha_v1 --unet results/seg_tech_v1/unet.pt \
  --split $sp --style sketch --seed 0 --out results/baselines_tech_v1; done   # the new U-Net on the synthetic splits
# CLIP's image tower fine-tuned on our drawings; each seed is compared with results/baselines_v3[_seedN]
for s in 0 1 2; do python -m iha.clip_finetune --data data/iha_v1 --out results/clip_ft_v2 --seed $s --threads 4; done  # 28-45 min per seed on our CPU
# CLIP fine-tuned to read the planform, the physics computes the margin (23-30 min per seed on our CPU)
for s in 0 1 2; do python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed $s --threads 4; done
# its variants, scored on held-out training geometries only, no test record read; the chosen one
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --head tokens --select-only
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --blocks 8 --select-only \
  --model-out b8_seed0.pt
python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0 --blocks 8 --from-model b8_seed0.pt
for s in 1 2; do python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed $s --blocks 8 --threads 4; done
# range-held-out validation: trained on aspect ratios up to 10, scored on 10-12, training data only
python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design split
for d in "--head pooled --blocks 4" "--head tokens --blocks 4" "--head pooled --blocks 8"; do
  python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design clip $d; done
python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design unet   # reference
# data-amount curve: the range and the exam fixed, only the number of training aircraft changes;
# a second dataset (another seed, the same ranges) adds aircraft, and only its training records are read (its AVL
# labels are not used, so AVL_BIN may be unset)
python -m iha.dataset --out data/iha_s2 --n 2000 --n-ood 300 --layouts 2 --seed 2
python -m iha.eval_range_split --design combine --data data/iha_v1 --extra data/iha_s2 --out data/iha_curve
for n in 245 490 980 1960; do for s in 0 1 2; do python -m iha.eval_range_split --data data/iha_curve \
  --out results/data_curve_v1 --design curve --size $n --blocks 8 --seed $s; done; done   # 8-47 min per run on our CPU
python -m iha.eval_range_split --data data/iha_curve --out results/data_curve_v1 --design oracle --blocks 8  # tail height alone
# its last step: the eight-block reader trained on the training records of both datasets (twice the aircraft) and
# scored on the main synthetic test and out-of-distribution splits of the first (the U-Net is not retrained)
for s in 0 1 2; do python -m iha.clip_ft_hybrid --data data/iha_curve --out results/clip_ft_hybrid_x2_v1 --seed $s \
  --blocks 8 --threads 4; done   # 49-65 min per seed on our CPU
python -m iha.eval_leakage --data data/iha_curve --out results/leakage_x2_v1   # no shared aircraft, images or texts
# techniques from the literature on the CLIP reader, chosen on the range split only (training data),
# three seeds; results/clip_methods_v1/split.json is a copy of results/range_split_v1/split.json
for s in 0 1 2; do
  python -m iha.eval_range_split --data data/iha_v1 --out results/clip_methods_v1 --design clip --head pooled \
    --blocks 8 --lpft --seed $s   # LP-FT, with WiSE-FT at alpha 0.25, 0.5 and 0.75
  python -m iha.eval_range_split --data data/iha_v1 --out results/clip_methods_v1 --design clip --head attn \
    --blocks 8 --seed $s          # attention pooling over the patch tokens
done   # 15-30 min per run on our CPU
# then, at the student's request (a description, not a selection), the same three on the main synthetic test and OOD splits
for s in 0 1 2; do
  python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_methods_v1 --seed $s --blocks 8 --threads 4 \
    --lpft --wise-extra 0.5      # LP-FT and, from the same training, WiSE-FT at alpha 0.5
  python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_methods_v1 --seed $s --blocks 8 --threads 4 \
    --head attn
done   # 30-43 min per run on our CPU
# a dense CLIP reader, added after the experiment freeze (report, Appendix A): CLIP's patch features from four
# blocks are decoded into the U-Net's five classes, then the U-Net's measurement and the same physics. The design is
# chosen on the range split (training data only); the final test trains on all training geometries and scores the
# test and out-of-distribution splits once (25-35 min per seed on our CPU; 353 MB of weights per run, of which only
# seed 0's final model is in the repository, in weights/). A second range-split run with --model-out gave identical
# results (results/clip_dense_v1_rerun/).
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v1 --seed $s \
  --model-out weights/clip_dense_range_seed$s.pt; done
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v2 --seed $s \
  --compress 0.75; done   # nose-to-tail compression of half the training drawings, not selected
for s in 0 1 2; do python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_final_v1 --seed $s --final; done
python -m iha.clip_dense --out results/clip_dense_final_v1 --seed 0 --real-drawings EARLIER_DIR DRAWINGS_DIR
# two further readers, both rejected on the range split: CLIP finds 14 corner points; then the two readers
# combined without training (needs the range-split weights above); then why they failed (saved predictions only)
for s in 0 1 2; do python -m iha.clip_landmarks --data data/iha_v1 --out results/clip_landmarks_v1 --seed $s; done
python -m iha.clip_two_readers --data data/iha_v1 --check-true-inputs inner   # alignment check with true inputs
for s in 0 1 2; do python -m iha.clip_two_readers --data data/iha_v1 --seed $s; done
python -m iha.eval_clip_readers --data data/iha_v1 --what components
for s in 0 1 2; do for w in np_cg oracle; do python -m iha.eval_clip_readers --data data/iha_v1 --what $w --seed $s; done; done
# the assistant and the demo with the dense reader (the final test's weights, seed 0; --compare-scalar also needs the
# scalar reader's weights, see "Optional demonstration")
python -m iha.assistant --image examples/uav_sketch.png --text "$(cat examples/uav_text.txt)" \
  --dense-reader weights/clip_dense_blocks8_final_seed0.pt
python -m iha.demo --reader clip_dense --compare-scalar --out examples/demo_out_dense
# the assistant with the dense reader on the course's other items (after the experiment freeze; seed-0 weights, no
# retraining): its gate from clean validation drawings, corrupted drawings, the battery advice, the conflict rules,
# then memory and time per query
for w in gate robustness advice conflicts; do python -m iha.eval_clip_path --data data/iha_v1 --what $w; done
python -m iha.eval_resources --data data/iha_v1 --paths clip_dense --out results/clip_path_v1
# its gate on the nine real drawings (EARLIER_DIR and DRAWINGS_DIR as above; not redistributed)
python -m iha.eval_clip_path --what real --real-drawings EARLIER_DIR DRAWINGS_DIR
python -m iha.eval_mapping --data data/iha_v1 --out results/mapping_v2 --formula-bias   # the formula's bias, true planform
python -m iha.eval_sensitivity --data data/iha_v1 --split test --out results/sensitivity_v1   # structural CG assumptions
python -m iha.eval_sensitivity --data data/iha_v1 --split val --out results/sensitivity_v1 --tail-height  # assumed tail height
python report/make_tables.py --baselines results/baselines_v3/summary_test_sketch.json \
  results/baselines_v3/summary_ood_sketch.json --system results/system_v2/system_test_sketch_unet_vlm.json \
  --clip-ft results/clip_ft_v2/summary_sketch_seed0.json --report-tables
python report/make_tables.py --check report/report.md   # the report's numeric tables against the result files
python report/make_figures.py   # Figures 1-3 of the report from the result files (Figures 4-5: python -m iha.demo --out report/figures/demo)
```

Real aircraft (external check): `python -m iha.real_examples --out results/real_v2` compares our VLM with the
neutral point a team reports for its DBF 2025 aircraft (VIPER); with `--pdf <the DBF 2025 top-3 reports PDF>
--unet $U` it also runs the assistant on the cleaned three-view. The PDF is not redistributed.
`--stage-a` (neutral point on more aircraft, with AVL when `AVL_BIN` is set) and `--stage-b` (centre of gravity
from the teams' parts lists), with `--out results/real_v3`, write `results/real_v3/`; the numbers come from team-hosted design reports listed in
`iha/real_examples.py`. `--mesh-refinement --out results/real_v3` compares the 12x6 panels with 40x14 on every real aircraft
(`results/real_v3/mesh_refinement.json`).

## Verification of the physics

```bash
python -m aero.verify       # analytic checks, panel convergence, moment transfer, second method -> results/aero_verification.json
python -m pytest -q         # all tests (the AVL test runs when AVL_BIN points to the AVL binary)
```

## Code

| Path | Content |
|---|---|
| `iha/` | geometry sampler, physics labels (VLM), text template and parser, drawings and masks, dataset, classical baseline, U-Net, CLIP readers (dense: `clip_dense.py`), end-to-end model, evaluation scripts, the assistant |
| `weights/` | the dense CLIP reader's weights in four parts (`iha/weights.py` joins and checks them) |
| `aero/` | verification of the stability physics (VLM against analytic results), AVL wrapper |
| `tests/` | tests |
| `results/` | saved results (JSON, CSV) |
| `examples/` | the small runnable example and the demo's inputs |
| `report/` | the report (`report.md`), its table and figure generators (`make_tables.py`, `make_figures.py`) |
