# What is in results/

Every number of the report comes from these files. "v2", "v3" mark the version of an experiment that the report uses.

| Folder or file | Content | Report |
|---|---|---|
| **`multimodal_v1/`** | **The assistant's model.** Exam: `range_*.json`; final test: `final_seed*.json`; per-record answers: `predictions_*.csv`; contradictory lists: `conflicts_*.csv`; means, spreads and paired intervals: `summary_final.json`, `ablation_margin.json` (`iha.eval_multimodal --what compare`); also the image side's parts, the gate, damaged drawings, reading the lists, battery advice, real drawings, error sources, failures, resources, the demo's scenes | Section 6 |
| **`fresh_v1/`** | **The confirmation on newly generated aircraft**, three methods, three seeds each | Sections 5, 6 |
| `baselines_v3/`, `_seed1/`, `_seed2/` | Claim I2: text only, drawing only, CLIP end to end (frozen), classical method, explicit planform (U-Net), true planform, shuffled labels; per-record answers | Section 6 |
| `clip_ft_v2/` | CLIP end to end, fine-tuned (`clip_ft_v1/`: its first configuration) | Section 6 |
| `seeds_v2/`, `avl_labels_v2/`, `mapping_v2/` | Claim I2 by seed; against the second solver's labels; why physics carries over | Section 6 |
| `learning_curve_v2/`, `stages_v2/`, `sensitivity_v1/` | More data for the end-to-end model; stage-wise errors of the U-Net path; assumed masses and tail height | `report/tables.md` |
| `system_v2/`, `conflict_v2/`, `robustness_v2/`, `robustness_gate_v1/`, `resources_v1/` | The U-Net path: battery advice, contradictions, damaged drawings, time and memory | Section 6 |
| `seg_v3/`, `_seed1/`, `_seed2/`, `gate_v1/`, `perception_v1/` to `v3/`, `error_examples_v2/`, `demo_v1/` | The U-Net: weights and training logs, its gate, its reading of validation drawings, five failures, its demo | Section 6 |
| `clip_dense_final_v1/`, `clip_dense_v1/`, `clip_dense_v2/`, `clip_path_v1/` | The dense CLIP reader of the drawing alone: final test, range exam, the rejected variant, and the other items (gate, damage, advice, contradictions, resources, real drawings) | Section 6 |
| `clip_hybrid_v2/`, `clip_ft_hybrid_v1/`, `clip_ft_hybrid_x2_v1/`, `clip_methods_v1/`, `data_curve_v1/`, `range_split_v1/` | CLIP regressing planform numbers: frozen, fine-tuned, with twice the aircraft, with LP-FT, WiSE-FT and attention pooling; the range exam | Section 6 |
| `clip_landmarks_v1/`, `clip_two_readers_v1/`, `clip_readers_diagnosis_v1/`, `clip_multimodal_v1/` | Readers rejected on the exam, why they failed, and the first two-tower attempt | Section 6 |
| `freetext_v1/` | The rule-based reader of the lists, the typed planform, real aircraft from text alone | Section 6 |
| `real_v2/`, `real_v3/`, `real_v4/`, `seg_tech_v1/`, `gate_tech_v1/`, `baselines_tech_v1/` | Real aircraft: neutral points, centres of gravity, drawings; a U-Net trained on a technical drawing style | Section 6 |
| **`real_aircraft_v1/`** | **The whole assistant on five real aircraft**: their published shapes drawn by us, their teams' eleven parts lists (`inputs/`), and every answer next to the margin the team reports | Section 6 |
| `leakage_v1/`, `leakage_x2_v1/` | No geometry, drawing or text in two splits | Section 5 |
| `aero_verification.json`, `dataset_v1_summary.json` | Checks of the physics; the dataset | Section 3 |
