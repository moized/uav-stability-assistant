# What is in results/

Every number of the report comes from these files. "v2", "v3" mark the version of an experiment that the report uses.

| Folder or file | Content | Report |
|---|---|---|
| **`multimodal_v1/`** | **The assistant's model.** Exam: `range_*.json`; final test: `final_seed*.json`; per-record answers: `predictions_*.csv`; contradictory lists: `conflicts_*.csv`; means, spreads and paired intervals: `summary_final.json`, `ablation_margin.json` (`iha.eval_multimodal --what compare`); also the image side's parts, the gate, damaged drawings, reading the lists, battery advice, real drawings, error sources, failures, resources, the demo's scenes | Section 6 |
| **`fresh_v1/`** | **The confirmation on newly generated aircraft**, three methods, three seeds each | Sections 5, 6 |
| **`real_aircraft_v1/`** | **The whole assistant on five real aircraft**: their published shapes drawn by us, their teams' eleven parts lists (`inputs/`), and every answer next to the margin the team reports | Section 6 |
| **`drawer_v1/`** | **Drawing from words, and corrected drawings**: training (`training.json`), masses and a margin (`a1_test.json`), overlap with existing aircraft (`a2_*.json`), words (`a3_test.json`), five real aircraft (`real.json`), corrected drawings (`fix_test.json`), wishes (`edit_test.json`), changes by talking (`talk_test.json`), the five scenes (`demo.json`) | Section 6 |
| **`one_input_v1/`** | **Is one input enough if it is read perfectly?** The exact shape without a list, the exact list without a drawing | Section 6.3 |
| **`finer_clip_v1/`** | **Where the lower error comes from**: CLIP + rules with the same fine reading of the drawing as the model, three runs each: on the exam (`seed*.json`, `summary.json`), on the final test and the fresh aircraft (`final_*.json`, `predictions_f*.csv`) | Sections 6.1, 6.2 |
| **`photo_v1/`** | **Photos of hand drawings on paper**, simulated: 100 familiar and 100 unseen shapes, with and without the photo step | Section 6 |
| `clip_dense_v1/`, `clip_dense_final_v1/`, `clip_path_v1/` | CLIP reading the drawing alone: range exam, final test (its files also hold a comparison with a method that the report does not use), and the other items (gate, damage, advice, contradictions, resources, real drawings). Its weights are the first training stage of the model's image tower | Section 6 |
| `baselines_v3/`, `_seed1/`, `_seed2/` | Existing methods on the same records: one input alone, CLIP end to end (frozen), classical image processing, the U-Net with physics; also the true planform and shuffled labels; per-record answers | Section 6 |
| `clip_ft_v2/` | CLIP end to end, fine-tuned | Section 6 |
| `seeds_v2/`, `avl_labels_v2/`, `mapping_v2/` | Claim 1 by seed; against the second solver's labels; why physics and not a learned last step | Section 6 |
| `seg_v3/`, `_seed1/`, `_seed2/`, `gate_v1/`, `system_v2/`, `conflict_v2/`, `robustness_v2/`, `robustness_gate_v1/`, `resources_v1/`, `demo_v1/` | The U-Net: weights and training logs, its gate, battery advice, contradictions, damaged drawings, time and memory, its demo | Section 6 |
| `freetext_v1/` | The rule-based reader of the lists, the typed planform, real aircraft from text alone | Section 6 |
| `real_v2/`, `real_v3/`, `real_v4/` | Real aircraft: neutral points, centres of gravity, and the U-Net on nine real drawings | Section 6 |
| `range_split_v1/`, `leakage_v1/` | The range exam's split; no geometry, drawing or text in two splits | Section 5 |
| `aero_verification.json`, `dataset_v1_summary.json` | Checks of the physics; the dataset | Section 3 |
