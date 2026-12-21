# Code for the final submission to the OpenBind Blind Challenge 1 (Zika NS2B-NS3 protease)

This repository holds the code that generated, picked, changed, repaired and zipped the 400 ligand poses of one submission to the OpenBind Blind Challenge 1, plus the small data files that the first steps read. The methods report (`REPORT.md`) says what each step did and why. This file says which file does what, what is not here, and how to rebuild the submission zip byte for byte.

The code is a record of what ran, not a software package. Scripts keep the names, the import-by-file-name style and the folder layout they had when they ran (see "Running the scripts").

## What the pipeline does

1. **Generation.** For each of the 400 compounds, candidate poses come from open co-folding models run on cloud GPUs (Boltz-2, Protenix, a LoRA fine-tune of Protenix trained on public crystal structures of the same construct, and OpenBind-0). A template-guided docking pipeline on a CPU adds poses built onto earlier crystals of similar compounds.
2. **Selection and calibration.** Every candidate is checked for physical validity with PoseBusters. The models' own confidence scores are put on one scale by monotone (isotonic) maps fitted on a development set of public crystal structures, scored with the organisers' evaluation code. One pose per compound is picked: the validity gate first, then the highest calibrated confidence. Two later rules refine that pick: a series check against a related public crystal, and a pick among the samples of the fine-tuned model for fragments.
3. **Changed picks.** For 23 compounds, the pose in the earlier (interim) submission was replaced by a pose from one of three routes: an OpenBind-0 pose, a template-guided pose, or a repaired pose. The scripts in `code/picks/` apply the declared rules for these routes mechanically; they also read OpenDDE samples as a candidate source, but no OpenDDE pose is in the final zip (see "Changed picks" below). The report says how the change was decided and what status it has.
4. **Repair.** One pose had its ligand coordinates repaired by `repair.py`: ligand atoms whose 3D chirality disagrees with the SMILES are re-embedded, then the ligand alone is minimised with a force field, a clash penalty against the fixed protein and a restraint to the starting positions.
5. **Zip assembly.** The 400 pose files are written into one zip by a fixed writer (sorted names, one compression level, fixed timestamps and mode), so the same members always give the same bytes.

## Where each area is

### Generation: `code/generation/`

| File | What it does |
|---|---|
| `make_boltz_inputs.py` | writes one Boltz-2 YAML per compound |
| `modal_boltz.py` | runs Boltz-2 on a cloud GPU (Modal) with the settings of the local runs |
| `gentest_inputs.py`, `protenix_inputs.py` | build the inputs of the generation test, and Protenix inputs (inputs.json and shared a3m alignments) for any compound list |
| `modal_protenix.py` | runs Protenix on Modal |
| `protenix_to_boltz_layout.py` | converts Protenix output into the Boltz-style PDB layout that the scoring scripts read |
| `make_devset.py`, `make_scoring_refs.py` | build the labelled development set from public structures of the same construct, and split its references into one file per ligand copy |
| `ft_prep_cif.py`, `ft_train.py`, `modal_protenix_ft.py` | the Protenix fine-tune: training mmCIF files, the training wrapper that runs inside the container, and the Modal launcher |
| `protenix_flatten_multiseed.py`, `ft_pilot_chain.sh` | fine-tuned output into the flat layout, then PoseBusters and the official scorer in Docker for a fine-tune run |
| `modal_openbind0.py`, `ob0_to_boltz_layout.py` | run OpenBind-0 (OpenFold3) on Modal, and convert its output into the Boltz-style layout |
| `gen4_blind.py`, `gen4_blind_dock.py`, `gen4_dock.py`, `gen4_blind_exclude7hp3.py`, `gen4_blind_shadow_chain3.sh` | the template-guided pipeline: tethered docking and shape-and-colour alignment poses, with Vina run in the template's own protein; a wrapper that leaves one crystal out of the library; the command that ran it on the blind set. `gen4_blind_dock.py` reads `gen4_dock.py`, so use them as a pair |
| `poolwiden.py`, `poolwiden_dock.py`, `poolwiden2_sa.py` | the docking arms that the pipeline above reuses |
| `analogue.py`, `gentest_anchors.py`, `gen2_oc.py`, `consensus.py` | helpers imported by the docking scripts: analogue evidence and the choice of the nearest related crystal as anchor, an occupancy prior, series-consistent picking |

### Selection and calibration: `code/selection/`

| File | What it does |
|---|---|
| `select_boltz_samples.py` | per compound, keeps the highest-confidence sample that passes PoseBusters |
| `final_pipeline.py` | the selection rule for the 400 compounds: the validity gate, then the highest isotonic-calibrated confidence |
| `zika_recipe_test.py`, `zika_trust_check.py`, `trust_model.py`, `trust_common.py`, `trust_v2_freeze.py`, `rerun_stability.py` | the calibration and trust layer: recipes fitted on the development set's tuning split, a learned trust model recalibrated on it, and the re-run stability check |
| `pose_features.py`, `rnp_structure_features.py`, `rnp_stereo_check.py` | label-free per-pose features (they never read a reference structure), including features computed on public Runs N' Poses predictions |
| `score_poses.py`, `Dockerfile` | score every sample of a development-set run against the references with the organisers' scorer, and the OpenStructure image it needs |
| `blind_sample_bands.py`, `veto_picks.py` | the series check: a per-sample table with each sample's core RMSD to the related crystal, and the pick table with the re-picks it causes |
| `fragselect_picks.py`, `ftclean_report.py` | the fragment pick among the fine-tuned model's samples, and the clean-set test of the fine-tuned checkpoint. The script that first wrote the fragment pick table was not kept: `fragselect_picks.py` re-derives the picks by the registered rule and asserts that they equal that table |

### Changed picks: `code/picks/`

| File | What it does |
|---|---|
| `library_v2_fetch.py`, `library_v2_build.py`, `library_v2_k.py` | a second library of public crystals: fetch the coordinate files of the new entries, convert them, and compute the anchors and replacement cells under three libraries |
| `common.py` | shared setup of the rule ladder |
| `step1_candidates.py`, `step3_transplant_all.py`, `step4_decide.py`, `step5_final_table.py` | the ladder steps: the candidate table, the ligand-only transplant into the earlier zip's protein file with PoseBusters in both tiers, the mechanical application of the declared rules, and the final decision table |
| `rules_v2.sha256` | SHA-256 of the second version of the declared rules text |
| `step1_prepare.py` | checks the earlier zip, extracts it, resolves the OpenBind-0 files and cross-checks them against a hash record |

**OpenDDE and the ladder.** OpenDDE (version 1.2.0) is an open co-folding model with Apache-2.0 weights; its training list and code are not released, and its training cutoff of 2021-09-30 is stated by its developers. We ran it on development and blind compounds as a fourth candidate source, next to the earlier pick, the template-guided poses and the OpenBind-0 pose. The ladder (`common.py`, `step1_candidates.py`, `step3_transplant_all.py`, `step4_decide.py`, `step5_final_table.py`) is the first, declared-rule version of the changed-picks step. Its default lane would have changed 22 members: 6 with OpenDDE poses, 12 template-guided and 4 OpenBind-0. The final zip follows the routes described in the report (18 OpenBind-0 poses, 4 template-guided poses, 1 repaired pose): 4 OpenBind-0 and 4 template-guided members are the same files as the ladder's, and for the 6 items where the ladder had an OpenDDE pose the final zip has an OpenBind-0 pose. No OpenDDE pose is in the final zip. The code that generated the OpenDDE samples is not included (see "What is not included"); the ladder scripts only read its output. In the code, `L63`, `L140` and `L211` name the reference libraries of 63, 140 and 184 crystals; `L211` is the report's 184-crystal library.

### Repair: `code/repair/`

`repair.py` is standalone (it imports only numpy, RDKit and SciPy). It is a Python function with no command line: put `code/repair/` on `PYTHONPATH` and call `repair(lig, protein_xyz, protein_vdw, smiles)` from `repair.py`. `lig` is the predicted ligand as an RDKit molecule (heavy atoms, bond orders, 3D coordinates), `protein_xyz` and `protein_vdw` are the coordinates (N x 3) and van der Waals radii (N) of the protein heavy atoms near the ligand, and `smiles` is the compound's SMILES. It returns an RDKit molecule in the SMILES atom order with one conformer, or `None` if the ligand does not match the SMILES or cannot be repaired. It reads no file and no reference structure. The scripts that applied it to the one pose and assembled that pose's file are listed by hash only (see "Scripts that are not released" below).

### Zip assembly and validation: `code/zip/`

| File | What it does |
|---|---|
| `zip_assemble.py` | the zip writer (`write_zip`) and the independent checks of a zip |
| `validate_submission.py` | runs the organisers' validator on a zip against the full ID and SMILES list |
| `assemble_final_zip.py` | new for this release: collects the 400 member files, checks that the writer is the pinned one, calls `write_zip` unchanged and prints the SHA-256 |

### Trust Card modules: `code/card/`

Two small modules rewritten from project scripts, kept to the same rules. `precedent_check.py`: for a predicted complex, finds the nearest related crystal in a library you give it, superposes the pockets, and reports the RMSD of the shared core, a band, a tolerance reading and whether the anchor entry predates the model's training cutoff. `confidence_thirds.py`: tabulates picks by the model's own confidence third and the precedent band; with your own right-or-wrong labels it adds counts and exact intervals. `code/card/README.md` gives inputs, outputs, limits, how the modules were checked and the SHA-256 of the project scripts they were rewritten from; `code/card/example/` runs module 1 on six public PDB entries, and `code/card/tests/` holds the unit tests. The Trust Card's renderer is not part of this release. Its text and forecast rates are files of the GitHub release `blind-outputs-2026-12-17`.

### Data: `data/`

`data/msa/` holds the two alignment files that every engine read (computed once with the public ColabFold MSA server). `data/devset/query_seqB.json` is the RCSB search query behind the development-set entries: a sequence search with the NS2B sequence (identity at least 0.9, E-value at most 1e-10) restricted to entries with a non-polymer entity. The development set itself, with its release-date range, one bound ligand per entry and its exclusions, is described in the report.

## Files edited for release

The scripts below ran with private working-folder paths, with compound ids in a comment or usage line, or with references to the working folder's internal documents in a comment. A release copy replaces those and makes the further changes listed below, and nothing else. All other code files are byte-for-byte the files that ran.

- `make_boltz_inputs.py`, `modal_openbind0.py`, `ob0_to_boltz_layout.py`, `fragselect_picks.py`, `step1_candidates.py`, `step3_transplant_all.py`: compound ids or numbers in usage text, docstrings or comments replaced by placeholders or removed (in `step3_transplant_all.py`, a file name that carries one is generalised).
- `gen4_blind.py`, `gen4_blind_dock.py`, `gen4_dock.py`, `poolwiden_dock.py`, `poolwiden2_sa.py`: a docstring path to the docking interpreter replaced by a placeholder.
- `modal_protenix.py`: one unverified licence remark removed from the docstring.
- `modal_boltz.py`, `gentest_anchors.py`, `make_devset.py`, `make_scoring_refs.py`, `trust_common.py`, and again `modal_openbind0.py` and `ob0_to_boltz_layout.py`: references to the working folder's internal documents removed from a docstring or comment (`modal_boltz.py`: three lines; the others: one); the registered `PREREG-` documents stay cited. `gen4_blind_shadow_chain3.sh`: the quoted approval in one comment reworded to a plain statement (the setting it comments on is unchanged).
- Path settings (the code is the same, only where it looks for a folder changes): `modal_protenix_ft.py` reads the source folder of the image build from the `PROTENIX_SRC` setting, `rnp_structure_features.py` reads its structure folder from `RNP_STRUCT_DIR`, `step1_prepare.py` and `common.py` read the project root from `OPENBIND_ROOT` (default: the current folder), and the four ladder step scripts and the two shell scripts locate their own folder instead of a fixed one. `gen4_blind_shadow_chain3.sh` takes the docking interpreter from `DOCKMM_PYTHON` and stops with a message when it is not set.
- Comments and docstrings were shortened in `gen4_blind.py`, `gentest_anchors.py`, `make_scoring_refs.py`, `modal_boltz.py`, `modal_protenix_ft.py`, `common.py`, `step1_candidates.py`, `step1_prepare.py`, `step3_transplant_all.py`, `step4_decide.py`, `step5_final_table.py`, `fragselect_picks.py`, `rnp_structure_features.py`, `trust_common.py`: internal notes and references that mean nothing outside the working folder were removed, the explanations of what a step does and why were kept. The code is the same: the syntax trees are identical once docstrings are removed.
- `modal_protenix_ft.py`: four estimates that were written in prose are removed (the estimates the script prints are computed at run time from the unit prices in its header, read from the provider's price page on 31 Oct 2026). `step3_transplant_all.py` lost an internal id inside one printed message, and the list of output files in the docstring of `step4_decide.py` is corrected to the files the script writes. For the first two files the syntax trees are identical once the same replacements are applied to every string of the previous copy; for `step4_decide.py` they are identical once docstrings are removed.
- `common.py` (in `code/picks/`) also derives one compound id from the flagged groups instead of having it typed; the value is the same by construction. A private check file can be given with `LADDER_LANE_PRIVATE`; the code runs without it.

Each copy was compared with its original. Where only comments, docstrings or usage text changed, the code is identical once these are removed (compared as syntax trees). Where a path or setting changed, one statement (or shell line) is replaced, plus an import where needed, and with the setting given the value equals the old path. SHA-256 of each original that ran, then of its release copy:

```
original SHA-256                                                                release copy SHA-256                                                              file
383194fa4c76ecfda1e5a73e33a283c54d7a55230bf54a98ab728601a7515fe5  58ec7641a8c77f2862a8b24f7944a245b2808f5fb85865463325fcd69a0b6743  make_boltz_inputs.py
541c29081705cb3f9523865e0759d99beafebf89ae69bf8c06c8ecd7acc9db09  b24d628eca80c8fbcf066ba11a4577241708ead76b1e8efd8b40f0180a4cb9e5  modal_protenix.py
8327425d20eb6419b07bda7c5876a51713bb623392d452836cfb76dd48372f99  3130d6b87a75cbf8b1d8a429747c2daa65c75e9673fc1ac6036797ba33e05fd1  modal_protenix_ft.py
aec1b0fca6e9d4face9f3c91392def6210f2b75702137d84428532cf21ea0b39  6078d2f314fe9845bc8d22082925f725a5e0f5fc8999674e2b1523ea9d674307  ft_pilot_chain.sh
9c7a4b867b3c8dd7ab5bc0f9e335d3d6aaca0e47c3e207fc75c4ef618be9d88e  4a93d6ce4ec60fbf65ae5e82820217274964e2bd8da5d823505cd5d13d5537d8  modal_openbind0.py
f5d5364a9d257ad5211b4de2978e09c00fd8775ae36fa05fbf99570ab74ddb3d  653143755b7f9c3f131085447ea95524a6a2e7af62ec307525ca50f73afc9742  ob0_to_boltz_layout.py
f513ebe74d74db223a418a2c1a79fdb4c520fc2e0d1f1d5ca89e1833f57251d7  4408cee0a388ff8f6641cc1a7ebc3cf1a9f2af329e02078d95f80e3e80c84f4b  gen4_blind.py
dfd7347024a19973ebdae4580eb32543d44a2795317754b3b745a58bafde2aa0  e32cc7aa3be937f3c5df7ce49d851a6512cce27b101e4e8fb52cb31128b0f4cc  gen4_blind_dock.py
984f7a9b108a8ecf0ca76b5e8a5bc1240a55d100868b7897c13bcebfa47a7eeb  d472976b1236f1d6b129a771d08a8964b9f0a686b9a84e3c81c4a23b5f3643cb  gen4_dock.py
1235ec5b8b2d234f74cabefacf971cdcf2737c623c8e719a3e43eb2c39a044f5  bd5462f27aa3b61f19d0874d464c61339ec2204de5d87f221ee949f17c2deaa3  poolwiden_dock.py
bc2b5897800106dfac29a804e7071caaec414ade3a078ebdbcec64af08db3f33  fefcf7dc576ca891e9037e8a8d47a7cb24bacdfccf795c353e0dfde61813c59c  poolwiden2_sa.py
83db4272ff7d911626bf481fea5479f9e6b9f0ea36816c9fbdcd276fe5238cb1  4d8644231d3891d8e43a4ed9b3b41907a115e45d72fdf4c519f92801f77d29f7  gen4_blind_shadow_chain3.sh
1c898392410c125e6bc51adbbe4b768daa1c12268a6f68e6724f5b6d58d39cf1  a8149888c4392281098c18a86be02d817aebe237fe6186ad6c60a1f8ae7072cb  rnp_structure_features.py
e33586b25308659b6ce68e3bf5c027b482ab65c9f7fe72b7bf89f45c77a6a678  9c2641c3768c86072fb2f5467f9981b7dd379291462d140cb9ef3894413da9e2  fragselect_picks.py
0186eb47a1ed2f2781bbdb060c2f938dc83b99dae22195a94cadf73f8ea7c70a  6be80b8f08e6030e4419f795105b6cc1b1bafcfa61d5a3717b03b5076b392eec  common.py
e361a694a42abfadd358e373bc595b1671e26cb7536d8476d67d29144b7a890e  e98fa5c9f0bece7277154c968f3437967f37aa2cc39296eb5d5396391faba34a  step1_candidates.py
07525e1a3c30700b291bbfd1a389a7420c597462531a7d86616d84d2e36196d6  b767942162f6b70bf4b43e4af42bc71d5d4009f074d166ebb7f92e49502f3a61  step3_transplant_all.py
5f745f7c2fad6bd7b001651a98c7ea1ae9c367bb029bb7e45ba458f49fa874cc  5abdfb7c370cff0a994f2dbafbad3731aa93caa073214c5fc4873a6094545f70  step4_decide.py
0efc9fcb0607b97d6803cf7990a9031c8aee31d7f8c928c8fdf408353d8676ff  2a1cd27760942abdfa3b6f2ccb8a09340b5e35c927b6154feb56ea4d8fa2e5de  step5_final_table.py
382df95928315d0d391870eb8752f51bae71db2b5988dae5902dc5a60b2a4347  043f2b543285f7f38236f23faf732d8a48c11f765c3e4d675502363ed7a78fd9  step1_prepare.py
00c57acaea0064fef53904f7125754115a9c2c714fd44716ca65227942027f9c  b783980b4f600e199fe717cf3b81ee7890234d0362622b42420a983246141369  gentest_anchors.py
4b0965c94a3cc6bb9cf4806eb9bc693c8b5af66eb479288480bcbf16c6dae23a  5b379bf04962213e9bc6a1d6eebf96c5d76a844a2eb3f8c246af1523e5828451  make_devset.py
a408f5e2a93864cacd54d3219f872dd3f20121ea9ab54465b90fa70bddc64786  0c6b926550e7fdaf8011ea7b927e8e9af4303405a54a878e1f9ddec09e8a6273  make_scoring_refs.py
3fdd47341f031c761896d54b94370dd0e8625d4b397d34ac720db86b15d2360d  bf7aa4a41ff30b22911981a3410afa512f8aa135e977483b8cbc04b13be30381  modal_boltz.py
dab1343f0245d4796e6185f5273279a20e39acafed7e48793242e0808116a46d  330e9fc89af3d7018ae106a03be33ac6992ecb04720cc1ed942a2ccaa0879d0c  trust_common.py
```

Two scripts record their own SHA-256 when they run: `fragselect_picks.py` writes it into `inputs_sha256.json`, and `modal_protenix_ft.py` into its launch record. A run of a release copy therefore records the copy's SHA-256 (second column above), not the original's.

## What is not included, and why

- **Model weights.** Boltz-2, Protenix and OpenBind-0 (OpenFold3) come from their own projects under their own licences (listed in the report). The fine-tuned checkpoint lives on a cloud volume and is not part of this release. The training index (one row per training entry, written by the Protenix data pipeline) is included as `data/finetune/indices_one.csv`: 63 public PDB entries, read back from the volume and matching the SHA-256 the training runs logged.
- **Candidate structures and per-compound tables.** The roughly seven thousand neural samples are not released. The picks table, the lane table and the zips name individual blind compounds, so they are not in this repository: they are files of the GitHub release `blind-outputs-2026-12-17`, together with the registered documents and the hash lists.
- **OpenDDE generation.** The run that generated the OpenDDE samples is not included. OpenDDE supplied no pose to the final zip, and the scripts in `code/picks/` only read its output as candidates.
- **Inputs of the changed-picks ladder.** The ladder scripts read the files below, which scripts outside this release made. The tables have rows keyed by individual blind compounds, so none of them is in this release:
  - `explore-data.json`: the compounds that the series check contradicts, and the swapped picks. It names blind compounds.
  - `audit_all400_label_free.csv`: a label-free audit of all 400 poses. One row per blind compound.
  - `gen4_vs_L211_anchor_per_item.csv`: agreement of the template-guided pose with the nearest related crystal. One row per blind compound.
  - `items_neutral.csv`, `oddeveto_count_items.csv`, `stereo_conc.csv`: item lists, a veto count table and a stereo-concordance table of the series check. Rows keyed by blind compound.
  - `LOOKS.log`: the ledger of registered looks at held-out labels, with script and registration hashes, which the scripts check and append to. It is the working folder's own record; a rerun starts a new one.
- **The declared rules text.** `step4_decide.py` reads `RULES-declared.md` (version 2, which holds version 1 as its first bytes) and `RULES-declared.v1.copy.md`. Both are registered, hash-listed documents and are files of the GitHub release `blind-outputs-2026-12-17` (the second as `RULES-declared.v1.md`). Only `rules_v2.sha256` is here.
- **Registered documents named in the code.** File names beginning with `PREREG-` in docstrings and comments are our pre-registration documents (plans and rules registered before the corresponding runs). They are hash-listed: the prereg chain in the GitHub release `blind-outputs-2026-12-17` gives the SHA-256 of 87 registrations. Thirteen of them are files of that release (one is a labelled redacted copy); the others are listed by hash only.
- **Other files named in the code.** Docstrings, usage lines and a few pinned hashes also name files of the working folder that are not part of this release: helper scripts such as `ft_pilot_tasks.py`, `ft_pilot_readout.py`, `cleanset_score.py`, `gen4_holdout.py`, `opening_labels.py`, `audit_t_poses.py`, `freshzip_freeze.py`, `library_v2_k_v1.py`, `trust_table.py`, `trust_baselines.py` and `step3_transplant_pb.py`; input tables such as `pilot_folds.csv`, `pilot_g1_order.txt` and `pilot_m1_subset_v2.csv`; and `FREEZE-NOTE-2026-11-07.md`. A hash pinned in the code for a file that is not here cannot be checked from this release.
- **Public third-party data.** Nothing from public third-party data is redistributed except the partial protein coordinates of 32 public PDB entries (the development-set crystals, from RCSB; the PDB archive is available under CC0 1.0), which the 90 template-guided poses of `gen4-shadow-picks-2026-11-07.zip` in the GitHub release `blind-outputs-2026-12-17` carry around our ligand. The Runs N' Poses data are not redistributed, and neither is the organisers' repository with the evaluation code and the validator, which several scripts import.
- **Steps with no saved script.** (a) The alignments came from one Boltz-2 run on a single compound with its MSA-server option, against the public ColabFold server with greedy pairing; the two result files are in `data/msa/`, but the exact flags beyond those were not recorded. (b) The development-set files were fetched from RCSB once, with the query in `data/devset/` and public entry and coordinate calls; no fetch script was kept. (c) The fine-tune task file shards the 67 fragment names across four tasks with a four-line rule (names taken every fourth, three seeds), documented here instead of released as code. (d) The script that reduced the Protenix index to one row per training entry is not in the repository; its output, the index itself, is.
- **Orchestration of the final build.** The scripts that built the lane table, staged dry-run zips and ran the validity battery are not included, because they hold per-compound lists. `assemble_final_zip.py` replaces them for the byte-level step: the zip is fixed by the member files and the unchanged writer, and the proof below shows that.
- **Scripts that are not released.** Nine scripts of the repair and forecast steps are listed by hash only: they cannot run without our internal files, and the declared-rates step also needs two pricing scripts that are not part of this release. The forecast files that the forecast scripts wrote, the registered method documents and the hash list are on the posted list and are files of the GitHub release `blind-outputs-2026-12-17`. SHA-256 of the files that ran, each equal to its line in our code hash list (`code-SHA256SUMS.txt`, SHA-256 `6e8c02d16f2bef3368a6e77f09162dde0af8e33ceb53476c30c2e6a2f53f21ff`, which is itself a line of the final hash list, posted 8 Dec):

  | File | What it does | SHA-256 |
  |---|---|---|
  | `pbfix263_2026-11-19.py` | Feasibility run of the repair on the one PoseBusters-invalid pick, with its registered success rule. | `34105ddbc50c4a5aebc122772ebd9946756a7491ea345a3b9d6ca1758963b76a` |
  | `step2_assemble_263.py` | Writes the repaired ligand coordinates into the archived entry's own file for that pick (protein lines kept). | `e60a69393773c42ce53455a8108be7e5a46529e9f82d3fa8f156581e5867868e` |
  | `make_declared_rates.py` | Computes the declared success rates of the changed picks from a recorded pricing model (seeded, no labels). | `e356a32af0d48ea3cad7ab9c06e5527e39f66abd08f552b6bb1515b0ceacbd9b` |
  | `copy_forecast.py` | Copies the frozen trust, forecast and per-group files of the earlier picks into the final forecast tag and adds the declared rates. | `b20ac105a8de09530c52602d8642de9b3a618d7a1e956fc27fe0c47df71cd591` |
  | `freeze_lenient_table.py` | Builds the lenient-frame table of the change distribution with a frozen script. | `9a110df105ff648f90c078f3e854add0e1a7a7438394cb7a97cd52f70a30a453` |
  | `l3_common.py` | Shared helpers of the forecast tools (root detection, location rules). | `8f2a4e4a788571fe56581fd93250e49cb67ae02e1be3109e2ebff632f1b6c014` |
  | `rates_contract.py` | The contract of the per-item rates file (header, one row per changed pick, group rules). | `de1af093a729ffa9c4e92e66e6074362592913a0bb51c79f2372da8520933c04` |
  | `release_scan.py` | Scans public forecast files for banned phrases and figures from a block list. | `5daea738f5cafa257d7737fca50ee2d7b20b5d5e111debfccd5ad8e627554c85` |
  | `forecast_tag_layout_declared.schema.json` | JSON schema of the forecast file layout. | `e5258c94d77ce799a2d16573d335e7e58b5cfc84297aeb12e5f3e834a29ee15b` |

## Running the scripts

- Most scripts find their inputs relative to the folder above the one that holds them (in the working tree they sat in a `scripts/` folder next to `data/`, `predictions/` and the organisers' `tutorial/`). A few use the current folder or the `OPENBIND_ROOT` setting. To run one, recreate that layout and supply its inputs.
- Scripts import each other by file name, and some imports cross the folders here (for example `gen4_blind.py` imports `final_pipeline.py` from `code/selection/`). Put the folders of `code/` on `PYTHONPATH`, or copy the files into one folder.
- The Modal scripts need a Modal account and run on GPUs. The docking scripts need a conda environment with Vina, Meeko and RDKit. The scoring scripts need the OpenStructure image built from `code/selection/Dockerfile`.
- `rnp_structure_features.py` needs `RNP_STRUCT_DIR` set to the Runs N' Poses `prediction_files` folder. Without it the default folder does not exist, and the script does not stop: it writes an error row for every sample.
- Docstrings that mention the "11 Nov upload" refer to the interim zip (built 7 Nov, uploaded 10 Nov; 11 Nov was the interim deadline).
- What runs on its own: `repair.py`, as a Python function (see "Repair" above), and `assemble_final_zip.py` with `zip_assemble.py` (see "Rebuilding the submission zip").

## Rebuilding the submission zip

The final zip has SHA-256 `9e0fb33d54a4d6ea5511fc7baf6bbd3733c789191f81cc6adc7e6f3891932068`. Its 400 members are the members of the earlier zip, which is the interim zip of the report (SHA-256 `c3c394c44fbc5153cd0d0c05bc9d0e75e38f7a8f79962016842fd646e608ae3c`) with 23 replaced: 18 OpenBind-0 poses, 4 template-guided poses and 1 repaired pose. The writer, `zip_assemble.py`, has SHA-256 `71a12e2c19c176c6eef1bbaf8914d392125f1c3cf497e2a69b74c456c101db86`, and `assemble_final_zip.py` refuses any other file.

The zips and the lane table (which lists the 23 replacements with their SHA-256) are files of the GitHub release `blind-outputs-2026-12-17`. With them three checks are possible, all in seconds, needing numpy and pandas:

```
python code/zip/assemble_final_zip.py --control earlier.zip --out control.zip
python code/zip/assemble_final_zip.py --members-dir members/ --out final.zip --expect-sha256 9e0fb33d54a4d6ea5511fc7baf6bbd3733c789191f81cc6adc7e6f3891932068
python code/zip/assemble_final_zip.py --base-zip earlier.zip --lane-spec lane_spec.csv --root . --out final.zip --expect-sha256 9e0fb33d54a4d6ea5511fc7baf6bbd3733c789191f81cc6adc7e6f3891932068
```

The first rebuilds the earlier zip from its own members and requires identical bytes: it checks the writer on your machine. The second needs a folder `members/` with exactly 400 files named `ID.pdb`. The third starts from the earlier zip, replaces the 23 members named in the lane table (each checked against two SHA-256 columns) and writes the final zip. The lane table is a CSV with the columns `Molecule_Name`, `member_path`, `member_sha256` and `x_member_sha256`; `member_path` is read relative to `--root`. The script never overwrites a zip and prints the SHA-256 it wrote.

On the Mac that built the zip, the second and third commands gave the SHA-256 above, and the first rebuilt the earlier zip byte for byte.

## Licences and citation

Code: Apache-2.0 (`LICENSE`). Documents, including this file and the report: CC-BY-4.0 (`LICENSE-docs`). Please cite the repository with `CITATION.cff`.

The challenge inputs come from OpenBind Blind Challenge 1, run by OpenBind with OpenADMET: the 400 compound SMILES are the dataset `openadmet/openbind-blind-challenge-1` on Hugging Face (Apache-2.0), and the construct sequence and the apo structure come from the challenge tutorial repository. The predicted poses in the GitHub release `blind-outputs-2026-12-17` are derived from these inputs; the dataset and the tutorial repository are not redistributed.
