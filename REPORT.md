# How the 400 poses of our final submission were generated, chosen and checked

OpenBind Blind Challenge 1: Zika virus NS2B-NS3 protease. Methods report for the final submission.

For 296 of the 400 blind compounds our final zip holds the pose that a calibration of two co-folding models ranked highest among the poses that pass a physical-validity gate; 64 fragment poses come from a fine-tuned model and 17 are the highest-calibrated pose left after a series check dropped samples; the other 23 we changed after the organisers' interim results, 22 to agree with a related earlier crystal and 1 repaired. Our forecast of the interim score missed (4.4), and we do not know why. The 23 changes are a declared judgement call that used the interim results: all are labelled NOT INDEPENDENT. The final zip scored 259 of 400 on the organisers' final leaderboard, 16 more than the interim zip, and all 16 are among the 23 changes (section 7).

**What may transfer.** (1) Stereochemistry: at rank 1, Protenix and OpenBind-0 fail the PoseBusters tetrahedral-chirality check for 36 of 84 and 42 of 84 chiral compounds (42.9% and 50.0%), Boltz-2 for 3 of 84 (3.6%); the validity gate leaves none in the final zip (5.2). (2) A registered forecast that missed, with an untested cause: rates measured where precedent was scarce were applied where it was abundant (share of lead-like compounds with a development ligand at Tanimoto 0.6 or above: 1% with series mates excluded, 54% included, 32% blind; 4.4). (3) The idea we would most like tested for new ligands in a known pocket: does agreement of a pose's core with the nearest related crystal separate right from wrong poses? Our evidence is a development association, largely inside one deposition batch (4.5), and the registered blind test, which reads ADOPT on one campaign (section 7). (4) OpenFold3 names samples in sampler order, not score order (3.2).

## 1. Summary

- **Final zip.** One PDB file per compound: 80 Boltz-2 poses, 233 Protenix, 64 from a Protenix model that we fine-tuned (fragments only), 18 OpenBind-0, 4 template-guided and 1 repaired Protenix pose (section 3).
- **Chosen.** Step 1 (20 Oct rule): the pose with the highest isotonic-calibrated confidence among the ten Boltz-2 and Protenix samples that pass PoseBusters 0.6.5 `redock` (4.1). Steps 2 and 3, registered after the development holdout was opened, chose 64 fine-tuned fragment poses and 17 re-picks (4.2, 4.3); step 4, after the interim results, replaced or repaired 23 poses (4.5, 3.4). We did not test whether the calibration adds anything beyond the gate plus each generator's own top confidence (4.1).
- **Forecast and miss.** We forecast the interim zip's score at 174.6 of 400 (90% range 143 to 201 from refits and outcome draws alone, 126 to 224 with the judged terms); it scored 243, so the forecast missed. The cause is unknown (4.4).
- **Development evidence.** On the 77-compound development holdout, a hard cluster split that is not a forecast of the blind rate, the registered rule picked 18 right on the tutorial scorer (0 of 28 fragments); on the 28 held-out fragments the fine-tune's per-sample success was 0.033 against 0.000 for the base arm on the tutorial scorer, a difference we do not read as an improvement, and 0.181 against 0.036 on the lenient scorer (post hoc; the picks: 2 of 28 against 0 of 28) (4.1, 4.2).
- **Status of the change.** 23 poses changed after the organisers' interim results, a declared judgement call that used them (4.6): 22 replace a pose whose core lay more than 2.0 Å from the nearest related crystal with an agreeing pose (18 OpenBind-0, 4 template-guided), and 1 is repaired. All 23 are labelled NOT INDEPENDENT. Section 6 says which outside timestamps cover which kinds of file.
- **Valid.** All 400 poses pass every check of PoseBusters 0.6.5 in both its `redock` (27 checks) and `dock` (22 checks) configurations, and the organisers' validator returns VALID; the interim zip had 399 of 400 (section 5).
- **Trust Card (the part meant to travel).** A separate record, released after the challenge closed, that accompanies each predicted pose and is built for new ligands in a known pocket: a validity gate, a check of the pose core against the nearest related crystal, and the model's own score in thirds. For each pose it states whether the pose's core agrees with the nearest earlier crystal of a related compound in the same pocket, shows where the model's own score falls in thirds beside the forecast rate of that kind of pick (trust v0, fitted on the development set), and labels any statement that is not independent of how the pose was chosen as NOT INDEPENDENT.
- **Result.** The final zip scored 259 of 400 on the organisers' final leaderboard, 16 more than the interim zip's 243. All 16 are among the 23 changed picks (16 gained, none lost, 7 wrong in both), against a forecast of +5.9 (80% range +2 to +10); the 23 are NOT INDEPENDENT, so this tests the replacement route and the card's filter, not the premise behind it. The registered test of the agreement verdict reads ADOPT: agree picks were right 72 of 79 times and contradict picks 0 of 11, with the agree picks ahead in all 10 groups (section 7).

**Identifiers and reading guide.** Submission zip: SHA-256 `9e0fb33d54a4d6ea5511fc7baf6bbd3733c789191f81cc6adc7e6f3891932068` (400 PDB files, 12,592,823 bytes). Interim zip (built 7 Nov 2026): SHA-256 `c3c394c44fbc5153cd0d0c05bc9d0e75e38f7a8f79962016842fd646e608ae3c`. The report starts from the zip and works back (template sections 1 to 5 map to our section 1; 2 and 3; 4, 5.2 and 5.3; 5.4; and 5.1). Appendix A dates each step; Appendix B lists software and licences; Appendix C holds detail tables and audit notes.

## 2. The prediction problem

**Target and construct.** The Zika virus NS2B-NS3 protease, in the closed-conformation construct that the organisers deposited as 29HN (ligand-free, released 1 April 2026; their dataset card names it as the construct used throughout the challenge). Two chains, one copy each, from the organisers' tutorial FASTA: chain A, the NS2B cofactor (46 residues), and chain B, the NS3 protease domain (168 residues); sequences in C.1. Our files number chain B from 1 (author numbering is our index plus 9). Each neural generator received only the two sequences, their MSAs (3.1) and the ligand SMILES: no structure, metal, water or cofactor.

**Compounds.** 400 SMILES from the organisers' blinded test file, 9 to 36 heavy atoms (mean 22.37, SD 5.78): 67 fragments (16 or fewer) and 333 lead-like compounds (17 to 36). 84 carry specified stereocentres, 1 a specified E double bond and 3 a formal charge; none has an unspecified stereocentre, a stereogenic double bond of unspecified geometry or more than one component.

**Public structures.** The rules allow earlier public NS2B-NS3 structures; we used two sets.

- *Development set.* 140 PDB entries of the exact construct with one bound ligand each, released 2024-05-08 to 2025-05-28 (additives dropped; one racemate entry excluded). All postdate Boltz-2's training cutoff (2023-06-01 in its report, Passaro et al., bioRxiv 2025; the other cutoffs are in C.1) and predate OpenBind-0's (2025-06-30); the Protenix base cutoff is 2021-09-30.
- *Related-crystal library*, fixed on 19 Nov 2026: 184 crystals, the 140 development crystals plus 44 further public complexes of the same protease (released 2016-12-14 to 2026-04-15).

No development ligand has the same InChIKey, or connectivity layer of it, as any blind ligand (0 of 140). The 63 fine-tuning ligands (3.2) have a maximum Morgan (radius 2, 2048 bits) Tanimoto similarity to their nearest blind ligand of 0.860 (median 0.413); 18 are at 0.6 or above and 1 at 0.8 or above. Close analogues of some blind compounds are in public structures by design, so we describe the task as new ligands in a known pocket.

**Anchor and core.** A compound's anchor is the library crystal with the highest Morgan Tanimoto similarity (radius 2, 2048 bits) to the compound among those whose maximum common substructure with it (RDKit, 5 s limit, rings matched only to rings and kept whole) has at least 7 heavy atoms and covers at least 50% of the compound's own heavy atoms; that substructure is the core, and a compound with no such crystal has no anchor. The series check and the template-guided pipeline anchor against the 139 usable development crystals (dev_7HP3, whose chain B is numbered six higher, is never an anchor); routes O and G (4.5) test the core against the 184-crystal library.

## 3. Candidate poses

### 3.1 Common setup

The 400 SMILES were given verbatim, with no protonation or tautomer step. No neural generator received templates or contact or pocket constraints. One set of MSAs, requested from the ColabFold MMseqs2 server, served every engine. All four neural generators ran on Modal GPUs. The Mac ran the PoseBusters gate and the pick code, the AutoDock Vina docking of the template-guided arm and the repair (all on CPU), and the format checks (detail in 3.4, 4.1, 5.1, 5.2 and C.3).

### 3.2 Neural generators

Boltz-2, Protenix and OpenBind-0 ran on all 400 compounds on 20 Oct 2026; the fine-tune trained on 1 Nov and ran on the 67 fragments on 4 Nov. The four generators made 7,005 structures: Boltz-2 2,000 (80 poses in the final zip), Protenix base 2,000 (233), fine-tuned Protenix 1,005 (64) and OpenBind-0 2,000 (18). Checkpoints, hashes, settings and the commands as executed are in Table C1 and C.2.

**Protenix fine-tuned (LoRA).** The base model plus low-rank adapters (rank 8) and a retrained confidence head, 7.31 M trainable parameters of 368.48 M, trained on the 63 entries of the development `tune` split (4.1) for 1,000 steps on one H100; only the final checkpoint (step 999, zero-indexed) was used, with the recipe and step count from an earlier pilot. It ran on the 67 blind fragments, 3 seeds x 5 samples. The checkpoint (on a Modal volume only) is loaded under the base file name, so its run manifests print the base model name; the hash identifies it. The recipe table is in C.2.

**OpenBind-0.** The organisers' open model. By their announcement of 21 August 2026, its training set contains "no OpenBind data, only public structures": PDB entries released up to 30 June 2025, which include earlier public NS2B-NS3 structures but none of the consortium's unreleased data. We converted its mmCIF output on 20 Oct, with `sample_ranking_score` as `confidence_score`. OpenFold3 names its five samples in the order its sampler returns them, not by score; the highest ranking score falls on the second sample for 233 of the 400 compounds (80 if position carried no information; all five counts are in C.2). This is not an indexing error (the confidence of each converted file matches the same raw sample in every case); we attribute it to the sampler re-applying the model seed for every query, which we read in the 0.4.5 source and did not check in the 0.5.0 container (C.2). The 18 final-zip poses are byte copies of the converted files: 17 are the second sample (`model_1`), 1 the fourth (`model_3`); the highest ranking score tends to fall on the second sample for compounds of their size (C.2: about 12.5 expected from size, 17 observed); each was chosen by its own ranking score among its gate-passing samples, not by its position.

### 3.3 The template-guided pipeline

This pipeline builds a compound's pose onto an earlier crystal of a similar compound; it is not a neural model. It ran on 7 Nov 2026 on the Mac, with the 139 development crystals as library and 399 of the 400 blind compounds as queries. The code reads no scoring file and asserts that no library ligand shares an InChIKey connectivity layer with a query. One compound was left out (reason in C.3); its zip member is the frozen pick, which passes every check.

It has two arms: tethered docking (TD) places conformers with the core atoms fixed to the anchor ligand's crystal coordinates and optimises them with AutoDock Vina in the anchor crystal's own protein (365 of 399 queries had an anchor); shape-and-colour alignment (SA) aligns conformers to the ligands of the top library crystals (settings in C.3).

Each pose is the donor crystal's protein plus the ligand block from the query's own Boltz-2 file at the new coordinates, and goes through the PoseBusters gate. Of the four template-guided poses in the final zip, three came from TD and one from SA, each with a development crystal as donor (pass counts and the four poses' values: C.3).

### 3.4 The repaired pose

The interim pose for one compound was a Protenix base pose that failed two PoseBusters checks (`non-aromatic_ring_non-flatness`, `minimum_distance_to_protein`), as did all five Protenix samples of that compound. The repair re-embeds atoms whose 3D chirality disagrees with the SMILES (ETKDGv3, other atoms fixed), then minimises the ligand alone with MMFF94 plus a clash penalty against fixed protein atoms and a harmonic restraint to the starting positions. The function reads no outcome label and no reference, but the registered check of its run (19 Nov) cited the related crystal, which is why the pose prints NOT INDEPENDENT. Its method was fixed and run before we decided to use the result; any look at the compound's geometry before that decision is declared in the registration of 7 Dec for this change, which also says that the frozen output was kept over a ring-aware variant after those looks. The limits registered on 19 Nov (RMS heavy-atom displacement at most 1.0 Å; core RMSD to the series anchor at most 1.5 Å) were met: displacement 0.76 Å (largest single-atom shift 1.66 Å), core RMSD to the anchor 0.37 Å before and 0.92 Å after. It ran once, on the Mac.

## 4. How one pose was chosen per compound

Our final submission changes 23 of the 400 poses archived on 7 Nov 2026 and scored at the interim; the rest are byte-identical. The released picks table marks them route X and gives the generator, sample index and zip-member file of every pose. Steps 1 to 3 chose the 377 unchanged poses (296 + 64 + 17); step 4 and the repair changed 23 (routes O, G, REPAIR; 4.5). Only steps 3 and 4 use the related-crystal comparison (Table 1): it bands a pose's shared core by distance to the nearest related crystal (within 1.5 Å, 1.5 to 2.0 Å, beyond 2.0 Å), and the Trust Card prints the model's own score as a position in thirds (not a probability) beside the forecast rate of that kind of pick (trust v0, in-sample on the development set until the blind answers arrive).

**Table 1. The four steps, and the repair.** Tier A: an outside timestamp from before the interim results covers the file's exact bytes; tier C: none does (Table 3, section 6).

| Step | Rule | Rule fixed | Poses | Uses the comparison | Tier |
|---|---|---|---:|---|---|
| 1. Calibrated confidence | gate, then highest calibrated confidence in a 10-pose pool (4.1) | 20 Oct 2026, before the development holdout was scored (4 Nov) | 296 kept | no | A |
| 2. Fine-tuned fragment generator | highest Protenix confidence among gate-passing fine-tuned samples (4.2) | 4 Nov 2026, after the holdout was opened | 64 | no | A |
| 3. Veto and re-pick | drop samples whose core differs from the anchor's, re-pick (4.3) | 4 Nov 2026 | 17 | yes | A |
| 4. Replace | an agreeing pose from OpenBind-0 (route O) or our template docking (route G) (4.5) | route rules 25 Nov 2026 | 22 (18 + 4) | yes | O: A; G: C |
| Repair | one pose repaired after it failed a validity check (3.4) | 19 Nov 2026 | 1 | see 3.4 | C |

### 4.1 Step 1: calibrated confidence

Step 1 picks, for each compound, the gate-passing pose with the highest isotonic-calibrated confidence among ten (5 Boltz-2 and 5 Protenix samples). 191 of the 400 compounds have at least one failing sample in that pool; the gate fails Protenix's rank-1 sample for 108 compounds and Boltz-2's for 4 (failing the chirality check: 36 of 84 chiral compounds for Protenix, 3 of 84 for Boltz-2; 5.2), and one compound has no passing sample (its pick, which keeps all ten samples eligible, is the pose later repaired, 3.4). The rule chose 230 Protenix and 170 Boltz-2 poses on 20 Oct; of the 296 picks kept in the final zip, 222 are Protenix and 74 Boltz-2, 277 the generator's own top-ranked sample and 19 a lower-ranked one. Within a generator the pick is thus mostly the raw top-confidence sample; the maps mainly decide between the two generators.

1. *Gate.* A pose is eligible if it passes PoseBusters 0.6.5 `redock`, with the reference ligand built from the challenge SMILES and the RMSD columns dropped; an exception while reading the pose counts as a failure. If no pose of a compound passes, all of its poses stay eligible. OpenBind-0 poses do not enter this pick.

2. *Score.* For each generator we fitted an isotonic regression of full success under the lenient scorer (defined below) on the generator's confidence, using all 63 tune compounds (315 samples per generator). The eligible pose with the highest `p_sel = isotonic(confidence) + 1e-6 x confidence` is picked. The maps are monotone, with 7 flat steps from 0 to 0.60 for Boltz-2 and 8 from 0 to 1.00 for Protenix, joined linearly between steps (the top step of Protenix's map is 16 tune samples, all successes). On all 400 compounds the rank-1 Protenix pose averages p = 0.556 and the rank-1 Boltz-2 pose 0.350; the top step of Protenix's map rests on few samples, and out of sample both maps were over-confident (below).

**Development split and labels.** The 140 development ligands were clustered and assigned by whole cluster to 63 `tune` and 77 `holdout` entries (C.4). A sample is a full success if BiSyRMSD is below 1.5 Å, lDDT-PLI above 0.8 and it passes the run's PoseBusters `redock` check. "The tutorial scorer" below is the evaluation function of the organisers' tutorial, run unchanged; "lenient" is our copy with one change, which accepts two chain mappings that agree wherever both are defined, and every calibration label comes from it (C.4).

**Development holdout.** The rule was fixed on 20 Oct and its picks for the 77 holdout compounds were in the 3 Nov stamped manifest, so the single scored opening on 4 Nov was a registered out-of-sample application of step 1; steps 2 to 4 were designed after it, and its labels were read again later (Appendix A). It found 18 of 77 right on the tutorial scorer (0 of 28 fragments). On the same 77, each generator's rank-1 pose was right for 10 (Boltz-2) and 14 (Protenix). These two counts are descriptive: computed after the opening, and we ran no test of the differences. The map is over-confident out of sample: the selected holdout poses averaged p = 0.50 and 19 of 77 were right on the lenient scorer it was fitted to. So p is an ordering, not a calibrated probability, and we ran no confirmatory test on the holdout of whether it adds to the generators' own confidence. The holdout is a hard whole-cluster split, so its rate is not a forecast of the blind rate (4.4).

**Re-derivation.** On 28 Nov we re-derived the rule from scratch from the tune labels and the PoseBusters tables of the two runs: all 400 picks (generator and sample) equal the file written on 20 Oct (score agreement and tie-break: C.4).

### 4.2 Step 2: fine-tuned fragments

For each of the 67 blind fragments there are 15 fine-tuned samples (5 for each of 3 seeds). The pick is the PoseBusters-passing sample with the highest Protenix confidence; ties go to the lowest seed, then the lowest sample index. 818 of the 1,005 samples pass the gate and 64 of the 67 compounds have a passing sample; the 3 others keep their frozen Boltz-2 pick. The picks table labels the 64 as produced by a model trained on related crystals.

On the 28 held-out fragments the fine-tuned model had per-sample success 0.033 against 0.000 for a compute-matched base arm on the tutorial scorer, and 0.181 against 0.036 on the lenient one (13 compounds up, 2 down); the pick rule of this step gave 2 of 28 right on the tutorial scorer and 7 of 28 on the lenient one, against 0 of 28 for the frozen picks. The fragment subgroup and the rule were chosen after the holdout was opened, so this is descriptive.

### 4.3 Step 3: the series check

The series check, the first step to use the comparison, covers the 333 lead-like compounds; 305 have a development crystal as series anchor, the other 28 none and are never changed. It takes the frozen pool and the gate of 4.1, bands each sample by its core RMSD to the anchor's core (agree, in between, differ), drops the samples that differ unless no non-differing, gate-passing sample remains (then the frozen pick stays), and takes the highest `p_sel` of the rest.

Without step 3 the procedure reproduces all 400 frozen step-1 picks (333 lead-like compounds and 67 fragments). Applied to the lead-like compounds, step 3 changes 17 picks; they are in the interim zip of 7 Nov, and a 28 Nov re-run of this step's script on the frozen per-sample table obtained the same 17. All 17 old picks differed from their anchor (core RMSD 2.001 to 8.202 Å) and passed the gate. The 17 new picks agree for 10 and lie in between for 7. The anchors are development crystals, holdout crystals among them, so the picks table labels all 17 as chosen with a related crystal.

### 4.4 The forecast and the miss

**What we forecast.** On 7 Nov 2026 we froze a forecast of the interim zip's score. Its model (trust v0) gives each pick the success rate of its evidence class on the 140 development compounds (core agreement with a related crystal, compound size; the 17 series-check re-picks form their own class, rated 0.46 from 5 right of 10 development re-picks, smoothed toward the pooled rate), with a 90% range from 2,000 cluster-bootstrap refits and outcome draws. On the tutorial scorer the lookup's rates, each the in-sample rate smoothed toward the pooled rate of the 140 development compounds, were 0.70 for lead-like picks whose core agrees with the nearest related crystal within 1.5 Å (46 compounds), 0.59 between 1.5 and 2.0 Å (4), 0.06 beyond 2.0 Å or without such a crystal (39) and 0.03 for fragments (51); they are forecast rates, not evidence for the premise of step 4 (4.5). It forecast 174.6 of 400 poses right (43.6%) on the tutorial scorer, with a 90% range of 143 to 201 from refits and outcome draws alone; lenient scorer, 180.6. Two judged terms, composition (a standard deviation of 6 percentage points) and hardware (1 percentage point), were combined with that spread in quadrature, which widens the range to 31.3% to 56.0% (126 to 224 as counts). A reading table of 8 Nov fixed the word for every possible total: held, held only within the composition allowance, or missed. Both files are in the interim hash list (timestamped 9 Nov, section 6; its SHA-256 posted publicly on 10 Nov, before our upload and the interim results).

**The forecast missed.** The interim zip scored 243 of 400 (60.75%) on the organisers' one-off interim leaderboard: above the 90% range, and above the wider range with the composition and hardware terms, so the word is missed on both scorer variants. The total lies at percentile 0.989 of the wider forecast distribution (0.983 for the lenient variant). The forecast and the result both refer to the scoring before the stereochemistry check and rescoring of all submissions that the organisers announced on 24 Nov.

**What we learned.** The range was too narrow for what we already knew: development lines on file before the interim result (tune to holdout −9.4 points, holdout to tune +10.1) implied a level spread of about 8 points net of sampling and refit noise, against the 6 registered, and the 90% range held only refit and outcome noise. Our live hypothesis, untested, is that the success rates were measured where precedent was scarce and applied where it was abundant: the share of lead-like compounds with a development ligand at Morgan Tanimoto 0.6 or above is 32% for the blind set, 1% for development compounds when their series mates are excluded (as their rates were measured) and 54% when they are included. The other effects we could measure (reference quality, generator mix) leave most of the miss unexplained, and reference quality is confounded with deposition batch on development data. The cause is unknown. If the hypothesis is right, the development rates behind the premise of step 4 and the Trust Card were also measured where precedent was scarce, so they may not carry to precedent-rich chemistry, and the card's thirds are an ordering, not rates to expect on a new series.

**What it means for this report.** Nothing in this report rests on the forecast level, which was wrong. The rates printed on the Trust Card (section 4) are the forecast's development-set rates, except for the 23 changed picks, which print the rates declared for their routes; neither is how often blind poses are right. The 23 changed picks are read under the reading plan of 4.6: one forecast of their net effect, scored once. The card's claims concern ranking and records (section 6), not a score level; one total cannot test the ranking.

### 4.5 Step 4: replacement from two sources

After the organisers' interim leaderboard was published (by 12 Nov 2026), we replaced 22 poses. The criterion, agreement with the nearest related crystal, is a premise, and a weakly supported one: its evidence is a registered association on the development holdout, largely inside one deposition batch, and a version restricted to earlier crystals fell short of its registered bar (details below). The registered test on the blind set is in section 7. On the tutorial scorer: 16 of 26 picks whose core agreed within 1.5 Å were right, against 1 of 41 whose core was more than 2.0 Å away, a difference of +0.59 (95% cluster-bootstrap interval +0.38 to +0.76). Two limits: among lead-like picks it sits mostly inside one deposition batch (inside it 14 of 20 against 0 of 4, outside 2 of 6 against 1 of 15; the 41 also hold 22 fragments, none of them right), and a version restricted to crystals released before the compound's own fell narrowly short of its registered bar (8 of 14 against 10 of 35). The replacement pool is 57 compounds: the 56 that the card flags (lead-like, with an anchor in the related-crystal library, and an interim core more than 2.0 Å from it) and one more, flagged only against the 184-crystal library (the card shows no precedent for it), whose anchor entry is a racemate. 22 were replaced; 18 were left out by the stereochemistry condition (1 anchor entry is a racemate; for 17 our check finds the stereochemistry inverted against the anchor's ligand); for 17 neither source met its conditions. None of the 17 series-check re-picks is among the 57: against the 184-crystal library each keeps the same nearest crystal and lies within 2.0 Å of it. Route O takes flagged compounds meeting its conditions (Table 2), route G those that O left. For each of the 22, no gate-passing sample of our own agreed with the anchor within 1.5 Å. Agreement with an anchor cannot detect a real change of binding mode between analogues; the 22 replacements assume there is none.

**Table 2. The conditions of routes O and G.** Both require the core within 1.5 Å of the anchor core in the 184-crystal library; route G's poses, donors and occupancy score use the 139 development crystals only (the compound's own anchor and templates removed from the score). By rule, each of the 22 replacement poses lies more than 2.0 Å (whole-ligand RMSD) from the interim pose it replaces.

| Condition | Route O (OpenBind-0) | Route G (template-guided) |
|---|---|---|
| Candidate | OpenBind-0's own chosen sample (its highest-confidence gate-passing sample of five, recorded on 20 Oct); no other is considered | TD and SA poses passing the pipeline's own gate, pooled and ranked by one occupancy score; duplicates (whole-ligand RMSD 0.10 Å or less) dropped; the top 3 examined, the first eligible taken |
| Further conditions | none | donor ligand not stereo-inverted; compound-donor Morgan Tanimoto (radius 2, 2048 bits) at least 0.40 |
| Ranking score | none (one candidate) | occupancy (higher is better; ties go to TD, then the lower index): mean over ligand heavy atoms of the log density (Gaussian, 1.0 Å width, plus 0.001) of library-crystal ligand atoms of the same type (polar N or O, or other) at the atom's position, crystals on a common frame |
| The file | OpenBind-0's own sample and protein model, byte for byte the converted file of 20 Oct; the crystal entered only in deciding which compounds to replace and in testing that the sample agrees with it | the pose of 3.3, built on the related crystal the card compares it with (agreement by construction for TD, by design for SA); after the rigid move below it passes PoseBusters in both configurations, the format checks and the validator (no repair was needed) |

A first check on 25 Nov found that the pipeline's own top-ranked pose agreed with the related crystal for all four compounds that later took a template-guided pose; about an hour later, before the other candidates were measured, we wrote down the rules. The two settings fixed after that, and what the stricter alternatives would have changed, are in C.5.

Under the registered rules an OpenBind-0 pose could cover 18 of the 22 compounds and a template-guided pose 16: 12 either, 6 only O, 4 only G (no OpenBind-0 pose qualified for them). For 11 of the 12 either-source compounds the G pose lies within 2 Å of the O pose. This shows that the placement is stable, not that it is right, and it is only partly independent: both poses lie within 1.5 Å of the same anchor core (C.5).

**How the template-guided and repaired poses sit in their files.** A template-guided pose is built in the frame of an earlier crystal's protein, and a file written there holds that crystal's partial protein, not the full protein construct of this challenge. We did not put such files in the zip: each template-guided ligand was moved rigidly (C.5) into our interim protein model, so the zip member is that model with only the ligand block (and its bond records) replaced by the moved ligand. The repaired pose differs from its interim file in ligand coordinates only; OpenBind-0 files keep their own protein. The ligand was not re-docked or relaxed, the validity checks tested the fit, and we do not know how our superposition compares with the organisers' scorer alignment. The move departs from an earlier caveat of ours (4.6).

### 4.6 The judgement call: what it used, what it departs from, what it is not

Our final submission changes a small set of picks against the submission scored at the interim. The project lead chose the change after the organisers had published the interim aggregate results, and the choice used those aggregates. It is a declared judgement call, not the outcome of a pre-registered test. We made no probe uploads, used no difference between live and interim scores, did not ask the organisers whether this use is acceptable, and will not change the set again. The interim zip of 10 Nov was our only upload as of 8 Dec 2026; the final zip was uploaded on 14 Dec. Two differences between live and interim scores were computed and not used (Appendix A). The interim submission stays archived and hashed; each changed pick is labelled by route.

The organisers run two leaderboards: a live one, which scores about half of the 400 compounds and updates through the challenge, and a one-off interim one, which scored all 400 compounds on entries uploaded by the 11 Nov deadline and was visible on 12 Nov.

**What the decision used.** The choice of the two replacement routes, and of route O where both sources qualified (25 Nov), was made after the interim results and after we had seen which compounds each would change; it is a declared judgement. The model that rated each change against the pick it replaces cannot be shown to have been built without the interim results: its pose-precision prior (0.74) and its other judgement inputs were set after them, with no derivation on file, and the success chance it gives the repaired pose (0.40) is an estimate that used them. A second estimate of the change, built from our interim total, is committed by hash and scored beside it as a rival. No reference structure of any blind compound was available to us and the route conditions use only label-free inputs.

**Departures.** The main departures from earlier rules of ours are: no OpenBind-0 or template-derived pose as a pick; never using the related earlier crystal to choose a pose; not rescuing a pose that fails the validity check; not reacting to the interim result; and, for the four template-guided poses, our caveat of 1 Nov that no repair would be added to template-derived files after the held-out development set was opened on 4 Nov, which the rigid move into our interim protein file on 25 Nov breaks (4.5). Each departure is recorded with date and source in our registrations and dated project notes, committed by hash before our final upload; the declaration that we release after the close lists the departures by theme, and the clause-by-clause register of them is committed by hash only.

A reading plan, listed in the hash list of the final submission (outside timestamp of 7 Dec 2026, Bitcoin block time 17:53 UTC), fixed how the 23 changes would be read: one forecast of their net effect, scored once, and a descriptive per-route comparison with no verdict word. The list's hash was posted publicly on 8 Dec 2026, before the upload. The plan was written after the interim aggregates, so it fixes the reading and does not make the change a test. The organisers released the references on 18 Dec 2026 and the plan was applied (section 7).

**Labels.** All 23 changed poses print NOT INDEPENDENT in the card with their route (the repaired pose: see 3.4) and their reasons: chosen with the related crystal (all), built from it (template-guided), or produced by a model that may have trained on it (the 16 OpenBind-0 picks whose related crystal predates the model's cutoff; we do not know that it did; the other 2 postdate it).

### 4.7 OpenBind-0 and our picks

Before our interim upload we read the live leaderboard once (29 Oct, Appendix A), for context; that read may have prompted our second look at OpenBind-0. The one route we then fixed for it was a pre-registered test on fragment picks, in which no leaderboard number set a threshold and OpenBind-0 did not pass, so our interim submission contained no OpenBind-0 pose. After the interim results OpenBind-0 poses entered as route O (4.5), departing from our earlier decision to drop OpenBind-0 as a source of picks. A dated account of that read, written before our first outside timestamp, is covered by that timestamp; it quotes leaderboard figures, so it is not reproduced here. Written as it was then, it describes OpenBind-0's role up to that time only; for the final submission, this section applies.

## 5. Checks

### 5.1 The zip, the validator and format

The zip holds 400 entries named `blind_challenge_NNN.pdb` (001 to 400) and nothing else; the build is deterministic. Every file holds chain A (NS2B, 1 to 46), chain B (NS3, 1 to 168) and chain C (ligand `LIG`), and no waters, ions or cofactors; our format checker, run against the organisers' FASTA on all 400 members, found 0 failures. The organisers' released validator (`structure_validation.py`) returns `VALID` for the final and the interim zip. It checks that all 400 files are present, each with exactly one residue `LIG`, at most 3 chains and a ligand RDKit can match to its SMILES, not protein completeness or pose quality; two negative controls (a member missing; `LIG` renamed `UNL`) were both `INVALID`. It is the organisers' released code, not their scoring backend.

### 5.2 PoseBusters

We used PoseBusters 0.6.5 in two configurations. **`redock`** embeds the reference ligand from the challenge SMILES (seed 42), drops the RMSD column and reports 27 columns: the 22 of `dock`, the check that the reference loads, and four identity checks (`molecular_formula`, `molecular_bonds`, `double_bond_stereochemistry`, `tetrahedral_chirality`), the last two being the stereo checks; it is our selection gate. **`dock`** has no reference and so reports 22 columns, with no identity or stereo check; the two otherwise run the same 22 tests with the same parameters.

On our re-run all 400 final members pass all 27 `redock` and all 22 `dock` checks, and the configurations disagree on no shared check. On 7 Dec a validity battery on the staged final zip ran PoseBusters in both configurations, three times, on the 23 changed members and 10 unchanged members drawn at random with a fixed seed, together with the validator, the negative controls above and a check that every changed file holds the full protein construct. All 33 members passed in all three repeats with identical results; the unrepaired pose of the repaired compound failed both configurations in all three. The pass counts above come from the single 28 Nov run on all 400 members.

Before selection the generators differ: of the 400 rank-1 poses, 4 of Boltz-2's, 108 of Protenix's and 78 of OpenBind-0's fail at least one `redock` check, against 1 of the interim zip and 0 of the final zip (Table C2; all samples: Table C3). The one failure in the interim zip was the Protenix base pose that route REPAIR changes (3.4).

**The stereo checks.** Both are scored against a reference that follows the SMILES, so no reference geometry is arbitrary. Per chiral compound the rank-1 `tetrahedral_chirality` failure rate is 3 of 84 (3.6%) for Boltz-2, 36 of 84 (42.9%) for Protenix and 42 of 84 (50.0%) for OpenBind-0; per-sample rates, the fine-tune and the one E double bond are in C.6.

### 5.3 Selected rank and integrity

**Selected rank.** Among its own generator's samples for that compound, the final pose is rank 1 (the highest confidence) for 75 of 80 Boltz-2 poses, 208 of 233 Protenix, 55 of 64 fine-tuned and 16 of 18 OpenBind-0 (Table C4).

**Integrity.** The provenance-table SHA-256 lines of the 23 changed members match the bytes in the final zip; the 4 template-guided members and the repaired member keep every protein line of the interim member of the same name. The 18 OpenBind-0 members equal the SHA-256 lines of the 3 Nov timestamped run list (18 of 18), as do the 336 Boltz-2 and Protenix poses of the interim zip from the 20 Oct runs (336 of 336).

### 5.4 Confidence of the selected poses

Table C5 gives the confidence summary of the selected poses. The confidence scores are not comparable across generators (OpenBind-0's ranking score is not a probability and exceeds 1). The comparable quantity is the isotonic p that chose the pose (a map from each generator's confidence to its success rate on 63 development compounds); only Boltz-2 and Protenix have one. The maps are fitted on the compounds they describe, so p ranks poses and is not a calibrated probability (4.1).

## 6. Records, timestamps and reproducibility

**Records.** Every Modal inference shard has a manifest (tool version or image tag, command or flags, hardware, start time, return code, input hash); the picks table gives each pose's SHA-256. We released most of our code with the final submission (upload: 14 December 2026) and the Trust Card modules (`code/card/`) after the close; the picks table, pose files, registered documents and hash lists are files of the repository's GitHub release `blind-outputs-2026-12-17`. The scripts that apply the repair to one pose and the forecast scripts are published only as hashes (the README lists them): they cannot run without our internal files, and the forecast files that the forecast scripts wrote are on the posted hash list.

**What outside timestamps show, and what they do not.** Two outside timestamps (OpenTimestamps proofs, Bitcoin attestation) predate the interim results: on 3 Nov, of a manifest of 5,801 frozen files that includes the step 1 rule and picks and the OpenBind-0 files; on 9 Nov, of the hash list of the interim zip built on 7 Nov. A timestamp shows that bytes existed before a time, not when we chose to use them or that we had not looked at them. No pre-interim outside timestamp covers the template-guided candidates (7 Nov), and no outside timestamp shows the order of the 25 Nov steps, the dates of steps 2 and 3 or when the route rules were set; these rest on file times and logged hashes (Appendix A).

Two later outside timestamps, both made after the interim results and before the final upload, cover the tier C files. On 2 Dec 2026 a manifest of the frozen files that had changed or been added since 3 Nov was timestamped; it lists the SHA-256 of each of the four route G poses and of the repaired pose, byte for byte as in the final zip, and the files of the template-guided candidates built on 7 Nov. On 7 Dec the hash list of the final submission was timestamped; it lists the final zip, the file of the 400 member hashes and the 2 Dec manifest. Each shows that the bytes existed before its time, not when we chose them. The proofs of all four timestamps are released after the close, with the manifests and hash lists they stamp, so that each date can be checked.

Our tier listing, `tiers.tsv` in the GitHub release `blind-outputs-2026-12-17` (rows that fail our release check stay hash-only), gives each listed file a tier (Table 1 shows the tier of each kind of pick).

**Table 3. Tier key.** (Tier B, a hash in our own dated log from before the holdout opened, is unused here.)

| Tier | What covers the file | Files |
|---|---|---|
| A | an outside timestamp from before the interim results covers its exact bytes, directly or through a hash list | unchanged picks, through the interim zip; route O files (the exact bytes of each converted file were in a run list covered by the first timestamp; only our registrations show when we chose them) |
| C | no outside timestamp from before the interim results covers its exact bytes; our notes and run logs count for no tier | route G and route REPAIR files, written after the interim results; neither pre-interim timestamp covers the template-guided runs they come from (the two later timestamps above cover the files). |

The tiers describe files, not decisions. Nothing here says that the final submission was fixed before the interim results were published: it was chosen after them, and only some of its files existed before.

**Reproducibility.** The Modal container images were only partly pinned: the model package (boltz 2.2.1, protenix 2.0.0) or the image tag (openfold3 0.5-conda, patch level not recorded) was fixed, but their dependencies and the image layers were not. Protenix is not bit-reproducible across containers, samples depend on which compounds share a process, and GPU types and kernels differ between runs for the same seed, so a re-run gives new samples; we do not promise that the poses can be regenerated.

Our offline scoring first used the tutorial's evaluation files, which we had taken for the organisers' scoring function. The leaderboard's scores come from different code, evidently the organisers' published backend (OpenADMET/blind-challenge-template; we ran v0.2.0). Our registered reproduction check against the board caught this on the first read: it failed (G-d NOT REPRODUCED), and the test of the agreement verdict (AC-gen) was recorded as NOT RESOLVED. On 19 Dec 2026 we ran the organisers' published code on the same poses; it reproduces the board's counts for the interim zip (243 successes of 400) and for the final zip, and all 400 per-compound lDDT-PLI values of the final zip; the score means differ by less than 0.002, so the check reads NEAR, not REPRODUCED. The plan had fixed that a failed check loses the word and that a later correction cannot restore it; the project lead set that rule aside for this implementation error and decided that the registered words are issued on the corrected scorer. No threshold or test form changed and no word was added; apart from the rule set aside above, no rule changed; the correction, and the change in the AC-gen reading that follows from it (NOT RESOLVED to ADOPT), were made after the outcomes were known. On the first scorer the same test gave +9.32 with the tutorial's scorer as released and +9.66 with our patched copy of it, with the same smallest p; the corrected scorer gives +9.66. The word changed because the reproduction check failed, not because the statistic moved. The first-read files stay on record, untouched. The development-set counts on the card (16 of 26 and 1 of 19 lead-like picks) come from our 4 Nov 2026 holdout opening, before any blind structure was released; they were scored with the tutorial's evaluation files and have not been re-scored on the organisers' code. The organisers' repository had been listed in our 12 Nov scouting notes; nobody read it. One of the three registered January claims, that a contradict verdict is a veto (on the 20 Oct picks, never uploaded: 6 of 73 lead-like contradict picks right, upper bound 0.149 against the bar of 0.15), meets its bar by 0.0013 under the cluster order our program uses; the registration does not fix that order, and another equally reasonable cluster order gives 0.1507, which would not meet it.

## 7. What we do not know, and what we use

**What we do not know.**
- **Accuracy and agreement.** Step 4 assumes that the agreeing pose is the better one; the registered holdout and the blind test below show an association with success, not that agreement makes a pose better, and neither is a clean test of the rules of step 4 (the blind picks were chosen with the related crystal in view); a pose that agrees with its related crystal can still be wrong in the pocket of its own compound.
- **Backend.** We do not see the leaderboard's code. The organisers' published backend (v0.2.0), run after the close, scores every file of both zips and reproduces the counts of both zips and all 400 per-compound lDDT-PLI values of the final zip (section 6), so we take it to be the same; the validator accepts the placeholder cell of our changed members and OpenBind-0's protein chains with warnings (details in C.9).

**What the references showed.** The final zip scored 259 of 400 on the organisers' final leaderboard, against 243 for the interim zip. All 16 additional successes are among the 23 changed picks: 16 gained, none lost, 7 wrong in both. The reading plan of 4.6 had forecast a net change of +5.9 (80% range +2 to +10). By route, the OpenBind-0 poses gained 13 of 18, the template-guided poses 2 of 4 and the repaired pose 1 of 1. The 23 are NOT INDEPENDENT of the interim results, so this tests the replacement route and the card's filter, not the agreement premise. The premise itself was tested by the registered test of the agreement verdict (AC-gen): within each of 10 groups of picks with the same related crystal and generator, it compares the share of agree picks that are right with the share of contradict picks that are right, and adds the differences. It reads ADOPT: agree picks were right 72 of 79 times and contradict picks 0 of 11, the sum of the differences is +9.66 of a possible +10, and the exact sign-flip p is 0.00098 against the registered level of 0.0125. It rests on 11 contradict picks (one in 9 of the 10 groups) and on one campaign, and the picks were chosen with the related crystal in view. It does not show whether agreement adds anything beyond the model's own confidence: that is NOT SHOWN.

**What we use.** No proprietary data and no AlphaFold 3 weights or outputs were used; every model weight is public and openly licensed (Appendix B), and the only training data we added are public PDB entries.

## Acknowledgements

We thank the OpenBind consortium and OpenADMET for the challenge, data, evaluation code and report template, the ASAP Discovery Consortium for many of the compounds, the authors of the open models and tools we used, and the depositors of the public PDB entries.

## Appendix A. When each step happened, and what dates it

| Date (2026) | Step | What dates it |
|---|---|---|
| 19 and 20 Oct | MSAs (19 Oct, one-compound local Boltz-2 test); Boltz-2, Protenix and OpenBind-0 runs, the 20 Oct rule registered and applied (20 Oct) | logs, manifests, file times; the 20 Oct files are in the manifest timestamped on 3 Nov |
| 29 Oct | we read the organisers' live leaderboard once, for context; nothing of ours had been uploaded; the next day we drafted and approved the OpenBind-0 fragment test | our saved copy of the page data (SHA-256 `ba4f2e7e7709f291fa9dfad4c87abb4dbbe450a575db99e82694497b078f28ae`) is a line of the 3 Nov manifest; our dated account is in the registration of 1 Nov, also covered |
| 1 and 3 Nov | fine-tune training (1 Nov); outside timestamp of a manifest of 5,801 frozen files (3 Nov) | training log; OpenTimestamps proof, Bitcoin attestation |
| 4 Nov | development holdout opened and scored (the one registered opening; its labels were read again under the same gate on 7, 10, 12, 20 and 25 Nov (see the project log), and, with no log entry, the holdout score files once more on 28 Nov for the two counts in 4.1); fine-tuned inference; series-check and fine-tuned-fragment rules registered after the scoring | file times, manifests, logged hashes |
| 7 Nov | template-guided candidate poses built; interim zip built | run log, file times, receipt |
| 9 and 10 Nov | outside timestamp of the interim hash list (9 Nov); interim zip uploaded (10 Nov, 11:48 UTC) | OpenTimestamps proof, Bitcoin attestation; upload receipt |
| 12 and 13 Nov | the organisers' interim leaderboard was visible and was read by us on 12 Nov (our third look at a leaderboard: 29 Oct, before our upload, and 10 Nov, to see our own row after it); their interim news post is dated 13 Nov | our saved snapshot of both tables; the organisers' post |
| 19 Nov | related-crystal library fixed; repair registered and run | file times, run log |
| 25 Nov | route rules for O and G declared; template-guided poses moved into our protein file; final zip staged; final composition confirmed | file times, hash files, project log |
| 28 Nov | rules of 4.1 and 4.3 re-derived; PoseBusters run on all 400 members of the final zip; format check and validator on both zips | run outputs, file times |
| 2 Dec | outside timestamp of the manifest of files changed since 3 Nov (route G and repair poses, 7 Nov template-guided candidates) | OpenTimestamps proof, Bitcoin block time 09:38 UTC |
| 7 Dec | final zip placed in our submissions folder; validity battery run on it; final hash list built and timestamped | run output; OpenTimestamps proof, Bitcoin block time 17:53 UTC |
| 8 Dec | public hash post by the project lead (13:58 UTC, in the challenge channel, as a reply to the post of 10 Nov): the SHA-256 of the final hash list (`a1f4a13fdffe4c1ee26777a575719cac83709d43d0c18d9522e4db80abe98fc7`) and of the card hash list (`d2d833986ce2aa783f05e2dfca8877ce0531bac0b16366a9b737369fa028b299`); the report follows | the post |
| 14 Dec, 17:40 UTC (planned for 10:00 UTC; moved on 9 Dec from 10 Dec, 12:00 UTC; the zip is the one whose hash list was stamped on 7 Dec and posted on 8 Dec) | final upload of the final zip with the report link (the report as linked at the upload is commit `0277376cbfffa9966f2211b3be2d48b26b716d6a`); code released | the organisers' bot, about 17:42 UTC: the submission of 17:40:37 UTC is valid |
| 19 and 20 Dec | scoring with the organisers' published code on the same poses; reproduction check read again; registered words issued on that scoring (section 6) | run records, logged hashes |

**Differences between live and interim scores.** Two were computed from the organisers' published tables, and neither was used for any decision on the submission. On 12 Nov, an internal note on how the live half relates to the full set across entries with unchanged uploads included our own entry. On 18 Nov, Claude, the AI assistant we worked with, subtracted our live-half score from our interim total. Neither identified a compound. The declaration filed on 7 Dec mentions only the second.

## Appendix B. Software by environment

| Environment (used for) | Versions recorded |
|---|---|
| Mac selection environment, 28 Nov 2026 (gate, pick rules, re-derivations; the 19 Nov repair used the project environment with RDKit 2026.09.1) | Python 3.12.13, PoseBusters 0.6.5, RDKit 2026.09.1, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6 |
| Boltz-2 on Modal (L40S, driver 610.57.04) | `boltz` 2.2.1; container Python 3.11; cuEquivariance kernels; other versions not recorded |
| Protenix on Modal (L40S) | `protenix` 2.0.0; other versions not recorded |
| Protenix fine-tuning (H100) and inference (L40S) on Modal | `protenix` 2.0.0, torch 2.7.1, NumPy 2.4.1, RDKit 2025.09.3, gemmi 0.6.7, biotite 1.4.0, cuequivariance 0.13.0, cuequivariance-torch 0.8.0 |
| OpenBind-0 on Modal (L40S) | container `openfoldconsortium/openfold3:0.5-conda`; OpenFold3 release 0.5.0 was current on 20 Oct, but the patch level inside the tag was not recorded |
| Mac docking environment, built 25 Oct 2026 (template-guided docking, 7 Nov) | Python 3.13.17, RDKit 2026.03.1, Meeko 0.7.1, Vina bindings 1.2.6 (module reports 1.2.5), Open Babel 3.2.1, NumPy 2.5.4 |

Licences: Boltz-2 MIT (code and weights); Protenix Apache-2.0, the fine-tune derived from its weights; OpenBind-0 Apache-2.0 (code, weights, training data, recipes); PoseBusters MIT; RDKit BSD-3-Clause; AutoDock Vina bindings, Meeko and Open Babel Apache-2.0, LGPL-2.1 and GPL-2.0; OpenStructure LGPL-3.0; ColabFold MMseqs2 server (MSAs) a public web service, ColabFold code MIT; this report CC-BY-4.0; our code Apache-2.0.

## Appendix C. Detail tables and audit notes

Detail moved out of the main report. Each subsection names the section it came from; numbers and wording are as in the main text.

### C.1 Construct, compounds and public structures (section 2)

The construct was deposited as 29HN; the organisers' supporting files also name an earlier ligand-free structure of the optimised system, 8PN6 (released 16 August 2023). Chain A, NS2B cofactor, 46 residues: `SMGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEE`. Chain B, NS3 protease domain, 168 residues: `MKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAWDGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGKREEETPVE`.

Related-crystal library: the crystals were converted by a fixed procedure (for the 44 further complexes, the ligand's centre within 10 Å of the catalytic serine oxygen).

Cutoffs: Boltz-2's training cutoff is 2023-06-01 in its report (Passaro et al., bioRxiv 2025, doi:10.1101/2025.06.14.659707); Protenix's README gives 2021-09-30 for its base model, the same date as the AlphaFold3 cutoff; the development crystals postdate both.

### C.2 Common setup and generators (sections 3.1 and 3.2)

Common setup. One set of MSAs served every engine: a one-compound Boltz-2 test on the Mac (Metal GPU, 19 Oct 2026) requested them from the ColabFold MMseqs2 server (`https://api.colabfold.com`, `--use_msa_server`, greedy pairing), giving 268 rows for NS2B and 1,034 for NS3; none of its poses is in the submission. The four neural generators ran on Modal GPUs (L40S; the fine-tune training on one H100).

**Table C1. Generators.**

| | Boltz-2 | Protenix base | Protenix fine-tuned | OpenBind-0 |
|---|---|---|---|---|
| Engine | `boltz` 2.2.1 | `protenix` 2.0.0 | `protenix` 2.0.0, LoRA adapters merged, confidence head retrained | OpenFold3, container `openfoldconsortium/openfold3:0.5-conda` (patch level not recorded) |
| Checkpoint | `boltz2_conf.ckpt` | `protenix_base_default_v1.0.0` | step 999 (zero-indexed: the last of 1,000 steps; EMA 0.99), loaded under the base file name | `of3-ob-2025-06-30-174k.pt` (174,000 training steps) |
| SHA-256 | `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1` (our Mac's copy; the Modal copy was not hashed) | `2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04` (recorded 1 Nov) | `e5535c03f4ed6bfaf3f02651c7af8d2e6ecaa802815edf45d3281fe2b9391945` | none computed |
| Hardware, shards | Modal L40S, 4 x 100 | Modal L40S, 5 x 80 | training 1 x H100; inference L40S, 4 x 16 or 17 | Modal L40S, 4 x 100 |
| Inference settings | defaults of 2.2.1 (3 recycling steps, 200 sampling steps, `bf16-mixed`, cuEquivariance kernels) with `--use_potentials` (Feynman-Kac steering and physical guidance: 3 particles, lambda 4.0, resampling every 3 steps, 20 gradient-descent steps); seed 42 once per process | defaults: 10 recycling cycles, 200 diffusion steps, bf16, cuEquivariance triangle kernels, 5 samples per seed, seed 101, templates off | as base, seeds 101, 102, 103 | 5 samples, one model seed (2746317213), our MSAs, no templates |
| Samples (poses in the final zip) | 2,000 (80) | 2,000 (233) | 1,005 (64) | 2,000 (18) |

`model_0` is Boltz-2's highest `confidence_score` for every compound; its 80 final poses are the raw PDB files, and Protenix CIF output is converted to that layout (chains A, B, C; ligand `LIG`).

Commands, reconstructed from the run scripts, their defaults and the recorded launch flags, once per shard (`<yaml_dir>`: 100 Boltz-2 YAML files; `<inputs.json>`: the Protenix job file, 80 compounds or 16 or 17 fragments; `<queries.json>`: 100 OpenFold3 queries; `<out_dir>`: the shard's output): Boltz-2, Protenix base, fine-tuned Protenix, OpenBind-0.

```
boltz predict <yaml_dir> --out_dir <out_dir> --use_potentials --accelerator gpu --diffusion_samples 5 --seed 42 --output_format pdb
protenix pred -i <inputs.json> -o <out_dir> -n protenix_base_default_v1.0.0 -s 101 -e 5 --use_msa true
protenix pred -i <inputs.json> -o <out_dir> -n protenix_base_default_v1.0.0 -s 101,102,103 -e 5 --use_msa true
run_openfold predict --query-json=<queries.json> --output-dir=<out_dir> --inference-ckpt-path=<of3-ob-2025-06-30-174k.pt> --num-diffusion-samples=5 --num-model-seeds=1 --use-msa-server=False --use-templates=False
```

We did not set the OpenBind-0 seed: with `--num-model-seeds=1` OpenFold3 generated 2746317213 in all four shards; reproducing it needs the seed in a runner file instead of the flag, as its documentation describes, which we did not test.

**Protenix fine-tuned (LoRA).** The base model plus low-rank adapters and a retrained confidence head.

| | Recipe |
|---|---|
| Data | the 63 entries of the development `tune` split (4.1): exact-construct crystals (resolution 1.32 to 2.67 Å, ligands of 7 to 35 heavy atoms), each cleaned to NS2B, NS3 and the ligand copy nearest the catalytic Ser135 oxygen (highest-occupancy alternate location; no waters, hydrogens or other ligand copies); on 28 Nov we re-checked that none is in the holdout split and none shares an InChIKey or connectivity layer with a blind ligand |
| Adapters | LoRA rank 8, alpha 16, on every linear layer of the main pairformer stack except the pair-to-bias projection of each block: 1,680 adapted layers, 6.69 M adapter parameters; the confidence head (except its own pairformer) trained directly, 0.62 M; 7.31 M trainable of 368.48 M, everything else frozen |
| Training | seed 42, bf16, peak learning rate 1e-3 with 50 warm-up steps and cosine decay to 10%, EMA 0.99, 1,000 steps, crop size 384, 48 diffusion samples per step, training-time recycling 4 and 20 diffusion steps; 5,960 s on one H100; only the step-999 (final) checkpoint was used, with recipe and step count from an earlier pilot (42 training entries, a held-out fold of 21); inference on the 67 blind fragments, 3 seeds x 5 samples |

OpenBind-0 sample order. The highest ranking score falls on samples 1 to 5 for 22, 233, 56, 45 and 44 of the 400 compounds. OpenFold3 re-applies the model seed before every query (0.4.5 source; not checked in the 0.5.0 container), so compounds with the same heavy-atom count start from the same noise and sample position is not exchangeable across compounds (the second sample scores highest for 114 of the 133 compounds of 21 to 23 heavy atoms). In OpenBind-0's own ranking, 16 of the 18 final-zip poses are rank 1 and 2 rank 2. 17 of the 18 are the second sample against 12.5 expected from the size pattern (Poisson-binomial P about 0.006, each compound's probability taken from the other compounds with the same heavy-atom count).

### C.3 Template-guided pipeline and repair (sections 3.3 and 3.4)

The two arms of the pipeline in 3.3, with settings:

- **Tethered docking (TD).** The anchor is the template; 365 of 399 queries had one. We generate 30 ETKDGv3 conformers with the core atoms fixed to the anchor ligand's crystal coordinates and place each by local AutoDock Vina optimisation in the anchor crystal's own protein; poses whose core deviates more than 1.0 Å from the anchor core are dropped and the 5 lowest Vina energies kept.
- **Shape and colour alignment (SA).** 50 conformers are aligned (RDKit shape alignment using colours) to the ligand of each of the top 5 library crystals with Morgan Tanimoto at least 0.25; the 3 best-aligned per template are optimised with Vina in that crystal's protein and kept if heavy-atom drift is at most 2.0 Å (5 in all).

One compound was left out of the pipeline: RDKit's template bond-order assignment on the ligand lines of its own Boltz-2 pose (the source of atom names, read without connectivity records) found 29 of the 30 SMILES bonds, because one ring bond is stretched to 2.3 Å there; all five Boltz-2 samples of this compound fail the PoseBusters bond-length check.

1,381 of 1,457 TD poses and 1,586 of 1,697 SA poses pass the PoseBusters gate. Of the four template-guided poses in the final zip, compound-donor Tanimoto similarity is 0.44 to 0.58, Vina energies -8.0 to -7.2 kcal/mol, and the tether deviation of the three TD poses 0.29 to 0.97 Å.

### C.4 Step 1: development split, labels and re-derivation (section 4.1)

**Development split.** We clustered the 140 ligands (Butina, Morgan radius 2, Tanimoto at least 0.6) and assigned whole clusters, within each of four deposition groups, to `tune` or `holdout`, seed 0: target tune fraction 0.43 per group (60 entries in all), clusters added in random order until a group reached it, which gave 63 tune and 77 holdout entries.

**Labels.** We scored every sample in a container with OpenStructure 2.12.0, against each reference copy in turn, keeping the best. In the official frame the tutorial's evaluation function ran unchanged. Every calibration label comes from the lenient frame: our copy of that function with one change, accepting two chain mappings that agree wherever both are defined where the released code raises an error. A sample is a full success if BiSyRMSD is below 1.5 Å, lDDT-PLI above 0.8 and it passes the run's PoseBusters `redock` check; a sample with no score fails.

The picked poses' scores agree with the stored values to 4.8e-5, the rounding of that file, far above the tie-break term; the agreement of the picks checks the tie-break, which decides for 256 of the 400 compounds (two or more eligible samples of one generator share the highest map step that any eligible sample of that compound reaches).

### C.5 Step 4: route G set-up, the two sources compared, the rigid move (section 4.5)

**How route G was set up.** Two settings (how many top poses to examine; whether to require agreeing poses from more than one earlier crystal) were fixed after the 25 Nov rules were written down, when by our dated record only aggregate support counts had been looked at (besides the first check described in 4.5) and no per-item rung decision had been formed; under the stricter alternative for either, one template-guided compound would have kept its interim pose, a different one each time.

**The two sources compared.** On the 12 either-source compounds, the G pose lies within 2 Å of the O pose for 11 (median about 1 Å; symmetry-aware whole-ligand heavy-atom RMSD after superposing the two protein models on their shared pocket; 2 Å is a descriptive cut, not a registered threshold). Both poses lie within 1.5 Å of the same anchor core, which alone leaves their cores at most 3.0 Å apart (2.8 Å here) and the rest of the ligand free (one pair is 3.5 Å apart over the whole ligand). For 9 of the 12 the template-guided pose was built on the crystal with which route O was chosen; the other three, built on a different development crystal, lie 0.9 to 1.2 Å from the O pose.

**The rigid move.** Each template-guided ligand was moved rigidly (pocket C-alpha superposition, NS3 residues near the ligand, NS2B not used) into our interim protein model; ligand internal distances change by at most 0.0013 Å.

### C.6 PoseBusters detail (section 5.2)

The organisers' template labels the configurations differently: its "22 checks" is its redock-without-RMSD set (not our `dock`) and its "18 checks" its dock set.

**Table C2. Compounds (of 400) failing each check, and pass rates before and after selection (PoseBusters 0.6.5, `redock`).** "Rank-1" is the highest-confidence sample of that generator for each compound. All other checks pass 400 of 400 in every column.

| Check | Boltz-2 rank-1 | Protenix rank-1 | OpenBind-0 rank-1 | Interim zip | Final zip |
|---|---:|---:|---:|---:|---:|
| `tetrahedral_chirality` | 3 | 36 | 42 | 0 | 0 |
| `minimum_distance_to_protein` | 0 | 65 | 37 | 1 | 0 |
| `non-aromatic_ring_non-flatness` | 0 | 14 | 2 | 1 | 0 |
| `bond_lengths` | 1 | 3 | 0 | 0 | 0 |
| `double_bond_flatness` | 0 | 1 | 0 | 0 | 0 |
| `double_bond_stereochemistry` | 0 | 1 | 0 | 0 | 0 |
| RDKit exception (counted as failure) | 0 | 3 | 0 | 0 | 0 |
| **Compounds failing any check** | 4 | 108 | 78 | 1 | 0 |
| **Pass every check** | 396 of 400 (99.0%) | 292 of 400 (73.0%) | 322 of 400 (80.5%) | 399 of 400 | 400 of 400 |

**Table C3. All samples of each generator: passes and selected failing checks (other failing checks are not shown).** A sample can fail several checks. Of the 1,005 fine-tuned samples, 818 pass (81.4%).

| | Boltz-2 | Protenix | OpenBind-0 |
|---|---:|---:|---:|
| Samples passing (of 2,000) | 1,977 (98.9%) | 1,424 (71.2%) | 1,608 (80.4%) |
| Pass rate, 335 fragment and 1,665 lead-like samples | 1.000 and 0.986 | 0.627 and 0.729 | 0.830 and 0.799 |
| Compounds with at least one passing sample (of 400) | 398 | 348 | 378 |
| `tetrahedral_chirality` | 10 | 189 | 203 |
| `minimum_distance_to_protein` | 0 | 357 | 196 |
| `non-aromatic_ring_non-flatness` | 4 | 69 | 6 |
| `double_bond_stereochemistry` | 0 | 5 | 0 |

**The stereo checks.** Both are scored against a reference that follows the SMILES: every stereocentre (84 compounds: 81 carry a CIP stereocentre and 3 more only a ring cis/trans mark, which the check also tests) and the one stereogenic double bond are specified, so no reference geometry is arbitrary. Only those 84 compounds can fail `tetrahedral_chirality`, and all failures are among them. Per chiral compound the rank-1 failure rate is 3 of 84 (3.6%) for Boltz-2, 36 of 84 (42.9%) for Protenix and 42 of 84 (50.0%) for OpenBind-0; per sample (84 x 5 = 420) it is 10 (2.4%), 189 (45.0%) and 203 (48.3%). The fine-tuned model fails it in 91 of the 120 samples of the 8 chiral fragments (75.8%) and in none of the other 885; for 3 of the 8 all 15 samples fail, so they keep the Boltz-2 pick. The five Protenix samples that fail `double_bond_stereochemistry` are all of the one compound with a specified E double bond; their C=C torsion is 63 to 105 degrees instead of about 180, so the gate fails all five.

### C.7 Selected rank (section 5.3)

**Selected rank.** Table C4 ranks each final pose among its own generator's samples for that compound (15 for the fine-tune). The repaired pose is Protenix rank 1 (sample 0 of seed 101; not among the 233).

**Table C4. Selected rank in the final zip, for the 395 poses that have a generator rank** (the 400 minus the 4 template-guided poses and the repaired pose). Rank 1 is the highest confidence (the picks table's sample index is zero-based, ranks are one-based); a dash is beyond the pool.

| Selected rank | Boltz-2 (80, of 5) | Protenix (233, of 5) | Fine-tuned (64, of 15) | OpenBind-0 (18, of 5) |
|---|---:|---:|---:|---:|
| 1 | 75 | 208 | 55 | 16 |
| 2 | 2 | 14 | 4 | 2 |
| 3 | 1 | 4 | 2 | 0 |
| 4 | 1 | 6 | 1 | 0 |
| 5 | 1 | 1 | 1 | 0 |
| 6 | - | - | 0 | - |
| 7 | - | - | 1 | - |

### C.8 Confidence of the selected poses (section 5.4)

Table C5 gives, for each selected pose, the fields present in all generators' confidence files: mean ± standard deviation (n-1), and for the pick score and isotonic p also median; minimum; maximum. A dash: none stored.

**Table C5. Confidence summary of the selected poses.**

| Source (n) | `confidence_score` (the pick score) | isotonic p of the pick | `iptm` | `ptm` | mean pLDDT (0 to 100) | `gpde` or `complex_pde` (Å) | NS3-ligand `iptm` | NS2B-ligand `iptm` |
|---|---|---|---|---|---|---|---|---|
| Boltz-2 (80) | 0.9602 ± 0.0066; 0.9609; 0.9365; 0.9710 | 0.353 ± 0.130; 0.317; 0.000; 0.600 | 0.9760 ± 0.0067 | 0.9826 ± 0.0045 | 95.63 ± 0.74 | 0.3022 ± 0.0287 | 0.7443 ± 0.0769 | 0.7293 ± 0.0792 |
| Protenix (233) | 0.9597 ± 0.0026; 0.9600; 0.9452; 0.9652 | 0.749 ± 0.240; 0.659; 0.051; 1.000 | 0.9586 ± 0.0030 | 0.9641 ± 0.0013 | 94.26 ± 0.17 | 0.3622 ± 0.0172 | 0.9751 ± 0.0095 | 0.9040 ± 0.0227 |
| Fine-tuned Protenix (64 fragments) | 0.8776 ± 0.0051; 0.8784; 0.8620; 0.8886 | no map | 0.8758 ± 0.0054 | 0.8851 ± 0.0042 | 95.22 ± 0.11 | 0.3567 ± 0.0267 | 0.6824 ± 0.0629 | 0.5292 ± 0.0697 |
| OpenBind-0 (18) | 1.0448 ± 0.0141; 1.0483; 1.0193; 1.0657 | no map | 0.9073 ± 0.0101 | 0.9206 ± 0.0089 | 89.84 ± 0.38 | 0.4170 ± 0.0827 | 0.8912 ± 0.1138 | 0.7972 ± 0.1559 |
| Repaired Protenix (1; values of the unrepaired pose) | 0.9584 | 0.659 | 0.9574 | 0.9624 | 94.05 | 0.3487 | 0.9807 | 0.9127 |
| Template-guided (4) | a docking or shape score, not a model confidence | - | - | - | - | - | - | - |

- Template-guided poses have no model confidence; their stored arm score (minus the Vina energy for TD, a shape-and-colour score for SA) is not the occupancy score that ranked route G.
- Interface entries are chain-pair values (chain 0 = NS2B, 1 = NS3, 2 = ligand): NS3 to ligand is row 1, column 2. Boltz-2's matrix is not symmetric (its ligand-to-NS3 entry equals its `ligand_iptm`); the others are.

### C.9 Gaps in our record (section 7)

- **Backend detail (section 7).** The organisers' backend code is published (section 6). 20 of the 23 changed members carry a `CRYST1` line with a placeholder cell (14 of those 20 have none in the interim file); the validator accepts all with warnings, and the published backend, run after the close, scored them and OpenBind-0's protein chains like every other file. Our files number chain A 1 to 46 and chain B 1 to 168, whereas crystal files use author numbering (chain B 9 higher plus a different start); the tutorial's released scorer never reads residue numbers, OpenStructure aligns chain sequences, and our development labels used the same offset, so we expect the offset to be immaterial for them; the published backend scored every file of both zips.
- **Fragments and binding site.** Fragments were clearly the weakest group in our development testing, and we make no claim that the fine-tuned fragment poses are better (4.2 is post hoc). On the 28 held-out fragments the tutorial scorer gave 2 right for that rule and our lenient scorer 7 (4.2); the lenient scorer differs only in accepting two chain mappings (C.4). On the blind set, the organisers' published code, run after the close (section 6), scores 33 of the 64 fine-tuned fragment poses of the interim zip right. Our comparisons assume the compound binds in the active-site pocket; one that binds elsewhere, or induces another conformation, lies outside them.
- **Gaps in our record.** Some versions, hashes and scripts were not recorded (listed below, in Table C1 and in Appendix B).

One log entry's hash for the route G run list has a typing error (two other records give it correctly); such records count for no tier (Table 3).

Torch and kernel versions of the 20 Oct runs and the model of the Mac CPU were not recorded; the Modal Boltz-2 and OpenBind-0 weights were never hashed; the 20 Oct Boltz-2 run script has been edited since (options added on 29 Oct, defaults unchanged), and no 20 Oct run recorded a script hash at run time (the 3 Nov manifest hashes the scripts as they then stood); the script that wrote the fine-tuned pick table is not in our code folder, although the registered rule reproduces the table (67 of 67 compounds).
