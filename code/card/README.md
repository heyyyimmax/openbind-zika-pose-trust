# Trust Card modules: precedent check and verdict beside confidence

Two small modules from the Trust Card, the record that accompanies each of our predicted poses for the OpenBind Blind
Challenge 1 (Zika NS2B-NS3 protease). They are intended to let anyone run the card's two label-free building blocks on their
own predictions and reference crystals. The card's renderer, its forecast rates and its text are not part of this release.

| File | What it does |
|---|---|
| `precedent_check.py` | Module 1. For a predicted complex, finds the nearest related crystal in your library, superposes the pockets, measures the RMSD of the shared core and reports a band, a tolerance reading and an independence flag. Needs no labels. |
| `confidence_thirds.py` | Module 2. Splits the model's own confidence into thirds within each generator and tabulates picks by third and band; with your own right-or-wrong labels it adds right counts and exact intervals. |
| `example/` | A worked example of module 1 on six public PDB entries (downloaded from the RCSB PDB). |
| `tests/` | Unit tests on synthetic structures and picks. |

Requirements: Python 3.10 or later, `pip install -r requirements.txt` (numpy, RDKit, SciPy; gemmi only for the example).
Tested with Python 3.12, RDKit 2026.09.1, numpy 2.5.4, SciPy 1.18.1, gemmi 0.7.5.

```
python tests/test_precedent_check.py && python tests/test_confidence_thirds.py
python example/run_example.py              # downloads six mmCIF files, compares with example/expected_output.json
```

## Module 1: precedent check (`precedent_check.py`)

**What it measures.** For one predicted pose of a query compound:

1. **Anchor.** References in your library are ranked by Morgan fingerprint similarity to the query (radius 2, 2048 bits).
   The first one whose maximum common substructure with the query (ring atoms match ring atoms only, complete rings only,
   5 s timeout) has at least 7 heavy atoms and at least half of the query's heavy atoms is the anchor. Ties keep library
   order. A reference that cannot be read (no ligand of the given residue name, a ligand graph that differs from its
   SMILES, no protein near the ligand) is skipped; the command line lists each one with its reason, and a pose with no
   usable reference says so in its note. A core search that hits the timeout is reported in the note, since it can make
   the anchor depend on machine speed.
2. **Pocket superposition.** Residues of the anchor's pocket chain with any heavy atom within 10 Å of the anchor's ligand
   form the pocket. Their C-alpha atoms are matched to the prediction's by a global sequence alignment (gaps are free at
   the ends and where a chain's numbering jumps over a missing stretch; only the same amino acid is paired), or by a fixed
   numbering offset if you give one, and superposed (Kabsch). Fewer than 15 matched pocket residues stops the check with a
   note. Without a chain, the reference's pocket chain is the protein chain with the most heavy atoms within the pocket radius of any ligand atom, and the prediction's is the
   chain with the most matched pocket residues; the output names the prediction's chain.
3. **Core RMSD.** The smallest RMSD between the predicted ligand's core atoms (in the anchor frame) and the anchor ligand's
   core atoms, over all matches of the core in the predicted ligand.
4. **Readings.**
   - Band: agree if the core RMSD is at most 1.5 Å, disagree above 2.0 Å, between otherwise. These two edges are
     conventions whose derivation is not recorded. (The card prints a disagree band as CONTRADICT.)
   - Tolerance reading: inside at most 0.75 Å, outside above 2.05 Å, borderline otherwise. These two values were measured on
     the Zika protease's development crystals (rigidly displaced crystal ligands scored against their crystal pose with the
     organisers' pose gates); re-measure them before relying on them for another target.
   - Independence: "not independent" if the anchor entry was released before the generator's training cutoff (taken as
     the first release date its training data excludes), "independent by date" otherwise, "unknown" without both dates.
     Only the anchor entry's date is checked. Further entries of the same series released before the cutoff, a fine-tune on
     the target's crystals (give it the release date of its latest training structure as its cutoff), templates used at
     inference, and a pose built from or chosen because it agrees with the anchor can each make a result not
     independent; record those yourself.

The card gave no verdict for ligands of 16 heavy atoms or fewer (fragments) and reported them separately; the module bands
any anchored ligand and leaves that choice to you (the output gives the number of core atoms and the core fraction).

**What it does not say.** Agreement with a related crystal is not correctness: a related compound can bind differently, and a
pose can agree and still be wrong. Whether agreement tells you anything beyond the model's own confidence is not shown;
module 2 lays out that comparison but does not test it.

**Inputs (command line).**

```
python precedent_check.py --library library.csv --poses poses.csv --out results.csv
```

Options: `--cutoffs cutoffs.csv`; `--residue-offset N` (a fixed numbering offset instead of the sequence alignment); and the anchor-rule values `--min-core-atoms` (default 7), `--min-core-fraction` (0.5), `--mcs-timeout` (5 s), `--pocket-radius` (10 Å) and `--min-pocket-residues` (15).

| File | Columns (optional in brackets) |
|---|---|
| `library.csv` | `id`, `smiles`, `structure` (PDB file, path relative to the CSV), [`release_date` YYYY-MM-DD, `group`, `ligand_resname` default LIG, `chain`: pocket chain, found if blank] |
| `poses.csv` | `id`, `smiles`, `structure` (predicted complex, PDB), [`generator`, `chain`: found if blank, `ligand_resname` default LIG, `date`: use only references released before it (references without a date are then dropped), `exclude_group`: skip references of this group] |
| `cutoffs.csv` | `generator`, `training_cutoff` (YYYY-MM-DD) |

Structures are PDB text (fixed columns); files from the RCSB PDB with five-character ligand codes need converting first, as
the worked example does. Ligand: the first copy; alternate locations: A if present, else the first label. Protein: ATOM
records and amino acids written as HETATM (such as selenomethionine), alternate location blank or A. Dates must be
YYYY-MM-DD. The output CSV has one row per pose: `id`, `anchor`, `tanimoto`, `core_atoms`, `core_fraction`, `pocket_chain`,
`pocket_residues`, `core_rmsd_A`, `band`, `tolerance`, `anchor_release_date`, `generator`, `training_cutoff`,
`independence`, `note`. A pose that cannot be processed gets a row whose note starts with "error:", and the run goes on.
The output file is never overwritten.

**As a library.** `find_anchor` takes every anchor-rule value as an argument; `check_pose` takes the pocket radius,
minimum pocket residues, band and tolerance edges and match limit, plus the anchor-rule values; structures can be paths,
PDB text or lists of lines with their newlines. Also `pocket_superposition`, `core_rmsd`, `band`, `tolerance_reading`,
`independence`, `align_residues`, `unusable_references`.

## Module 2: verdict beside confidence (`confidence_thirds.py`)

```
python confidence_thirds.py --picks picks.csv
```

Options: `--level` (interval level, default 0.95) and `--out table.json` (also writes the table as JSON; an existing file is never overwritten).

`picks.csv` columns: `id`, `generator`, `band` (agree, between, disagree; CONTRADICT is read as disagree; anything else is not
counted), `confidence` (the model's own score; required and finite for every pick with a band), and optionally `right`
(1/0, 1.0/0.0 or true/false; blank while not known).

Within each generator, over the picks that carry a band, the confidence is cut at its 1/3 and 2/3 quantiles (linear
interpolation); a score equal to an edge goes to the lower third. Each third × band cell gets its number of picks and, when
every pick has a label, the number right with the exact (Clopper-Pearson) 95% interval and the right and total counts of
each generator, because generators are often unbalanced across bands. Without complete labels the table gives cell sizes
only. The interval assumes the picks in a cell are independent; compounds of one series are not, so read it as optimistic.

The table is intended to describe where picks were right. It is not a test of whether agreement adds anything beyond the
model's own score: such a test needs a comparison fixed before the labels are seen and enough picks per cell.

## How the modules were checked

Before release, both modules were run against our frozen outputs (internal runs; no labels, and no held-out crystal opened):

- Module 1 reproduced, to 4 decimals (largest difference below 1e-14 Å), the core RMSD, band and pocket residue count of all
  560 anchored samples of the tune split of our development set (two generators, five samples each, 56 of 63 compounds
  anchored, the same anchors), and of 1,510 samples of the 151 blind compounds whose anchor is a tune-split development
  crystal (library restricted to the tune split). The sequence alignment gave exactly the fixed numbering offset the
  original code used on every structure pair. This held with the pocket chains found automatically.
- Module 2 reproduced the third of every one of the 287 picks with a verdict in our interim submission of 7 Nov and the
  card's cell sizes (no labels used).
- The worked example matches the original code's crystal-versus-anchor values for the same three pairs to within 0.001 Å
  (the RCSB files differ slightly from the copies the original read, and alternate locations are now chosen the same way
  for both structures).
- The tolerance reading was not part of the acceptance; it is a fixed comparison with the two values above.

## Where the code comes from

Both modules are rewrites of project scripts, kept to the same rules. SHA-256 of the originals that are released here:

| Original | SHA-256 | Used for |
|---|---|---|
| `scripts/gentest_anchors.py` (released, with edited comments, as `code/generation/gentest_anchors.py`, SHA-256 `b783980b4f600e199fe717cf3b81ee7890234d0362622b42420a983246141369`) | `00c57acaea0064fef53904f7125754115a9c2c714fd44716ca65227942027f9c` | anchor rule values |
| `scripts/analogue.py` (released as `code/generation/analogue.py`) | `6effb5afc602bc17285df85789c2402def2d5e912733e59ecdbe1ec778e16aa4` | pocket superposition, core RMSD, bands |
| `scripts/trust_v2_freeze.py` (released as `code/selection/trust_v2_freeze.py`) | `eb0d6d40cd4e297a8f8091ab190abe3cea789bdbf7a9cd3d14de14ea894517fe` | anchor search over a library |
| `scripts/pose_features.py` (released as `code/selection/pose_features.py`) | `cf5e806439c35a3c340a52183302a6117bb6610fa0217c220f9afe9faf4e7d7d` | Kabsch |
| `scripts/select_boltz_samples.py` (released as `code/selection/select_boltz_samples.py`) | `764c0b2b31bcb828d5640baafaad83ce5b9fbcb96c84641bc31b3a845e37b46d` | predicted ligand with SMILES bond orders |
| `scripts/blind_sample_bands.py` (released as `code/selection/blind_sample_bands.py`) | `336bdf7d06962c31ed603ac7b2ebf8dc54996ef13251e01a95233986d8794c14` | the minimum of 15 pocket residues |

Module 2's confidence-by-verdict table and thirds rule come from the card's build scripts, which are not part of this release.

Changes against the originals:
- residues are matched by sequence alignment by default (the originals used a fixed chain-B numbering offset of 9, still
  available as `--residue-offset`);
- the library, chains, ligand residue name and rule values are arguments, and pocket chains are found when not given;
- a ligand modelled only with alternate locations other than A is read (the originals skipped it), and the predicted
  structure gets the same first-copy and alternate-location rules as references;
- amino acids written as HETATM count as protein;
- unusable references, failed poses and core-search timeouts are reported instead of stopping or passing silently;
- module 1 adds the independence flag, and module 2 the labelled table and intervals.

License: Apache-2.0 (see the repository's LICENSE).
