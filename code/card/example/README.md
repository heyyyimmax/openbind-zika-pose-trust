# Worked example: the precedent check on public crystal structures

`run_example.py` downloads six public PDB entries of the Zika virus NS2B-NS3 protease from the RCSB PDB (mmCIF; chain A is
NS2B, chain B is NS3, which holds the pocket), converts each to PDB text with gemmi, and runs the precedent check
(`../precedent_check.py`) on three of them against a library of the other three.

| Role | Entries |
|---|---|
| Library (reference crystals) | 7HP5, 7HPC, 7I9V |
| Queries (crystal poses standing in for predictions) | 7HP7, 7HPF, 7I9W |

The queries are crystal structures, not predictions, so the example shows how the check reads related crystals of one
compound series. The two generators in the cutoff table (`example-early-cutoff`, 2023-06-01; `example-late-cutoff`,
2025-06-30) are made-up names that show the independence flag; release dates are read from each entry's audit history.

```
pip install -r ../requirements.txt
python run_example.py
```

`--cache DIR` keeps the downloaded mmCIF files in `DIR` (default: a temporary folder).

Expected result (`expected_output.json`; core RMSD compared to within 0.001 Å):

| Query | Anchor | Core atoms | Core RMSD | Band | Tolerance | Independence (early / late cutoff) |
|---|---|---|---|---|---|---|
| 7HP7 | 7HP5 | 17 | 6.66 Å | disagree | outside | independent by date / not independent |
| 7HPF | 7HPC | 15 | 0.70 Å | agree | inside | independent by date / not independent |
| 7I9W | 7I9V | 18 | 0.42 Å | agree | inside | independent by date / not independent |

7HP7 shows that two related compounds of one series can sit differently in the same pocket: its shared core lies 6.7 Å
from 7HP5's, in the same site (the core is flipped). Both ligands are modelled at partial occupancy (about 0.3), only
with alternate locations C and D; the check reads location C, and all four C/D combinations give the same 6.66 Å.
