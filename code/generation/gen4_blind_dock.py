"""Docking half of gen4_blind.py: runs scripts/gen4_dock.py's code unchanged for the tags hcheck / blind.

gen4_dock.py accepts only the tags equiv / holdout, and the frozen script is not edited. This wrapper compiles its source with
that one assert line swapped and nothing else.
  <dockmm-env>/bin/python -I scripts/gen4_blind_dock.py td|tdf|sa hcheck|blind
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "gen4_dock.py"
OLD = 'assert arm in ("td", "tdf", "sa") and tag in ("equiv", "holdout")'
NEW = 'assert arm in ("td", "tdf", "sa") and tag in ("hcheck", "blind")'
src = SRC.read_text()
assert src.count(OLD) == 1, "gen4_dock.py changed; re-check this wrapper"
# __file__ stays this wrapper, so gen4_dock's isolated SA subprocesses re-enter through it with the same swap
exec(compile(src.replace(OLD, NEW), str(SRC), "exec"), {"__name__": "__main__", "__file__": __file__})
