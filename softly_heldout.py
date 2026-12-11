"""Held-out data guard: evaluation and dev sets must never feed training, candidates, DPO or generation.

  data/eval_set_*.jsonl  scoring only (eval_set_v2 is also never used to tune prompts or rules)
  data/dev_set_*.jsonl   for tuning prompts and safety rules, never for training

Every script that reads or writes training, candidate or review data calls refuse_held_out(...) on its paths.
"""
import re
import sys

HELD_OUT_PREFIXES = ("eval_set", "dev_set")


def is_held_out(path):
    name = re.split(r"[\\/]", str(path))[-1]  # works for Windows and Linux paths
    return name.lower().startswith(HELD_OUT_PREFIXES)


def refuse_held_out(*paths):
    """Exit with a clear message if any path is an eval or dev set."""
    bad = [str(p) for p in paths if p and is_held_out(p)]
    if bad:
        sys.exit(f"Refusing: {', '.join(bad)} is held-out data (eval_set*/dev_set*), "
                 "for evaluation and rule tuning only, never training, candidates, DPO or generation.")
