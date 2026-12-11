"""Tidy the data folder: keep only the eval sets (and anything you name) at the top of data/.

Nothing is deleted. Old files are moved into an archive folder:
  data/<archive>/results/  model answers (eval_*.jsonl, safety_*.jsonl)
  data/<archive>/review/   review batches (review_*.jsonl)
  data/<archive>/          everything else (synthetic, rejected, dpo_pool, splits...)

  python tools/tidy_data.py                      # shows what it would move
  python tools/tidy_data.py --yes                # moves into data/archive_v2
  python tools/tidy_data.py --yes --archive archive_v3 --keep synthetic_v3.jsonl

New eval results go to data/results/ automatically; the viewer shows data/ and data/results/,
and hides archive folders.
"""
import argparse, shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--archive", default="archive_v2")
    p.add_argument("--keep", nargs="*", default=[], help="file names to leave in place")
    p.add_argument("--results", action="store_true", help="also archive data/results/")
    p.add_argument("--yes", action="store_true", help="actually move (otherwise just show the plan)")
    a = p.parse_args()

    data = Path(a.data)
    arch = data / a.archive
    files = [f for f in data.glob("*.jsonl") if not f.name.startswith(("eval_set_", "dev_set_")) and f.name not in a.keep]
    if a.results and (data / "results").is_dir():
        files += list((data / "results").glob("*.jsonl"))

    plan = []
    for f in sorted(files):
        if f.name.startswith(("eval_", "safety_")):
            dest = arch / "results" / f.name
        elif f.name.startswith("review_"):
            dest = arch / "review" / f.name
        else:
            dest = arch / f.name
        plan.append((f, dest))

    if not plan:
        print("Nothing to move. data/ already holds only the eval sets and kept files.")
        return
    for f, dest in plan:
        note = "  (already in archive, skipped)" if dest.exists() else ""
        print(f"{f}  ->  {dest}{note}")
    if not a.yes:
        print(f"\n{len(plan)} files. Run again with --yes to move them.")
        return
    moved = 0
    for f, dest in plan:
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(dest))
        moved += 1
    print(f"\nMoved {moved} files into {arch}. Left at the top of {data}:")
    for f in sorted(data.glob("*.jsonl")):
        print("  " + f.name)


if __name__ == "__main__":
    main()
