"""Split synthetic data by couple into SFT train / validation / a DPO pool, in chat format.

  python tools/prepare_data.py --input data/synthetic.jsonl
  python tools/prepare_data.py --input data/synthetic_qwen4_clean.jsonl data/synthetic_qwen4_safety_clean.jsonl

Writes data/sft_train.jsonl, data/sft_val.jsonl and data/dpo_pool.jsonl.
The DPO pool is held back from SFT: those drafts become review items for the expert.
Never pass eval_set*.jsonl or dev_set*.jsonl here: they are held out, and the script refuses them.
"""
import argparse, collections, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402
from softly_prompts import ACTIONS, answer, chat_messages  # noqa: E402


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("draft"):
                r["draft"] = re.sub(r"^\s*me\s*:\s*", "", r["draft"], flags=re.I)  # stray "me:" label
            if r.get("draft") and r.get("action") in ACTIONS and r.get("couple_id"):
                if r["action"] == "keep":
                    r["suggestion"] = r["draft"]
                rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", default=["data/synthetic.jsonl"])
    p.add_argument("--outdir", default="data")
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--dpo-pool", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    refuse_held_out(*a.input)
    rows = [r for path in a.input for r in load(path)]
    couples = sorted({r["couple_id"] for r in rows})
    random.Random(a.seed).shuffle(couples)
    n_val, n_pool = int(len(couples) * a.val), int(len(couples) * a.dpo_pool)
    val_c, pool_c = set(couples[:n_val]), set(couples[n_val:n_val + n_pool])

    out = Path(a.outdir)
    files = {"train": open(out / "sft_train.jsonl", "w", encoding="utf-8"),
             "val": open(out / "sft_val.jsonl", "w", encoding="utf-8"),
             "pool": open(out / "dpo_pool.jsonl", "w", encoding="utf-8")}
    counts = collections.Counter()
    actions = collections.Counter()
    for r in rows:
        split = "val" if r["couple_id"] in val_c else "pool" if r["couple_id"] in pool_c else "train"
        counts[split] += 1
        if split == "pool":
            keep = {k: r.get(k) for k in ("id", "couple_id", "topic", "level", "style_profile",
                                          "style_examples", "recent_thread", "draft", "action")}
            files["pool"].write(json.dumps(keep, ensure_ascii=False) + "\n")
            continue
        if split == "train":
            actions[r["action"]] += 1
        msgs = chat_messages(r) + [{"role": "assistant",
                                    "content": answer(r["action"], r.get("suggestion"), r.get("why"))}]
        files[split].write(json.dumps({"id": r.get("id"), "messages": msgs}, ensure_ascii=False) + "\n")
    for f in files.values():
        f.close()

    print(f"{len(rows)} usable rows from {len(couples)} couples")
    print(f"train {counts['train']}  val {counts['val']}  dpo pool {counts['pool']}")
    print("train actions:", dict(actions))
    if counts["train"] < 500:
        print("Note: under ~500 training rows. Generate more data for a useful SFT run.")


if __name__ == "__main__":
    main()
