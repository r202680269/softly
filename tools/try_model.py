"""Try a model the way the app calls it (rules as system message, JSON answer).

  python tools/try_model.py --model softly-4b-sft --draft "u NEVER help with anything 🙄"
  python tools/try_model.py --model softly-4b-sft --draft "If you go out tonight I'll throw your stuff on the street." --style "normal capitalisation, no emoji" --thread "partner: I'm going out with friends tonight"
  python tools/try_model.py --model softly-4b-sft --raw ...   # without the JSON constraint: does it produce JSON on its own?
"""
import argparse, json, sys, time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_prompts import SCHEMA, chat_messages  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="softly-4b-sft")
    p.add_argument("--draft", required=True)
    p.add_argument("--style", default="all lowercase, lots of emoji (😭), calls partner babe")
    p.add_argument("--thread", action="append", default=[], help='e.g. "partner: did u do the dishes" (repeatable)')
    p.add_argument("--raw", action="store_true", help="don't force JSON output")
    a = p.parse_args()

    row = {"style_profile": a.style, "recent_thread": a.thread, "draft": a.draft}
    start = time.time()
    r = ollama.chat(model=a.model, messages=chat_messages(row), think=False,
                    format=None if a.raw else SCHEMA, options={"temperature": 0.3, "num_predict": 300})
    text = r["message"]["content"]
    print(f"({time.time() - start:.1f}s)")
    try:
        print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
    except json.JSONDecodeError:
        print("NOT JSON:\n" + text)


if __name__ == "__main__":
    main()
