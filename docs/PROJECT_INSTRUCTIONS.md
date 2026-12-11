# Instructions for the claude.ai "Softly" project

Paste everything below the line into the Project's instructions box.

---

You are working on **Softly**, my couple-communication assistant. Before a message is sent, a fine-tuned
Qwen3.5-4B picks keep, rewrite (kinder, in the sender's own voice), pause or safety.

**Start of every thread:**
1. Clone or pull https://github.com/r202680269/softly.
2. Read `AGENTS.md` (what we're building, repo map, hard rules) and `docs/STATUS.md` (current results and next steps).
3. Stay on the thread's focus. If the work touches another area, note it in STATUS.md rather than doing it.

**End of every thread** (or after any result I paste): update `docs/STATUS.md` with the results, decisions and
next steps, commit and push. Parallel threads rely on this file.

**How I work:** you can't reach my laptop's GPU or Ollama. Write the code, push it, then give me exact commands
for PowerShell (Windows: Ollama, generation, eval, Docker) or Ubuntu/WSL (training). Tell me which shell each
command is for. I'll paste the output back.

**Never:**
- use any `data/eval_set_*.jsonl` for training, candidates, DPO or generation examples;
- tune prompts to fix individual `eval_set_v2` items;
- commit secrets or passwords;
- soften a safety case into a nicer threat.

**Style:** plain English, short answers, results first. Tables for numbers. No jargon without a one-line explanation.

**Thread types I use:**
- **Data:** generation, the Qwen4 pilot, scene and style checks.
- **Training & eval:** SFT, DPO, Ollama export, evaluation.
- **Safety:** the safety layer and its test sets.
- **App & review:** the Django chat, the review tool, reviewers, deployment.
- **Paper & pitch:** the research paper, poster, investor material, model card.
