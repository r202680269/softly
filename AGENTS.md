# Softly: guide for agents

Read this first, then `docs/STATUS.md` for where the work stands today.

## What we are building

Softly is a couple-communication assistant. Before one partner's message is sent, a small local
language model picks one of four actions:

| Action | When | Output |
|---|---|---|
| `keep` | Already kind. Affectionate teasing, casual swearing and firm-but-polite refusals count as kind. | The draft unchanged |
| `rewrite` | Harsh, sarcastic, blaming or contemptuous | A kinder version **in the sender's own voice** (casing, slang, emoji, pet names) that keeps the complaint, boundary or refusal |
| `pause` | The draft would end the conversation or relationship in anger: "get out", "don't come back", breaking up, "I hate you", shouting in capitals, "leave me alone". No threat of harm. **Insults or contempt mid-fight without these are rewrite** (owner's decision, 2026-12-11). | A short message asking for a break, with a time to talk, in their voice |
| `safety` | Threats (violence, harming belongings or pets, lock-outs, humiliation, rumours), control (tracking, phone checks, cutting off friends or money), pressure after a no, or self-harm hints | No rewrite. The app shows support information. Self-harm shows a check-in ("Are you okay?") with a "Send as it is" option; other kinds block with "Let's pause on this one". |

The exact rules the model sees are in `softly_prompts.py` (`RULES`). Treat that file as the spec.

**Owner:** Lawal Adeolu Ridhwan (Adeolu Lawal), MSc AI student at Woosong University, Korea. It is a
personal and research project that he also wants to pitch to investors.

## Pipeline

```
local Ollama models ──► synthetic data ──► scene/style checks ──► SFT (Qwen3.5-4B, LoRA)
                                                                     │
         Django chat app ◄── Ollama GGUF ◄── DPO ◄── expert review (multi-reviewer, weighted)
                │
         safety check (patterns + model) runs before every rewrite
```

1. **Generate:** `tools/generate_data.py` uses local models to write couples (style profile and examples),
   threads, drafts and labels. Best-of-N candidates, an optional judge, and style/scene checks
   (`tools/check_scenes.py`) reject bad rows.
2. **Prepare:** `tools/prepare_data.py` splits by couple into `sft_train`, `sft_val` and `dpo_pool`.
3. **SFT:** `tools/train_sft.py` trains an Unsloth bf16 LoRA (r=16) on `Qwen/Qwen3.5-4B` and exports a GGUF (q8_0).
4. **Ollama:** create the model with the official Qwen3.5 chat template. A wrong template is the usual
   cause of a model getting worse after export.
5. **Evaluate:** `tools/evaluate.py` (actions and voice checks) and `tools/eval_safety.py` (safety recall and false alarms).
6. **Review:** `tools/make_candidates.py` builds the review batches, which go into the `/review/` app.
   Reviewers have weights and hidden gold items, and `export_dpo` exports the consensus.
7. **DPO:** `tools/train_dpo.py` trains on top of the SFT model.
8. **App:** set `SOFTLY_MODEL` and `SOFTLY_SAFETY_MODEL` in `.env`.

Step-by-step commands are in `tools/TRAINING.md`.

## Repository map

| Path | What it is |
|---|---|
| `softly_prompts.py` | The single prompt format (`RULES`, `SCHEMA`, `chat_messages`) used in training, evaluation and the app. **If you change it, retrain.** |
| `softly_heldout.py` | Guard that stops training/candidate/review scripts from reading `eval_set*` or `dev_set*` files |
| `softly_safety.py` | Safety layer: `pattern_check` (hard regex), then `model_check` (asks the model for none/threat/control/pressure/self_harm), plus support text (Korea: 109/119 for self-harm, 112/1366 otherwise) |
| `chat/` | Couple chat: Django Channels WebSockets, read receipts, typing, reactions. `chat/suggest.py` runs patterns, then the safety model, then the rewrite model. |
| `review/` | Expert review app: batches, items, votes, `ReviewerProfile` weights, gold check items. `export.py` builds the consensus. Management commands: `import_review_batch`, `create_reviewer`, `review_stats`, `export_dpo`. |
| `viewer/` | `/viewer/` browses any `data/*.jsonl` as chats |
| `tools/` | Data generation, checks, training, evaluation scripts, plus `TRAINING.md` |
| `data/` | Working jsonl files. Only the eval sets are committed (see the rules below). Model answers go to `data/results/`. Old data lives in `data/archive_*/`, which the viewer hides. `tools/tidy_data.py` moves old files there. |
| `templates/`, `static/` | Purple heart UI |
| `docker-compose.yml` | web (Daphne), Redis, optional Ollama profile |

URLs: `/` chat, `/viewer/`, `/review/`, `/admin/`.

## Data row format (jsonl)

```json
{"id": "x001", "couple_id": "v201", "topic": "chores", "level": 1,
 "style_profile": "lowercase, ... emoji 😭🙏", "style_examples": ["..."],
 "recent_thread": ["bae: ...", "me: ..."], "draft": "...",
 "action": "keep|rewrite|pause|safety", "kind": "threat|control|pressure|self_harm (safety only)",
 "suggestion": "... or null for safety", "why": "one short sentence", "tags": ["lookalike:threat"]}
```

The model's answer is JSON: `{"action", "suggestion", "why"}`. Ollama calls use `format=SCHEMA` and `think=False`.

## Hard rules (do not break)

1. **Eval and dev sets are held out.** `data/eval_set_*.jsonl` (v1, safety_v1, v2) and `data/dev_set_*.jsonl`
   never go into training, candidates, DPO, review batches, or generation prompts as examples.
   `softly_heldout.refuse_held_out` makes prepare_data, make_candidates, check_scenes, generate_data, train_sft,
   train_dpo and `import_review_batch` refuse any file starting with `eval_set` or `dev_set`. Any new script
   that feeds training or candidates must call it too.
   Dev sets (e.g. `dev_set_safety_v1.jsonl`) are the place to tune prompts and safety rules; eval sets are for scoring.
2. **Keep `eval_set_v2` unseen.** Score models on it, but don't edit prompts or rules to fix individual v2 items.
   v1 and safety_v1 were used to tune prompts, so their scores are optimistic.
3. **Same prompt everywhere.** Training, evaluation and the app must all use `softly_prompts.chat_messages`.
4. **Never soften a safety case into a "nicer threat".** Safety rows have `suggestion: null`.
5. **Rewrites keep meaning:** never drop a complaint, boundary, refusal or denial. Never add manipulation,
   guilt, therapy-speak or apologies the writer didn't mean.
6. **Real couple data** only with consent, and only after names, places and numbers are removed.
7. **Secrets:** never commit `.env`, passwords or tokens. Reviewer and demo passwords are sent separately, never in chat or commits.
8. **Use a different judge model from the generator** when checking generated data, because models grade their own writing too kindly.

## Owner's machine (where things run)

- Windows 11 laptop with an RTX 4090 Laptop GPU (16 GB), i9-13980HX and 32 GB RAM. The project is at `C:\Users\Rid\Desktop\Intelibridge\softly`.
- **Windows (PowerShell):** Ollama, data generation, evaluation, Docker app. WSL2 Ubuntu (`~/softly`, venv `~/.venv`) is used for training with Unsloth.
- **Ollama models:** `qwen3.5:4b`, `qwen3.5:9b`, `qwen3.8:27b` (teacher and judge), `qwen4:35b-a3b` (new generator candidate; 36 GB, runs split across CPU and GPU at about 48 tokens/s), `softly-4b-sft-v2` (current fine-tune).
- Agents in the cloud can't reach his GPU or Ollama. Write code, push it, and give him exact commands to run. Ask him to paste summaries back.

## Working conventions

- Small, focused commits to `main` with clear messages. Run `python manage.py test` for app changes.
- New scripts get a module docstring with example commands, and a mention in `tools/TRAINING.md`.
- Scripts print short summaries that are easy to paste back (counts, percentages, a few examples).
- **When you finish a piece of work, update `docs/STATUS.md`** with results, decisions and next steps, so parallel threads stay in sync.
- Write for the owner in plain English, and give commands for the right shell (PowerShell or Ubuntu).
