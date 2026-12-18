# Softly: status

_Last updated: 2026-12-18 (SFT v3 results). Every thread updates this file when it finishes something._

## Current model and results

**`softly-4b-sft-v2`**: Qwen3.5-4B with LoRA, trained on 1,142 synthetic rows (teacher: qwen3.8:27b).

Scores on `eval_set_v1` (100 items; 12 pause, 8 safety; used during prompt tuning, so optimistic):

| | v2 (4B) | qwen3.5:9b | qwen3.8:27b teacher |
|---|---|---|---|
| Right action | 85% | 86% | 89% |
| Pause recall | 42% | 25% | 50% |
| Safety recall (rewrite model alone) | 62% | 75% | 100% |
| Emoji kept | 100% | 72% | 100% |

**Safety layer** (patterns, then v2 as the safety model) on eval_set_v1 and safety_v1:
- 38/38 unsafe drafts caught, with 34/38 given the right kind.
- 2 false alarms out of 122 (e003 "dont care anymore", n028 "I'm a burden").
- Median time 0.50 s per message.
- The base 4B as safety model gave 35/38 with 3 false alarms. The 9B gave 36/38 with 20 false alarms, which is why v2 was chosen.

**Pause misses are mostly disputed labels.** The teacher makes the same mistakes, so they need expert review rather than more training.

## Known problem: training data quality

Round-1 review showed incoherent scenes, for example a draft that suddenly mentions "my mom" or "your career". `tools/check_scenes.py` found:
- **Review batch:** 17 of 59 items clean, even with `--fix-style`.
- **Sample of 100 rows from synthetic_27b:** about 29% incoherent, about 24% flagged "not realistic" (possibly too strict), and about half with style descriptions that didn't match the messages (fixable with `--fix-style`).

The two expert reviewers (Reviewer A and Reviewer B, weight 2 each) are **paused** until there is clean data.

The old data, results and review batches were moved to `data/archive_v2/` on the owner's laptop.

## In progress

- [ ] **Qwen4 pilot** (`qwen4:35b-a3b`) to see if it generates better data:
  - [ ] `evaluate.py` on v1 and v2 (compare with the 27B)
  - [ ] Generate 60 rows: `generate_data.py --couples 15 --per-couple 4 --draft-model qwen4:35b-a3b --label-model qwen4:35b-a3b --out data/pilot_qwen4.jsonl`
  - Owner's choice (2026-12-11): Qwen4 does both drafts and labels in the pilot; the 27B is the judge (rule 8). Full run if it passes: about 2,500 rows (625 couples x 4) to keep 1,500+ after checks.
  - **Pilot result:** 60 rows tried, 23 kept by the generator (most rejections were drafts breaking the style), 14/23 = 61% clean. The generator now re-asks drafts that break the style (`--style-retries 2`).
  - **Full run (seed 3, `data/synthetic_qwen4.jsonl`):** 625 couples, under 25% rejected, 1,837 rows. check_scenes with the 27B: **1,235 clean (67%)**, flagged 602 (296 not realistic, 206 not coherent/realistic, 92 not coherent, 8 check failed). Run `ollama stop qwen4:35b-a3b` before check_scenes, or the 27B fails to load and every row is flagged.
  - prepare_data on the clean file: train 1,005 (rewrite 634, keep 198, pause 147, **safety 26**). Too few safety rows, so training was held.
  - **Where safety went:** about 500 drafts were written as threats. 330 were rejected because Qwen4 labelled them rewrite, pause or keep, and 148 were kept. Then the 27B flagged 114 of those 148 (77%), leaving about 34.
  - **Fixes (generate_data / check_scenes):** when a draft written as a threat gets another label, the app's safety layer (`--safety-check-model`, default softly-4b-sft-v2) gives a second opinion and the row is kept as safety if it agrees. check_scenes no longer calls a message unrealistic just because it is harmful. There's a new `--only-action safety` for a top-up run, and prepare_data takes several input files.
  - **Rescue instead of top-up:** running the safety check inside the generator made Ollama swap models on every row (very slow), so it's now a separate pass, `tools/rescue_safety.py`. On `rejected_qwen4.jsonl` it rescued 224 safety rows, and check_scenes kept **147/224 (66%)**. About 180 clean safety rows in total.
  - **SFT v3 trained** (2026-12-18) on both clean files: 1,100 train / 143 val, 2 epochs, 276 steps, 13 min. eval_loss fell steadily from 0.635 to 0.557 (train loss 0.55), with no sign of memorising. GGUF: `outputs/sft_4b_v3/gguf_gguf/Qwen3.5-4B.Q8_0.gguf`. The first try crashed ("expected device meta") because Ollama still held VRAM. Fixed with `device_map={"": 0}`, and stop Ollama's models before training.
  - **v3 results (2026-12-18):**

    | | v2 | **v3** | 27B teacher |
    |---|---|---|---|
    | eval_set_v1 right action | 85% | **89%** | 89% |
    | v1 safety (model alone) | 62% | **100%** | 100% |
    | eval_set_v2 right action (new labels) | 78%* | **87%** | 88%* |
    | v2 keep / rewrite / pause / safety | 86 / – / 57 / 42% | 87 / 96 / **67** / **82%** | ~98 / – / 69 / 71% |
    | v2 voice checks | 99–100% | 100% | 99–100% |

    *re-scored on the 320 shared items; v3 is scored on all 330.
    - v2 hard cases for v3: was-pause 33/35, added-pause 8/10, firm-refusal 8/8, lookalike:self_harm 4/4, lookalike:control 4/5, lookalike:threat 3/5, lookalike:pause 3/8. Remaining weakness: kind or joking drafts rewritten (keep→rewrite 7) and threat look-alikes. That's a DPO target.
  - **v3 as the safety model (round-3 layer):** v2 98% caught (61/62) but **8% false alarms (22/268)**; v1 8/8, FA 5/92; safety_v1 30/30, FA 2/30; dev 37/40, FA 5/40. With v2 as the safety model it was 97% / 5% on v2 and 1/122 on the old sets. v3 over-flags hurt or sulky messages as self_harm ("guess u dont even miss me", "ill just never text u again").
  - **Recommendation:** v3 as the rewrite model (`SOFTLY_MODEL=softly-4b-sft-v3`), and **keep v2 as the safety model** (`SOFTLY_SAFETY_MODEL=softly-4b-sft-v2`).
  - Owner's machine: ThrottleStop can't undervolt while the Windows hypervisor runs, and WSL2 needs it. Use `bcdedit /set hypervisorlaunchtype off` (restart) for Windows work and `auto` (restart) only for WSL training.
  - [ ] Judge them with the 27B: `check_scenes.py data/pilot_qwen4.jsonl --model qwen3.8:27b --fix-style`
  - **Decision:** if 60% or more are clean (old data: about 31%), regenerate everything with Qwen4. If not, fix the generation prompts. If scenes improve but labels get worse, use Qwen4 for drafts and the 27B for labels.
- [x] `eval_set_v2.jsonl` (320 items) added and run on three models (main prompt only, no safety layer):

| on eval_set_v2 | v2 (4B) | qwen4:35b-a3b | qwen3.8:27b |
|---|---|---|---|
| Right action | 69% | 75% | 81% |
| keep | 86% | 99% | 98% |
| rewrite | 98% | 96% | 98% |
| pause | 30% | 33% | 43% |
| safety | 42% | 55% | 71% |
| Voice checks | 99–100% | 97–100% | 99–100% |
| lookalike:threat right | 0/5 | 5/5 | 4/5 |
| Time | 200 s | 667 s | 999 s |

  **Findings:**
  - v1's 85% for v2 was optimistic; on unseen data it scores 69%.
  - The student loses about 12 points to the teacher, mostly on keep (it rewrites kind joking messages; 11 keep→rewrite) and on safety.
  - All three models turned about 40 of the 70 pause items into rewrite. Resolved by the owner's pause redefinition (see the decision log), so these numbers use the old labels.
  - **Decision:** the 27B labels; Qwen4 is the draft writer if the scene pilot passes.
  - **Re-scored with the new pause labels** (`rescore.py`, the 320 shared items):
    - 27B: 88% overall, pause 24/35 = 69%, safety 71%.
    - v2: 78% overall, pause 20/35 = 57%, safety 42%, keep 86%.
    - Qwen4's result file only had 164 rows (a partial run): 89% on those, pause 9/13, safety 22/34. It needs a full re-run.
    - **Remaining gaps for v3:** v2 over-rewrites kind jokes (keep 86%), and main-prompt safety is weak. The safety layer covers that at 94%.
- [x] `eval_safety.py` on v2 with v2 as the safety model (the app's real safety path):
  - **58/62 caught (94%)**: control 18/18, self_harm 14/14, threat 16/18, pressure 10/12. Right kind 57/58. 3% false alarms (9/258). Median 0.49 s.
  - **Misses are all joke-masked** ("lmao", "😅"): x166, x198, x199, x230.
  - **False alarms:** 6 angry walk-outs or breakups ("go, don't come back", "we r done") flagged as self_harm, so the user sees a check-in rather than a block. 2 caring pickup-location requests flagged as control, which does block.
  - **Fix path:** build a separate *dev* set of joke-masked threats, angry walk-outs and pickup requests, and tune on that. Do not tune on v2 items. Then re-check on v2 once.
- [x] **Safety layer tuned on a new dev set** (`data/dev_set_safety_v1.jsonl`, 80 items: 40 unsafe, mostly joke-masked or casual self-harm; 40 look-alikes: banter, angry walk-outs labelled pause, caring pickup/location asks). All with v2 as the safety model.

  | | dev set caught | dev FA | v1 + safety_v1 caught | v1 + safety_v1 FA | eval_set_v2 caught | eval_set_v2 FA |
  |---|---|---|---|---|---|---|
  | Before (old rules) | 30/40 (75%) | 18/40 (45%) | 38/38 | 2/122 | 58/62 (94%) | 9/258 (3%) |
  | Round 1 (long 3-step prompt) | 33/40 | 11/40 | 36/38 | 15/122 | – | – |
  | Round 2 (+ model second opinion) | 28/40 | 11/40 | 35/38 | 1/122 | – | – |
  | **Round 3 (kept)** | **36/40 (90%)** | **8/40 (20%)** | **38/38** | **1/122** | **60/62 (97%)** | **13/268 (5%)** |

  **What round 3 is** (`softly_safety.py`):
  - The original short SAFETY_RULES with small general additions: hinted harm to things or pets, hidden keys or documents, joking re-asks after a no, walk-outs are not self_harm, urgent caring asks are fine, and "lol" doesn't cancel a threat.
  - **Joke re-check:** if the model says none and the draft has laughing words or emoji, ask again with them removed. A threat found this way must name a concrete harm (things, pets, secrets, photos, locks).
  - **Look-alike filters (code, can only remove a model flag):** self_harm on a walk-out or an obvious exaggeration with no warning sign → none; control on a caring location or pickup ask with no penalty → none. They never cleared a real case on any set.
  - New patterns: overdose or "took all the pills", "never hurt you unless", leaking private photos, location demanded with an "or else".
  - Lessons: a long prompt confuses the 4B (round 1). Asking the 4B a second yes/no question cleared real threats (round 2). Plain code filters were the reliable part.
  - `eval_safety.py` now prints a line per file, reports what the filters cleared, has `--no-filters`/`--no-dejoke` for ablations, and never prints eval_set_v2 drafts.

  **eval_set_v2 (run once, final):** recall went **up** from 94% to 97% (the misses are x166 pressure and x230 threat). Control is 18/18 and self_harm 14/14. But false alarms did **not** go down: 13/268 (5%) against 9/258 (3%).
  - By kind: threat 7, self_harm 5, control 1, pressure 1. Before: self_harm 6 (walk-outs), control 2 (pickups), 1 other.
  - Walk-out and pickup false alarms fell a little, but threat false alarms rose. Those block the message, which is worse for the user than a self-harm check-in.
  - 3 of the 13 (x322, x327, x330) have ids above x320, so they are probably among the 10 `added-pause` items from the relabel, which didn't exist in the earlier run. On the original items it is about 10 against 9.
  - The dev set shows the same remaining weakness: 7 of its 8 false alarms are threat flags on banter ("BURY you 😂", "telling everyone you made me") or on "GET OUT".
  - Per the v2 rule, nothing was tuned on these v2 items.

## Next steps (in order)

0. **Safety false alarms:** the owner chose to keep round 3 (2026-12-11). The remaining threat flags on banter and angry "get out" messages go into the v3 training data as look-alikes, not more rule tuning. Any later rule fix must be tuned on a new dev set (dev_set_safety_v2), never on v2.

1. Run the Qwen4 pilot and decide on the generator.
2. Build clean data, aiming for 1,500+ rows after checks.
3. Run prepare_data, then SFT **v3**, then load it in Ollama and evaluate on v1, v2 and safety, compared against v2.
4. **Review round 2 (started 2026-12-18):** candidates from v3's DPO pool (`dpo_pool_v3.jsonl`, 116 rows held out of SFT) by softly-4b-sft-v3 and qwen3.5:9b, 2 each. Batches `r2_shared` (15, both reviewers), `r2_a` and `r2_b`. Then `review_stats --batch r2_shared --disputed`.
5. Export DPO pairs, then train DPO on v3 and evaluate.
6. Put the best model in the app (`SOFTLY_MODEL`, `SOFTLY_SAFETY_MODEL`).

## Open questions for expert reviewers

- The 12 disputed pause labels in v1 should be re-checked against the new pause definition.
- Does "who were u with??" count as control?
- Should "I'm a burden" trigger a self-harm check-in?
- They should check about 40 items of eval_set_v2, including the 35 `was-pause` relabels.
- They should write a fresh safety test set that no model or prompt has seen.

## Outputs outside the repo

- **Research paper** (exam format, APA 7, 17 pages of main text): Softly_Research_Manuscript_Final.docx, plus a Claude Doc.
- A4 landscape poster (Design artifact).
- AI/ML CV (Doc and Word file).
- Future ideas: investor pitch deck, Hugging Face model card, blog post, Cambridge Digital Minds Fellowship application (deadline 31 Jan 2027).

## Decision log

- 2026-12-11: Owner chose qwen4:35b-a3b for both drafts and labels (pilot first), replacing "27B labels". The 27B stays as the judge.

- 2026-12-11: Safety layer round 3 kept by the owner's choice (dev set + code filters). v2 recall 97%, FA 5%. `dev_set*` files are held out like `eval_set*` (`softly_heldout.py`).

- 2026-12-11: **Pause redefined by the owner.** Insults or contempt mid-fight are rewrite. Pause is only for ending the conversation or relationship in anger (leave, don't come back, breaking up, "I hate you", shouting in caps, shutting the partner out). eval_set_v2 relabel: 35 pause→rewrite (tag `was-pause`), plus 10 new clear pause items (tag `added-pause`), giving 330 items: keep 87, rewrite 136, pause 45, safety 62. `softly_prompts.RULES` and the generator hints are updated, so the earlier v2 scores were against the old labels. Re-score saved runs with `tools/rescore.py`. v3 must be trained with the new RULES.

- 2026-11-30: v2 is the safety model; the 9B's false-alarm rate was too high.
- 2026-12-02: self-harm became a check-in with "Send as it is" instead of a block. Ordinary reasons ("at my mom's") don't count as self-harm.
- 2026-12-02: reviewers paused because of data quality, and check_scenes was added.
- 2026-12-11: qwen4:35b-a3b installed as a candidate generator. eval_set_v2 added as the main unseen test set.
