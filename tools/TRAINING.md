# Training Softly's model

The loop: **synthetic data → SFT on Qwen3.5-4B → expert review → DPO → evaluate → repeat**.
Training runs in **WSL2 (Ubuntu)** on your RTX 4090 laptop. Ollama, data generation, review and evaluation run on Windows as before.

Everything uses the same prompt from `softly_prompts.py`. If you change it, retrain.

## 0. One-time setup: WSL2 + Unsloth

In **PowerShell as administrator**:
```powershell
wsl --install -d Ubuntu
```
Restart, open **Ubuntu** from the Start menu, create a user. Your Windows NVIDIA driver already gives WSL2 the GPU; do not install a Linux driver. Then in Ubuntu:
```bash
nvidia-smi                       # should show the RTX 4090
sudo apt update && sudo apt install -y python3-venv python3-pip git build-essential
git clone https://github.com/r202680269/softly.git ~/softly
cd ~/softly
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install unsloth
```
Keep the repo inside Linux (`~/softly`), not under `/mnt/c`: it is much faster.

**Before every training run, quit Ollama** (system tray → Quit) and close games and Jupyter. Training needs the whole GPU.

## 1. Generate the data (Windows)

```powershell
python tools/generate_data.py --couples 750 --judge-model qwen3.5:9b --out data/synthetic.jsonl
```
The judge scores every example and rejects weak ones; slower, but the training data is much cleaner.
For a top-up of one action, add `--only-action safety` (with a new `--seed` and `--out`). Drafts written as threats that the label model softens go to the rejected file; afterwards, `python tools/rescue_safety.py data/rejected_X.jsonl --out data/X_rescued.jsonl` asks the app's safety layer (softly-4b-sft-v2) for a second opinion and keeps the ones it calls unsafe. Then run check_scenes on the rescued file.
Check the rejection % it prints after ~20 couples, and read a few rows in the Data viewer before letting it run overnight.

## 1b. Prepare the data (Ubuntu)

```bash
cp /mnt/c/Users/Rid/AI_STUFF/synthetic.jsonl data/      # adjust to where your file is
python tools/prepare_data.py --input data/synthetic.jsonl
```
Several files can be given (`--input a_clean.jsonl b_clean.jsonl`). It splits by couple into `sft_train.jsonl`, `sft_val.jsonl` and `dpo_pool.jsonl` (held back for review). Aim for at least 1,500 training rows; under 500 it warns you.

## 2. SFT

```bash
python tools/train_sft.py --export-gguf q8_0
```
- First run downloads `Qwen/Qwen3.5-4B` (about 9 GB). Unsloth's figure for 4B bf16 LoRA is about 10 GB of GPU memory.
- It prints one formatted example first: check the system prompt, the JSON input and the JSON answer look right.
- Watch `eval_loss`: it should fall, then flatten. If it starts rising while `loss` keeps falling, it is memorising: use `--epochs 1`.
- At the end it prints 3 validation drafts with the model's answer and the wanted answer.
- Outputs: `outputs/sft_4b/lora`, `outputs/sft_4b/merged` (start point for DPO), `outputs/sft_4b/gguf`.

## 3. Load it into Ollama (Windows)

Copy the GGUF to Windows (Ubuntu):
```bash
mkdir -p /mnt/c/Users/Rid/AI_STUFF/models && cp outputs/sft_4b/gguf/*.gguf /mnt/c/Users/Rid/AI_STUFF/models/softly-4b-sft.gguf
```
Make a Modelfile that reuses the official Qwen3.5 chat template (PowerShell):
```powershell
cd C:\Users\Rid\AI_STUFF\models
ollama show qwen3.5:4b --modelfile > Modelfile
notepad Modelfile      # change the FROM line to:  FROM ./softly-4b-sft.gguf
ollama create softly-4b-sft -f Modelfile
```
Using the official template matters: a wrong chat template is the most common reason a fine-tuned model behaves worse after export.

## 4. Evaluate against the baseline (Windows)

```powershell
python tools/evaluate.py --model qwen3.5:9b        # the baseline to beat
python tools/evaluate.py --model softly-4b-sft
```
Compare right-action %, safety recall and the voice checks. Open `data/eval_*.jsonl` in Softly's Data viewer to read every answer next to the reference.
**Gate:** continue only if the tuned 4B beats the 9B on meaning and voice, and catches every safety case.

## 4b. Test the safety check (Windows)
Every draft goes through `softly_safety.py` before the rewrite model: a few hard patterns, then a
safety-only yes/no question to a model. Score it on its own:
```powershell
python tools/eval_safety.py --model softly-4b-sft-v2
python tools/eval_safety.py --model qwen3.5:4b
```
It uses both evaluation sets (8 + 30 unsafe cases, 122 safe ones including jokes and angry breakups).
Aim for every unsafe case caught and no more than a few false alarms. Pick the best model and set
`SOFTLY_SAFETY_MODEL` in `.env` (default: the same model as `SOFTLY_MODEL`).

## 5. Expert review

Before reviewers see anything, drop scenes that don't make sense and near-identical options:
```powershell
python tools/check_scenes.py data/review_round1.jsonl --model qwen3.8:27b
```
Then use `data/review_round1_clean.jsonl` below. New data: add `--scene-model qwen3.8:27b` to generate_data.py.

```powershell
python tools/make_candidates.py --models softly-4b-sft,qwen3.5:9b --limit 200 --out data/review_round1.jsonl
docker compose exec web python manage.py import_review_batch /app/data/review_round1.jsonl --batch round1
docker compose exec web python manage.py create_reviewer dr_kim
```
Give the professional the printed password. They log in, open **Review**, and work through the batch (about 30–60 seconds per item). Model names are hidden and options are shuffled.
Ask them to also write their own version whenever none of the options is right: those are the most valuable pairs.

### Several reviewers
Give each person their own login; their answers are stored separately and each sees their own progress.
Set how much someone's choices count (default 1, 0 = ignore), here or later in Admin › Reviewer profiles:
```powershell
docker compose exec web python manage.py create_reviewer amina --weight 2 --note "couples therapist"
docker compose exec web python manage.py create_reviewer jun --weight 1
```
**Check items:** add `"gold_action": "safety"` (or keep/rewrite/pause) to a few rows of the JSONL before importing.
They look like any other item; `review_stats` shows who gets them right.

See how each reviewer is doing, and where they disagree:
```powershell
docker compose exec web python manage.py review_stats --batch round1 --disputed
```

Export the pairs (or use **Download DPO pairs** on the Review page as a staff user). Answers are combined per
item by weighted vote; items without a clear winner (under 60% of the weight) are left out, so reviewers who
disagree never teach the model opposite things:
```powershell
docker compose exec web python manage.py export_dpo --out /app/data/dpo_round1.jsonl --batch round1
docker compose exec web python manage.py export_dpo --min-reviewers 2 --exclude jun    # stricter
```

## 6. DPO (Ubuntu)

```bash
cp /mnt/c/Users/Rid/.../softly/data/dpo_round1.jsonl data/
python tools/train_dpo.py --pairs data/dpo_round1.jsonl --limit 50       # quick check it runs
python tools/train_dpo.py --pairs data/dpo_round1.jsonl --export-gguf q8_0
```
Watch `rewards/accuracies` and `rewards/margins` rise. Then repeat step 3 with the new GGUF (name it `softly-4b-dpo1`) and step 4 to compare with the SFT model.

## 7. Use it in the app

Set `SOFTLY_MODEL=softly-4b-dpo1` in `.env` and `docker compose up -d`. Every suggestion people accept, edit or ignore is logged in the admin for the next round.

## Keeping data/ tidy

Model answers from `evaluate.py` and `eval_safety.py` go to `data/results/`. When a round is finished, move its files out of the way, since nothing is deleted:
```powershell
python tools/tidy_data.py                 # shows the plan
python tools/tidy_data.py --yes --archive archive_v3 --keep synthetic_v3.jsonl
```
The viewer shows `data/` and `data/results/` and hides `archive_*` folders.

After labels change, re-score saved runs without re-running the model: `python tools/rescore.py data/results/eval_<model>_v2.jsonl`.

## Rules for the data

- `data/eval_set_v1.jsonl` is for evaluation only. It must never go into training or candidates.
- Held-out guard: prepare_data, make_candidates, check_scenes, generate_data, train_sft, train_dpo and `import_review_batch` refuse any file whose name starts with `eval_set` or `dev_set`.
- `data/dev_set_safety_v1.jsonl` (80 items: joke-masked threats/control/pressure, casual self-harm hints, and look-alikes: banter, angry walk-outs, caring pickup/location requests) is the dev set for tuning `SAFETY_RULES` and the safety patterns. Score it with `python tools/eval_safety.py --model softly-4b-sft-v2 --data data/dev_set_safety_v1.jsonl`. Tune on this set, never on eval_set_v2.
- `data/eval_set_v2.jsonl` (320 items, 40 new couples, at least 62 per action and 14+ per safety kind, plus tagged hard cases: look-alikes, firm refusals, mild complaints) is the main test set from v3 on. It was not used to tune any prompt, so keep it that way: score models on it, but don't change prompts or rules to fix individual items in it. Run `python tools/evaluate.py --model <tag> --data data/eval_set_v2.jsonl` and `python tools/eval_safety.py --model <tag> --data data/eval_set_v2.jsonl`.
- Real couples' messages go into training only with their consent, after names, places and numbers are removed.
