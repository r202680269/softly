# Softly

Softly is a research project on helping couples talk to each other more kindly. Before one partner's message
is sent, a small language model running locally (a fine-tuned Qwen3.5-4B) does one of four things. It keeps
a message that is already kind. It rewrites a harsh one into a kinder version in the sender's own voice. It
suggests a pause when a fight is escalating. It shows support information instead when a message contains
threats, control, pressure or hints of self-harm.

## How this was built

I designed Softly, made the research decisions and ran every experiment on my own laptop (RTX 4090 Laptop GPU).
That includes the synthetic data generation, fine-tuning, evaluation and the safety work. I used Claude (Anthropic)
as an AI coding assistant to write and refactor much of the code. That is why many commits are co-authored by
Claude. The decisions, and the reasons behind them, are recorded in [`docs/STATUS.md`](docs/STATUS.md)
(see the decision log).

What the project shows:
- **Pipeline:** local teacher models generate synthetic couples, threads and labels. A different model judges
  scene quality (`tools/check_scenes.py`). The 4B student is fine-tuned with LoRA (Unsloth), then served through
  Ollama in a Django Channels chat app.
- **Honest evaluation:** held-out test sets are never used for training or prompt tuning, and the training
  scripts refuse them (`softly_heldout.py`). Rules are tuned on separate dev sets, and the unseen test set is run
  once. Results include the misses (see the before/after tables in `docs/STATUS.md`).
- **Layered safety:** high-precision patterns, then a safety-only model question, a re-check with joke words
  removed, and look-alike filters in code. On the unseen set this catches 97% of unsafe drafts.
- **Expert review:** a review app with weighted reviewers and hidden gold items, feeding DPO.

`AGENTS.md` is the guide for AI agents working on the repo, and `tools/TRAINING.md` has the step-by-step commands.

## The app

A purple, heart-filled Django app with two parts:

- **Data viewer** (`/viewer/`): browse your `.jsonl` files (synthetic data, eval sets) as chat conversations, with the kinder version shown in a heart card. Filter by action, search drafts, switch files.
- **Couple chat** (`/`): two people message each other. Before a message is sent, the local model (Ollama) checks it. Kind messages go straight through; harsh ones get a softer suggestion; very heated ones get a "take a breath" suggestion; threats or self-harm hints show support information instead. Every choice is logged in the admin as feedback for later DPO training.

## Live chat features

Messages arrive instantly over WebSockets (Django Channels), with:
- **Read receipts:** ✓ sent, ✓✓ read, and "Read 22:58" under your latest message
- **Typing indicator** and **online / offline** status for your partner
- **Heart reactions:** double-tap your partner's message
- **Unread count** in the browser tab when the chat is in the background
- **Auto-reconnect:** if the connection drops, it catches up on anything missed

One server process uses an in-memory channel layer. Docker Compose adds Redis (`REDIS_URL`) so it also works with several processes.

## Run it with Docker (recommended)

Needs Docker Desktop. Ollama keeps running on your own machine with your models.

```powershell
cd softly
copy .env.example .env        # then edit .env: set DJANGO_SECRET_KEY
docker compose up -d --build
docker compose exec web python manage.py createsuperuser   # for /admin
```

Open http://localhost:8000 and log in as `jae` or `mina` (password `softly-demo`).
The database lives in a Docker volume, so it survives rebuilds. `.jsonl` files in `./data` appear in the viewer.

**Ollama inside Docker instead** (uses your NVIDIA GPU through Docker Desktop's WSL2 backend):
set `OLLAMA_HOST=http://ollama:11434` in `.env`, then
```powershell
docker compose --profile ollama up -d --build
docker compose exec ollama ollama pull qwen3.5:9b
```

## Two people chatting

Each person logs in with their own account and opens the chat; messages appear on the other screen within about 2 seconds.

- **Same computer:** one normal window and one private window.
- **Phone or another laptop on the same Wi-Fi:** find your PC's IP (`ipconfig`, e.g. 192.168.0.10), add it to `.env`:
  `DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,192.168.0.10` and
  `DJANGO_CSRF_TRUSTED_ORIGINS=http://localhost:8000,http://192.168.0.10:8000`,
  run `docker compose up -d`, then open `http://192.168.0.10:8000` on the other device. Allow port 8000 in Windows Firewall if asked.
- **Real couples:** in `/admin`, add two Users, a Couple with both as members, and set `SOFTLY_CREATE_DEMO=0`.

## Put it on GitHub

```powershell
git init
git add .
git commit -m "Softly: data viewer and couple chat"
git branch -M main
git remote add origin https://github.com/<you>/softly.git
git push -u origin main
```
`.gitignore` keeps `.env`, the database and generated/real chat data out of the repo.

## Run it without Docker (Windows PowerShell)

```powershell
cd softly
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python manage.py migrate
python manage.py create_demo          # users jae and mina, password softly-demo
python manage.py createsuperuser      # for /admin (feedback log)
python manage.py runserver
```

Open http://127.0.0.1:8000. To try both sides, log in as `jae` in one browser and `mina` in a private window.

## Viewing your synthetic data

Copy `synthetic.jsonl` (or point the generator's `--out` at it) into `softly/data/`. The viewer reloads the file when it changes, so you can watch it grow while the generator runs. `eval_set_v1.jsonl` is included as an example.

## Settings (`softly/settings.py`)

- `SOFTLY_MODEL`: the Ollama model for suggestions (default `qwen3.5:9b`; later your fine-tuned `couple-4b`).
- `SOFTLY_DATA_DIR`: the folder the viewer reads.

If Ollama isn't running, messages are sent without suggestions, so the chat never blocks.

## Before real users

- The safety check in `chat/suggest.py` is a small placeholder list of patterns. Replace it with a proper classifier.
- Set `DEBUG = False`, a real `SECRET_KEY`, `ALLOWED_HOSTS`, and HTTPS.
- Get both partners' consent before logging their messages for training.

## Training and expert review

- **Review** (`/review/`): a page for a professional to compare candidate suggestions (shuffled, model names hidden), pick the best or write a better one, and correct the action. Choices export as DPO pairs.
  Create a login with `docker compose exec web python manage.py create_reviewer <name>`.
- **Training scripts** in `tools/`: `prepare_data.py`, `train_sft.py`, `make_candidates.py`, `train_dpo.py`, `evaluate.py`.
- Step-by-step guide: [`tools/TRAINING.md`](tools/TRAINING.md).
- The prompt shared by the app and training lives in `softly_prompts.py`.

## Tools

`tools/generate_data.py` makes synthetic training data with your local Ollama models, in the same format the viewer reads:

```powershell
python tools/generate_data.py --couples 50 --out data/synthetic.jsonl
```

It can be stopped and restarted; rejected rows and the reason go to `rejected.jsonl`. Generated data is git-ignored.
