# AI01 Module 11: the course project

This folder is the reference project of Module 11. It turns the course CNN (Fashion-MNIST, L21) into a small product
that runs on a CPU. A training pipeline makes a versioned model file. A FastAPI service serves the CNN, the L52
mini-CLIP and a RAG assistant over the course slides. A Streamlit page talks to that API. A local language model
(Qwen2.5-0.5B-Instruct, run by the llama.cpp server) writes the RAG answers. Docker Compose runs the whole system,
GitHub Actions tests it, and L65 deploys it to one AWS EC2 server. You build it step by step in lessons L59 to L67.
In the lessons, your copy of this folder is called `ai01-project`.

## Folder map

| Path | What it holds | Lesson |
|---|---|---|
| `src/ai01app/` | The package: `cnn.py`, `data.py`, `train.py`, `service.py`, `clip.py`, `rag.py` | L60, L62, L66 |
| `configs/train_cnn.yaml` | The training settings (seed, epochs, learning rate, data folder) | L59, L60 |
| `scripts/fetch_models.sh` | Downloads the GGUF language model and copies the L52 mini-CLIP checkpoint | L64, L65 |
| `scripts/make_samples.py` | Writes test pictures for the API into `samples/` | L62 |
| `api/main.py` | The FastAPI inference API | L62 |
| `ui/app.py` | The Streamlit front end | L63 |
| `rag/ingest.py` | Builds the RAG index from the course slides | L66 |
| `tests/` | pytest tests for the service and the API | L60, L61, L62 |
| `requirements/` | Pinned requirements: `api.txt`, `ui.txt`, and `dev.txt` (both plus pytest, httpx, ruff) | L60 |
| `pyproject.toml` | Project metadata, pytest and ruff settings | L60 |
| `docker/` | `api.Dockerfile` and `ui.Dockerfile` | L64 |
| `compose.yaml` | The three services: `api`, `llm`, `ui` | L64, L65 |
| `.github/workflows/ci.yml` | CI: lint, tests, image builds; images go to GHCR on a `v*` tag | L61, L64 |
| `eval/` | `gate.py`, the CPU evaluation of the running system, and its saved results | L66, L67 |
| `agent/` | A tool-using agent for Part 2 (L80 to L82); not part of L59 to L67 | L80 |
| `.streamlit/config.toml` | Streamlit settings for runs from the project root: no first-run e-mail prompt, no usage statistics | L63 |
| `.gitignore`, `.dockerignore` | What Git and the Docker build leave out (`.env` is in both) | L59, L64 |
| `artifacts/`, `models/` | Created by you: model files and the RAG index. Git-ignored | L60, L64, L66 |
| `samples/` | Created by you: the test pictures of `scripts/make_samples.py`. Git-ignored | L62 |

Keep your copy next to the course's `lessons/` and `plan/` folders. `scripts/fetch_models.sh`, `rag/ingest.py` and
`eval/gate.py` read `../lessons` and `../plan`.

## Requirements

- **Python 3.12.** `pyproject.toml` accepts 3.11 or newer; the lessons and the Docker images use 3.12.
  If your distribution has no Python 3.12 (Ubuntu 26.04 ships 3.14), install it with uv:
  `uv python install 3.12`, then `uv venv --seed --python 3.12 ~/.venvs/ai01`.
  On macOS: Python 3.12 from python.org or Homebrew (`brew install python@3.12`).
- **Git.** On Windows, Git for Windows.
- **Docker.** Docker Desktop on Windows and macOS, Docker Engine on Linux. Needed from L64 on.
- **Disk, approximately.** The virtual environment takes about 1.9 GB. The pip and Hugging Face caches take about
  0.45 GB. Fashion-MNIST takes about 80 MB. The language model file is 491,400,032 bytes (about 491 MB, 469 MiB). The three Docker images take
  about 4.4 GB more (api about 2.4 GB, llama.cpp server about 1.2 GB, ui about 0.8 GB).
- **Memory, approximately.** Measured peaks on one Linux desktop: training about 760 MB, the API about 580 MB, the UI
  about 55 MB. The memory limits in `compose.yaml` add up to about 1.7 GB, so the whole stack fits a 2 GB server.
- **No GPU.** Everything runs on the CPU. PyTorch comes from the free CPU wheel index.

## Quick start

Run every command from the project root. The virtual environment lives in your home folder, outside the project.
New terminal later? Activate it again; you do not need to create it again.

**1. Create and activate the virtual environment** (L60)

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `py -3.12 -m venv $env:USERPROFILE\.venvs\ai01` | `python3.12 -m venv ~/.venvs/ai01` |
| `& $env:USERPROFILE\.venvs\ai01\Scripts\Activate.ps1` | `source ~/.venvs/ai01/bin/activate` |

**2. Install the requirements** (L60; the same on both)

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/dev.txt
```

**3. Fetch the models** (L64, L65). This downloads `models/qwen2.5-0.5b-instruct-q4_k_m.gguf` and copies
`artifacts/mini_clip.pt` from `../lessons/L52-clip/`. It is a bash script; on Windows, run it in Git Bash.
The download goes to `models/qwen2.5-0.5b-instruct-q4_k_m.gguf.part` and is renamed only when it is complete, so an
interrupted download never counts as done: run the script again and it starts the download again.

```
bash scripts/fetch_models.sh
```

**4. Train the CNN** (L60). It writes `artifacts/cnn-0.1.0.pt` and `artifacts/cnn-0.1.0.json`.

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `$env:PYTHONPATH = "src"` (once per terminal) | |
| `python -m ai01app.train --config configs/train_cnn.yaml` | `PYTHONPATH=src python -m ai01app.train --config configs/train_cnn.yaml` |

Check the fingerprint against the `sha256` in the JSON file:

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `Get-FileHash artifacts\cnn-0.1.0.pt` | `sha256sum artifacts/cnn-0.1.0.pt` (macOS: `shasum -a 256 artifacts/cnn-0.1.0.pt`) |

**5. Lint and test** (L60, L61)

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `ruff check src api ui tests rag; if ($?) { pytest -q }` | `ruff check src api ui tests rag && pytest -q` |

The tests need no download and no trained model.

**6. Make the test pictures** (L62). They go into `samples/`.

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `$env:PYTHONPATH = "src"; python scripts\make_samples.py` | `PYTHONPATH=src python scripts/make_samples.py` |

**7. Build the RAG index** (L66; the same on both). It reads the slides in `../lessons` and writes `artifacts/rag/`.

```
python rag/ingest.py --lessons ../lessons --out artifacts/rag
```

**8. Run the API** (L62), then check it from a second terminal

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `$env:PYTHONPATH = "src"; uvicorn api.main:app --port 8000` | `PYTHONPATH=src uvicorn api.main:app --port 8000` |
| `curl.exe -s http://127.0.0.1:8000/health \| python -m json.tool` | `curl -s http://127.0.0.1:8000/health \| python -m json.tool` |
| `curl.exe -s -F file=@samples/sneaker.png -F top_k=3 http://127.0.0.1:8000/v1/classify \| python -m json.tool` | `curl -s -F file=@samples/sneaker.png -F top_k=3 http://127.0.0.1:8000/v1/classify \| python -m json.tool` |
| `Invoke-RestMethod http://127.0.0.1:8000/health \| ConvertTo-Json` | |

Write the address as `http://127.0.0.1:8000`. `Invoke-RestMethod` refuses an address without `http://`. On Windows,
`localhost` is tried as the IPv6 address `::1` first; uvicorn listens only on 127.0.0.1, so each request to
`localhost` waits about 2 seconds before it falls back.

For generated RAG answers, start the language model first (L66, the same on both, in its own terminal):
`docker compose run --rm -p 127.0.0.1:8080:8080 llm`. Then start the API with the model's address:

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `$env:PYTHONPATH = "src"; $env:LLM_URL = "http://127.0.0.1:8080"; uvicorn api.main:app --port 8000` | `PYTHONPATH=src LLM_URL=http://127.0.0.1:8080 uvicorn api.main:app --port 8000` |

**9. Run the UI** (L63), in another terminal while the API runs. Open the URL it prints, http://localhost:8501.
Run it from the project root: then Streamlit reads `.streamlit/config.toml` and does not stop at its first-run
"Email:" prompt.

| Windows PowerShell 5.1 | Linux / macOS |
|---|---|
| `$env:API_URL='http://127.0.0.1:8000'; streamlit run ui/app.py --server.address localhost` | `API_URL=http://127.0.0.1:8000 streamlit run ui/app.py --server.address localhost` |

Stop the API and the UI with Ctrl+C.

**10. Run everything with Docker Compose** (L64; the same on both). Steps 3, 4 and 7 must have run first:
the containers read `artifacts/` and `models/` from your folder.

```
docker compose up -d
docker compose ps
docker compose logs api --tail 5
docker compose down
```

Open http://localhost:8501. Only the UI port is published, and only on 127.0.0.1.

## Where the data and models go, and why

- **Fashion-MNIST** goes to `~/ai01_env/data` (`data_dir` in `configs/train_cnn.yaml`), outside the project. This is
  on purpose: it is the course environment's data folder, so the data is downloaded once and never committed.
  `scripts/make_samples.py` uses the same folder. To keep the data elsewhere, change `data_dir` in a copy of the config.
- **Model files** go to `artifacts/` (the CNN, mini-CLIP, the RAG index) and `models/` (the GGUF language model).
  Both folders are in `.gitignore`. They are large and can be rebuilt from code and config, so Git does not track
  them. L59 shows how to share a trained model as a GitHub release file instead.
- **The virtual environment** lives in `~/.venvs/ai01` (Windows: `$env:USERPROFILE\.venvs\ai01`), outside the
  repository, so it never shows up in `git status`.
- **`samples/`** is written into the project and is in `.gitignore`: `scripts/make_samples.py` makes it again in
  seconds.
- **`.env`** (L64, L65: the image registry and tag for Compose) is in `.gitignore` and in `.dockerignore`, so it is
  never committed and never copied into an image.

## Which lesson covers which part

| Lesson | Part of the project |
|---|---|
| L59 Git and GitHub | The project as a Git repository: commits, branches, merges, `.gitignore`, GitHub over SSH, pull requests, a release tag |
| L60 Reproducible pipeline | Virtual environment, pinned requirements, `train.py` with a config, seeds, the model file and its JSON record, tests |
| L61 GitHub Actions CI | `.github/workflows/ci.yml`: ruff and pytest on every push and pull request |
| L62 FastAPI serving | `api/main.py`: `/health`, `/v1/classify`, `/v1/match`, `/v1/ask`, upload limits, tests |
| L63 Streamlit front end | `ui/app.py` against the API, with error states |
| L64 Docker packaging | The two Dockerfiles, `compose.yaml`, images published to GHCR on a `v*` tag |
| L65 AWS EC2 deployment | One EC2 server, Docker, the Compose stack, nginx with HTTPS, updates, teardown |
| L66 RAG in practice | `rag/ingest.py`, retrieval, the local llama.cpp model, citations, `eval/gate.py` |
| L67 Capstone | The whole system end to end, graded against the capstone rubric |

## Cost

The tools are free: Python, PyTorch, FastAPI, Streamlit, Git, Docker, the llama.cpp server and the Qwen2.5-0.5B
model (Apache-2.0). GitHub Actions and GHCR are free for a public repository. The AWS part (L65) costs USD 0 in cash: a new
account on the Free plan, one t3.small server, and the public IPv4 address and the disk paid from the sign-up credits. L65 also sets a zero-spend budget. When you finish, run the L65 teardown: terminate the instance, then
delete the security group, the key pair, the alarm and its topic, and the local key file.

## Troubleshooting

- **`No module named 'ai01app'`.** The package is in `src/` and is not installed. Set `PYTHONPATH=src` on Linux/macOS,
  or `$env:PYTHONPATH = "src"` once per PowerShell terminal. pytest does not need it: `pyproject.toml` sets it.
- **`error: externally-managed-environment`.** You ran pip outside the virtual environment. Activate it (step 1).
- **Ubuntu: `ensurepip is not available`.** Run `sudo apt install python3.12-venv` first.
- **No `python3.12` on your Linux distribution.** Use `uv python install 3.12` (see Requirements).
- **PowerShell: "running scripts is disabled".** Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **PowerShell 5.1: `curl` behaves differently.** Type `curl.exe`; in Windows PowerShell 5.1, `curl` is another
  command. To send JSON to `/v1/ask`, use `Invoke-RestMethod` (L62, L66): PowerShell 5.1 strips the inner quotes of a
  JSON string passed to `curl.exe`.
- **PowerShell: `Invoke-RestMethod` says "The URI prefix is not recognized".** The address has no `http://`. Write
  `http://127.0.0.1:8000/...`.
- **Windows: every request to the API takes about 2 seconds more.** The address says `localhost`, which Windows
  tries as `::1` first. Use `http://127.0.0.1:8000`.
- **Streamlit stops at "Email:" on its first run.** You started it outside the project root, so it did not read
  `.streamlit/config.toml`. Press Enter once (this writes `~/.streamlit/credentials.toml`), or start it from the
  project root.
- **`UnicodeDecodeError` on Windows.** Python on Windows reads text files in the ANSI code page unless told
  otherwise. The project's own scripts open `curriculum.json` and the slides as UTF-8; do the same in your code:
  `read_text(encoding="utf-8")`.
- **A leftover `models/*.gguf.part` file.** `fetch_models.sh` was interrupted during the download. Run it again.
- **PowerShell 5.1: `&&` is an error.** Join commands with `;`, or with `; if ($?) { ... }` to stop on failure.
- **PowerShell: a variable stays set.** `$env:` variables stay set in that terminal until you close it.
- **`/health` shows `retriever: null` and `No such file or directory: 'artifacts/rag/chunks.jsonl'`.** The RAG index
  is not built yet. Run step 7. The classifier and the matcher still work.
- **The UI cannot reach the API.** Outside Docker, set `API_URL=http://127.0.0.1:8000`. Without it, the UI uses
  `http://api:8000`, the address inside Compose. The UI caches its health check for 30 seconds.
- **`curl http://127.0.0.1:8000` gets no answer while Compose runs.** This is by design: only the UI port is published.
  Ask the API from inside: `docker compose exec ui python -c "import requests; print(requests.get('http://api:8000/health', timeout=5).json())"`.
- **Linux: `docker` needs sudo.** Run `sudo usermod -aG docker $USER`, then log out and back in.
  Docker Desktop on Windows and macOS needs no such step.
- **`artifacts/mini_clip.pt` is missing.** `fetch_models.sh` copies it from `../lessons/L52-clip/resources/lecture1/`
  and skips the copy without an error if that file is not there. Keep the project next to the course's `lessons/`.

<!--
Sources for each section (all commands are taken from the lessons or derived from the code):
- What this is: pyproject.toml description; compose.yaml; src/ai01app/*; lessons L59-L67 lesson headers ("copy of
  courses/AI01-deep-learning/m11-reference named ai01-project", L59 script.md line 6).
- Folder map: the files themselves; L59 script.md L59-01 (ls -A); .gitignore; agent/README.md (L80).
  "Keep your copy next to lessons/ and plan/": scripts/fetch_models.sh (../lessons/L52-clip), rag/ingest.py default
  --lessons ../lessons, eval/gate.py defaults ../plan/curriculum.json and ../lessons; L66 script.md line 6.
- Requirements: pyproject.toml requires-python; docker/*.Dockerfile (python:3.12-slim); L60 script.md SETUP card
  (line 44: uv python install 3.12, uv venv --seed --python 3.12, brew install python@3.12);
  plan/reports/LINUX_T1_m11_native_2026-12-06.md (Ubuntu 26.04 ships 3.14; disk use 1.9 GiB venv, 449 MiB caches,
  82 MiB data, 469 MiB GGUF; peak RSS train 761 MiB, API 583 MiB, UI 55 MiB); L64 script.md line 45 (Docker Desktop
  vs Linux); L67 script.md line 242 (image sizes 2.37 GB, 803 MB, 1.24 GB); compose.yaml header (about 1.7 GB, 2 GB).
- Quick start:
  1 L60 script.md line 44 (SETUP card), lines 46-47.
  2 L60 script.md line 48; requirements/api.txt comment; .github/workflows/ci.yml Install step.
  3 L65 script.md line 278 (bash scripts/fetch_models.sh); scripts/fetch_models.sh. "Run it in Git Bash on Windows"
    is derived (the script is bash; Git for Windows is the Git of L59), not shown in a lesson.
  4 L60 script.md line 136 and the line-52 card ($env:PYTHONPATH = "src"); fingerprint: L60 lines 138-139, 273-274.
  5 L61 script.md line 163 (both forms); L60 / L61 pytest -q; tests/test_api.py docstring (no download, no training).
  6 scripts/make_samples.py docstring; L62 shotlist.md lines 111-126 (both forms).
  7 L66 script.md line 132; rag/ingest.py docstring.
  8 L62 script.md lines 73-75 (both forms, curl.exe), line 103 (classify); L62 line 75 (later Windows commands: curl.exe, the same arguments); L66 script.md lines 194-195 (LLM_URL, both forms), line 261 and line 259 (docker compose run ... llm, same
    on both).
  9 L63 script.md lines 45-46 (both forms); compose.yaml port 8501.
  10 L64 script.md lines 259, 260, 340, 342; compose.yaml volumes ./artifacts and ./models, UI_BIND 127.0.0.1;
    L64 line 262 (API not reachable from the host).
- Data and models: configs/train_cnn.yaml data_dir; src/ai01app/data.py (expanduser, download=True);
  scripts/make_samples.py; .gitignore (artifacts/, models/); L59 script.md lines 95, 442-449 (check-ignore, release
  download); L60 script.md line 379 (venv outside the repository); T1 report findings 2 and 3.
- Lesson table: lesson titles and SHOT cues of L59-L67 script.md; L67 script.md line 19 (rubric).
- Cost: L59 script.md cost line (free account, public repository, GHCR); .github/workflows/ci.yml header; L64 cost
  line; L65 script.md line 9 (Free plan, credits, t3.small), lines 47-48, 91 (zero spend budget), line 613 recap
  (teardown order), line 585 (key file); scripts/fetch_models.sh (Apache-2.0).
- Troubleshooting: L60 script.md line 52 (ModuleNotFoundError), line 54 (pyproject pythonpath), line 44 SETUP card
  (ensurepip, uv, Set-ExecutionPolicy), line 45 (externally-managed-environment); L62 script.md line 75 (curl.exe),
  line 157 (variable stays set), line 395 (Invoke-RestMethod, inner quotes); L61 script.md line 163 and L67 script.md
  line 8 (no && in PowerShell 5.1); T1 report step 4 (retriever null, chunks.jsonl); ui/app.py API_URL default;
  L63 script.md line 196 and L64 line 304 (30 s health cache); L64 script.md lines 262-263 (no answer on the host,
  exec ui); L64 script.md line 45 (docker group); scripts/fetch_models.sh (cp -n ... || true).
- Windows 10 test (W1, Windows PowerShell 5.1.19041, 6 Dec 2026): Invoke-RestMethod without http:// fails with "The
  URI prefix is not recognized"; localhost costs 2.1-2.5 s per request against 127.0.0.1; Streamlit 1.68 stops at
  "Email:" without a config (server.showEmailPrompt, checked in streamlit/config.py and runtime/credentials.py);
  eval/gate.py read curriculum.json as cp1252 (UnicodeDecodeError); an interrupted fetch_models.sh download was
  skipped on the next run; GGUF 491,400,032 bytes. .dockerignore: lessons/L64-docker-packaging/proposed_dockerignore.
  samples/ and .env in .gitignore: T1 report finding 2, L64 STATUS open issues 1-2.
-->
