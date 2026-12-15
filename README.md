#PR-Sentinel

PatchScope includes a browser dashboard and a FastAPI backend for experimenting with code-defect signals.

## Dataset and model scope

The local JSONL files are CodeXGLUE defect-detection data: each row contains one C function (`func`), a binary `target` label, and an `idx`. The current train/valid/test splits contain 21,854 / 2,732 / 2,732 rows, and their `idx` values do not overlap.

The trainer uses pretrained `microsoft/codebert-base` embeddings and fuses them with Tree-sitter AST/code metrics in a fine-tuned neural classification head. The encoder is frozen by default to make CPU training feasible; pass `--unfreeze-encoder` for full fine-tuning. `target=1` is the dataset's defective-function class. Model sigmoid outputs are not calibrated probabilities. This is not a PR-level regression label; a score on diff-added lines is out of distribution and must not be interpreted as PR risk. The dataset does not provide project or time metadata for chronological cross-project evaluation.

## Setup on Windows

Use Python 3.10–3.13 and run these commands from the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

Train CodeBERT from the local data (the pretrained weights are downloaded on first run):

```powershell
python -m backend.train --epochs 1 --max-length 128 --batch-size 16
```

Training defaults to CUDA when available and otherwise uses CPU. This workspace has no CUDA GPU, so CodeBERT fine-tuning on the full dataset can take a long time. Increase `--epochs` and `--max-length` for a longer experiment. The script selects the checkpoint with the best validation F1 and reports precision, recall, F1, PR-AUC, and ROC-AUC on the held-out test split. Model weights and metrics are written to `backend\artifacts\codebert-hybrid`.

Start the API after training:

```powershell
python -m uvicorn backend.app.main:app --reload
```

## API

- `GET /health` — model/device status and the trained label definition.
- `POST /predict` — classify a complete code function: `{"code":"int f(){ return 0; }","language":"c"}`.
- `POST /analyze` — parse a unified diff, return changed-line signals and per-file scores. Diff scores apply a complete-function classifier to added-line snippets and are explicitly marked out of distribution; they are not PR risk scores.
- `GET /history` — recent analysis records stored in SQLite.

The default history database is `backend\data\history.sqlite3`; set `DATABASE_URL` to use another SQLAlchemy database URL. `MODEL_DIR` can override the trained-model directory.

## Next.js dashboard

Run the API and trained model first, then in another PowerShell window:

```powershell
cd dashboard
npm install
npm run dev
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` if the API is not at `http://127.0.0.1:8000`. The earlier `index.html` remains available as a browser-only heuristic demo.
