#PR-Sentinel

PatchScope is organized as a small monorepo:

```text
backend/
  app/                 FastAPI API, parsing, features, inference, and storage
  data/raw/            CodeXGLUE JSONL splits
  tests/               Backend tests
  artifacts/           Locally trained model files (ignored by Git)
  train.py             CodeBERT training and evaluation
frontend/
  app/                 Next.js application
  components/ui/       Reusable UI components
  public/              Static assets and the standalone heuristic demo
```

## Dataset and model scope

The JSONL files are CodeXGLUE defect-detection data: each row contains one C function (`func`), a binary `target` label, and an `idx`. The train/validation/test splits contain 21,854 / 2,732 / 2,732 rows.

The trainer uses pretrained `microsoft/codebert-base` embeddings and fuses them with Tree-sitter AST/code metrics in a neural classification head. The encoder is frozen by default to make CPU training feasible; pass `--unfreeze-encoder` for full fine-tuning. `target=1` is the dataset's defective-function class. Model outputs are uncalibrated and are not PR-level regression probabilities. Diff-added snippets are out of distribution for this function-level dataset.

## Backend (local development)

Use Python 3.10–3.13 from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m backend.train --epochs 1 --max-length 128 --batch-size 16
python -m uvicorn backend.app.main:app --reload
```

The first training run downloads pretrained weights. Training uses `backend\data\raw` and writes the selected model to `backend\artifacts\codebert-hybrid`. The training script reports precision, recall, F1, PR-AUC, and ROC-AUC on the held-out test split.

API endpoints:

- `GET /health` — model and device status.
- `POST /predict` — classify a complete code function.
- `POST /analyze` — parse a unified diff and return per-file model outputs and review signals.
- `GET /history` — recent analysis records.

Set `CORS_ORIGINS` to a comma-separated list of exact frontend origins. `DATABASE_URL` can point to PostgreSQL for persistent analysis history; the default SQLite file is for local development. Set `MODEL_DIR` when the trained artifact directory differs from the default.

## Frontend (local development)

```powershell
cd frontend
npm ci
npm run dev
```

Copy `frontend\.env.example` to `frontend\.env.local` and set `NEXT_PUBLIC_API_URL` to the backend URL when it is not `http://127.0.0.1:8000`.

## Deploying the frontend to Vercel

1. Import the Git repository into Vercel and set **Root Directory** to `frontend`.
2. Keep the framework preset as **Next.js** and use the standard `npm ci` / `npm run build` commands.
3. Add `NEXT_PUBLIC_API_URL` in the Vercel project's environment variables, pointing to the publicly reachable backend base URL (no trailing slash).
4. On the backend host, set `CORS_ORIGINS` to the exact Vercel production origin, for example `https://your-project.vercel.app`.

The FastAPI service should be deployed separately from the Vercel frontend. It needs Python, PyTorch/Transformers, the trained model artifacts, and persistent storage for history; Vercel's frontend deployment does not provide these backend runtime assets. Keep the CodeBERT artifacts out of Git and provide them to the backend host through its persistent storage or model-artifact mechanism. For durable history, configure a managed PostgreSQL `DATABASE_URL`.

`frontend\public\heuristic-demo.html` is the older, standalone heuristic-only page; the main Vercel app is the Next.js application at `/`.
