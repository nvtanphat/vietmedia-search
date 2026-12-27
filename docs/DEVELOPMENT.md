# Development Guide

## Prerequisites

- Python `3.11+` (tested on `3.12` Windows and Linux CI)
- Node.js `20+` and `npm` (for `apps/web`)
- Optional: Docker Engine + Docker Compose v2, NVIDIA Container Toolkit (for GPU profile)

## Naming & Architecture Conventions

- **Python modules & functions:** `snake_case`
- **React components:** `PascalCase` (`apps/web/src/components/*.tsx`)
- **TypeScript utilities:** `kebab-case` (`apps/web/src/lib/*.ts`)
- **No versioned source filenames:** Avoid `v31`, `v32`, `final`, `new`, `fixed`, `backup`, `optimized` in production, evaluation, or test code filenames. Name files by domain responsibility; preserve experiment versions strictly in release locks and `docs/experiments/`.
- **Import boundaries (AST-enforced):**
  - `src/vietmedia/` must never import `apps/` or `offline/`.
  - `apps/` must never import `offline/`.
  - Production Docker images exclude `offline/`.
- **Size & complexity limits (`offline/check_code_quality.py` & `apps/web/.eslintrc.json`):**
  - `<= 300` lines per file across `apps/`, `src/`, `offline/`, and `apps/web/src/`
  - `<= 40` lines per function, cyclomatic complexity `<= 10`
  - `<= 12` source files per folder (excluding `__init__.py`)
  - No catch-all `utils.py` / `helpers.py`
  - Zero cross-file duplicate blocks (`>= 8` statements)

## Quality Gates

Run before every commit (mirrored in `.github/workflows/ci.yml`):

```bash
# Python lint, formatting, quality, dead code, typing, tests
ruff format --check apps src offline tests
ruff check apps src offline tests
python -m offline.check_code_quality
vulture apps src offline --min-confidence 80 --exclude "*/migrations/*,*/__pycache__/*"
mypy --config-file pyproject.toml --follow-imports=skip src/vietmedia apps/api apps/worker
python -m unittest discover -s tests

# Frontend checks (apps/web)
npm --prefix apps/web run typecheck
npm --prefix apps/web run lint
npm --prefix apps/web run build
```

## Running the Web UI Locally

```bash
npm --prefix apps/web run dev
# or production preview on port 3010
npm --prefix apps/web run build
npx --prefix apps/web next start -H 127.0.0.1 -p 3010
```

Configure `NEXT_PUBLIC_API_BASE_URL` (default `http://localhost:8000`) to point at your FastAPI backend.

## Offline GPU Execution

- Run reproducible GPU suites through [offline/kaggle/cli.py](../offline/kaggle/cli.py) or approved Colab CLI workflows (`offline/colab/`).
- Never commit credentials, `.env`, `runs/`, `data/`, `releases/`, `*.safetensors`, or local design zips.
- Canonical evaluation helpers for reranking live at [offline/evaluation/multimodal/rag_rerank_benchmark.py](../offline/evaluation/multimodal/rag_rerank_benchmark.py).
