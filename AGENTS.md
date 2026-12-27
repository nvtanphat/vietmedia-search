# VietMedia Search — Engineering Contract

Read `docs/ARCHITECTURE.md`, `docs/AI_PIPELINE.md`, `docs/EVALUATION.md`, `docs/RELEASE_DECISION.md`, and `configs/releases/release_lock.json` for architecture, locked models, dataset revisions, and acceptance thresholds. Keep historical progress and detailed procedures out of this file; delegate workflows to `.agents/skills/`.

## Mandatory Rules

1. **Root cause first:** Reproduce failures with concrete inputs, config, seed, and logs before editing. Fix the owning layer; never patch symptoms downstream or swallow exceptions.
2. **Research before deciding:** Inspect existing code, official docs, papers, and maintained implementations before complex architectural or algorithmic decisions.
3. **One canonical implementation:** Maintain a single implementation per responsibility shared across production, evaluation, and Kaggle entrypoints. Never copy pipelines across stages.
4. **Replace, don't accumulate:** Migrate callers to proven replacements and delete obsolete code, dead flags, unused configs, dependencies, and redundant wrappers in the same change.
5. **Clean boundaries & naming:** Use concise semantic names (`snake_case` / `PascalCase` / `UPPER_SNAKE_CASE`), cohesive modules, typed boundaries, and clear domain folders. Avoid `final_v2`, `fix_new`, `utils2`, `backup`, or speculative abstractions.
6. **Strict production/offline separation:** `apps/` and `src/vietmedia/` must never import `offline/`; `src/vietmedia/` must never import `apps/`. Production Docker images must exclude `offline/`. `ai-service` is the sole GPU owner.
7. **Zero leakage, hardcoding, or fabrication:** Never tune on frozen test data, hardcode benchmark answers/queries/IDs, fabricate metrics or citations, or report `PASS` when a required gate failed or was `NOT_EVALUATED`. Separate reference validity from semantic grounding.
8. **Fair benchmarking before promotion:** Isolate single-variable changes under identical splits, preprocessing, metrics, seeds, and protocol. Report latency, VRAM, and paired CIs; promote only empirically justified improvements.
9. **Locked scope & Kaggle GPU policy:** Keep only locked open-weight models and approved datasets (`configs/releases/release_lock.json`). Run GPU workloads exclusively via `offline/kaggle/cli.py` unless explicitly authorized otherwise. Never expose secrets, `.env`, `/runs/`, `/data/`, `/releases/`, or `*.safetensors` in Git or logs.
10. **Evidence before completion:** Run relevant checks, linters, and tests, and inspect actual outputs before reporting completion, `PASS`, commit, or push. Local manifest integrity does not replace quality gates.
11. **Minimal blast radius:** Preserve unaffected functionality, historical release locks, and frozen test provenance. Avoid unrelated edits and never commit unrequested changes.

## Skill Activation Policy (`.agents/skills/`)

Load **only** the skill(s) relevant to the active task (progressive disclosure):

| Task | Skill | Boundary |
|---|---|---|
| Complex bugs, failing tests, anomalies | `systematic-debugging` | Root-cause isolation before editing |
| Research, papers, technical selection | `literature-review` | Do not execute `scripts/generate_schematic*.py` (paid OpenRouter API) |
| Leakage, bias, stats, experimental validity | `scientific-critical-thinking` | Independent validity & statistical audit |
| AI Core, RAG, eval, serving, parity | `production-ai-engineering` | Read only the relevant `references/*.md` |
| Kaggle CLI, kernels, datasets, quota, logs | `kaggle-cli` | GPU runs through `offline/kaggle/cli.py`; never log keys |
| Completion, acceptance, commit/PR checks | `verification-before-completion` | Actual output required before claims |

## Automated Quality Gates (CI-Enforced)

Run before commit and enforced in `.github/workflows/ci.yml`:

- `ruff check apps src offline tests` & `ruff format --check apps src offline tests`
- `python -m offline.check_code_quality`: enforces `<= 300` lines/file across `apps/`, `src/`, `offline/`, and `apps/web/src/`, `<= 40` lines/function, `CC <= 10`, `<= 12` source files/folder, no catch-all `utils.py`/`helpers.py`, zero cross-file duplicate blocks (`>= 8` stmts), zero secret/local-path/fabricated-feature patterns, and strict `apps`/`src`/`offline` import boundaries.
- `vulture apps src offline --min-confidence 80 --exclude "*/migrations/*,*/__pycache__/*"` (dead code)
- `mypy --config-file pyproject.toml --follow-imports=skip src/vietmedia apps/api apps/worker` (static types)
- `python -m unittest discover -s tests` + frontend `typecheck`/`lint`/`build` + Docker image isolation builds.

## Hard Gate Rule

Proceed strictly in gate order (`G0 -> G6`). Stop on failure with evidence; do not mark `G6` complete until live Docker deployment and end-to-end validation actually pass.
