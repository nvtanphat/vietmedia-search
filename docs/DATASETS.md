# Datasets

VietMedia Search evaluates and trains strictly on approved open/research datasets with explicit split isolation and zero image/clip leakage across splits. Machine-readable dataset plans live in [configs/datasets.plan.json](../configs/datasets.plan.json) and immutable hashes in [configs/releases/release_lock.json](../configs/releases/release_lock.json).

## Approved Core Datasets

| Dataset | Revision / Source | Split Structure | Primary Role | Audio Stream |
|---|---|---|---|---|
| **`UIT-OpenViIC`** | Research release | `9,044` train / `2,006` dev / `2,001` test imgs (`10,000` test queries; `49` duplicates purged from train/dev) | Zero-shot Vietnamese T2I, I2T, region (`I2`), and crop I2I retrieval | No |
| **`MSVD-Vi`** | `NTQAI/MSVD-Video-Captioning-Vi` @ `aebe0f58168ce426ead23bb41c87dee3e6e1dd37` | `1,200` clips; `188` dev (`940` q) / `175` frozen test (`875` q) | Clip-level Vietnamese text-to-video training & regression | **No** (no audio tracks) |
| **`ViInfographicVQA`** | `duytranus/ViInfographicVQA` @ `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2` | `16,119` eligible train, `val_300` (`476` imgs), `dev_60` (`30/30`), `frozen_50` (`25/25`) | Infographic Visual QA, RAG, reranking, and selective answering | No |

### Disjoint Split Policy (`ViInfographicVQA`)

- `val_300` (`476` images) has verified **0** image overlap against `eligible_full` (`16,119`), `dev_60`, and `frozen_50`.
- Connected-component partitioning (`seed=42`) splits `val_300` into:
  - `selection = 120` (candidate selection)
  - `calibration = 60` (selective answering calibration)
  - `holdout = 120` (blind holdout; never used for tuning)
- `frozen_50` and `val300_hold` were inspected across historical releases and are classified as **historical holdout / frozen regression sets**, not brand-new unseen tests.
- `ViInfographicVQA` does **not** include human claim-level evidence span annotations; therefore `semantic_claim_support` is strictly reported as `NOT_EVALUATED`.

## Extension Evaluation Datasets

| Dataset | Source / License | Scope Used | Role |
|---|---|---|---|
| **`TACoS`** | `yeliudev/VideoMind-Dataset` (Research only) | `273` raw `.mp4` clips; stratified `16` val (`80` q) / `25` test (`150` q) | Timestamped video moment localization (silent static-camera cooking clips) |
| **`FLEURS` (`vi_vn`)** | `google/fleurs` (CC-BY-4.0) | `60` official Parquet test samples | Vietnamese ASR WER/CER/RTF benchmark & audio-only QA smoke |
| **`ESC-50`** | `ashraq/esc50` (CC-BY-NC-4.0) | Fold 5 (`200` clips / `37` classes, `48 kHz`) | Zero-shot `LAION-CLAP` acoustic retrieval (raw VI, offline VI→EN, EN upper bound) |

## Corpus Audit & Hygiene Tools

- `offline/datasets/audit.py`, `audit_io.py`, `audit_splits.py` verify image integrity, duplicate hashes, and zero cross-split leakage.
- `offline/datasets/qlora_corpus.py`, `corpus_io.py`, `corpus_manifest.py` assemble reproducible training corpora pinned by manifest SHA-256.
- Raw datasets, images, video files, and downloaded archives live exclusively under git-ignored `data/` and `runs/`.
