"""Thin CLI entrypoint delegating to canonical ViInfographicVQA corpus builder."""

from __future__ import annotations

import json
from pathlib import Path

from offline.training.unseen_corpus import DATASET_REV, SEED, build_canonical_unseen_manifest

RAW_DATA_DIR = Path("data/raw/viinfographicvqa/data")
LEGACY_PREP_DIR = Path("data/prepared/qlora_viinfographic")
EXP_A_DIR = Path("data/prepared/exp_a_viinfographic")
OUT_DIR = Path("data/prepared/canonical_corpus")


def main() -> None:
    _manifest_path, manifest = build_canonical_unseen_manifest(
        RAW_DATA_DIR,
        LEGACY_PREP_DIR / "dev_60.jsonl",
        LEGACY_PREP_DIR / "train_pilot_1600.jsonl",
        OUT_DIR,
        val300_path=EXP_A_DIR / "val_300.jsonl",
        seed=SEED,
        revision=DATASET_REV,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
