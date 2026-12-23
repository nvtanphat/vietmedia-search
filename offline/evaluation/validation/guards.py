"""Runtime isolation, invalid-input, and adapter-corruption guard checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter
from src.vietmedia.retrieval import (
    RetrievalAdapterError,
    SiglipRetrievalEncoder,
    normalize_query_vi,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings


def check_runtime_isolation() -> dict[str, Any]:
    import src.vietmedia as vm_pkg

    vm_dir = Path(next(iter(vm_pkg.__path__))).resolve()
    with tempfile.TemporaryDirectory(prefix="vms_iso_") as td:
        iso_root = Path(td)
        shutil.copytree(vm_dir, iso_root / "src" / "vietmedia", ignore=shutil.ignore_patterns("__pycache__"))
        probe = (
            "import importlib, json, sys\n"
            "mods = ['src.vietmedia.config','src.vietmedia.grounding','src.vietmedia.perception',"
            "'src.vietmedia.retrieval','src.vietmedia.qa','src.vietmedia.qa.rag',"
            "'src.vietmedia.serving.scheduler','src.vietmedia.serving.runtime',"
            "'src.vietmedia.serving.client','src.vietmedia.serving.app']\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "bad = [k for k in sys.modules if k == 'offline' or k.startswith('offline.') or k == 'apps' or k.startswith('apps.')]\n"
            "assert not bad, f'Leaked modules: {bad}'\n"
            "try:\n"
            "    importlib.import_module('offline')\n"
            "    raise AssertionError('offline unexpectedly importable')\n"
            "except ModuleNotFoundError:\n"
            "    pass\n"
            "print(json.dumps({'ok': True, 'checked_modules': len(mods), 'leaked': bad}))\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = str(iso_root)
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(iso_root), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Runtime isolation subprocess failed: {proc.stderr or proc.stdout}")
        return json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])


def check_invalid_inputs() -> dict[str, bool]:
    res = {"nfc_lowercase_norm": normalize_query_vi("  Người   Đang Đi  ") == "người đang đi"}
    for name, arr in (
        ("zero_norm_rejected", np.array([[0.0, 0.0]], dtype=np.float32)),
        ("nan_rejected", np.array([[1.0, float("nan")]], dtype=np.float32)),
        ("wrong_dim_rejected", np.array([[1.0, 0.0]], dtype=np.float32)),
    ):
        try:
            validate_and_normalize_embeddings(arr, expected_dim=1152 if name == "wrong_dim_rejected" else None)
            res[name] = False
        except ValueError:
            res[name] = True
    return res


def check_adapter_corruption_guards(lock: ReleaseLock, base_dir: Path) -> dict[str, bool]:
    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="vms_corrupt_") as td:
        tmp = Path(td)
        for tag, spec, cfg_cls, loader_cls, err_cls in (
            ("retrieval", lock.retrieval, RetrievalConfig, SiglipRetrievalEncoder, RetrievalAdapterError),
            ("qa", lock.qa, QAConfig, Qwen3VLAdapter, AdapterVerificationError),
        ):
            src_w = (base_dir / spec.adapter.path).resolve()
            bad_d = tmp / f"bad_{tag}"
            bad_d.mkdir()
            shutil.copy2(src_w.parent / "adapter_config.json", bad_d / "adapter_config.json")
            raw = bytearray(src_w.read_bytes())
            raw[0] ^= 0xFF
            (bad_d / "adapter_model.safetensors").write_bytes(bytes(raw))
            ad_bad = LoRAAdapterSpec(
                path=str(bad_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id
            )
            cfg_b = (
                cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    adapter=ad_bad,
                )
                if tag == "retrieval"
                else cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    mode="qlora",
                    adapter=ad_bad,
                )
            )
            try:
                (loader_cls(cfg_b, device="cpu") if tag == "retrieval" else loader_cls(cfg_b)).load()
                results[f"{tag}_corrupt_weights_rejected"] = False
            except err_cls:
                results[f"{tag}_corrupt_weights_rejected"] = True

            no_d = tmp / f"nocfg_{tag}"
            no_d.mkdir()
            shutil.copy2(src_w, no_d / "adapter_model.safetensors")
            ad_n = LoRAAdapterSpec(
                path=str(no_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id
            )
            cfg_n = (
                cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    adapter=ad_n,
                )
                if tag == "retrieval"
                else cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    mode="qlora",
                    adapter=ad_n,
                )
            )
            try:
                (loader_cls(cfg_n, device="cpu") if tag == "retrieval" else loader_cls(cfg_n)).load()
                results[f"{tag}_missing_config_rejected"] = False
            except err_cls:
                results[f"{tag}_missing_config_rejected"] = True

        tampered = json.loads((base_dir / "release_lock.json").read_text(encoding="utf-8"))
        tampered["retrieval"]["adapter"]["sha256"] = "0" * 64
        bad_lp = tmp / "bad_lock.json"
        bad_lp.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            rt_bad = AIRuntime(
                ServingSettings(release_lock_path=bad_lp, release_base_dir=base_dir, ai_verify_adapter_files=True)
            )
            rt_bad.shutdown()
            results["airuntime_tampered_lock_rejected"] = False
        except ValueError:
            results["airuntime_tampered_lock_rejected"] = True
    return results
