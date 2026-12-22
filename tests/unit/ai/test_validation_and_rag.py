"""Regression tests for validation engineering, GT-free RAG primitives, and honest gate aggregation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offline.evaluation.validation import (
    build_connected_component_splits,
    build_seeded_arrival_trace,
    classify_rag_error,
    compute_overload_metrics,
    compute_paired_bootstrap_ci,
    gate,
    write_validation_bundle,
)
from src.vietmedia.config import ReleaseLock
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    allocate_dynamic_image_sizes,
    build_ocr_bm25_index,
    compute_ece_and_brier,
    compute_ocr_token_overlap,
    compute_risk_coverage,
    compute_visual_tokens_from_grid,
    fit_conformal_risk_threshold,
    hybrid_retrieve_rrf,
    is_multi_image_query_cue,
    parse_sufficiency_label,
    parse_verification_label,
    resolve_vision_grid_spec,
    safe_eval_arithmetic,
    select_evidence_adaptive,
)
from src.vietmedia.retrieval import (
    build_ocr_aware_regions,
    compute_query_adaptive_weights,
    fuse_evidence_candidates_rrf,
    make_candidates_from_scores,
    select_evidence_mmr,
    tokenize_vi,
)


class TestValidationAndRag(unittest.TestCase):
    def test_overload_metrics_use_independent_denominator(self) -> None:
        # Even if zero requests are rejected while offered >> budget, rate MUST be 0.0 (not trivially 1.0!).
        m0 = compute_overload_metrics(
            offered=100,
            completed=40,
            rejected_capacity=0,
            rejected_deadline=0,
            timeout_queue=30,
            timeout_exec=30,
            failed_oom=0,
            failed_other=0,
            observation_window_s=100.0,
            slo_met=40,
            sustainable_budget_requests=40,
        )
        self.assertEqual(m0["excess_offered"], 60)
        self.assertEqual(m0["overload_rejection_rate"], 0.0)
        self.assertAlmostEqual(m0["offered_load_success_rate"], 0.4, places=4)
        self.assertAlmostEqual(m0["slo_goodput_rps"], 0.4, places=4)

        m1 = compute_overload_metrics(
            offered=100,
            completed=40,
            rejected_capacity=40,
            rejected_deadline=20,
            timeout_queue=0,
            timeout_exec=0,
            failed_oom=0,
            failed_other=0,
            observation_window_s=100.0,
            slo_met=38,
            sustainable_budget_requests=40,
        )
        self.assertEqual(m1["overload_rejection_rate"], 1.0)
        self.assertEqual(m1["rejected_total"], 60)
        self.assertAlmostEqual(m1["slo_goodput_rps"], 0.38, places=4)

    def test_failed_required_gate_forces_overall_fail_despite_valid_manifest(self) -> None:
        lock = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            report = write_validation_bundle(
                out,
                mode="rag_ablation",
                stage="serving-smoke",
                run_id="test_run",
                source_sha="a" * 64,
                lock=lock,
                isolation={"ok": True, "checked_modules": 10, "leaked": []},
                gates=[
                    gate("evidence_recall_at_5", False, 0.82, 0.90, note="below threshold"),
                    gate("semantic_claim_support", None, "unannotated_not_evaluated", None),
                ],
                results={},
                perf={},
                preds=[],
                dataset_hashes={"dev": "b" * 64},
                workload_seed=42,
                elapsed_s=1.2,
                torch_mod=None,
            )
            self.assertEqual(report["overall_status"], "FAIL")
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["overall_status"], "FAIL")
            self.assertTrue((out / "SUCCESS").is_file())
            fail_rep = json.loads((out / "failure_report.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_rep["failed_gate_names"], ["evidence_recall_at_5"])
            self.assertIn("below threshold", fail_rep["failure_reasons"]["evidence_recall_at_5"])

    def test_hybrid_rrf_and_adaptive_selection_are_gt_free(self) -> None:
        ocr_map = {
            "img_a": "Doanh thu ngành bảo hiểm năm 2023 tăng 15 phần trăm",
            "img_b": "Các biện pháp phòng chống muỗi vằn sốt xuất huyết",
            "img_c": "Doanh thu ngành bảo hiểm năm 2022 đạt 200 tỷ đồng",
        }
        bm25 = build_ocr_bm25_index(ocr_map)
        fused = hybrid_retrieve_rrf("doanh thu ngành bảo hiểm 2023", ["img_b", "img_a", "img_c"], bm25, top_n=3)
        self.assertEqual(fused[0][0], "img_a")
        self.assertGreater(compute_ocr_token_overlap("doanh thu bảo hiểm", ocr_map["img_a"]), 0.9)
        self.assertTrue(is_multi_image_query_cue("So sánh doanh thu giữa hai ảnh?"))

        # Redundant duplicate embedding gets dropped deterministically.
        embs = {
            "img_a": np.array([1.0, 0.0], dtype=np.float32),
            "img_dup": np.array([0.999, 0.044], dtype=np.float32),  # cosine > 0.99
            "img_c": np.array([0.0, 1.0], dtype=np.float32),
        }
        sel = select_evidence_adaptive(
            ["img_a", "img_dup", "img_c"],
            [0.9, 0.85, 0.8],
            query_vi="Doanh thu năm 2023",
            embeddings_by_id=embs,
            min_images=1,
            max_images=3,
            score_ratio_threshold=0.7,
            redundancy_cosine_threshold=0.96,
        )
        self.assertIn("img_dup", sel["dropped_redundant"])
        self.assertEqual(sel["selected_ids"], ["img_a", "img_c"])

    def test_parsers_selective_policy_and_risk_coverage(self) -> None:
        self.assertEqual(parse_sufficiency_label("INSUFFICIENT"), "insufficient")
        self.assertEqual(parse_sufficiency_label("SUFFICIENT"), "sufficient")
        self.assertEqual(parse_verification_label("CONTRADICTED"), "contradicted")
        self.assertEqual(parse_verification_label("SUPPORTED"), "supported")

        pos = [{"top1_visual": 0.4, "visual_margin": 0.1, "ocr_overlap": 0.9, "bm25_top1": 8.0, "sufficiency_label": "sufficient", "verification_label": "supported"} for _ in range(10)]
        neg = [{"top1_visual": 0.1, "visual_margin": 0.0, "ocr_overlap": 0.0, "bm25_top1": 0.5, "sufficiency_label": "insufficient", "verification_label": "insufficient"} for _ in range(10)]
        pol = SelectiveAnswerPolicy.fit_logistic_calibrated(pos + neg, [1] * 10 + [0] * 10)
        ok_p, score_p = pol.should_answer(pos[0])
        ok_n, score_n = pol.should_answer(neg[0])
        self.assertTrue(ok_p)
        self.assertFalse(ok_n)
        self.assertGreater(score_p, score_n)

        rc = compute_risk_coverage([0.9, 0.8, 0.2, 0.1], [0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(rc["aurc"], 5.0 / 24.0, places=4)

    def test_error_taxonomy_and_paired_bootstrap(self) -> None:
        self.assertEqual(classify_rag_error(kind="single", gt_set={"a"}, supplied_set={"b"}, status="answered", anls=0.0), "retrieval_miss")
        self.assertEqual(classify_rag_error(kind="multi", gt_set={"a", "b"}, supplied_set={"a", "c"}, status="answered", anls=0.3), "partial_evidence")
        self.assertEqual(classify_rag_error(kind="single", gt_set={"a"}, supplied_set={"a", "b"}, status="answered", anls=0.0, oracle_anls=1.0), "irrelevant_evidence")
        self.assertEqual(classify_rag_error(kind="single", gt_set={"a"}, supplied_set={"a"}, status="answered", anls=0.0, oracle_anls=0.0), "reader_error")
        self.assertEqual(classify_rag_error(kind="multi", gt_set={"a", "b"}, supplied_set={"a", "b"}, status="answered", anls=0.2, oracle_anls=0.2), "cross_image_reasoning")
        self.assertEqual(classify_rag_error(kind="single", gt_set={"a"}, supplied_set={"a"}, status="insufficient_evidence", anls=0.0), "false_abstention")

        ci = compute_paired_bootstrap_ci([0.8, 0.9, 0.7, 1.0], [0.5, 0.6, 0.7, 0.8], seed=42)
        self.assertGreater(ci["mean_delta"], 0.0)
        self.assertEqual(ci["wins"], 3)
        self.assertEqual(ci["ties"], 1)
        self.assertEqual(ci["losses"], 0)

    def test_connected_component_splits_never_leak_multi_image_links(self) -> None:
        items = [
            {"image_paths": ["A", "B"]},
            {"image_paths": ["B", "C"]},  # linked to item 0 via B!
            {"image_paths": ["D"]},
            {"image_paths": ["E"]},
            {"image_paths": ["F"]},
            {"image_paths": ["G"]},
        ]
        fit, cal, ev = build_connected_component_splits(items, fractions=(0.4, 0.3, 0.3), seed=42)
        self.assertEqual(sorted(fit + cal + ev), list(range(len(items))))
        # Items 0 and 1 share image B, so they MUST belong to the exact same partition!
        for part in (fit, cal, ev):
            if 0 in part or 1 in part:
                self.assertIn(0, part)
                self.assertIn(1, part)

    def test_qwen3_vl_grid_spec_and_evidence_token_budget(self) -> None:
        from types import SimpleNamespace

        proc = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2))
        spec = resolve_vision_grid_spec(proc, None)
        self.assertEqual(spec.spatial_factor, 32)
        self.assertEqual(compute_visual_tokens_from_grid([[1, 32, 32]], spatial_merge_size=2), 256)

        sizes = allocate_dynamic_image_sizes(
            [(1000, 1000), (1000, 1000), (500, 500)],
            total_pixel_budget=1_200_000,
            per_image_min_pixels=100_000,
            per_image_max_pixels=1_000_000,
            patch_multiple=32,
            weights=[2.0, 1.0, 3.0],
        )
        for w, h in sizes:
            self.assertEqual(w % 32, 0)
            self.assertEqual(h % 32, 0)
        self.assertLessEqual(sum(w * h for w, h in sizes), 1_200_000)

    def test_numeric_tokenizer_hierarchical_regions_mmr_and_safe_arith(self) -> None:
        toks = tokenize_vi("Tăng trưởng 10,5% đạt 25 km/h")
        self.assertIn("10.5%", toks)
        self.assertIn("km/h", toks)

        spans = [
            {"text": "Doanh thu 10,5%", "confidence": 0.95, "polygon": [[10, 10], [200, 10], [200, 40], [10, 40]]},
            {"text": "Năm 2024", "confidence": 0.90, "polygon": [[10, 45], [160, 45], [160, 75], [10, 75]]},
        ]
        regs = build_ocr_aware_regions("img1", 1000, 1000, spans, max_regions=3)
        self.assertGreaterEqual(len(regs), 1)
        self.assertTrue(all(r.parent_id == "img1" and r.content_hash for r in regs))

        v_c = make_candidates_from_scores(["imgB", "imgA"], [0.9, 0.8], "global_visual")
        b_c = make_candidates_from_scores(["imgA", "imgB"], [14.0, 1.0], "ocr_bm25")
        w = compute_query_adaptive_weights("Doanh thu tăng 10,5% năm 2024?", v_c, b_c)
        self.assertGreater(w["bm25"], w["visual"])
        fused = fuse_evidence_candidates_rrf({"visual": v_c, "bm25": b_c}, w, top_n=2)
        self.assertEqual(fused[0].source_id, "imgA")
        self.assertEqual(fused[0].rank, 1)

        embs = {"imgA": np.array([1.0, 0.0], dtype=np.float32), "imgB": np.array([0.0, 1.0], dtype=np.float32)}
        mmr = select_evidence_mmr(fused, query_vi="So sánh hai ảnh", embeddings_by_id=embs, max_images=2)
        self.assertEqual(len(mmr["selected"]), 2)

        self.assertAlmostEqual(safe_eval_arithmetic("(12,5 + 7.5) / 4"), 5.0, places=4)
        self.assertAlmostEqual(safe_eval_arithmetic("10%"), 0.1, places=4)
        self.assertIsNone(safe_eval_arithmetic("__import__('os').system('id')"))

    def test_conformal_risk_control_ece_brier_and_seeded_trace(self) -> None:
        # Hand-check CRC formula: n=9, B=1.0, alpha=0.20 => need (loss_sum + 1)/10 <= 0.20 => loss_sum <= 1.0
        confs = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.40, 0.30, 0.20]
        losses = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        crc = fit_conformal_risk_threshold(confs, losses, alpha=0.20, bound_b=1.0)
        self.assertTrue(crc["feasible"])
        self.assertAlmostEqual(crc["threshold"], 0.60, places=4)
        self.assertAlmostEqual(crc["crc_bound"], 0.20, places=4)

        cal = compute_ece_and_brier([0.9, 0.1], [1, 0])
        self.assertAlmostEqual(cal["brier"], 0.01, places=4)
        self.assertAlmostEqual(cal["ece"], 0.10, places=4)

        t1 = build_seeded_arrival_trace(30.0, 0.8, seed=42)
        t2 = build_seeded_arrival_trace(30.0, 0.8, seed=42)
        self.assertEqual(t1, t2)
