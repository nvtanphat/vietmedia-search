import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const ts = require(path.resolve("apps/web/node_modules/typescript"));

function loadTsModule(relPath, mocks = {}) {
  const src = fs.readFileSync(path.resolve(relPath), "utf8");
  const { outputText } = ts.transpileModule(src, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
  });
  const mod = { exports: {} };
  const fn = vm.runInThisContext(`(function(exports, require, module) { ${outputText}\n})`, {
    filename: relPath,
  });
  fn(mod.exports, (id) => {
    if (id in mocks) return mocks[id];
    throw new Error(`Unexpected import ${id} in ${relPath}`);
  }, mod);
  return mod.exports;
}

// Install minimal mock localStorage for qa-history testing.
const store = new Map();
globalThis.window = {
  localStorage: {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  },
};

const qaStatus = loadTsModule("apps/web/src/lib/qa-status.ts");
const qaHistory = loadTsModule("apps/web/src/lib/qa-history.ts", {
  "@/lib/qa-status": qaStatus,
});

const validCite = [{ evidence_id: "ev_0", asset_id: "a1", filename: "doc.png", kind: "image", segment_id: "s1", start_ms: null, end_ms: null }];

// 1. answered + consistent
const okDisp = qaStatus.resolveQaDisplay({
  status: "answered",
  answer_vi: "17,6 triệu lượt",
  citations: validCite,
  numeric_consistency_status: "consistent",
});
assert.equal(okDisp.isAnswer, true);
assert.equal(okDisp.bodyText, "17,6 triệu lượt");
assert.equal(okDisp.warningText, null);
assert.equal(okDisp.saveToHistory, true);

// 2. answered + unverified shows exact neutral warning without rejecting.
const unvDisp = qaStatus.resolveQaDisplay({
  status: "answered",
  answer_vi: "100 thùng",
  citations: validCite,
  numeric_consistency_status: "unverified",
});
assert.equal(unvDisp.isAnswer, true);
assert.equal(unvDisp.bodyText, "100 thùng");
assert.equal(unvDisp.warningText, "Số liệu chưa được xác minh đầy đủ.");
assert.equal(unvDisp.saveToHistory, true);

// 3. invalid_output never exposes rejected answer_vi and is excluded from history.
const invDisp = qaStatus.resolveQaDisplay({
  status: "invalid_output",
  answer_vi: "999 tỷ bịa đặt",
  citations: [],
  numeric_consistency_status: "numeric_mismatch",
});
assert.equal(invDisp.isAnswer, false);
assert.ok(!invDisp.bodyText.includes("999"));
assert.equal(invDisp.saveToHistory, false);

// 4. answered without valid citations fails closed as invalid_output.
const noCiteDisp = qaStatus.resolveQaDisplay({
  status: "answered",
  answer_vi: "Không trích dẫn",
  citations: [],
  numeric_consistency_status: "consistent",
});
assert.equal(noCiteDisp.isAnswer, false);
assert.ok(!noCiteDisp.bodyText.includes("Không trích dẫn"));
assert.equal(noCiteDisp.saveToHistory, false);

// 5. insufficient_evidence / refused / generation_error never expose raw internals.
for (const [st, raw] of [
  ["insufficient_evidence", "low_rerank_confidence"],
  ["refused", "policy_reject"],
  ["generation_error", "RuntimeError: CUDA OOM"],
]) {
  const d = qaStatus.resolveQaDisplay({ status: st, answer_vi: raw, citations: [], numeric_consistency_status: "not_evaluated" });
  assert.equal(d.isAnswer, false);
  assert.ok(!d.bodyText.includes(raw));
  assert.equal(d.saveToHistory, st !== "generation_error");
}

// 6. Legacy localStorage entries containing invalid_output / generation_error / no-cite answered are filtered out.
const key = "vms_qa_history_v2:u1:ws1";
const legacyEntries = [
  { id: "old_inv", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q1", created_at: "2026-01-01T00:00:00Z", response: { status: "invalid_output", answer_vi: "999 tấn", citations: [], latency_ms: 100 } },
  { id: "old_err", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q2", created_at: "2026-01-01T00:00:00Z", response: { status: "generation_error", answer_vi: "traceback", citations: [], latency_ms: 100 } },
  { id: "old_nc", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q3", created_at: "2026-01-01T00:00:00Z", response: { status: "answered", answer_vi: "bịa", citations: [], latency_ms: 100 } },
  { id: "good_unv", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q4", created_at: "2026-01-01T00:00:00Z", response: { status: "answered", answer_vi: "100 thùng", citations: validCite, numeric_consistency_status: "unverified", latency_ms: 100 } },
  { id: "good_ref", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q5", created_at: "2026-01-01T00:00:00Z", response: { status: "insufficient_evidence", answer_vi: "Không đủ", citations: [], latency_ms: 100 } },
];
window.localStorage.setItem(key, JSON.stringify(legacyEntries));
const loaded = qaHistory.loadQaHistory("u1", "ws1");
assert.deepEqual(loaded.map((s) => s.id), ["good_unv", "good_ref"]);

// 7. saveQaSession refuses to store invalid_output.
const afterSave = qaHistory.saveQaSession({
  id: "new_inv", user_id: "u1", workspace_id: "ws1", workspace_name: "W", question: "Q6", created_at: "2026-01-02T00:00:00Z",
  response: { status: "invalid_output", answer_vi: "bịa", citations: [], latency_ms: 50 },
});
assert.deepEqual(afterSave, []);
assert.deepEqual(qaHistory.loadQaHistory("u1", "ws1").map((s) => s.id), ["good_unv", "good_ref"]);

// 8. Both chat panel and history page consume the canonical resolveQaDisplay helper.
const panelSrc = fs.readFileSync("apps/web/src/components/AiAssistantPanel.tsx", "utf8");
const pageSrc = fs.readFileSync("apps/web/src/app/qa/page.tsx", "utf8");
assert.ok(panelSrc.includes("resolveQaDisplay("));
assert.ok(pageSrc.includes("resolveQaDisplay("));

console.log("FRONTEND_QA_STATUS_TESTS_PASS (8/8 groups)");
