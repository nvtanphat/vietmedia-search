"""Provider-independent multimodal QA contracts and Qwen3-VL-8B-Instruct adapter."""
from .contracts import (
    EvidenceItem,
    QAClaim,
    QAResponse,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
    validate_citations,
)
from .qwen_vl_adapter import AdapterVerificationError, DEFAULT_MODEL_ID, Qwen3VLAdapter, QwenVLConfig

__all__ = [
    "AdapterVerificationError",
    "DEFAULT_MODEL_ID",
    "EvidenceItem",
    "QAClaim",
    "QAResponse",
    "Qwen3VLAdapter",
    "QwenVLConfig",
    "build_grounded_qa_prompt",
    "parse_structured_qa_output",
    "validate_citations",
]
