"""Provider-independent multimodal QA contracts, canonical adapter, and RAG pipelines."""
from .contracts import (
    VALID_QA_MODES,
    EvidenceItem,
    QAClaim,
    QAResponse,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
    validate_citations,
    wrap_direct_answer_as_grounded_response,
)
from .pipeline import run_qa_c0, run_qa_c1, run_qa_s
from .preprocessing import (
    allocate_dynamic_image_sizes,
    preprocess_qa_images,
    resize_image_max_side,
    resize_images_dynamic,
)
from .qwen_vl_adapter import AdapterVerificationError, DEFAULT_MODEL_ID, Qwen3VLAdapter

__all__ = [
    "AdapterVerificationError",
    "DEFAULT_MODEL_ID",
    "VALID_QA_MODES",
    "EvidenceItem",
    "QAClaim",
    "QAResponse",
    "Qwen3VLAdapter",
    "allocate_dynamic_image_sizes",
    "build_grounded_qa_prompt",
    "parse_structured_qa_output",
    "preprocess_qa_images",
    "resize_image_max_side",
    "resize_images_dynamic",
    "run_qa_c0",
    "run_qa_c1",
    "run_qa_s",
    "validate_citations",
    "wrap_direct_answer_as_grounded_response",
]
