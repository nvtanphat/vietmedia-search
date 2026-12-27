"""Video/image/audio perception, shot/region segmentation, OCR, ASR, and CLAP adapters."""

from .audio_asr import ASRChunk, UnifiedASRAdapter, compute_wer_cer, extract_audio_wav_16k
from .audio_clap import (
    CLAP_EMBEDDING_DIM,
    CLAP_MODEL_ID,
    CLAP_SAMPLE_RATE,
    AudioWindow,
    ClapAudioEncoder,
    slice_audio_windows,
    translate_acoustic_query_vi_to_en,
)
from .media import (
    VideoSegment,
    compute_frame_deltas,
    detect_audio_stream,
    detect_shot_boundaries,
    probe_media_metadata,
    select_adaptive_keyframes,
)
from .ocr_asr import (
    VietnameseASRAdapter,
    VietnameseOCRAdapter,
    compute_ocr_cache_fingerprint,
    format_ocr_context,
)
from .regions import ImageRegionCrop, clamp_normalized_bbox, crop_normalized_bbox, generate_multiscale_regions
from .video_moments import (
    KeyframeSample,
    TemporalCoverage,
    VideoHierarchy,
    build_video_hierarchy,
    compute_temporal_coverage,
    decode_video_frames_with_coverage,
    decode_video_frames_with_pts,
    iter_selected_keyframes,
    iter_video_chunks_with_pts,
    plan_video_hierarchy,
)

__all__ = [
    "CLAP_EMBEDDING_DIM",
    "CLAP_MODEL_ID",
    "CLAP_SAMPLE_RATE",
    "ASRChunk",
    "AudioWindow",
    "ClapAudioEncoder",
    "ImageRegionCrop",
    "KeyframeSample",
    "TemporalCoverage",
    "UnifiedASRAdapter",
    "VideoHierarchy",
    "VideoSegment",
    "VietnameseASRAdapter",
    "VietnameseOCRAdapter",
    "build_video_hierarchy",
    "clamp_normalized_bbox",
    "compute_frame_deltas",
    "compute_ocr_cache_fingerprint",
    "compute_temporal_coverage",
    "compute_wer_cer",
    "crop_normalized_bbox",
    "decode_video_frames_with_coverage",
    "decode_video_frames_with_pts",
    "detect_audio_stream",
    "detect_shot_boundaries",
    "extract_audio_wav_16k",
    "format_ocr_context",
    "generate_multiscale_regions",
    "iter_selected_keyframes",
    "iter_video_chunks_with_pts",
    "plan_video_hierarchy",
    "probe_media_metadata",
    "select_adaptive_keyframes",
    "slice_audio_windows",
    "translate_acoustic_query_vi_to_en",
]
