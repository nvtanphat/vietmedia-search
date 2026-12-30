import type { QAResponse } from "./types";

export interface QaDisplayState {
  isAnswer: boolean;
  badgeLabel: string | null;
  bodyText: string;
  warningText: string | null;
  saveToHistory: boolean;
}

export const UNVERIFIED_NUMERIC_NOTICE = "Số liệu chưa được xác minh đầy đủ.";

const INVALID_OUTPUT_STATE: QaDisplayState = {
  isAnswer: false,
  badgeLabel: "Đầu ra không hợp lệ",
  bodyText: "Không thể xác minh đầu ra từ mô hình nên câu trả lời này không được hiển thị.",
  warningText: null,
  saveToHistory: false,
};

const INSUFFICIENT_STATE: QaDisplayState = {
  isAnswer: false,
  badgeLabel: "Không đủ bằng chứng",
  bodyText: "Không đủ bằng chứng đáng tin cậy để trả lời câu hỏi này.",
  warningText: null,
  saveToHistory: true,
};

const REFUSED_STATE: QaDisplayState = {
  isAnswer: false,
  badgeLabel: "Đã từ chối",
  bodyText: "Hệ thống đã từ chối trả lời do không đủ căn cứ an toàn.",
  warningText: null,
  saveToHistory: true,
};

const ERROR_STATE: QaDisplayState = {
  isAnswer: false,
  badgeLabel: "Lỗi xử lý",
  bodyText: "Đã xảy ra lỗi khi tạo câu trả lời. Vui lòng thử lại.",
  warningText: null,
  saveToHistory: false,
};

/**
 * Single canonical presentation contract for QA response statuses across chat and history.
 * Only status="answered" with >= 1 citation and non-empty text may render as an answer.
 */
export function resolveQaDisplay(response: Pick<QAResponse, "status" | "answer_vi" | "citations" | "numeric_consistency_status">): QaDisplayState {
  if (response.status === "answered") {
    const text = (response.answer_vi ?? "").trim();
    const hasCitations = Array.isArray(response.citations) && response.citations.length > 0;
    if (!text || !hasCitations) {
      return INVALID_OUTPUT_STATE;
    }
    const warningText =
      response.numeric_consistency_status === "unverified" ? UNVERIFIED_NUMERIC_NOTICE : null;
    return {
      isAnswer: true,
      badgeLabel: null,
      bodyText: text,
      warningText,
      saveToHistory: true,
    };
  }
  if (response.status === "insufficient_evidence") {
    return INSUFFICIENT_STATE;
  }
  if (response.status === "refused") {
    return REFUSED_STATE;
  }
  if (response.status === "invalid_output") {
    return INVALID_OUTPUT_STATE;
  }
  return ERROR_STATE;
}

export function isHistoryEligible(response: Pick<QAResponse, "status" | "answer_vi" | "citations" | "numeric_consistency_status">): boolean {
  return resolveQaDisplay(response).saveToHistory;
}
