const RAW_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.DEV ? "http://localhost:8000" : "")
).trim();
export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");

function assertApiBaseUrl() {
  if (!API_BASE_URL) {
    throw new FinBaseApiError(
      "Backend API URL is not configured. Set VITE_API_BASE_URL in your deployment environment.",
      { errorCode: "FRONTEND_CONFIG_ERROR" }
    );
  }
}

export class FinBaseApiError extends Error {
  constructor(message, { statusCode = null, errorCode = null, details = null } = {}) {
    super(message);
    this.name = "FinBaseApiError";
    this.statusCode = statusCode;
    this.errorCode = errorCode;
    this.details = details;
  }
}

export async function checkBackendHealth() {
    if (!API_BASE_URL) {
      return {
        online: false,
        openaiStatus: "offline",
        openaiDetail: "VITE_API_BASE_URL is not configured.",
      };
    }
    try {
      const response = await fetch(`${API_BASE_URL}/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        return { online: false, detail: `HTTP ${response.status}` };
      }
      const data = await response.json();
      const openaiCheck = data?.checks?.openai;
      return {
        online: data?.status === "ok",
        openaiStatus: openaiCheck?.status || "unknown",
        openaiDetail: openaiCheck?.detail || "",
      };
    } catch {
      return { online: false, openaiStatus: "offline", openaiDetail: "" };
    }
}

export async function sendChatQuestion(question, topK = 5, conversationContext = []) {
  assertApiBaseUrl();
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({
        question,
        top_k: topK,
        conversation_context: conversationContext,
      }),
    });
  } catch {
    throw new FinBaseApiError(
      `Unable to connect to the FinBase backend at ${API_BASE_URL}. Please ensure the API server is running.`,
      { errorCode: "NETWORK_ERROR" }
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const message =
      payload?.message ||
      payload?.detail ||
      `Backend returned an error (HTTP ${response.status}).`;
    throw new FinBaseApiError(message, {
      statusCode: response.status,
      errorCode: payload?.error_code || `HTTP_${response.status}`,
      details: payload?.details || null,
    });
  }

  return payload;
}

export async function streamChatQuestion(
  question,
  { topK = 5, conversationContext = [], onToken, onDone, signal } = {}
) {
  assertApiBaseUrl();
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify({
        question,
        top_k: topK,
        conversation_context: conversationContext,
      }),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      throw err;
    }
    throw new FinBaseApiError(
      `Unable to connect to the FinBase backend at ${API_BASE_URL}. Please ensure the API server is running.`,
      { errorCode: "NETWORK_ERROR" }
    );
  }

  if (!response.ok) {
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    const message =
      payload?.message ||
      payload?.detail ||
      `Backend returned an error (HTTP ${response.status}).`;
    throw new FinBaseApiError(message, {
      statusCode: response.status,
      errorCode: payload?.error_code || `HTTP_${response.status}`,
      details: payload?.details || null,
    });
  }

  if (!response.body) {
    throw new FinBaseApiError("Streaming response body is unavailable.", {
      errorCode: "STREAM_UNSUPPORTED",
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let doneReceived = false;

  const processEventBlock = (rawBlock) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (!dataLines.length) {
      return;
    }

    const parsed = JSON.parse(dataLines.join("\n"));
    if (eventName === "token" && parsed.delta) {
      onToken?.(parsed.delta);
    } else if (eventName === "done") {
      doneReceived = true;
      onDone?.(parsed);
    } else if (eventName === "error") {
      throw new FinBaseApiError(
        parsed.message || "Unable to generate a response at this time.",
        { errorCode: parsed.error_code || "EXTERNAL_SERVICE_ERROR" }
      );
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: !done });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || "";
        for (const block of parts) {
          if (block.trim()) {
            processEventBlock(block);
          }
        }
      }
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          processEventBlock(buffer);
        }
        break;
      }
    }
  } catch (err) {
    if (err instanceof FinBaseApiError || err?.name === "AbortError") {
      throw err;
    }
    throw new FinBaseApiError(
      "The response stream was interrupted. Please retry your question.",
      { errorCode: "STREAM_INTERRUPTED" }
    );
  }

  if (!doneReceived) {
    throw new FinBaseApiError(
      "The response stream ended unexpectedly before completion. Please retry.",
      { errorCode: "STREAM_INTERRUPTED" }
    );
  }
}
