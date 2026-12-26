import CitationsPanel from "./CitationsPanel";
import MarkdownContent from "./MarkdownContent";
import SafetyAlerts from "./SafetyAlerts";
import StatusBadge from "./StatusBadge";

function formatTime(isoString) {
  try {
    return new Date(isoString).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export default function ChatMessage({
  message,
  onRetry,
  onSelectSuggestion,
  isLoading,
}) {
  if (message.role === "user") {
    return (
      <div className="message-row message-row--user">
        <div className="message-user">
          <p className="message-user__text">{message.text}</p>
          {message.createdAt && (
            <span className="message-user__time">{formatTime(message.createdAt)}</span>
          )}
        </div>
      </div>
    );
  }

  if (message.error) {
    return (
      <div className="message-row message-row--assistant">
        <article className="message-error" role="alert">
          <div className="assistant-header">
            <span className="error-label">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.9" />
                <path
                  d="M15 9L9 15M9 9L15 15"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                />
              </svg>
              <span>Unable to complete request</span>
            </span>
            <span className="error-code-tag">{message.errorCode || "API_ERROR"}</span>
          </div>
          <p className="error-message">{message.error}</p>
          <div className="error-actions">
            <button
              type="button"
              className="btn-retry"
              onClick={() => onRetry(message.question)}
            >
              Retry question
            </button>
          </div>
        </article>
      </div>
    );
  }

  if (message.streaming) {
    return (
      <div className="message-row message-row--assistant">
        <div className="assistant-turn">
          <article className="message-assistant">
            <div className="assistant-header">
              <div className="assistant-header__left">
                <span className="assistant-avatar" aria-hidden="true">
                  FB
                </span>
                <span className="assistant-name">FinBase Assistant</span>
                <StatusBadge status="streaming" />
              </div>
            </div>

            <div className="answer-body">
              <MarkdownContent content={message.answer} />
              <span className="streaming-cursor" aria-hidden="true" />
            </div>
          </article>
        </div>
      </div>
    );
  }

  const data = message.payload;
  const followUps = data.follow_up_suggestions || [];

  return (
    <div className="message-row message-row--assistant">
      <div className="assistant-turn">
        <article className="message-assistant">
          <div className="assistant-header">
            <div className="assistant-header__left">
              <span className="assistant-avatar" aria-hidden="true">
                FB
              </span>
              <span className="assistant-name">FinBase Assistant</span>
              <StatusBadge status={data.status} />
            </div>
            <span className="assistant-meta">
              {data.model}
              {message.createdAt ? ` · ${formatTime(message.createdAt)}` : ""}
            </span>
          </div>

          <div className="answer-body">
            <MarkdownContent content={data.answer} />
          </div>

          <SafetyAlerts warnings={data.warnings} conflicts={data.conflicts} />
          <CitationsPanel citations={data.citations} />
        </article>

        {followUps.length > 0 && (
          <div className="followup-section" aria-label="Suggested follow-up questions">
            <p className="followup-section__label">Follow-up questions</p>
            <div className="followup-list">
              {followUps.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  className="followup-chip"
                  disabled={isLoading}
                  onClick={() => onSelectSuggestion(suggestion)}
                >
                  <span className="followup-chip__text">{suggestion}</span>
                  <svg
                    className="followup-chip__icon"
                    width="14"
                    height="14"
                    viewBox="0 0 24 24"
                    fill="none"
                    aria-hidden="true"
                  >
                    <path
                      d="M7 17L17 7M17 7H9M17 7V15"
                      stroke="currentColor"
                      strokeWidth="1.9"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
