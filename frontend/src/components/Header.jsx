export default function Header({ backendStatus, hasMessages, onResetChat }) {
  const statusClass = backendStatus.checking
    ? "status-pill--checking"
    : backendStatus.online
      ? "status-pill--online"
      : "status-pill--offline";

  const statusText = backendStatus.checking
    ? "Connecting..."
    : backendStatus.online
      ? "Assistant Online"
      : "Assistant Offline";

  return (
    <header className="app-header">
      <div className="app-header__inner">
        <div className="brand">
          <div className="brand__mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path
                d="M4 7.5L12 3L20 7.5V16.5L12 21L4 16.5V7.5Z"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <path
                d="M9 12H15M9 9.5H13.5M12 9.5V16"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="brand__text">
            <div className="brand__title-row">
              <span className="brand__name">FinBase</span>
              <span className="brand__divider" aria-hidden="true">
                /
              </span>
              <span className="brand__product">Customer Support</span>
            </div>
          </div>
        </div>

        <div className="app-header__actions">
          {hasMessages && (
            <button
              type="button"
              className="btn-reset"
              onClick={onResetChat}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 5V19M5 12H19"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              </svg>
              <span>New chat</span>
            </button>
          )}

          <div
            className={`status-pill ${statusClass}`}
            title={
              backendStatus.online && backendStatus.geminiStatus === "not_configured"
                ? "Backend reachable; configure GOOGLE_API_KEY or GEMINI_API_KEY on the server for live replies."
                : undefined
            }
          >
            <span className="status-pill__dot" aria-hidden="true" />
            <span>{statusText}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
