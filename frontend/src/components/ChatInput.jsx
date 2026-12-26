import { useEffect, useRef, useState } from "react";

export default function ChatInput({ onSubmit, isLoading }) {
  const [text, setText] = useState("");
  const [validationError, setValidationError] = useState("");
  const textareaRef = useRef(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) {
      return;
    }
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
    el.style.overflowY = el.scrollHeight > 160 ? "auto" : "hidden";
  }, [text]);

  function submitCurrent() {
    const trimmed = text.trim();
    if (!trimmed) {
      setValidationError("Please enter a FinBase question before sending.");
      return;
    }
    setValidationError("");
    setText("");
    onSubmit(trimmed);
  }

  function handleFormSubmit(event) {
    event.preventDefault();
    if (!isLoading) {
      submitCurrent();
    }
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!isLoading) {
        submitCurrent();
      }
    }
  }

  function handleChange(event) {
    setText(event.target.value);
    if (validationError && event.target.value.trim()) {
      setValidationError("");
    }
  }

  return (
    <form className="composer" onSubmit={handleFormSubmit} noValidate>
      {validationError && (
        <p className="composer__error" role="alert">
          {validationError}
        </p>
      )}
      <div className={`composer__box ${isLoading ? "composer__box--loading" : ""}`}>
        <label htmlFor="chat-question-input" className="sr-only">
          Ask a FinBase customer support question
        </label>
        <textarea
          ref={textareaRef}
          id="chat-question-input"
          className="composer__input"
          rows={1}
          placeholder="Ask a FinBase policy question..."
          value={text}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          disabled={isLoading}
          maxLength={1000}
        />
        <button
          type="submit"
          className="composer__send"
          disabled={isLoading}
          aria-label={isLoading ? "Sending question" : "Send question"}
        >
          {isLoading ? (
            <span className="composer__send-spinner" aria-hidden="true" />
          ) : (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M5 12H19M13 6L19 12L13 18"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          )}
          <span>{isLoading ? "Sending" : "Send"}</span>
        </button>
      </div>
      <p className="composer__hint">
        Enter to send · Shift+Enter for new line · Answers grounded in verified FinBase policy documents
      </p>
    </form>
  );
}
