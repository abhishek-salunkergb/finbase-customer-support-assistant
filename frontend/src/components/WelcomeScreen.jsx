const SUGGESTED_QUESTIONS = [
  {
    category: "Personal Loans",
    question: "What is the minimum personal loan eligibility?",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M12 3V21M16.5 7.5C16.5 5.84 14.49 4.5 12 4.5C9.51 4.5 7.5 5.84 7.5 7.5C7.5 9.16 9.51 10.5 12 10.5C14.49 10.5 16.5 11.84 16.5 13.5C16.5 15.16 14.49 16.5 12 16.5C9.51 16.5 7.5 15.16 7.5 13.5"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      </svg>
    ),
  },
  {
    category: "UPI & Payments",
    question: "What are the UPI transaction limits?",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M7 10L12 5L17 10M17 14L12 19L7 14"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    ),
  },
  {
    category: "Fixed Deposits",
    question: "How much interest do senior citizens earn on fixed deposits?",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M4 18H20M6 15V11M10 15V8M14 15V10M18 15V6"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      </svg>
    ),
  },
  {
    category: "KYC & Security",
    question: "What documents are accepted for KYC?",
    icon: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M12 3L19 6V11.5C19 16.1 16.05 19.95 12 21C7.95 19.95 5 16.1 5 11.5V6L12 3Z"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        <path
          d="M9.5 12L11.2 13.7L14.8 10.1"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    ),
  },
];

export default function WelcomeScreen({ onSelectQuestion, disabled }) {
  return (
    <section className="welcome" aria-label="Welcome and suggested questions">
      <div className="welcome__hero">
        <div className="welcome__badge">
          <span className="welcome__badge-dot" aria-hidden="true" />
          <span>FinBase Policy Knowledge Base</span>
        </div>
        <h1 className="welcome__title">
          Your financial questions, answered with confidence.
        </h1>
        <p className="welcome__subtitle">
          Ask about FinBase Fixed Deposits, UPI &amp; refunds, Credit Cards, Savings
          Accounts, Personal Loans, or KYC compliance. Every answer is grounded in
          official policy documents with transparent citations and conflict checks.
        </p>
      </div>

      <div className="welcome__prompts">
        <p className="welcome__prompts-label">Popular questions</p>
        <div className="prompt-grid">
          {SUGGESTED_QUESTIONS.map((item) => (
            <button
              key={item.question}
              type="button"
              className="prompt-item"
              disabled={disabled}
              onClick={() => onSelectQuestion(item.question)}
            >
              <span className="prompt-item__icon">{item.icon}</span>
              <span className="prompt-item__content">
                <span className="prompt-item__category">{item.category}</span>
                <span className="prompt-item__question">{item.question}</span>
              </span>
              <svg
                className="prompt-item__arrow"
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M7 17L17 7M17 7H9M17 7V15"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
