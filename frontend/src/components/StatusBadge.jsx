const STATUS_CONFIG = {
  answered: {
    label: "Grounded Answer",
    className: "answer-status--answered",
  },
  partially_answered: {
    label: "Partially Answered",
    className: "answer-status--partial",
  },
  insufficient_evidence: {
    label: "Insufficient Evidence",
    className: "answer-status--insufficient",
  },
  policy_conflict: {
    label: "Policy Conflict Detected",
    className: "answer-status--conflict",
  },
  uncertain_information: {
    label: "Uncertain Financial Value",
    className: "answer-status--uncertain",
  },
  streaming: {
    label: "Writing answer...",
    className: "answer-status--streaming",
  },
};

export default function StatusBadge({ status }) {
  const cfg = STATUS_CONFIG[status] || {
    label: status || "Unknown Status",
    className: "answer-status--insufficient",
  };

  return (
    <span className={`answer-status ${cfg.className}`}>
      <span className="answer-status__dot" aria-hidden="true" />
      {cfg.label}
    </span>
  );
}
