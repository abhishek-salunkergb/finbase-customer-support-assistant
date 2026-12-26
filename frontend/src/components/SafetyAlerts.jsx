export default function SafetyAlerts({ warnings = [], conflicts = [] }) {
  if (!warnings.length && !conflicts.length) {
    return null;
  }

  return (
    <div className="safety-alerts">
      {warnings.length > 0 && (
        <div className="safety-box safety-box--warning" role="alert">
          <div className="safety-box__title">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M12 9V13M12 17H12.01M10.29 3.86L1.82 18A2 2 0 0 0 3.53 21H20.47A2 2 0 0 0 22.18 18L13.71 3.86A2 2 0 0 0 10.29 3.86Z"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>Policy &amp; Data Quality Warnings</span>
          </div>
          <ul className="safety-box__list">
            {warnings.map((warning, idx) => (
              <li key={`${idx}-${warning.slice(0, 24)}`}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      {conflicts.length > 0 && (
        <div className="safety-box safety-box--conflict" role="alert">
          <div className="safety-box__title">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.9" />
              <path
                d="M12 8V12.5M12 16H12.01"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
              />
            </svg>
            <span>Unresolved Policy Conflicts ({conflicts.length})</span>
          </div>
          <div className="conflict-list">
            {conflicts.map((conflict) => (
              <article key={conflict.conflict_id} className="conflict-item">
                <div className="conflict-item__header">
                  <span className="conflict-item__id">{conflict.conflict_id}</span>
                  <span className="conflict-item__meta">
                    {conflict.document_id}
                    {conflict.source_sections?.length
                      ? ` · Sec. ${conflict.source_sections.join(", ")}`
                      : ""}
                    {conflict.source_pages?.length
                      ? ` · p. ${conflict.source_pages.join(", ")}`
                      : ""}
                  </span>
                  <span className="conflict-item__status">
                    {conflict.resolution_status || "unresolved"}
                  </span>
                </div>
                <p className="conflict-item__desc">{conflict.conflict_description}</p>
                {conflict.conflicting_values?.length > 0 && (
                  <div className="conflict-item__values">
                    {conflict.conflicting_values.map((val, idx) => (
                      <span key={idx} className="conflict-value-pill">
                        {val}
                      </span>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
