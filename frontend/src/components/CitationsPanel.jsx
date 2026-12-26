import { useState } from "react";

function groupCitationsByDocument(citations) {
  const groups = [];
  const byDocCode = new Map();

  citations.forEach((cit, idx) => {
    const number = cit.citation_number ?? idx + 1;
    const key = cit.document_code || cit.document_name;
    let group = byDocCode.get(key);
    if (!group) {
      group = {
        documentCode: cit.document_code,
        documentName: cit.document_name,
        effectiveDate: cit.effective_date,
        passages: [],
      };
      byDocCode.set(key, group);
      groups.push(group);
    }
    group.passages.push({ ...cit, displayNumber: number });
  });

  return groups;
}

export default function CitationsPanel({ citations = [] }) {
  const [expandedIds, setExpandedIds] = useState({});

  if (!citations.length) {
    return null;
  }

  const groups = groupCitationsByDocument(citations);
  const allExpanded = citations.every((cit) => Boolean(expandedIds[cit.clause_id]));

  function toggleAllExcerpts() {
    if (allExpanded) {
      setExpandedIds({});
      return;
    }
    const next = {};
    for (const cit of citations) {
      next[cit.clause_id] = true;
    }
    setExpandedIds(next);
  }

  function toggleExcerpt(clauseId) {
    setExpandedIds((prev) => ({ ...prev, [clauseId]: !prev[clauseId] }));
  }

  return (
    <section className="sources-section" aria-label="Sources">
      <div className="sources-section__header">
        <div className="sources-section__title">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M6 4H15L19 8V20H6V4Z"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinejoin="round"
            />
            <path
              d="M9.5 12H15.5M9.5 16H13.5"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
          <span>Sources ({citations.length})</span>
        </div>

        <button
          type="button"
          className="sources-section__toggle"
          aria-expanded={allExpanded}
          onClick={toggleAllExcerpts}
        >
          {allExpanded ? "Collapse excerpts" : "Expand excerpts"}
        </button>
      </div>

      <div className="sources-groups">
        {groups.map((group) => (
          <div key={group.documentCode || group.documentName} className="source-group">
            <div className="source-group__header">
              <div className="source-group__title-row">
                <strong className="source-group__doc">{group.documentName}</strong>
                <span className="source-row__code">{group.documentCode}</span>
              </div>
              {group.effectiveDate && (
                <span className="source-group__date">Effective {group.effectiveDate}</span>
              )}
            </div>

            <div className="source-group__passages">
              {group.passages.map((cit) => {
                const isOpen = Boolean(expandedIds[cit.clause_id]);
                return (
                  <article key={cit.clause_id} className="source-passage">
                    <div className="source-passage__top">
                      <div className="source-passage__main">
                        <span className="source-row__index">[{cit.displayNumber}]</span>
                        <span className="source-passage__loc">
                          Section {cit.section_number}
                          {cit.section_title ? `: ${cit.section_title}` : ""}
                          {" · "}Page {cit.page_number}
                        </span>
                        {cit.is_uncertain && (
                          <span className="source-row__uncertain">Uncertain Source</span>
                        )}
                      </div>

                      <div className="source-passage__actions">
                        <span className="source-row__clause">{cit.clause_id}</span>
                        <button
                          type="button"
                          className="source-passage__btn"
                          aria-expanded={isOpen}
                          onClick={() => toggleExcerpt(cit.clause_id)}
                        >
                          {isOpen ? "Hide excerpt" : "View excerpt"}
                        </button>
                      </div>
                    </div>

                    {isOpen && (
                      <blockquote className="source-row__excerpt">{cit.excerpt}</blockquote>
                    )}
                  </article>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
