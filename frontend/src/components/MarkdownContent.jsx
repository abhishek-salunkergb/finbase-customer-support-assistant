function renderInline(text, keyPrefix) {
  const parts = [];
  const tokenRegex =
    /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*|(?:^|\s)_[^_\n]+_(?=\s|[.,;:!?)]|$)|\[\d{1,2}\])/g;
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = tokenRegex.exec(text)) !== null) {
    let matchStart = match.index;
    let token = match[0];

    if (token.startsWith(" ") && token.slice(1).startsWith("_")) {
      parts.push(text.slice(lastIndex, matchStart + 1));
      token = token.slice(1);
      matchStart += 1;
    } else if (matchStart > lastIndex) {
      parts.push(text.slice(lastIndex, matchStart));
    }

    if (token.startsWith("***") && token.endsWith("***")) {
      parts.push(
        <strong key={`${keyPrefix}-bi-${idx}`}>
          <em>{token.slice(3, -3)}</em>
        </strong>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(<strong key={`${keyPrefix}-b-${idx}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code key={`${keyPrefix}-c-${idx}`} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (/^\[\d{1,2}\]$/.test(token)) {
      parts.push(
        <sup key={`${keyPrefix}-cite-${idx}`} className="inline-cite">
          {token}
        </sup>
      );
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      parts.push(<em key={`${keyPrefix}-i-${idx}`}>{token.slice(1, -1)}</em>);
    }

    lastIndex = tokenRegex.lastIndex;
    idx += 1;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function parseTableBlock(lines) {
  if (lines.length < 2) {
    return null;
  }
  const splitRow = (row) =>
    row
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());

  const headers = splitRow(lines[0]);
  const separator = splitRow(lines[1]);
  const isSeparator =
    separator.length === headers.length &&
    separator.every((cell) => /^:?-{2,}:?$/.test(cell));

  if (!headers.length || !isSeparator) {
    return null;
  }

  const rows = lines.slice(2).map(splitRow);
  return { headers, rows };
}

function isBulletLine(rawLine) {
  return /^\s*[-*•]\s+/.test(rawLine);
}

function isOrderedLine(rawLine) {
  return /^\s*\d+[.)]\s+/.test(rawLine);
}

export default function MarkdownContent({ content = "" }) {
  const lines = String(content).replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    if (/^#{1,4}\s+/.test(trimmed)) {
      const level = trimmed.match(/^(#{1,4})/)[1].length;
      const text = trimmed.replace(/^#{1,4}\s+/, "");
      const HeadingTag = level <= 2 ? "h3" : "h4";
      blocks.push(
        <HeadingTag key={`h-${i}`} className="md-heading">
          {renderInline(text, `h-${i}`)}
        </HeadingTag>
      );
      i += 1;
      continue;
    }

    if (/^[-*_]{3,}$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${i}`} className="md-hr" />);
      i += 1;
      continue;
    }

    if (/^>\s?/.test(trimmed)) {
      const quoteLines = [];
      const startIdx = i;
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      blocks.push(
        <blockquote key={`q-${startIdx}`} className="md-quote">
          {renderInline(quoteLines.join(" "), `q-${startIdx}`)}
        </blockquote>
      );
      continue;
    }

    if (trimmed.startsWith("|")) {
      const tableLines = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i]);
        i += 1;
      }
      const parsedTable = parseTableBlock(tableLines);
      if (parsedTable) {
        blocks.push(
          <div key={`tbl-${i}`} className="md-table-wrap">
            <table className="md-table">
              <thead>
                <tr>
                  {parsedTable.headers.map((header, hIdx) => (
                    <th key={hIdx}>{renderInline(header, `th-${i}-${hIdx}`)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {parsedTable.rows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {parsedTable.headers.map((_, cIdx) => (
                      <td key={cIdx}>{renderInline(row[cIdx] || "", `td-${i}-${rIdx}-${cIdx}`)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
        continue;
      }
    }

    if (isBulletLine(rawLine)) {
      const items = [];
      const startIdx = i;
      while (i < lines.length) {
        if (isBulletLine(lines[i])) {
          const match = lines[i].match(/^(\s*)[-*•]\s+(.*)$/);
          const indent = match ? match[1].length >= 2 : false;
          const text = match ? match[2].trim() : lines[i].trim();
          items.push({ text, indent });
          i += 1;
        } else if (
          items.length > 0 &&
          lines[i].trim() &&
          !isOrderedLine(lines[i]) &&
          !/^#{1,4}\s+/.test(lines[i].trim()) &&
          !/^[-*_]{3,}$/.test(lines[i].trim()) &&
          !/^>\s?/.test(lines[i].trim()) &&
          !lines[i].trim().startsWith("|")
        ) {
          items[items.length - 1].text = `${items[items.length - 1].text} ${lines[i].trim()}`;
          i += 1;
        } else {
          break;
        }
      }
      blocks.push(
        <ul key={`ul-${startIdx}`} className="md-list">
          {items.map((item, idx) => (
            <li key={idx} className={item.indent ? "md-list__nested" : undefined}>
              {renderInline(item.text, `ul-${startIdx}-${idx}`)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    if (isOrderedLine(rawLine)) {
      const items = [];
      const startIdx = i;
      while (i < lines.length) {
        if (isOrderedLine(lines[i])) {
          const match = lines[i].match(/^(\s*)\d+[.)]\s+(.*)$/);
          const indent = match ? match[1].length >= 2 : false;
          const text = match ? match[2].trim() : lines[i].trim();
          items.push({ text, indent });
          i += 1;
        } else if (
          items.length > 0 &&
          lines[i].trim() &&
          !isBulletLine(lines[i]) &&
          !/^#{1,4}\s+/.test(lines[i].trim()) &&
          !/^[-*_]{3,}$/.test(lines[i].trim()) &&
          !/^>\s?/.test(lines[i].trim()) &&
          !lines[i].trim().startsWith("|")
        ) {
          items[items.length - 1].text = `${items[items.length - 1].text} ${lines[i].trim()}`;
          i += 1;
        } else {
          break;
        }
      }
      blocks.push(
        <ol key={`ol-${startIdx}`} className="md-list md-list--ordered">
          {items.map((item, idx) => (
            <li key={idx} className={item.indent ? "md-list__nested" : undefined}>
              {renderInline(item.text, `ol-${startIdx}-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    const paraLines = [];
    const startIdx = i;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^#{1,4}\s+/.test(lines[i].trim()) &&
      !/^[-*_]{3,}$/.test(lines[i].trim()) &&
      !/^>\s?/.test(lines[i].trim()) &&
      !isBulletLine(lines[i]) &&
      !isOrderedLine(lines[i]) &&
      !lines[i].trim().startsWith("|")
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push(
      <p key={`p-${startIdx}`} className="md-paragraph">
        {renderInline(paraLines.join(" "), `p-${startIdx}`)}
      </p>
    );
  }

  return <div className="md-content">{blocks}</div>;
}
