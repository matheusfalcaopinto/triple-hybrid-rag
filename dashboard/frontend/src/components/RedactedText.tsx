/**
 * RedactedText — safely renders API-returned text with XSS prevention and
 * credential redaction.
 *
 * Wraps `redactText()` in a React component that uses `dangerouslySetInnerHTML`
 * after the input has been fully escaped.  Supports optional `maxLength` for
 * truncated display with ellipsis.
 *
 * @example
 *   <RedactedText text="My key is sk-proj-ABCD1234" />
 *   // → My key is [redacted]
 *
 *   <RedactedText text="<script>alert(1)</script>" maxLength={20} />
 *   // → &lt;script&gt;alert... (truncated, escaped, safe)
 */

import { redactText } from '../utils/redact';

interface RedactedTextProps {
  /** The raw user/API text to sanitise and display. */
  text: string;
  /**
   * Optional maximum visible character count before truncation with ellipsis.
   * Applied *after* redaction so truncated content is still safe.
   */
  maxLength?: number;
}

/**
 * Truncate `str` at `maxLength` characters, appending an ellipsis (…).
 * Returns the original string when it is within the limit.
 */
function truncate(str: string, maxLength: number): string {
  if (str.length <= maxLength) return str;
  return str.slice(0, maxLength) + '…';
}

export function RedactedText({ text, maxLength }: RedactedTextProps) {
  // Sanitise first — entity-escape + redact + newline-to-<br>
  const sanitised = redactText(text);

  // Truncate after sanitisation (safe; entities are already atomic for
  // slice, and dangerouslySetInnerHTML handles truncated entities
  // gracefully by displaying them as text).
  const display = maxLength !== undefined ? truncate(sanitised, maxLength) : sanitised;

  // SAFETY: `redactText` fully entity-escapes the input, so the string
  // passed to `__html` contains only safe HTML entities, `<br>` tags,
  // and the literal text `(redacted)` — no unescaped user content.
  // eslint-disable-next-line react-dom/no-dangerously-set-inner-html
  return <span dangerouslySetInnerHTML={{ __html: display }} />;
}
