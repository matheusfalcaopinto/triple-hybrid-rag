/**
 * RedactedText utilities — XSS-safe text rendering with API key redaction.
 *
 * Order of operations (important for safety):
 *   1. Entity-escape HTML (< > & " ') so no injection is possible.
 *   2. Redact known credential patterns (sk-*, jina_*, Bearer tokens).
 *   3. If the result is entirely redacted, return a single '(redacted)'.
 *   4. Preserve newlines as <br> (after escaping, so < → &lt; before line break insertion).
 */

// Minimum length after the prefix to consider a match a real key (avoids
// false positives on short strings like "sk-id" or "bearer x").
const MIN_SK_LENGTH = 10;
const MIN_JINA_LENGTH = 4;
const MIN_BEARER_LENGTH = 8;

const API_KEY_PATTERNS: readonly RegExp[] = [
  // OpenAI-style: sk-<alphanumeric+dashes+underscores>
  new RegExp(`\\b(sk-[A-Za-z0-9_-]{${MIN_SK_LENGTH},})\\b`, 'g'),
  // Jina-style: jina_<alphanumeric+dashes+underscores>
  new RegExp(`\\b(jina_[A-Za-z0-9_-]{${MIN_JINA_LENGTH},})\\b`, 'g'),
  // Bearer tokens: case-insensitive Bearer + alphanumeric/extended chars
  new RegExp(`\\b([Bb]earer\\s+[A-Za-z0-9_.-]{${MIN_BEARER_LENGTH},})\\b`, 'g'),
];

const REDACTED_PLACEHOLDER = '[redacted]';

/**
 * Returns true when `text` contains nothing but placeholders and whitespace.
 */
function isFullyRedacted(text: string): boolean {
  const trimmed = text.trim();
  if (trimmed === '') return true;
  // Match one or more `[redacted]` tokens separated by whitespace.
  return /^(\[redacted\]\s*)+$/.test(trimmed);
}

/**
 * Escape HTML special characters in `text`.
 *
 * Order: & first so later replacements don't double-escape.
 */
function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Redact known credential patterns in `text`.
 *
 * Operates on already-escaped text so that escape sequences themselves
 * don't accidentally match credential patterns.
 */
function redactCredentials(text: string): string {
  let result = text;
  for (const pattern of API_KEY_PATTERNS) {
    result = result.replace(pattern, REDACTED_PLACEHOLDER);
  }
  return result;
}

/**
 * Convert newlines to `<br>` for HTML rendering.
 *
 * Called *after* escaping so `<` in the original text is already `&lt;`
 * and won't be confused with an HTML tag.
 */
function newlinesToBr(text: string): string {
  return text.replace(/\n/g, '<br>');
}

/**
 * Sanitise `text` for safe HTML rendering:
 *   - HTML-entity-escapes `<`, `>`, `&`, `"`, `'`
 *   - Redacts API keys (`sk-…`, `jina_…`, `Bearer …`)
 *   - Preserves newlines as `<br>`
 *   - Returns `'(redacted)'` when the entire string is redacted
 *
 * @example
 *   redactText('Key: sk-test-secret-123') // 'Key: [redacted]'
 *   redactText('<script>alert(1)</script>') // '&lt;script&gt;alert(1)&lt;/script&gt;'
 */
export function redactText(text: string): string {
  // Step 1: entity-escape (prevents XSS)
  let result = escapeHtml(text);

  // Step 2: redact credentials (safe after escaping; credential chars are
  // never <>&"', so escaping doesn't interfere with pattern matching)
  result = redactCredentials(result);

  // Step 3: fully-redacted short-circuit
  if (isFullyRedacted(result)) {
    return '(redacted)';
  }

  // Step 4: preserve newlines (after escaping so < → &lt; before <br>)
  result = newlinesToBr(result);

  return result;
}
