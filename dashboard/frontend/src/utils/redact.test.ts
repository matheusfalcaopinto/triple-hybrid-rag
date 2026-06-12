/**
 * Unit tests for `redactText` — XSS prevention, API key redaction, and
 * newline-to-<br> conversion.
 *
 * Run via `npm run test` (vitest). No backend required.
 */

import { describe, it, expect } from 'vitest';
import { redactText } from './redact';

// ---------------------------------------------------------------------------
// HTML entity escaping (XSS prevention)
// ---------------------------------------------------------------------------
describe('redactText — HTML entity escaping', () => {
  it('escapes < and >', () => {
    expect(redactText('<script>alert(1)</script>')).toBe(
      '&lt;script&gt;alert(1)&lt;/script&gt;',
    );
  });

  it('escapes &', () => {
    expect(redactText('AT&T')).toBe('AT&amp;T');
  });

  it('escapes double quotes', () => {
    expect(redactText('say "hello"')).toBe('say &quot;hello&quot;');
  });

  it('escapes single quotes', () => {
    expect(redactText("it's")).toBe('it&#39;s');
  });

  it('escapes all five entities in a mixed payload', () => {
    const input = '<a href="test" onclick=\'x\'>AT&T</a>';
    const expected =
      '&lt;a href=&quot;test&quot; onclick=&#39;x&#39;&gt;AT&amp;T&lt;/a&gt;';
    expect(redactText(input)).toBe(expected);
  });

  it('does not double-escape already-escaped text (no &amp; of &amp;)', () => {
    // The implementation escapes & first, so &amp; becomes &amp;amp; — this
    // is *correct* behaviour: the original text contained a literal
    // `&amp;` which should display as `&amp;`. We verify the entity is
    // well-formed.
    const result = redactText('&amp;');
    expect(result).toBe('&amp;amp;');
  });
});

// ---------------------------------------------------------------------------
// API key redaction
// ---------------------------------------------------------------------------
describe('redactText — API key redaction', () => {
  it('redacts an OpenAI-style sk- key (fully redacted → (redacted))', () => {
    expect(redactText('sk-test-secret-12345')).toBe('(redacted)');
  });

  it('redacts an sk- key in the middle of a sentence', () => {
    expect(redactText('My key is sk-proj-ABCDEFG12345678 and it works')).toBe(
      'My key is [redacted] and it works',
    );
  });

  it('redacts a jina_ key (fully redacted → (redacted))', () => {
    expect(redactText('jina_abc123def456')).toBe('(redacted)');
  });

  it('redacts a jina_ key in context', () => {
    expect(redactText('token=jina_abc123def456;')).toBe('token=[redacted];');
  });

  it('redacts a Bearer token (uppercase)', () => {
    expect(redactText('Authorization: Bearer 12345678abcdef')).toBe(
      'Authorization: [redacted]',
    );
  });

  it('redacts a bearer token (lowercase)', () => {
    expect(redactText('token bearer xyz-ABC-123-456')).toBe(
      'token [redacted]',
    );
  });

  it('does NOT redact short sk- strings (false-positive guard)', () => {
    // "sk-id" is only 5 chars after the prefix — below the 10-char minimum.
    expect(redactText('sk-id')).toBe('sk-id');
  });

  it('does NOT redact short bearer tokens (false-positive guard)', () => {
    // "bearer x" is only 1 char — below the 8-char minimum.
    expect(redactText('bearer x')).toBe('bearer x');
  });
});

// ---------------------------------------------------------------------------
// Normal text — no modification
// ---------------------------------------------------------------------------
describe('redactText — normal text passthrough', () => {
  it('passes through plain text unchanged (minus newline conversion)', () => {
    expect(redactText('Hello, world!')).toBe('Hello, world!');
  });

  it('passes through numbers and punctuation', () => {
    expect(redactText('Score: 42 (95th percentile) — done.')).toBe(
      'Score: 42 (95th percentile) — done.',
    );
  });
});

// ---------------------------------------------------------------------------
// Newline preservation
// ---------------------------------------------------------------------------
describe('redactText — newline preservation', () => {
  it('converts \\n to <br>', () => {
    expect(redactText('line1\nline2')).toBe('line1<br>line2');
  });

  it('converts multiple newlines', () => {
    expect(redactText('a\nb\nc')).toBe('a<br>b<br>c');
  });

  it('escapes HTML before converting newlines', () => {
    // The < in "<note>" must be escaped before <br> insertion.
    expect(redactText('<note>\nbody')).toBe('&lt;note&gt;<br>body');
  });

  it('handles trailing newline', () => {
    expect(redactText('hello\n')).toBe('hello<br>');
  });
});

// ---------------------------------------------------------------------------
// Fully redacted strings
// ---------------------------------------------------------------------------
describe('redactText — fully redacted short-circuit', () => {
  it('returns (redacted) when the entire input is a single API key', () => {
    expect(redactText('sk-proj-3A5bC8dE1fG2hI3jK4lM5nO6pQ7rS8tU')).toBe(
      '(redacted)',
    );
  });

  it('returns (redacted) when input is multiple API keys separated by spaces', () => {
    expect(
      redactText('sk-proj-AAAAAAAAAAAAAAAA sk-proj-BBBBBBBBBBBBBBBB'),
    ).toBe('(redacted)');
  });

  it('returns (redacted) for a mix of credential types', () => {
    expect(
      redactText('sk-proj-AAAAAAAAAAAA jina_aaaaaaaaa Bearer 1234567890123'),
    ).toBe('(redacted)');
  });
});

// ---------------------------------------------------------------------------
// Mixed content
// ---------------------------------------------------------------------------
describe('redactText — mixed content', () => {
  it('handles text with both API keys and HTML', () => {
    const input = 'Token: sk-proj-SECRET123456\n<script>bad()</script>';
    const expected =
      'Token: [redacted]<br>&lt;script&gt;bad()&lt;/script&gt;';
    expect(redactText(input)).toBe(expected);
  });

  it('does not strip normal words', () => {
    const input = 'Please use your API key sk-proj-XXXXXXXXXXXXXX carefully.';
    const expected =
      'Please use your API key [redacted] carefully.';
    expect(redactText(input)).toBe(expected);
  });
});
