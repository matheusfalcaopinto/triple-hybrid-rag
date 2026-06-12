/**
 * Formats a score value for display.
 *
 * Returns an em dash ('—') when the score is `undefined` or `null`,
 * and `score.toFixed(4)` otherwise (including `0`).
 *
 * @param score - The score value to format.
 * @returns A display-ready string.
 */
export function formatScore(score: number | undefined | null): string {
    if (score === undefined || score === null) return '—';
    return score.toFixed(4);
}
