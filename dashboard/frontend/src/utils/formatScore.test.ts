import { describe, it, expect } from 'vitest';

import { formatScore } from './formatScore';

describe('formatScore', () => {
    it('returns em dash for null', () => {
        expect(formatScore(null)).toBe('—');
    });

    it('returns em dash for undefined', () => {
        expect(formatScore(undefined)).toBe('—');
    });

    it('returns "0.0000" for 0', () => {
        expect(formatScore(0)).toBe('0.0000');
    });

    it('returns "0.4200" for 0.42', () => {
        expect(formatScore(0.42)).toBe('0.4200');
    });

    it('returns "0.1234" for 0.1234', () => {
        expect(formatScore(0.1234)).toBe('0.1234');
    });

    it('returns "1.0000" for 1', () => {
        expect(formatScore(1)).toBe('1.0000');
    });
});
