import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ProvidersPage } from './ProvidersPage';
import { useLlmProfiles } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';
import type { LlmProviderProfile, LlmProfileCreatePayload, LlmProfileListResponse, LlmProviderType } from '../types';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(() => ({ tenantId: 'tenant-a' })),
}));

vi.mock('../hooks/useApi', () => ({
    useLlmProfiles: vi.fn(),
}));

const mockUseTenant = vi.mocked(useTenant);
const mockUseLlmProfiles = vi.mocked(useLlmProfiles);

function emptyProfileList(kind: string | null = null): LlmProfileListResponse {
    const preset = (provider_type: LlmProviderType) => ({
        provider_type,
        display_name: provider_type,
        description: '',
        requires_api_key: false,
        default_base_url: '',
        fields: [],
    });
    return {
        api_version: '1.0',
        tenant_id: 'tenant-a',
        active_profile_id: null,
        profiles: [],
        catalog: {
            openai_compatible: preset('openai_compatible'),
            local_vrag: preset('local_vrag'),
            ollama: preset('ollama'),
            anthropic: preset('anthropic'),
        },
        warnings: kind ? [`loaded-${kind}`] : [],
    };
}

describe('ProvidersPage OCR profile creation', () => {
    const fetchProfiles = vi.fn();
    const createProfile = vi.fn();

    beforeEach(() => {
        mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
        fetchProfiles.mockImplementation(async (kind?: string) => emptyProfileList(kind ?? null));
        createProfile.mockImplementation(async (payload: LlmProfileCreatePayload) => ({
            id: 'ocr-profile-1',
            tenant_id: 'tenant-a',
            provider_type: payload.provider_type,
            provider_kind: payload.provider_kind,
            display_name: payload.display_name,
            base_url: payload.base_url,
            model: payload.model,
            config: {},
            has_api_key: false,
            secret_updated_at: null,
            is_active: false,
            readiness_status: 'not_ready',
            readiness_checked_at: null,
            created_at: '2026-09-14T00:00:00Z',
            updated_at: '2026-09-14T00:00:00Z',
        }) satisfies LlmProviderProfile);
        mockUseLlmProfiles.mockReturnValue({
            loading: false,
            error: null,
            fetchProfiles,
            createProfile,
            updateProfile: vi.fn(),
            deleteProfile: vi.fn(),
            checkReadiness: vi.fn(),
            activateProfile: vi.fn(),
            deactivateProfile: vi.fn(),
            generateStructuredOutput: vi.fn(),
        } as ReturnType<typeof useLlmProfiles>);
    });

    afterEach(() => {
        cleanup();
        vi.clearAllMocks();
    });

    it('lets the create modal save an explicit OCR Local VRAG profile', async () => {
        render(<ProvidersPage />);

        fireEvent.click(screen.getByText('Local VRAG'));
        const dialog = screen.getByText('Add Provider Profile').closest('.modal');
        expect(dialog).not.toBeNull();

        const providerKindSelect = within(dialog as HTMLElement).getAllByRole('combobox')[0];
        expect(within(providerKindSelect).getByRole('option', { name: 'OCR' })).toBeTruthy();
        fireEvent.change(providerKindSelect, { target: { value: 'ocr' } });

        fireEvent.change(within(dialog as HTMLElement).getByPlaceholderText('e.g. Production OpenAI'), {
            target: { value: 'Local LightOn OCR' },
        });
        fireEvent.change(within(dialog as HTMLElement).getByPlaceholderText('https://api.openai.com/v1'), {
            target: { value: 'http://127.0.0.1:8000/v1' },
        });
        fireEvent.change(within(dialog as HTMLElement).getByPlaceholderText('gpt-4.1-mini'), {
            target: { value: 'lightonai/LightOnOCR-2-1B' },
        });
        fireEvent.click(within(dialog as HTMLElement).getByRole('button', { name: 'Create Profile' }));

        await waitFor(() => {
            expect(createProfile).toHaveBeenCalledWith({
                provider_type: 'local_vrag',
                provider_kind: 'ocr',
                display_name: 'Local LightOn OCR',
                base_url: 'http://127.0.0.1:8000/v1',
                model: 'lightonai/LightOnOCR-2-1B',
            });
        });
    });
});
