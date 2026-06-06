import type {
	ClaimChainsResponse,
	ClaimEvidenceResponse,
	ClaimsResponse,
} from "../types";

export const populatedClaimsResponse: ClaimsResponse = {
	total: 1,
	claims: [
		{
			claim_id: "00000000-0000-0000-0000-00000000c101",
			tenant_id: "tenant-a",
			text: "Entity A supports entity B.",
			status: "approved",
			confidence: 0.91,
			subject: "Entity A",
			predicate: "supports",
			object_value: "Entity B",
			created_at: "2026-05-08T12:00:00",
			lifecycle_status: "active",
		},
	],
};

export const populatedEvidenceResponse: ClaimEvidenceResponse = {
	evidence: [
		{
			evidence_id: "00000000-0000-0000-0000-00000000e101",
			claim_id: "00000000-0000-0000-0000-00000000c101",
			document_id: "00000000-0000-0000-0000-00000000d101",
			chunk_id: "00000000-0000-0000-0000-00000000b101",
			quote_text: "Entity A supports entity B in source text.",
			source_url: null,
			span_start: 10,
			span_end: 32,
			confidence: 0.87,
			checksum: "sha256:evidence",
			created_at: "2026-05-08T12:01:00",
		},
	],
	citations: [
		{
			citation_id: "00000000-0000-0000-0000-00000000a101",
			claim_id: "00000000-0000-0000-0000-00000000c101",
			citation_label: "[1]",
			text: "Entity A supports entity B",
			evidence_id: "00000000-0000-0000-0000-00000000e101",
			source_document_id: "00000000-0000-0000-0000-00000000d101",
			source_chunk_id: "00000000-0000-0000-0000-00000000b101",
			page_number: 3,
			created_at: "2026-05-08T12:02:00",
		},
	],
};

export const populatedChainsResponse: ClaimChainsResponse = {
	chains: [
		{
			chain_id: "00000000-0000-0000-0000-00000000c201",
			claim_id: "00000000-0000-0000-0000-00000000c101",
			claim_text: "Entity A supports entity B.",
			related_claim_id: "00000000-0000-0000-0000-00000000c102",
			related_claim_text: "Entity B is supported by Entity A.",
			link_type: "supports",
			confidence: 0.74,
			created_at: "2026-05-08T12:03:00",
		},
	],
};

export const emptyClaimsResponse: ClaimsResponse = { claims: [], total: 0 };
export const emptyEvidenceResponse: ClaimEvidenceResponse = { evidence: [], citations: [] };
export const emptyChainsResponse: ClaimChainsResponse = { chains: [] };
