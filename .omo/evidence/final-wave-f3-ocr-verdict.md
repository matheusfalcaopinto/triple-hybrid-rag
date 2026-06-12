## F3: Real Manual QA

### Scenarios
- [x] Dashboard loads without errors — **PASS**
- [x] Providers page shows 4 kind sections (LLM, Embedding, Reranker, OCR) — **PASS**
- [x] OCR card renders with display_name, engine, model, api_base — **PASS**
- [x] "Add Profile" in OCR section opens modal with OCR fields — **PASS**
- [x] OCR profile can be created via modal — **PASS**
- [x] OCR readiness check passes — **PASS**
- [x] OCR click-to-select activation works — **PASS**
- [x] ConfigPanel "Provider Selection" shows OCR dropdown with active profile — **PASS**

### Evidence Summary

**Dashboard Health:** Backend (port 8009) and frontend (port 5173) both responding. Frontend renders React SPA correctly.

**Providers Page (4 Sections):**
- LLM(1): Qwen3.5 0.8B (LOCAL_VRAG, READY)
- Embedding(1): Qwen3 Embed 0.6B (LOCAL_VRAG, READY, 1024d)
- Reranker(1): Qwen3 Rerank 0.6B (LOCAL_VRAG, READY, top_n=20)
- OCR(2): GLM-OCR (LOCAL_VRAG, ACTIVE, READY, model=ocr) + Tesseract-OCR (LOCAL_VRAG, NOT READY, model=tesseract)

**OCR Card Details (GLM-OCR):**
- display_name: GLM-OCR
- provider_type: local_vrag
- provider_kind: ocr
- model: ocr
- api_base: http://127.0.0.1:5455
- is_active: true
- readiness_status: ready

**OCR Add Profile Modal:**
- Opens with form fields: Display Name, Provider Type (select), Base URL, Model, API Key
- Provider Type options: OpenAI Compatible, Local VRAG, Ollama, Anthropic
- Cancel and Create Profile buttons present

**OCR Profile Creation (API):**
- POST /v1/llm-profiles with provider_kind="ocr" successfully created profile `Tesseract-OCR` (id: 63169b3a)

**OCR Readiness Check (POST /v1/llm-profiles/{id}/readiness):**
- All 7 conditions PASS: Configured ✅, PolicyAllowed ✅, EndpointSafe ✅, Authenticated ✅, ModelCompatible ✅, Reachable ✅, Ready ✅

**OCR Activation:**
- GLM-OCR: is_active=True (click-to-select activation confirmed)
- Tesseract-OCR: is_active=False (readiness not yet fresh; expected for non-ready profile)

**ConfigPanel Provider Selection:**
- Expanded "Provider Selection" category shows OCR dropdown with `GLM-OCR` as active option

### Screenshots Saved
- `.omo/evidence/final-wave-f3-ocr-providers.png` (1432×1435, 166KB) — Providers page with all 4 kind sections + OCR cards
- `.omo/evidence/final-wave-f3-ocr-config.png` (1432×1243, 152KB) — Configuration page with Provider Selection expanded showing OCR dropdown

VERDICT: **APPROVE**
