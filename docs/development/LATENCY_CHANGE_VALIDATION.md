# Validação local dos ajustes de latência — 2026-09-27

Implementado como perfil explícito `run_local --latency-profile optimized`, mantendo
modelo, voz, ferramentas e `.env`. O processo já em execução não foi reiniciado.
O prompt compacto é escolhido com `--prompt PROMPT_LATENCY.md`.

## Arquivos

- `scripts/run_local.py`, `src/voice_agent/config.py`, `.env.example`: opções de
  comparação e rollback por processo; sem misturar com suítes versionadas/MVP.
- `src/voice_agent/bot.py`, `src/voice_agent/app.py`: integração no pipeline,
  configuração efetiva em `/info` e `latency_config` no log por chamada.
- `src/voice_agent/services/cartesia_stt.py`, `cartesia_stt_receipts.py` e
  `src/voice_agent/processors/latency_turn_stop.py`: correlação STT/Smart Turn,
  preservação do prazo e fallback conservador em ciclos ambíguos.
- `src/voice_agent/services/voice_startup.py`: sobreposição do handshake TTS com
  startup STT, mantendo lifecycle e cleanup de cada conexão.
- `src/voice_agent/transports/latency_twilio_serializer.py` e
  `latency_twilio_transport.py`: marcas após primeiro bloco de áudio e
  invalidação em clear, mantendo validação de stream e pacing existente.
- `prompts/PROMPT_LATENCY.md`: remoção de assinaturas e exemplos redundantes,
  50.130 → 21.400 caracteres; prompt original preservado.
- Testes novos: `tests/test_latency_profile.py`, `test_latency_pipeline_wiring.py`,
  `test_latency_turn_stop.py`, `test_latency_stt_correlation.py`,
  `test_voice_startup.py`, `test_latency_twilio_serializer.py`.
- Guia operacional: `docs/guides/LATENCY_MANUAL_TEST_GUIDE.md`.

## Evidência

A bateria conjunta passou **302 testes** em 4,28 s. Após o reparo da precedência
do argumento `--runtime-profile baseline`, os **12 testes de perfil** passaram,
incluindo uma regressão nova: **303 casos distintos aprovados** no total.

```bash
.venv/bin/python -m pytest tests/test_latency*.py tests/test_voice_startup.py tests/test_twilio_output_delivery.py tests/test_media_session.py tests/test_manual_call_scripts.py tests/test_run_local_text_suite.py tests/test_runtime_security.py tests/test_pipecat_module.py tests/test_turn_detection.py tests/test_call_turn_stop.py tests/test_cartesia_stt.py tests/test_cartesia_stt_cycles.py tests/test_runtime_mvp_wiring.py tests/test_tts_leading_silence.py tests/test_response_latency.py -q --tb=short --disable-warnings
```

Os testes exercitam o Pipecat instalado, a fábrica e o pipeline reais com fronteiras
de rede simuladas: flags independentes, concorrência, conexão única, cancelamento,
ACK antes/depois de texto, transcrição tardia, retomada durante análise/liberação,
reconexão, clear concorrente, isolamento e preservação de modelo/ferramentas.
Uma revisão independente identificou e levou à correção de dois casos de turno
e da precedência do perfil no launcher.

Ruff passou nos 16 arquivos Python alterados/adicionados; compileall passou.
Mypy passou em configuração, launcher, estratégia, recibos STT, startup e ambos
os módulos novos de transporte. A checagem ampliada de `bot.py`, `app.py` e
`cartesia_stt.py` ainda aponta **16 erros de tipagem em trechos preexistentes**:
argumentos dinâmicos de contexto/ferramentas, narrowing de opcionais/coordenador,
tipo de opções LLM e assinatura assíncrona `run_stt` do upstream.
Não representa aprovação de mypy para o runtime inteiro.

## Limites

- Não houve nova ligação, envio, reserva ou consulta autenticada a provedores.
- Não há ganho pós-alteração medido no celular. Os números do guia são hipóteses.
- Comparação de prompt mede caracteres, não tokens nem TTFT. O catálogo não foi reduzido.
- VAD continua em 300 ms e P99 STT em 1,5 s até calibração; 250/200 ms são opções de teste.
- Correlação ambígua degrada ao timeout até reconexão, favorecendo integridade da fala.
- Marcas automáticas não têm `response_id`; use sequência/tempo por chamada.
  ACK sem clear é evidência do protocolo do provedor, não prova de audição no celular.
- Os módulos adaptam hooks do Pipecat 1.7 instalado; reexecutar os testes em upgrades.
