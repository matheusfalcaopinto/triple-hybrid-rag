# Validação do agente: automação antes da telefonia

**Escopo corrigido pelo usuário em 22/09/2026:** validar os elementos do pipeline de voz, sem homologar integrações backend/frontend/OpenCall. O [contrato de escopo](voice-pipeline-scope.md) prevalece sobre os gates intermodulares da v2. O goal de executar a etapa textual pelo `run_local` foi concluído; a etapa manual abaixo está planejada, ainda sem execução.

**Rodada concluída:** 612 testes locais passaram; T1–T9 e a restrição global de simulação cumpriram os critérios na captura com o prompt canônico e DeepSeek v4 Flash. Foram 26 turnos e 36 requisições, sem retry, em aproximadamente 52 segundos. [Resultados, limites e evidências](reports/2026-09-22-terminal-call-suite.md).

## Próxima etapa: chamadas v4 com pendências incluídas

O [plano manual v4](manual-call-suite-v4.md) mantém as chamadas **V1 → V2 → V3**, agora com silent B, espera explícita, DTMF e toda a cadeia de ferramentas como requisitos do aceite completo. Alvo de **8min30s**, teto de **11 minutos conectados**, sem repetição automática. [Cartão do participante](../guides/LIVE_CALL_TEST_CARD.md).

O [relatório de gaps](reports/2026-09-22-call-suite-integration-gaps.md) registra nove frentes, distinguindo função ausente, adaptação de teste e prova telefônica pendente. A rodada completa está bloqueada por integrações: descrever o novo teste não implementa o recurso. Há oito gates autônomos e 22 casos telefônicos, com rastreabilidade dos 33 casos originais, 23 passos da v2 e nove extensões. Não houve novas chamadas ou execução funcional nesta revisão documental.

A [v3 anterior](manual-call-suite-v3.md) e seu [cartão preservado](../guides/LIVE_CALL_TEST_CARD_v3.md) continuam disponíveis: propunham duas chamadas principais e uma condicional. Na v4, omitir as pendências permite somente resultado parcial, sem aprovação completa.

## Executar os cenários de conversa pelo terminal

```bash
.venv/bin/python scripts/run_local.py --text-suite
```

Esse modo reutiliza o harness `PipecatChatAgent` com o modelo, prompt e parâmetros selecionados no ambiente da raiz. Faz inferência real; mantém gravações de cadastro e tarefas em fixtures locais, bloqueia os demais efeitos externos e não inicia o servidor de chamadas. O limite é uma rodada de T1–T9 mais o negativo de simulação global, até quarenta requisições e trezentos segundos, sem retry ou troca de modelo. Os [critérios](terminal-call-criteria.md) distinguem conclusão da execução de aprovação das respostas.

As evidências ficam em um diretório novo de `logs/validation/`. Para escolher outro destino, acrescente `--text-output-dir CAMINHO_NOVO`. O resumo de execução informa se a captura terminou; a avaliação semântica também deve verificar todas as respostas e prefácios de ferramentas. A aprovação textual não comprova áudio, pronúncia, DTMF, silent B ou latência percebida no telefone.

## Histórico anterior à correção de escopo

O manifesto **v2** foi organizado em P0–P5 autônomas e P6 com três chamadas finais. [Plano anterior](../../.omx/plans/live-call-validation-20260921.md) · [Manifesto v2](agent-validation-suite-v2.yaml). Sua parte telefônica foi substituída pelas revisões manuais, atualmente v4. Os resultados e pendências abaixo pertencem à investigação ampliada e não são gates da rodada manual nem do goal textual já concluído.

**Registro anterior à correção de escopo — 22/09/2026.** O [relatório de correções e revalidação](reports/2026-09-21-automatic-remediation.md) registra os resultados daquela investigação, as revisões de prompt e as pendências. A conferência então reunia **2.370 testes únicos de componentes aprovados**: raiz 983, backend 651 e engine 736. Inclui a reconciliação e a publicação do fuso, com revisões independentes e hashes vinculados ao código verificado naquele momento. A raiz reaproveitou 972 casos com fontes inalteradas e acrescentou 11 testes do contrato publicado. Os limites dos snapshots temporais estão registrados no relatório. Interrupção com descarte no cliente e recuperação após erro STT passaram em capturas com revisão independente; seus limites e os negativos originais estão preservados. A recuperação STT usou controle de raciocínio explícito por sessão, sem mudar a configuração operacional.

A última rodada textual do produto, revision-05 com a candidata272ae, concluiu 23 estímulos e 34 requisições sem retry. A revisão independente aprovou os critérios originais T1–T9, incluindo abertura, reconciliação após escrita incerta, títulos completos e horário local. Permanece uma falha na preparação da fala: códigos dos títulos ainda aparecem como sequências alfanuméricas, sem soletração. O perfil experimental foi Gemma low/4096 com fuso America/Sao_Paulo; a mesma candidata ainda não passou pela raiz ou pela mídia. A correção dessa orientação está em preparação. A vinculação final de mídia e voz segue pendente. O prompt canônico e os padrões operacionais permanecem inalterados, e nenhuma candidata foi adotada. Nenhuma chamada telefônica foi realizada.

A [rodada inicial de 21/09](reports/2026-09-21-automatic-suite.md) permanece preservada: 1.164 testes existentes, 36 verificações adicionais de ferramentas, nove cenários com LLM real e testes reais de TTS/STT. Os resultados de rodadas sobrepostas não devem ser somados.

O manifesto permanece uma especificação declarativa: seus campos `NOT_RUN` são o estado inicial dos casos, não o resultado da última rodada. A execução usou condutores próprios registrados com os artefatos; ainda não existe um executor genérico completo da v2. Os 32 casos autônomos podem gerar vários testes por ferramenta, voz e variante. Há 23 verificações no roteiro telefônico e rastreabilidade dos 33 casos da v1 e nove extensões.

## O que já pode ser reaproveitado

Usar o interpretador do respectivo projeto. Os comandos abaixo são seleções existentes para P1, não um executor da suíte v2. Os resultados verificados e o isolamento usado estão no relatório da rodada; não se transferem automaticamente para outro checkout/configuração. Não iniciar pelo agregador geral ou por suites de escrita sem revisar ambiente/destinos.

Na raiz `voice-agent-v5`, contratos locais com fixtures:

```bash
.venv/bin/python -m pytest tests/test_tool_call_input_preservation.py tests/test_idle_cancellation.py -q
.venv/bin/python -m pytest tests/test_tool_timeout_uncertainty.py tests/test_tool_timeout_runtime.py -q
.venv/bin/python -m pytest tests/test_response_latency.py tests/test_latency_event_capture.py tests/test_latency_replay.py -q
.venv/bin/python -m pytest tests/test_local_tts_service.py tests/test_local_tts_protocol.py tests/test_tts_leading_silence.py tests/test_stt_diagnostic.py -q
```

- [Chat textual](../../scripts/pipecat_chat.py:171): usa LLM e ferramentas configurados; precisa de batch, parâmetros equivalentes, fixtures e registros por caso para P2. Pode produzir efeitos reais; preparar o escopo antes de executar.
- [Harness de ferramentas](../../scripts/run_harness.py:169): invoca ferramentas diretamente. Email/WhatsApp/calendário recebem stubs; CRM exige revisão de alvo. Não prova escolha pelo LLM nem entrega real.
- [Smoke ai-local TTS](../../scripts/check_local_tts.py:138): pode produzir síntese real sem telefonia, com modelo/voz/endpoint explícitos. Integrar em M1; não trocar a voz configurada para aproveitar o script.
- [Replay de latência](../../scripts/replay_latency.py:255): reprocessa eventos existentes sem gerar nova chamada. A fronteira continua sendo o transporte local.
- [Diagnóstico STT](../../scripts/debug_stt_connection.py:1): somente handshake; falta runner com áudio de referência e conferência de transcrição.

No repositório `hermes-call-engine`, com o ambiente Python dele:

```bash
python -m pytest tests/test_tts_semantics.py tests/test_tts_semantics_qa_fixes.py tests/test_speech_local_adapters.py tests/test_speech_cloud_adapters.py tests/test_pipecat_omnivoice_tts.py -q
```

Esses testes usam doubles de provedores. A seleção abaixo é uma categoria diferente: integração local com dependências Docker/PostgreSQL, a preparar sem interferir nos serviços existentes.

```bash
python -m pytest tests/test_media_conversation.py tests/test_runtime_tools.py -q
```

Nomes como `real_pipeline` ou `integration` não dispensam identificar componentes falsos. Testes isolados de tool execution/muting não aprovam sua presença e política no pipeline atual.

## Pendências registradas antes do recorte atual

1. Concluir a regressão textual no mesmo prompt congelado e preservar o conteúdo completo na resposta. Uma execução interrompida por timeout permanece incompleta; não fornece aprovação dos casos ausentes.
2. Completar os vínculos entre o prompt/configuração aceitos e as capturas de mídia. Core, espera, sobreposição, falhas, término e controles nativos possuem provas nas configurações registradas; reconciliação solicitada posteriormente não aprova reconciliação autônoma após uma escrita incerta.
3. Manter a distinção entre execução direta e escolha pelo modelo. As 12 leituras/utilidades do gateway e as 23 da raiz têm provas diretas próprias, com CRM descartável e comparação com SQL onde aplicável; isso não aprova todas as escritas ou entregas externas. Envio externo exige destinos próprios autorizados e prova final de recebimento ou estado.
4. Vincular as capturas de TTS/STT ao perfil selecionado e manter explícitas as divergências do reconhecimento automático. Pronúncia e experiência percebida continuam na avaliação humana.
5. Atualizar a matriz dos 32 requisitos e conferir configuração, artefatos e limpeza antes de liberar P6. A generalização dos condutores num executor único continua sendo trabalho separado; o manifesto declarativo não executa os testes sozinho.

Os bloqueios têm critérios concretos no plano/manifesto. Resultado raiz não aprova OpenCall; texto não aprova áudio; API não aprova escolha da ferramenta; áudio local não aprova telefonia. Reutilizar autorização existente, continuar casos independentes e pedir informação humana apenas quando ela for indispensável.
