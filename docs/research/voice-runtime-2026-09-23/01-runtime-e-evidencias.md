# Runtime atual e evidências locais das chamadas V1

Snapshot inspecionado em **2026-09-23, 22:11 UTC**, repositório `/mnt/nvme1tb/repos/voice-agent-v5`, HEAD `2961acb77a092ac504241169e7d461eb23d12352`. Há aproximadamente 600 entradas modificadas/não rastreadas no working tree; o HEAD não representa sozinho o runtime estudado. Esta pesquisa não alterou código nem executou chamadas, inferências ou outros requests a provedores. Não foram repetidos testes nesta etapa: a cobertura abaixo foi examinada no código e nos resultados históricos.

## 1. Fronteira arquitetural que deve orientar o plano

A V1 aqui estudada roda no **runtime Pipecat de compatibilidade da raiz**, lançado por `scripts/run_local.py --manual-twilio --v1-stt-diagnostic`. O processo observado foi o PID 508484, com ficha V1 revisão 4. A configuração e os resultados dessas chamadas não certificam o caminho de produto React → control-plane FastAPI → Hermes/OpenCall.

O ADR aceito atribui ao engine separado provider, mídia, lifecycle, gravação e encerramento; o produto mantém autenticação, tenant/RBAC, CRM, campanhas e projeções. Ver [ADR 0001](../../adr/0001-call-engine-boundary.md) e [AGENTS do runtime](../../../src/voice_agent/AGENTS.md). O plano deve produzir contratos e testes reutilizáveis nos dois caminhos, mas escolher explicitamente onde será implementada cada mudança. Corrigir a raiz e afirmar que Hermes foi corrigido seria uma extrapolação.

## 2. Versões realmente instaladas

Consulta feita com `.venv/bin/python` e `importlib.metadata.version`, sem importar clientes nem chamar provedores:

| Componente | Versão na `.venv` |
| --- | --- |
| Python | 3.13.5 |
| pipecat-ai | **1.7.0** |
| openai | 2.54.0 |
| twilio | 9.11.0 |
| onnxruntime | 1.24.4 |
| websockets | 15.0.1 |
| soxr | 1.0.0 |
| numpy / scipy | 2.5.2 / 1.18.1 |
| fastapi / uvicorn | 0.141.1 / 0.52.4 |
| pydantic / pydantic-settings | 2.13.4 / 2.15.0 |

Não há distribuição `cartesia` nem `torch` instalada nesta `.venv`; isso não é, por si, falha, pois o adaptador Cartesia usado é o do Pipecat via WebSocket, e Silero/SmartTurn usam ONNX. O manifesto declara `pipecat-ai[cartesia,openai,silero]>=1.7.0,<2`, uma faixa mais ampla que a versão efetivamente examinada ([pyproject.toml](../../../pyproject.toml:9)). Mudanças futuras de resolução devem revalidar as semânticas de frames e turnos, pois o runtime contém subclasses de classes do Pipecat.

## 3. Caminho efetivo de áudio e decisões

```text
Twilio Media Stream (µ-law, 8 kHz)
  → validação do binding stream/call
  → serializer oficial: µ-law → PCM mono 8 kHz
  → FastAPIWebsocketTransport.input
  → captura PCM de entrada [modo diagnóstico]
  → DTMF collector
  → Cartesia STT WebSocket (ink-whisper, pt, PCM 8 kHz)
  → idle handler
  → CallAwareLLMUserAggregator
       ├─ Silero VAD
       ├─ política de início de turno / interrupção
       ├─ SmartTurn V3 + espera pela transcrição / deadline STT
       └─ contexto de usuário
  → OpenAI-compatible LLM + coordenador de continuação/ferramentas
  → recuperação de resposta vazia
  → Cartesia TTS (streaming de texto token)
  → remoção de silêncio inicial
  → FastAPIWebsocketTransport.output + serializer PCM → µ-law 8 kHz
  → captura PCM pós-output [modo diagnóstico]
  → buffer de gravação [conforme configuração]
  → agregador de contexto do assistente
```

Fontes: [app.py:718](../../../src/voice_agent/app.py:718), [app.py:828](../../../src/voice_agent/app.py:828), [bot.py:473](../../../src/voice_agent/bot.py:473), [bot.py:695](../../../src/voice_agent/bot.py:695), [bot.py:797](../../../src/voice_agent/bot.py:797), [serializer validado](../../../src/voice_agent/transports/validated_twilio_serializer.py:18). O transporte customizado em `transports/twilio_transport.py` não é a instância construída para esta rota ativa.

### Configuração: três fontes que não devem ser confundidas

O import de `SETTINGS` em um processo novo leu `ink-whisper`, `pt`, TTFS 1,5 s, VAD 0,4 / 300 ms / volume 0,005, TTS `sonic-3` / 8 kHz / `token` / 100 ms, trim ligado. Porém leu **guard=false**, captura vazia e LLM `github:copilot`. Isso descreve o ambiente-base, não substitui a configuração do processo da chamada.

O launcher `--v1-stt-diagnostic` sobrescreve guard para true, habilita a captura PCM e gravação caller-only ([run_local.py:310](../../../scripts/run_local.py:310)). Os logs do processo da tentativa 8 registram explicitamente **gpt-6-luna**, raciocínio desabilitado, modo TTS token e buffer 100 ms (`runtime-revision4-luna-fixed.log:251,315-316`). Não foi alterada nenhuma configuração durante esta análise. Deve-se persistir, em cada chamada, um snapshot seguro dos valores efetivos após todos os overrides.

### SmartTurn já está presente

`_create_context_aggregator` fornece `UserTurnStrategies(start=...)` sem `stop` ([bot.py:160](../../../src/voice_agent/bot.py:160)). Na versão instalada, `UserTurnStrategies.__post_init__` completa essa ausência com `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3())`. O analyzer usa o modelo bundled **smart-turn-v3.2-cpu.onnx**, processamento ONNX local e áudio interno a 16 kHz. Fontes instaladas: `.venv/lib/python3.13/site-packages/pipecat/turns/user_turn_strategies.py:42-78` e `audio/turn/smart_turn/local_smart_turn_v3.py:24-50`.

Portanto, “adicionar SmartTurn” não é uma intervenção nova neste runtime. A lacuna é tornar sua configuração/veredito observáveis, validar sua atuação nos segmentos pt-BR de telefonia e acertar a interação entre VAD, decisão semântica e transcrição. O warning do log real confirma `TurnAnalyzerUserTurnStopStrategy` ativo e alerta que o VAD stop de 0,3 s difere do benchmark p99 de 0,2 s.

## 4. Proteções atuais e seus limites

### VAD e início de turno

Silero usa início de 200 ms, silêncio de 300 ms, confiança 0,4 e volume mínimo 0,005 ([bot.py:134](../../../src/voice_agent/bot.py:134)). O VAD está no agregador de usuário; ele não está sendo configurado no transporte ativo. O STT recebe o fluxo antes do agregador: a posição no pipeline não demonstra que o áudio de entrada esteja sendo cortado pelo VAD. Não se deve atribuir a perda de cauda a um buffer inexistente sem rastrear os bytes efetivamente enviados ao provedor.

No diagnóstico, as estratégias de início são: comando textual de parada e mínimo de três palavras finais. Fora desse modo, há `TranscriptionUserTurnStartStrategy`. O comando só aceita `pare|parar|espere|espera` ([call_turn_start.py:11](../../../src/voice_agent/processors/call_turn_start.py:11)). Assim, o áudio de “Pare” transcrito como “Fim” não aciona essa exceção. A regra de três palavras protege contra ruído curto, mas também exige avaliar pedidos legítimos curtos, como “não”, “volte” e “repita”.

### Backchannels e agradecimentos

O agregador descarta as formas normalizadas `aham`, `uhum`, `hum`, `hmm`, `mmhm`, `mmhmm`, `uhhuh`, `uh` durante a fala local do bot. No modo diagnóstico, inclui dois segundos após `BotStoppedSpeakingFrame`, e também suprime `obrigado/obrigada` isolados nessa janela ([call_continuation.py:50](../../../src/voice_agent/processors/call_continuation.py:50), [linha 168](../../../src/voice_agent/processors/call_continuation.py:168), [linha 911](../../../src/voice_agent/processors/call_continuation.py:911)).

É uma heurística textual/contextual; não classifica o áudio. A janela está ancorada no estado local, não em reprodução no celular. Uma resposta breve legítima a uma pergunta do agente pode cair nessa janela. A melhora observada para os dois “aham” da tentativa 8 justifica manter a proteção como baseline de comparação, mas não generaliza para todos os contextos de agradecimento/assentimento.

### Finalização do STT e liberação do turno

O wrapper local rastreia `finalize`, `flush_done`, reconnect e `done` de encerramento; mantém uma FIFO de ACKs e oferece `wait_for_flush` com timeout ([cartesia_stt.py:97](../../../src/voice_agent/services/cartesia_stt.py:97)). A busca no runtime mostra que **`wait_for_flush` não é consumido pela política de término do turno**; seus consumidores diretos são testes.

O adaptador upstream entrega `TranscriptionFrame(result=data)` quando o provedor diz `is_final=true`, mas não preenche `finalized=True` (`pipecat/services/cartesia/stt.py:471-499`). A estratégia SmartTurn aguarda veredito COMPLETE e texto; o gatilho rápido usa `frame.finalized`, caso contrário depende do temporizador p99 (`turn_analyzer_user_turn_stop_strategy.py:277-305,330-364`). Isso explica a existência de espera residual mesmo após a chegada de um resultado final do provedor. **Não autoriza simplesmente marcar todo segmento `is_final` como turno final**: segmento final do provedor e conclusão da fala inteira podem representar fronteiras diferentes.

Experimento necessário: correlacionar geração de fala/VAD, transcrições acumuladas, finalize e ACK, invalidando ACKs de geração anterior quando a pessoa retoma a fala. Comparar o deadline atual com um término que reconheça a conclusão do flush sem perder palavras tardias nem liberar dois turnos. Validar timeout, reconnect, ACK atrasado/ausente e múltiplos segmentos finais.

### Continuação não é reprodução retomável

`CallContinuationCoordinator` coordena causas de nova geração (`voice`, `tool_result`, `digits`), revisões do contexto, grupos de ferramentas e deduplicação. Ele mantém flags de geração e fala local, mas não um cursor de texto/áudio ouvido, resposta suspensa ou resto falado a retomar ([call_continuation.py:98](../../../src/voice_agent/processors/call_continuation.py:98), [linha 548](../../../src/voice_agent/processors/call_continuation.py:548)).

A retomada precisa de um contrato explícito: o que foi gerado, enfileirado, enviado logicamente, confirmado pelo transporte remoto e descartado; em que ponto retomar; quando uma nova intenção invalida o resto. Dizer ao LLM “continue” sem esse estado não oferece garantia de continuidade e pode repetir conteúdo ou perguntar qual era o assunto.

## 5. Evidência histórica: o que aconteceu e o que não está provado

Diretório canônico: [rodada diagnóstica](../../../data/call-validation/rodada-v1-diagnostica-20260923/). Os relatórios têm SIDs, timestamps, áudio e eventos associados. Não há `attempt-1.md`: a primeira tentativa está em `result.md`.

| Tentativa | Fato registrado / relato humano | Limite da conclusão |
| --- | --- | --- |
| 1 (`result.md`) | No-answer, zero segundos, sem sessão de áudio. | Não executou V1. SIP 480 não identifica por si a origem da indisponibilidade. |
| 2 | Pessoa confirmou “uma viagem”; transcrição omitiu a cauda. “Aham” causou VAD/interrupção sem texto final; pediu “Continue”. Telefone rápido; ficha não tinha números CPF/CNPJ. | Não se sabe se a cauda chegou íntegra ao STT. VAD→interrupção sem texto foi mitigado depois. |
| 3 | “Uma viagem” novamente ausente mesmo com TTFS 1,5 s e flush observado. Pessoa confirmou ter dito apenas “aham”; STT emitiu “Obrigado”, interrompeu e gerou “De nada”. CPF teve dígito extra no texto TTS. | Aumentar TTFS não resolveu a ocorrência; não isola modelo de segmentação/áudio. |
| 4 | Viagem completa. Dois “aham” confirmados pelo usuário viraram `Uh-huh`/`Uh` e ambos interromperam. `E`/`E aí` também interromperam. Pessoa percebeu cortes. | Origem de `E`/`E aí` não adjudicada; saída ainda não capturada. Lacunas locais de até 2,14 ms não medem áudio remoto. |
| 5 | Primeiro backchannel suprimido; segundo `Uh` ~1,6 s após fim local gerou novo turno. Pessoa relata interrupção e pedido de contexto. | Origem temporal do efeito audível exige medir buffer/reprodução. Foi adicionada depois a janela de 2 s. |
| 6 | Três backchannels durante fala não geraram nova resposta/interrupção. Viagem correta; “Pare” virou `Firei`; pedido seguinte sobre música interrompeu. “Leia” isolado levou a bloco B. | Não exercitou janela após fala. “Pare” isolado e bloco C ainda não aprovados. |
| 7 | gpt-6-luna retornou HTTP 400 nas requests de ferramentas com reasoning incompatível; houve só recuperação de fala vazia após saudação. | Tentativa inválida para QA V1. Correção do parâmetro foi validada antes da tentativa 8. |
| 8 | Nove respostas LLM com conteúdo; viagem completa. “Pare” → `Fim`. Dois `Uh-huh`, durante e 1,49 s depois do fim local, não geraram nova resposta. Nome fragmentado; ano gerado com repetição no texto. | Evidência auditiva da revisão 4 pendente; não testou desligamento durante TTS. Persistem erros distintos de STT e geração textual. |

Fontes: [result.md](../../../data/call-validation/rodada-v1-diagnostica-20260923/result.md), [attempt-2](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-2.md), [attempt-3](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-3.md), [attempt-4](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-4.md), [attempt-5](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-5.md), [attempt-6](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-6.md), [attempt-7](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-7.md), [attempt-8](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-8.md).

Nenhuma dessas tentativas é uma aprovação formal `--suite-run` da suíte v4. A cobertura percebida de CPF/CNPJ/telefone melhorou segundo o avaliador, mas não deve contaminar a avaliação separada de turnos, “Pare”, continuidade e saída remota.

### Comparação STT offline já feita

O relatório atual compara 14 recortes caller-only da tentativa 8, com recortes corrigidos por wall time e sem sobreposição de “Pare” com o pedido de música. Cartesia batch teve a melhor avaliação geral dessa amostra; Whisper local acertou “Pare” isolado mas confundiu backchannels; Nemotron teve quatro saídas vazias. Latência média de request: Cartesia batch 412 ms, Whisper local 871 ms, Nemotron local 637 ms. Fonte: [comparison-summary.md](../../../data/call-validation/rodada-v1-diagnostica-20260923/offline-stt-comparison/comparison-summary.md).

O baseline live não recebeu as mesmas fronteiras dos WAVs batch. Portanto, a vantagem batch sugere investigar integração e segmentação, mas não mede diretamente o ganho de substituir o provider na chamada. N=14 de uma chamada/voz não estima taxa de erro da população; são casos de regressão úteis. Os relatórios `offline-stt-comparison-superseded-*` são históricos, não o resultado vigente. Há necessidade de referências humanas por clip, categorização de ruído/silêncio/comando e score por intenção, além de WER/CER.

## 6. Latência, reprodução e instrumentação

Na tentativa 8 (`CAe187...`), o JSONL tem nove respostas LLM com primeiro áudio local, **mediana 3,286 s**, mínimo 2,806 s, máximo 4,031 s desde o fim estimado pelo VAD. Essa é uma recomputação dos campos `response_latency.phase=first_audio, origin=llm, first_audio_ms`, não uma medida no celular. Uma resposta (`llm-9`) foi decomposta em: VAD 300 ms; final STT adicional 228 ms; liberação do turno adicional 1.203 ms; primeiro conteúdo LLM 1.350 ms; TTS ~327 ms; passagem local ~2 ms. Fonte: [JSONL da tentativa 8](../../../logs/calls/CAe1876902c7c345f8481b1460df1dee3c.jsonl).

O arquivo chamado `latency-stack-last-call.md` corresponde à tentativa 4, não à última tentativa 8; sua mediana de 3,138 s não deve ser apresentada como o valor atual. Nele três correlações inválidas foram excluídas explicitamente. Em futuras medições, preservar a versão do correlacionador e critérios de exclusão.

Há eventos para VAD, finalização/flush STT, transcrições finais, início/fim de turno, interrupção, resposta LLM, TTS request/áudio e áudio local. Os `BotStarted/StoppedSpeaking` são marcados `played=false` ([call_events.py:360](../../../src/voice_agent/observability/call_events.py:360)). As capturas PCM têm hash, offsets/timestamps, indicador de incompletude e permissões privadas ([stt_input_capture.py:24](../../../src/voice_agent/processors/stt_input_capture.py:24)).

O serializer ativo envia `clear` para `InterruptionFrame`, converte PCM em µ-law e recebe mídia/DTMF. Valida o binding de um `mark` recebido, mas o deserializer upstream retorna `None` para esse evento (`pipecat/serializers/twilio.py:276-314`). Ainda não há ledger de marks de reprodução no caminho ativo. A captura pós-output é evidência de emissão lógica no pipeline, **não confirmação de entrega nem reprodução**; a lane específica de áudio documenta ainda a captura interna de erros de envio pelo transporte. Nenhum resultado de microgap local descarta perda/reprodução remota ou silêncio já existente no PCM.

## 7. Cobertura local que existe e experimentos faltantes

| Área | Cobertura examinada no código | Lacuna decisiva |
| --- | --- | --- |
| VAD/início/interrupção | `test_pipecat_module.py:243,320,431`: VAD sem transcrição não interrompe; “Pare” textual interrompe; vocábulos curtos e graça pós-fala. | Áudio real→STT→estratégia, variantes de comandos e confirmação legítima após perguntas. |
| STT lifecycle | `test_cartesia_stt.py:83,100,123,134,156`: FIFO, timeout, overflow, reconnect, cauda no encerramento. | ACK usado para término do turno com revisões de fala; resultado final tardio sem perda/duplicação. |
| TTS streaming | `test_cartesia_text_streaming.py:157,192`: fragmentos preservam espaçamento; cancelamento descarta áudio tardio. | Continuidade acústica de token vs sentence no mesmo texto e transporte remoto. |
| Transporte/gravador | `test_pipecat_integration.py:154`; `test_demo_audio.py:26,587,660`: clear, áudio bidirecional e não gravar áudio descartado. | ACK remoto, erro real de send/close, marks limpos vs reproduzidos. |
| Continuação/ferramentas | `test_call_continuation.py`: dedupe, grupos, revisões, DTMF e resultados tardios. | Retomada do trecho interrompido com cursor de reprodução e prevenção de repetição. |
| Métricas | `test_response_latency.py`: períodos sobrepostos, áudio silencioso, âncora ausente, correlação legada. | Validação contra marcas remotas e observação auditiva; métricas de SmartTurn/backchannel por decisão. |

O escopo inicial do plano deve incluir estes experimentos antes de escolher algoritmos adicionais:

1. **Corpus reproduzível e anotado:** congelar áudio de entrada exato e fronteiras, transcrição humana, intenção e palavra de comando; incluir silêncio, ruído, “aham”, agradecimento real, respostas sim/não e pausas internas. Replays com pacing real e cortes batch idênticos são modalidades diferentes.
2. **Ablation de fechamento:** runtime atual versus correlação de flush/final de turno; medir palavras finais perdidas, turnos duplicados, corte prematuro e p50/p95 até primeiro áudio. SmartTurn já existe: registrar seu veredito e duração em cada variante.
3. **Política de interrupção:** manter comandos curtos válidos, distinguir respostas a perguntas de acompanhamento durante monólogo; medir falsos positivos e falsos negativos por contexto, incluindo pós-fala e atraso do STT.
4. **Reprodução e retomada:** adicionar ledger no transporte ativo, distinguir ACK de reprodução de ACK após clear, cancelar gerações obsoletas e retomar por unidade textual segura somente quando a política exigir. Verificar ferramentas com efeitos antes de permitir regeneração.
5. **Continuidade acústica:** avaliar PCM gerado, PCM emitido e saída percebida; comparar token/sentence e trim ligado/desligado com o mesmo texto. Alterar packetização, pacing ou fades somente com defeito correspondente demonstrado.
6. **Gate de chamada:** repetir V1 com evidência auditiva e técnica por item; incluir “Pare” isolado durante fala ativa, dois backchannels em posições controladas, fim completo da viagem, seletor C e desligamento durante TTS. Critérios de aprovação precisam ser definidos antes da chamada.

## 8. Identidade dos arquivos principais neste snapshot

| Arquivo | SHA-256 |
| --- | --- |
| `src/voice_agent/bot.py` | `6c20b0b607eb83f00aaf25bac6e2812ab8aa26f9a3ca4d30454f33f49354a311` |
| `src/voice_agent/config.py` | `f2bcfa1335831a715b7c6f4a8deb1db3adba4efe6dba321f5e67660af662afbf` |
| `src/voice_agent/processors/call_continuation.py` | `2a739a610101d7d4de53f2a341b0e8ac0181b04aee0cf291558d72951a265bb3` |
| `src/voice_agent/processors/call_turn_start.py` | `9013ce2e79a951aefdaab6f1c583748383c5fc995b5c99f6f1b27cb82c68d00a` |
| `src/voice_agent/services/cartesia_stt.py` | `b5cc9a703a10d124df4f9e26de0354ea81cffc3808f69db028c764e8ba7b3602` |
| `uv.lock` | `ab2f7e17b37f56d23775b085cebb36a253a9fd891abd2e10fa3b4c3740af4bca` |
| `attempt-8.md` | `87a51340eb3fe9b656c26d31bd1ebc01e84ce5c03a0aaddf4a281c3fd1f70f2a` |
| `offline-stt-comparison/comparison-summary.md` | `59cd80c23e5c51339d03d66cebf621b460c3aba848e10588740fb20aa9dc4d17` |

As referências de linha são do working tree inspecionado; arquivos de evidência em `data/` e `logs/` podem estar ignorados pelo Git e dependem de preservação local. Este documento não contém credenciais, telefone do participante nem transcrições pessoais completas.
