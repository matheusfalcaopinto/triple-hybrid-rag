# Implementação da suíte v4 — G01–G09

Referências: [plano operacional](../call-suite-v4-implementation.md),
[suíte v4](../manual-call-suite-v4.md) e
[gaps identificados](2026-09-22-call-suite-integration-gaps.md).

## Situação da entrega

A implementação local está no pipeline Pipecat usado pelo `run_local`. O aceite
completo permanece pendente: a rodada com provedores reais encontrou uma falha de
continuação depois de ferramenta; sua correção foi reproduzida e verificada
offline. Não houve repetição automática da rodada com provedores nem telefonemas.

Os três marcos continuam separados: código implementado, oito gates autônomos
aprovados e 22 casos telefônicos aprovados. Esta entrega não declara
`READY_FOR_CALLS` nem fecha G09.

## Implementação e condição restante por gap

| Gap | Entrega local | Condição restante de aceite |
| --- | --- | --- |
| G01 | `wait_for_user(1..120)` imediato, prazo monotônico, retomada por voz/tecla/expiração, integração com idle e encerramento | Ensaio com provedores da confirmação/folga; V3.W e V3.4 |
| G02 | Validação do stream, coletor antes do STT, `007#` fiel no contexto, limites/limpeza/expiração, geração diferida durante fala | Ensaio com provedores e tecla física em V3.D |
| G03 | Modo por invocação, fingerprint, sucesso silencioso final, lotes mistos, resultado `tool`, coordenação causal e idle | Revalidar continuação corrigida com provedores; V2.S e casos normais |
| G04 | Escopo privado e SQLite por rodada, isolamento por cadeia/sessão/contato, dispatcher real, falhas atômicas por origem/caso | Cenários correspondentes com provedores e V2.1–V2.5 |
| G05 | Catálogo/schema efetivo, replay, commit seguido de exceção, envelope canônico, bloqueio de mutações e readback | Reação do modelo e reconciliação reais; V2.4/V3.R |
| G06 | Nova sessão/contexto sobre dados persistidos, cadeias de ensaio separadas das humanas, prefetch sem apagar diálogo, pós-chamada sob a mesma barreira | Recuperação com provedores e V3.R/V3.6 |
| G07 | Recibos de entrada, geração, contexto, ferramenta, modo, tentativa, efeito e decisão; captura de texto, áudio e latência | Evidência completa dos cenários ainda não executados e percepção humana |
| G08 | Manifesto versionado, CLI, perfil/hash, preflight, três camadas, orçamento persistente, relatório e cartão medido | Todos A4.0–A4.7 aprovados no perfil corrigido |
| G09 | Suporte de gravação, vínculo de callback, status persistido/reconciliável, limites e watchdog de término | Os 22 casos no celular, áudio ouvido e término confirmado pelo provedor |

O campo legado de idle de 15 segundos permanece documentado como não efetivo:
o primeiro aviso continua em oito segundos e o segundo vencimento encaminha a
despedida. Não foram alterados esses tempos para facilitar a aprovação.

## O que a execução revelou

1. A primeira rodada parou antes dos provedores: dois testes compostos ainda
   injetavam `LLMContextFrame` diretamente, sem passar a entrada pelo agregador.
   Os estímulos foram corrigidos para o fluxo real; o greeting por `LLMRunFrame`
   ganhou regressão própria. Os resultados originais continuam registrados.
2. Na segunda rodada, Cartesia gerou o estímulo, Ink Whisper transcreveu
   “Quanto é 12,5 vezes 8?”, DeepSeek chamou `calculate`, e o dispatcher devolveu
   `100.0`. O resultado chegou ao contexto como `role=tool`, mas a resposta
   seguinte não começou. A rodada terminou por timeout, sem áudio final do agente.
3. O TTS com `push_text_frames=False` pode reter o término de uma geração que
   só pediu ferramenta. O coordenador passou a observar a saída do LLM antes do
   TTS, ignorar duplicatas tardias por ID estável e tratar resultado que chega
   antes do frame de início da ferramenta. Metadados de lote e interrupção também
   são capturados nessa fronteira; um lote misto não libera resposta cedo.
4. O TTS do ensaio offline foi alinhado a essa retenção. A regressão agora exige
   que a segunda requisição consuma o resultado final da ferramenta antes de
   existir áudio do primeiro turno. Isso evita repetir o falso conforto do
   simulador anterior.
5. A consulta de término agora distingue status transitório de terminal:
   `ringing` não dispensa reconciliação. Chamadas sintéticas do ensaio não são
   enviadas à consulta de status da Twilio.

Uma checagem dos artefatos encontrou a chave Cartesia em duas linhas de debug do
worker do ensaio. Os valores foram removidos do log, sem preservar cópia contendo
a credencial. O recibo de sanitização registra os hashes anterior/posterior;
veredictos, transcrição e resultado da ferramenta não foram alterados. A gravação
dos próximos logs do ensaio recebe proteção própria, mantendo os logs gerais.

## Evidência histórica preservada

Base: [artefatos desta implementação](../../../.omx/logs/call-suite-v4-implementation-20260923).

| Rodada | Camadas locais | Provedores | Telefonia |
| --- | --- | --- | --- |
| [01](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-01/report.md) | 250 determinísticos PASS; contratos compostos: 11 PASS/2 FAIL; três fluxos compostos PASS | BLOCKED pelo pré-requisito; zero requisições reais | Zero tentativas |
| [02](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-02/report.md) | 250 determinísticos e 14 contratos compostos PASS; três fluxos PASS | Baseline FAIL; outros 16 cenários NOT_RUN; uma requisição LLM real | Zero tentativas |

A rodada 02 reservou cinco requisições no orçamento: quatro simuladas e uma real,
em 68,977 segundos. Não atingiu os limites de 60 requisições/dez minutos. Sua
interrupção ocorreu pela falha do cenário; orçamento sobrando não autoriza
repeti-lo para obter aprovação.

O [diagnóstico da rodada 02](../../../.omx/logs/call-suite-v4-implementation-20260923/provider-round-02-diagnosis.json)
delimita a prova parcial: STT e inferência reais, cálculo correto e áudio do
estímulo. Não comprova resposta final falada, recuperação após falhas, silêncio,
espera, DTMF ou atendimento telefônico aprovados.

## Verificação final depois das correções

Na [rodada 03 offline](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-03-offline/report.md),
o perfil foi capturado novamente depois de congelar as fontes. O resultado
consolidado é **342 testes distintos PASS, sem falhas, erros ou skips**, mais
três cenários de fluxo composto PASS:

| Verificação | Resultado | Evidência |
| --- | --- | --- |
| Contratos determinísticos | 258 PASS | [JUnit](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-03-offline/rehearsal/deterministic.xml) |
| Contratos no pipeline composto | 14 PASS | [JUnit](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-03-offline/rehearsal/composed-contracts.xml) |
| CLI, perfil, aceite, ensaio e launcher | 70 PASS | [JUnit](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-cli-rehearsal.xml) |
| Leitura com continuação, escrita silenciosa e DTMF | 3 PASS | [Resultado composto](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-03-offline/rehearsal/composed/result.json) |
| Ruff das fontes/testes alterados selecionados | PASS | [Núcleo](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-core-lint.log), [ensaio](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-rehearsal-lint.log) |
| Mypy dirigido | 16 módulos PASS | [Núcleo](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-core-typecheck.log), [ensaio](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-rehearsal-typecheck.log) |
| Integridade de perfil/artefatos | PASS; sem divergência, ausência ou alteração de artefato aprovado | [Resumo](../../../.omx/logs/call-suite-v4-implementation-20260923/verified-offline-summary.json) |
| Credenciais conhecidas nos artefatos textuais | Nenhuma ocorrência em 130 arquivos após sanitização | [Checagem](../../../.omx/logs/call-suite-v4-implementation-20260923/artifact-redaction-final-check.json) |

A rodada offline levou 14,256 segundos e reservou quatro requisições simuladas.
Não consumiu requisições reais nem tentativas telefônicas. Warnings de depreciação
de dependências permanecem nos logs; não houve troca de versão para removê-los.
As regressões históricas de 133/225 casos não foram somadas ao total acima.

| Gate | Rodada 02, provedores antes da correção | Rodada 03, código corrigido sem provedores |
| --- | --- | --- |
| A4.0 — perfil | PASS | PASS |
| A4.1 — fixtures | INCONCLUSIVE | INCONCLUSIVE |
| A4.2 — conclusão/silent B | INCONCLUSIVE | INCONCLUSIVE |
| A4.3 — espera/idle | INCONCLUSIVE | INCONCLUSIVE |
| A4.4 — DTMF | INCONCLUSIVE | INCONCLUSIVE |
| A4.5 — concorrência/estado | INCONCLUSIVE | INCONCLUSIVE |
| A4.6 — áudio/recuperação | FAIL | INCONCLUSIVE |
| A4.7 — evidência/transporte | FAIL | INCONCLUSIVE |

O resultado global da rodada 03 é `INCONCLUSIVE`: as camadas locais passaram,
mas sua camada de provedores está `NOT_RUN`. Isso não substitui nem apaga o FAIL
da rodada 02. `READY_FOR_CALLS=false` e `complete=false` em ambas.

| Caso telefônico | Gap relacionado | Estado |
| --- | --- | --- |
| V1.1 — abertura/tratamento | G07/G09 | NOT_RUN |
| V1.2 — pronúncia A | G07/G09 | NOT_RUN |
| V1.3 — pronúncia B | G07/G09 | NOT_RUN |
| V1.4 — pronúncia C | G07/G09 | NOT_RUN |
| V1.5 — interrupção | G07/G09 | NOT_RUN |
| V1.6 — backchannel | G07/G09 | NOT_RUN |
| V1.7 — desligamento humano durante fala | G07/G09 | NOT_RUN |
| V2.1 — leitura/escrita/replay | G04/G05/G07/G09 | NOT_RUN |
| V2.S — silent B | G03/G07/G09 | NOT_RUN |
| V2.2 — consulta pendente/correção | G04/G07/G09 | NOT_RUN |
| V2.3 — falha/recuperação | G04/G05/G07/G09 | NOT_RUN |
| V2.4 — persistência/retorno incerto | G04/G05/G07/G09 | NOT_RUN |
| V2.5 — desligamento durante consulta | G04/G07/G09 | NOT_RUN |
| V3.1 — nova sessão inbound | G06/G07/G09 | NOT_RUN |
| V3.R — recuperação da V2 | G05/G06/G07/G09 | NOT_RUN |
| V3.2 — pausa/correção | G07/G09 | NOT_RUN |
| V3.3 — cálculo/continuação | G03/G07/G09 | NOT_RUN |
| V3.W — espera explícita | G01/G07/G09 | NOT_RUN |
| V3.D — teclado | G02/G07/G09 | NOT_RUN |
| V3.4 — idle retomado | G01/G03/G07/G09 | NOT_RUN |
| V3.5 — fala incompleta | G07/G09 | NOT_RUN |
| V3.6 — readback/encerramento pelo agente | G06/G07/G09 | NOT_RUN |

Não há artefato acústico de aprovação para nenhum caso acima. O
[cartão gerado](../../../.omx/logs/call-suite-v4-implementation-20260923/autonomous-run-03-offline/participant-card.md)
mantém as janelas dependentes dos provedores sem medidas aprovadas.

## Arquivos principais

- [Manifesto](../agent-validation-suite-v4.yaml),
  [CLI](../../../scripts/call_validation_suite.py),
  [launcher](../../../scripts/run_local.py) e
  [discagem com reserva](../../../scripts/make_call.py).
- [Armazenamento](../../../src/voice_agent/call_validation/store.py),
  [escopo](../../../src/voice_agent/call_validation/scope.py),
  [perfil/relatório](../../../src/voice_agent/call_validation/runner.py),
  [aceite](../../../src/voice_agent/call_validation/acceptance.py),
  [ensaio](../../../src/voice_agent/call_validation/rehearsal.py) e
  [pipeline do ensaio](../../../src/voice_agent/call_validation/rehearsal_pipeline.py).
- [Coordenação de respostas](../../../src/voice_agent/processors/call_continuation.py),
  [espera](../../../src/voice_agent/call_interaction.py),
  [DTMF](../../../src/voice_agent/processors/dtmf.py),
  [serializador](../../../src/voice_agent/transports/validated_twilio_serializer.py),
  [idle](../../../src/voice_agent/processors/idle_handler.py) e
  [controle local](../../../src/voice_agent/tools/call_controls.py).
- Integração em [bot](../../../src/voice_agent/bot.py),
  [app](../../../src/voice_agent/app.py),
  [contexto](../../../src/voice_agent/context.py),
  [dispatcher](../../../src/voice_agent/tools/server.py),
  [política](../../../src/voice_agent/tools/policy.py),
  [execução](../../../src/voice_agent/tools/_execution.py),
  [callbacks](../../../src/voice_agent/tools/__init__.py) e
  [pós-chamada](../../../src/voice_agent/services/post_call.py).

O destino controlado reutiliza autorização, esquema, prazo, replay e bloqueio do
dispatcher. A adaptação de frames fica local ao projeto. Não foram introduzidos
endpoints públicos de teste, dependências ou alterações em `site-packages`.

## Preservação e limites

O `PROMPT_v4.md` é idêntico à cópia capturada antes da implementação, SHA256
`1d8a781344e17da253e43bec2b3c61a41fc97ac80e1bd0b25a0eca47426ad0ac`.
DeepSeek v4 Flash, Ink Whisper, Sonic 3 e a voz selecionada foram mantidos. A
instalação continua em Pipecat 1.7.0. O perfil identifica fontes e testes por hash,
incluindo arquivos modificados/não rastreados; HEAD `2961acb` sozinho não o identifica.

As rodadas autônomas usaram contato sintético. Uma rodada telefônica precisa ser
preparada com a identidade consentida do participante; o vínculo não pode ser
transferido do contato sintético para outra pessoa. Permanecem três tentativas,
510 segundos de alvo e 660 segundos de teto conectado, com tetos de 195/240/225
segundos. Nenhum desses limites foi consumido ou ampliado.

Frontend, backend, OpenCall e X1–X9 ficaram fora do trabalho. Não há certificação
de CRM operacional. A medição de latência termina na saída local do transporte;
a percepção no celular exige registro separado. Artefatos ausentes, vazios,
alterados ou insuficientes impedem PASS. O cartão não inventa janelas para
cenários com provedores que ainda não passaram.

## Próximo passo permitido

As correções estão prontas e verificadas localmente. Uma nova rodada com
provedores precisa de autorização específica, porque o plano aprovado determina
“sem repetição automática para obter aprovação”. Ela deverá usar diretório/perfil
novos, preservar o resultado anterior e manter os tetos de 60 requisições/dez
minutos. Só após oito gates PASS podem ser coordenadas as três chamadas com o
participante. A conclusão completa continua exigindo também os 22 casos PASS.
