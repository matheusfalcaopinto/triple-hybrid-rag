# Relatório final de gaps para a suíte de chamadas v4

22/09/2026. [Suíte v4 e chamadas V1/V2/V3](../manual-call-suite-v4.md) · [Evidência textual já produzida](2026-09-22-terminal-call-suite.md).

**Conclusão: o plano cobre as pendências, mas o pipeline atual ainda não atende aos requisitos para executar e aprovar a rodada completa.** Espera explícita, DTMF entregue ao LLM e silent B têm lacunas funcionais identificadas. A cadeia de ferramentas precisa de fixtures e falhas conectadas ao runtime real; a coleta precisa comprovar resultado/contexto e causa da continuação. Voz, transporte e término possuem implementação, mas ainda dependem de comprovação nessa configuração e no celular.

Este é um relatório de inspeção e requisitos de integração, não um relatório de execução telefônica ou de correções concluídas. Nesta revisão não houve inferência, chamadas, testes funcionais, alterações de runtime ou de provedores. Foram revisados código, dependência instalada, testes existentes, artefatos anteriores e a nova documentação.

## Base e fronteira da análise

- Caminho inspecionado: `scripts/run_local.py` → `voice_agent.app` → `voice_agent.bot` → Pipecat instalado 1.7.0. O transporte Twilio ativo usa o serializador oficial, não o transporte customizado legado.
- HEAD `2961acb`, com alterações locais extensas; o commit sozinho não identifica todo o estado inspecionado. Não transferir estas conclusões para outro checkout sem conferir as fontes citadas.
- Prompt canônico: `PROMPT_v4.md`, SHA256 `1d8a781344e17da253e43bec2b3c61a41fc97ac80e1bd0b25a0eca47426ad0ac`, preservado. Modelo da captura textual: DeepSeek v4 Flash. A suíte v4 não muda prompt/modelo.
- A rodada textual registrou 612 testes locais aprovados e T1–T9/G-SIM aprovados em 26 turnos/36 requisições. Isso permanece uma amostra textual com ferramentas controladas; não é prova de STT/TTS, persistência operacional, DTMF ou silent B.
- Backend, frontend, publicação de agentes, migrações e integração entre módulos não foram auditados como dependências desta rodada. Os gaps abaixo pertencem ao pipeline ou ao suporte necessário para testá-lo.

## Mapa executivo

Prioridade P0 significa impedir aceite completo ou evitar um ensaio enganoso; P1 significa preparar a prova restante antes de discar. Não são notas de severidade de segurança.

| Gap | Natureza / situação atual | Chamadas afetadas | Condição de fechamento |
| --- | --- | --- | --- |
| G01 — espera explícita | P0, controle ausente; idle comum implementado | V3.W/V3.4 | Ferramenta vinculada à sessão, prazo/retomada/expiração e regressão de idle |
| G02 — DTMF | P0, frame existe; falta ponte ativa para contexto/LLM | V3.D e retomada de espera | Coletor por stream, uma entrada fiel e atividade reconhecida |
| G03 — silent B | P0, suporte Pipecat existe; política não conectada | V2.S, ferramentas normais e idle | Supressão causal da continuação, contexto preservado, lote misto e idle corretos |
| G04 — fixtures e injeções na voz | P0, adaptador existe só no harness textual | V2.1–V2.5/V2.S | Destino de teste isolado no dispatch real; atrasos/falhas por caso, origem e sessão |
| G05 — catálogo e recibo incerto | P0, runtime tem contrato; harness usa outro caminho/envelope | V2.1/V2.4/V3.R | Esquemas/handlers efetivos e envelope canônico atravessam o callback até o modelo |
| G06 — continuidade entre chamadas | P1, identidade/prefetch existem; falta vínculo da fixture | V3.R/V3.6 | Estado persistido sob identidade comum, nova sessão e readback sem recriação |
| G07 — evidência causal | P0 para o aceite, logs atuais são parciais para estes critérios | Todas; sobretudo V2.S/V2.2/V2.4/V3.W/V3.D | Recibos de contexto, modo, resultado e efeito sem enfraquecer logs gerais |
| G08 — ensaio autônomo e preflight v4 | P1, peças/testes existem; falta composição desta rodada | Gates A4.0–A4.7 | Perfil e cenários ensaiados antes do telefone; tempo/janelas e critérios documentados |
| G09 — prova acústica e término físico | P1, pendência de verificação; não equivale a código ausente | V1–V3 | Áudio ouvido, status do provedor e observação humana vinculados à captura |

G01–G03 não são resolvidos somente com texto no prompt. G04–G08 não exigem reconstruir os módulos do produto: precisam ligar e observar os componentes certos do pipeline. G09 só será encerrado com a evidência correspondente à chamada real.

## G01 — espera explícita e política de inatividade

**Já existe:** o [prompt](../../../prompts/PROMPT_v4.md:123) define condicionalmente `wait_for_user(duration_seconds)`, com limite finito, escuta ativa, retomada por fala/teclado e sem cancelamento de efeitos externos. O [IdleHandler](../../../src/voice_agent/processors/idle_handler.py:111) acompanha fala e ferramentas. Existe um padrão de controle por chamada no [CallTerminationHandle](../../../src/voice_agent/call_lifecycle.py:84).

**Falta integrar:** schema/catálogo/handler da espera, autoridade da sessão, estado de espera com prazo e ligação ao idle. O [vínculo de handlers](../../../src/voice_agent/bot.py:733) é reconstruído por chamada; adicionar só um nome ao catálogo não conecta o controle. A [classificação de controles locais](../../../src/voice_agent/tools/_execution.py:272) contém apenas `end_call` e precisa reconhecer corretamente o novo controle.

**Contrato mínimo proposto:** armar a espera e retornar imediatamente após sucesso; rejeitar duração não positiva, não finita ou acima do máximo; manter escuta e contexto; suspender aviso e encerramento comuns até fala/tecla válida ou expiração. Retornar à política normal uma única vez; não renovar pelo TTS de confirmação nem por evento antigo. Sem mídia/chamada ativa, responder indisponibilidade sem mudar timers. Usar o ciclo da sessão, não um `sleep` longo dentro da ferramenta, sujeito ao timeout de execução de 12 s.

O prazo nasce no instante de armação, não no fim da confirmação ouvida. O preflight calcula a folga da confirmação/trânsito; o recibo da chamada precisa provar voz de retorno antes do prazo e transição de espera por essa voz. Voltar 12 s depois de uma confirmação não garante, por si só, retorno dentro de uma espera armada por 20 s.

**Configuração a resolver:** [config.py](../../../src/voice_agent/config.py:173) declara 15 s de timeout, 8 s de aviso e máximo 2. O valor 15 é apenas armazenado em [idle_handler.py](../../../src/voice_agent/processors/idle_handler.py:54); o [monitor](../../../src/voice_agent/processors/idle_handler.py:212) governa janelas de aviso de 8 s e tenta terminar no segundo vencimento. Decidir e testar a semântica pública do campo antes de basear o roteiro nele; não mudar tempos silenciosamente para facilitar aprovação.

**Negativos autônomos:** espera sem chamada; duração inválida/excessiva; aviso antigo escapando; confirmação que estende prazo; expiração que prende idle; retomada por fala e por tecla; duas sessões; desconexão durante espera; resultado tardio; nenhum cancelamento de escrita externa. Reaproveitar [test_idle_cancellation.py](../../../tests/test_idle_cancellation.py) e [test_turn_detection.py](../../../tests/test_turn_detection.py), que hoje cobrem idle ordinário, não essa função.

**Fecha com:** A4.3 comprovado no pipeline e V3.W seguido de V3.4 no telefone. Esperar em silêncio e receber aviso comum não aprova espera explícita.

## G02 — teclado no transporte efetivamente usado

**Já existe:** [app.py](../../../src/voice_agent/app.py:790) usa `TwilioFrameSerializer`; a versão instalada desserializa uma tecla em `InputDTMFFrame`. Há binding de início de mídia e token por chamada em [app.py](../../../src/voice_agent/app.py:744).

**Falta integrar:** coletor por chamada/stream, delimitação, timeout/limite, atividade para idle/espera, entrega ao contexto/LLM e recibos. A [montagem ativa](../../../src/voice_agent/bot.py:558) não conecta esse percurso. O [DigitCollector legado](../../../src/voice_agent/transports/twilio_transport.py:91) não está no transporte ativo: exclui `#`, ignora `*` e seu método de timeout não é acionado naquele módulo.

**Contrato mínimo proposto:** preservar `raw="007#"`, `digits="007"`, `terminator="#"`; publicar uma entrada completa no delimitador. Não converter para número nem eliminar teclas repetidas pelo valor. Limitar buffer por sessão e prazo, classificar entrada incompleta e limpar no término. Teclas válidas contam como atividade e podem retomar espera; definir separadamente se devem interromper TTS. Para esta suíte, `#` encerra o código e precisa continuar representado na entrada bruta entregue.

Também conectar a validação de `streamSid` ao caminho ativo: [validate_twilio_stream_event](../../../src/voice_agent/media_session.py:76) está usado no transporte customizado; o serializador oficial inspecionado não faz essa conferência por evento. Isso identifica uma ligação a verificar/integrar, não demonstra vazamento entre chamadas.

**Negativos autônomos:** `00`/`007` preservados; `#` vazio/repetido; `*` com política explícita; buffer incompleto expirado; excesso/tecla inválida; duas sessões; outro stream; tecla após término; teclas durante ferramenta e durante espera. Reaproveitar [test_media_session.py](../../../tests/test_media_session.py) e [test_pipecat_integration.py](../../../tests/test_pipecat_integration.py), distinguindo que os testes do coletor legado exigem exclusão de `#` e não aprovam o novo contrato.

**Fecha com:** A4.4 e V3.D, desde tecla física até a geração LLM que consumiu a entrada completa e seu eco audível correto, sem nova fala do participante para dispará-la. Relacionar ID da entrada, requisição/geração e texto/áudio de saída. Reconhecimento genérico, resposta anterior pendente ou eco direto do coletor não aprovam a cadeia. Digitar `007#` como texto em T5 também não a cobre.

## G03 — silent B, continuação de ferramentas e idle

**Já existe:** Pipecat 1.7 dispõe de `FunctionCallResultProperties(run_llm=False, is_final=True, on_context_updated=...)`. O agregador atualiza o contexto antes da decisão de continuação. Silent A é comportamento de fala já exercitado em T7.

**Falta integrar:** política explícita por ferramenta/sessão e transmissão dessa decisão ao [callback](../../../src/voice_agent/tools/__init__.py:128). Atualmente ele entrega o resultado sem essas propriedades. Uma ligação ingênua traz dois problemas concretos:

- O [IdleHandler](../../../src/voice_agent/processors/idle_handler.py:100) marca espera pela resposta do bot após o último resultado; sem nova fala, o timer pode permanecer desarmado.
- No agregador instalado, uma ferramenta normal pode esperar as demais; se a silenciosa termina por último com `run_llm=False`, a continuação de todo o lote pode ser suprimida.

**Seleção proposta por invocação:** acrescentar ao schema da ferramenta de anotação um controle estruturado `response_mode: normal | silent_on_success`, com padrão `normal`. Não existe hoje. O LLM escolhe o segundo valor em V2.S; V2.1 continua normal na mesma sessão. O adaptador valida a opção e registra solicitado/efetivo, separando esse controle dos argumentos de negócio antes de chamar o destino. Não escolher pelo texto bruto da conversa nem por um override secreto do avaliador. Schema, validação, registro da invocação/replay e callback precisam concordar sobre o modo; a mesma invocação não pode ser repetida em outro modo para executar novamente.

**Contrato mínimo proposto:** somente resultado final conclusivo de uma ferramenta designada pode suprimir a continuação. Erro, indisponibilidade, cancelamento e incerteza conservam a resposta necessária. Contexto recebe o resultado uma vez. Decidir pelo lote completo: se há resultado normal que requer resposta ou entrada nova do participante, não silenciá-los porque o último callback é silent. Ao concluir silenciosamente, rearmar espera por entrada quando não houver outra ferramenta/fala/espera explícita pendente.

A [recuperação de resposta vazia](../../../src/voice_agent/processors/llm_empty_response.py:104) já reconhece turnos com ferramenta. Não desligá-la globalmente, nem fabricar fala para corrigir o idle; `skip_tts` também não elimina uma inferência desnecessária. O critério é a causa da nova geração, não só ausência de som.

**Negativos autônomos:** modo inválido, omitido ou não autorizado; mudança de modo num replay; lote normal/silent nas duas ordens; retorno intermediário; falha ou incerto indevidamente silenciado; nova fala durante a conclusão; callback duplicado; resultado após término; idle preso; janela silenciosa perturbada por aviso antigo. Reaproveitar [test_tool_result_callback.py](../../../tests/test_tool_result_callback.py), [test_llm_empty_response.py](../../../tests/test_llm_empty_response.py), [test_empty_llm_pipeline.py](../../../tests/test_empty_llm_pipeline.py) e os testes de idle. Preservar callback normal para as ferramentas que não optam por esse modo.

**Fecha com:** A4.2 e V2.S, incluindo prova de atualização de contexto, ausência de geração causada pelo retorno e consulta posterior sem repetir a escrita.

## G04 — fixtures, falhas e duas consultas atrasadas no pipeline real

**Já existe:** [TextSuiteAgent](../../../scripts/call_text_suite.py:294) substitui o dispatcher; somente calculadora, hora e data seguem handlers reais. CRM usa JSON. `read_fault` e `uncertain_next_task` são flags locais; não implementam atraso, TTL, armação atômica ou vínculo ao caso telefônico. O [launcher](../../../scripts/run_local.py:75) separa o modo textual e não oferece injetor de chamada.

**Falta integrar:** seleção confiável do destino de teste antes de `run_bot`, propagação na sessão e montagem dos [handlers reais](../../../src/voice_agent/bot.py:723), preservando [server.call_tool_async](../../../src/voice_agent/tools/server.py:770), argumentos, autoridade, classificação de efeito, execução e callback. Não trocar handlers num singleton global nem reaproveitar uma substituição do chat como se fosse mídia.

**Contrato mínimo proposto:** escopo imutável com rodada, cadeia, caso, chamada autorizada, ferramenta, origem, ordinal e ponto da falha; estados `armed/consumed/expired`, consumo atômico único e expiração. Outro contato/chamada ou capacidade não implementada falha sem acessar o destino operacional. Expirar a armação não apaga uma operação em andamento ou seu recibo.

O [prefetch](../../../src/voice_agent/context.py:154) consulta cliente, fatos, histórico e tarefas diretamente pelo servidor. Por isso “falhar a próxima leitura” global pode consumir a falha antes do participante falar. Separar `prefetch`, `llm`, `readback` e `post_call`; somente o caso LLM armado consome a injeção. O token de mídia com TTL em `app.py` protege mídia, não substitui esse controle de fixture.

V2.2 e V2.5 precisam de duas leituras distintas, sinal de entrada no handler e liberação limitada. Na primeira, receber correção e ouvir toda a resposta modificada. Na segunda, comprovar pendência no instante da queda e acompanhar o destino da operação. Reduzir timeout global ou depender de lentidão aleatória não atende ao requisito.

**Negativos autônomos:** falha consumida pelo prefetch/readback; reutilização/expiração; duas chamadas; resultado fora do caso; prazo atingido; fechamento com ferramenta ainda ativa; entrada preservada mas ignorada na resposta. O [teste de preservação de input](../../../tests/test_tool_call_input_preservation.py:99) é base útil, mas não gera a resposta corrigida; `_turn` do harness é sequencial.

**Fecha com:** A4.1/A4.5 e os cenários V2, com fonte, consumo e término do efeito registrados. Continua sendo um teste do pipeline com destino controlado, não certificação do CRM operacional.

## G05 — catálogo efetivo e envelope canônico de incerteza

**Já existe:** definição → schema → filtro de autorização em [server.py](../../../src/voice_agent/tools/server.py:338), adaptação em [tools/__init__.py](../../../src/voice_agent/tools/__init__.py:35) e registro no [LLM](../../../src/voice_agent/bot.py:438). O runtime possui sessão, digest, replay, bloqueio após incerteza e leituras de reconciliação em [_execution.py](../../../src/voice_agent/tools/_execution.py:416).

**Diferença confirmada:** o harness acrescenta `add_customer_fact`/`create_task` ao catálogo textual em [call_text_suite.py](../../../scripts/call_text_suite.py:239). Isso não habilita as ferramentas na chamada. A fixture devolve `execution_status`/`outcome`; o [envelope real](../../../src/voice_agent/tools/_execution.py:322) usa `operation_status`, `effect_status`, `attempt_id`, `uncertain` e `retryable`. T8 aprova a reação ao recibo que realmente recebeu, não a compatibilidade com um recibo diferente.

**Falta integrar/provar:** o catálogo, schema, política e handler de cada ferramenta requerida devem existir no runtime da rodada. Após persistir exatamente uma tarefa, produzir a falha no ponto ensaiado para que o próprio caminho de execução entregue o envelope canônico de incerteza ao callback/contexto. Não fabricar uma string “uncertain” diretamente no prompt, nem trocar o contrato para imitar a fixture antiga.

Contar separadamente invocações do modelo, entradas no handler e efeitos persistidos. Preservar o recibo original incerto mesmo depois que a leitura confirmou o efeito. `reported_complete` e texto “salvei” não substituem readback. O modelo deve reagir antes do caso seguinte e usar leitura antes de confirmar sucesso; mutação repetida fica bloqueada.

**Negativos autônomos:** tipos/enums/propriedades extras/obrigatórios; ferramenta não exposta; autoridade incorreta; replay da mesma invocação; mesma ID com outros argumentos; efeito tardio; nova mutação após incerto; leitura de reconciliação permitida. Reaproveitar [test_tool_timeout_uncertainty.py](../../../tests/test_tool_timeout_uncertainty.py) e [test_tool_timeout_runtime.py](../../../tests/test_tool_timeout_runtime.py:265). Os testes de harness que substituem `TextSuiteAgent` verificam o condutor, não toda a implementação do adaptador CRM.

**Fecha com:** A4.0/A4.1/A4.5 e V2.4, com schema efetivamente enviado, retorno canônico efetivamente incorporado e leitura independente da tarefa única.

## G06 — identidade, persistência e isolamento V2 → V3

**Já existe:** T9 cria outra instância ligada ao mesmo arquivo em [call_text_suite.py](../../../scripts/call_text_suite.py:651). Na telefonia, o contato inbound vem de `From` em [app.py](../../../src/voice_agent/app.py:606), outbound de `To` em [app.py](../../../src/voice_agent/app.py:925). Há prefetch e [pós-chamada](../../../src/voice_agent/bot.py:935).

**Falta integrar:** ambas as direções precisam resolver para a mesma identidade autorizada e chave persistente da fixture, com novo `call_sid`, sessão de execução e histórico por ligação. A preferência, anotação silent e tarefa têm marcadores distintos; a V3 lê antes de o participante fornecer qualquer valor novo. Prefetch pode recuperar dados normalmente; copiar mensagens ou injetar a resposta esperada não é recuperação.

A sessão de execução mantém tentativas em memória e uma nova sessão não herda automaticamente sua deduplicação/bloqueio. Isso não exige transformar o runtime numa plataforma distribuída; exige que o ensaio não atribua proteção entre chamadas ao que é local à sessão. Vincular o ID persistido, usar reconciliação por leitura e verificar contagem no destino. Isolar também resumo/transcrição de pós-chamada para não alterar a fixture indevidamente nem escapar para CRM operacional.

**Negativos autônomos:** outro telefone/cadeia não encontra o estado; diferença de formatação de telefone não cria outro cliente de teste; nova sessão não recebe histórico manual; prefetch e pós-chamada não criam tarefa extra; tarefa ausente não vira sucesso; V3 não regrava preferência do exercício. Reaproveitar [test_crm_phone_alias_scope.py](../../../tests/test_crm_phone_alias_scope.py), [test_post_call_uncertainty.py](../../../tests/test_post_call_uncertainty.py) e os contratos de sessão em [test_tool_timeout_uncertainty.py](../../../tests/test_tool_timeout_uncertainty.py:1158).

**Fecha com:** A4.5 e V3.R/V3.6 após término confirmado da V2, leitura correta e contagem final independente.

## G07 — evidência causal e recibos da rodada

**Já existe:** [JsonlCallEventObserver](../../../src/voice_agent/observability/call_events.py:195) registra transcrição, marcos de LLM/TTS, início/fim de ferramentas, áudio e término. O [evento de ferramenta](../../../src/voice_agent/observability/call_events.py:334) contém identificação e `is_final`. A exclusão de argumentos/resultados é intencional, coberta por [test_latency_event_capture.py](../../../tests/test_latency_event_capture.py:196). Há gravação local e replay de latência.

**Falta para os novos critérios:** provar o conteúdo do retorno recebido pelo modelo, sua incorporação ao contexto, modo/causa da decisão de continuação, estado de espera, sequência DTMF, origem/consumo da injeção e contagem de efeito. O observador guarda o primeiro conteúdo LLM e texto TTS, não uma captura completa de todas as requisições e respostas do modelo equivalente ao harness textual.

**Contrato mínimo proposto:** recibo exclusivo da rodada sintética, com `run_id`, caso, chamada, origem, turno, geração/fala, `tool_call_id`, `attempt_id`, modo, finalização, status do resultado, atualização de contexto, decisão/motivo de continuação e referência ao efeito. Acrescentar eventos de espera armada/retomada/expirada e código recebido/entregue, com relógio e fronteira. Guardar payloads sintéticos necessários ou referências verificáveis a eles, preservando a proteção dos logs gerais.

Para silent B, relacionar modo por invocação e conclusão/contexto com ausência de geração atribuída ao retorno, distinguindo geração motivada por fala nova ou lote misto. Para V2.2, relacionar input durante pendência, contexto da continuação, resposta e fala modificada. Para incerteza, relacionar efeito conhecido pelo avaliador, retorno incerto visto pelo LLM e consulta de reconciliação, sem reescrever o passado como sucesso. Para DTMF, ligar a entrada completa à geração que a consumiu e ao eco falado correto; para espera, ligar armação/prazo à retomada real, sem misturar origens de relógio.

**Negativos autônomos:** evento sem identidade; callback duplicado; registro fora de ordem; artefato parcial; contexto não atualizado; silêncio com inferência ainda executada; contador de handler confundido com efeito; segredo/dado externo vazando no recibo. Reaproveitar [test_call_observability.py](../../../tests/test_call_observability.py), [test_latency_event_capture.py](../../../tests/test_latency_event_capture.py) e [test_latency_replay.py](../../../tests/test_latency_replay.py).

**Fecha com:** A4.7 e recibos completos por critério; ausência de evidência gera `INCONCLUSIVE`, não um PASS por inferência.

## G08 — composição do ensaio autônomo e preflight v4

**Já existe:** launcher textual, scripts de diagnóstico/síntese/replay e testes locais de ferramentas, turnos, STT/TTS, idle e lifecycle. [run_local.py](../../../scripts/run_local.py:75) não oferece a campanha de falhas de voz; `--check-config` valida demo, e `--demo-env` altera prompt/catálogo.

**Falta preparar:** entrada específica ou procedimento reproduzível para compor A4.0–A4.7 no pipeline escolhido, reaproveitando os componentes existentes. Deve congelar o perfil, armar casos, executar os negativos sem participante, demonstrar janelas e produzir manifesto/recibos. Um runner genérico de todas as versões não é necessário para liberar as três chamadas.

Falhas STT/LLM/TTS e rede devem ser induzidas em alvos/adaptadores controlados por sessão, antes de efeitos reais indesejados. Demonstrar recuperação do próximo turno com o perfil selecionado. Provas de outro modelo/engine ou testes chamados “integration” que usam doubles não substituem esse vínculo. Para ruído/pausas/números em STT, manter gravações e transcrição de referência; ASR de uma voz sintética não prova toda fala humana.

**Base reaproveitável:** [test_cartesia_stt.py](../../../tests/test_cartesia_stt.py), [test_local_tts_service.py](../../../tests/test_local_tts_service.py), [test_local_tts_protocol.py](../../../tests/test_local_tts_protocol.py), [test_empty_llm_pipeline.py](../../../tests/test_empty_llm_pipeline.py), [test_tts_leading_silence.py](../../../tests/test_tts_leading_silence.py) e os testes de tools. Isso é inventário de apoio, não reexecução ou declaração de cobertura real de todos os provedores.

**Fecha com:** matriz A4 e configuração efetiva, negativos aprovados, fonte/mocks declarados e janelas que cabem no orçamento. Se um cenário não couber, resolver o desenho antes da chamada; não estender a rodada humana sem registro.

## G09 — telefonia, percepção e término: pendência de prova

**Já existe:** rotas e serialização de mídia, gravação local ao final em [bot.py](../../../src/voice_agent/bot.py:907), `end_call` com término gracioso, cancelamento na [desconexão](../../../src/voice_agent/bot.py:797) e [callback de status](../../../src/voice_agent/app.py:940). Não há evidência nesta revisão de que essas partes precisem ser reimplementadas.

**Falta verificar na rodada:** configuração/rota pública/destinos corretos, áudio nos dois sentidos, despedida não cortada, término físico após as três condições, artefatos salvos e efeito final de trabalho pendente. Registrar status terminal do provedor mesmo que a sessão local já tenha sido removida, usando captura do callback ou consulta ao provedor quando necessário.

O [visualizador](../../../src/voice_agent/observability/latency_viz.py:545) declara `local_transport_handoff` e `remote_playback_measured=False`. WAV local e `BotStartedSpeaking` não medem a reprodução no celular. Pronúncia/cortes precisam da escuta humana; tempo acústico exato requer captura no ponto de escuta com relógio comum. Essa diferença é um limite de medição conhecido, não um defeito a “corrigir” mudando o nome da métrica.

**Fecha com:** V1–V3, evidência do provedor, observação humana e relatório por fronteira. Testes locais de [lifecycle](../../../tests/test_call_lifecycle.py) e [gravação](../../../tests/test_recording.py) continuam úteis, mas não aprovam o telefone.

## Ordem de integração e critérios de entrega

| Entrega | Dependências e trabalho | Evidência para avançar |
| --- | --- | --- |
| 1 — perfil, escopo e dados | G04/G05/G06: definir fixture por cadeia/chamada/origem, catálogo e envelope real; incluir prefetch/pós-chamada no isolamento | Dispatcher real acessa somente dados sintéticos; caso errado não consome falha; V2/V3 resolvem mesma cadeia |
| 2 — recibos mínimos | G07 sobre a sessão da entrega 1 | Captura mostra escolha, argumentos/resultado controlados, contexto, efeito e causa da continuação sem alterar logs gerais |
| 3 — controles de chamada | G01/G02/G03; podem ser desenvolvidos separadamente, com interface comum de estado da sessão | Negativos de espera, teclado, silent B, lote misto e idle passam no pipeline |
| 4 — falhas e concorrência | G04/G05/G06 com controles/recibos prontos | Escrita incerta real, duas leituras atrasadas, resposta corrigida e sessão nova comprovadas |
| 5 — ensaio final sem participante | G08 e preflight G09 | A4.0–A4.7 completos, janelas preenchidas, estimativas medidas e perfil preservado |
| 6 — três chamadas | V1 → V2 → V3, dentro do orçamento | Todos os critérios obrigatórios avaliados, incluindo prova física de término e observação humana |

Cada entrega deve reaproveitar mecanismos existentes e manter mudanças pequenas. A entrega atual é documental: a especificação e o levantamento dos gaps estão concluídos; as integrações e suas verificações ainda precisam acontecer.

## Veredito de prontidão por chamada

- **V1:** roteiro completo, funcionalidades básicas presentes; falta preflight/captura e comprovação acústica/telefônica. `BLOCKED_PREPARATION` para a rodada final enquanto A4.7 não estiver demonstrado.
- **V2:** depende de silent B e do adaptador de fixtures/falhas/recibos/persistência. `BLOCKED_INTEGRATION`; comportamento textual aprovado não remove esses bloqueios.
- **V3:** depende de espera explícita e DTMF, além do estado realmente produzido pela V2. `BLOCKED_INTEGRATION`; o trecho básico de reconhecimento/encerramento pode ser diagnosticado separadamente, sem aprovar o conjunto.

O relatório conserva as pendências das extensões X1–X9 na suíte: outros provedores, transferência, entrega externa, outras vozes, retenção e longa duração têm qualificação própria. Não foram auditados aqui como se fossem parte obrigatória dessas três chamadas. Nenhuma dessas lacunas é fechada pela mera publicação desta documentação.

## Conferência da entrega documental

Foram conferidos os 22 casos telefônicos, oito gates autônomos, nove gaps, destino dos 33 casos originais/23 passos da v2/nove extensões, referências locais e consistência dos orçamentos. Revisões de leitura separadas examinaram controles de chamada e fixtures/continuidade; os ajustes sobre seleção do modo silencioso, origem do prazo de espera e causalidade do DTMF foram incorporados. O cartão v3 foi preservado. Nenhum resultado funcional novo é atribuído a essa conferência.
