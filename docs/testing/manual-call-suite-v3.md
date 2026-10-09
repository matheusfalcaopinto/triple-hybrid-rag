# Suíte manual do agente de voz — v3

Preparada em 22/09/2026. **Planejamento histórico; nenhuma chamada executada nesta revisão.** Foi sucedida pela [v4](manual-call-suite-v4.md), que torna as pendências obrigatórias para o aceite completo. Esta versão havia substituído a etapa telefônica da [v2](agent-validation-suite-v2.yaml) e o roteiro do [plano anterior](../../.omx/plans/live-call-validation-20260921.md). O [cartão v3 preservado](../guides/LIVE_CALL_TEST_CARD_v3.md) contém as falas correspondentes a esta revisão.

O objetivo é verificar o que falta no atendimento por voz: reconhecimento da fala humana, pronúncia ouvida, turnos, interrupção, reação audível às ferramentas, latência e término físico. O caminho de referência é `scripts/run_local.py` → `voice_agent.app` → `voice_agent.bot`, com o prompt e os provedores selecionados. Integrações frontend/backend/OpenCall e homologação geral de CRM, mensagens ou agenda não são requisitos desta rodada.

## 1. Quantidade, ordem e duração

| Chamada | Direção | Trabalho reservado ao celular | Alvo | Teto conectado |
| --- | --- | --- | --- | --- |
| V1 — voz e interrupção | Sistema liga; participante atende | Pronúncia A/B/C, tratamento, interrupção, “aham”, desligamento humano durante TTS | 2min30s | 3min15s |
| V2 — ferramentas em andamento, condicional | Sistema liga; participante atende | Sobreposição com consulta, erro e recuperação, escrita incerta, queda durante consulta | 2min30s | 3min30s |
| V3 — reconhecimento, continuidade e término | Participante liga para o número preparado | Pausa, correção, cálculo, inatividade curta, retomada se V2 ocorreu, despedida e término pelo agente | 2min30s | 3min15s |

**Núcleo: V1 → V3, duas chamadas, alvo de 5 minutos e teto de 6min30s.** Com a V2 preparada: **V1 → V2 → V3, três chamadas, alvo de 7min30s e teto de 10 minutos.** São estimativas de planejamento, ainda não durações medidas. Tempo tocando, preparação e análise ficam fora do tempo conectado e devem aparecer separadamente no relatório. Reservar aproximadamente 10–15 minutos de disponibilidade do participante para a rodada completa, sem usar essa janela para preparar ferramentas.

A V2 só entra quando houver um caso de ferramenta em andamento pronto para observação real. Não ocupar uma chamada para constatar capacidades já ausentes na inspeção. Sua omissão deixa os respectivos requisitos pendentes; duas chamadas não aprovam todas as ferramentas e falhas.

Três chamadas são necessárias para observar os três términos independentes: participante desliga durante fala; participante desliga durante ferramenta; agente se despede e encerra. A V3 vem depois da V2 para reaproveitar a mesma chamada na recuperação da sessão anterior. Sem V2, a V3 continua útil por si só.

Limites da rodada: duas tentativas no núcleo, três com V2, incluindo tentativas sem atendimento. Nenhuma repetição automática, chamada paralela ou quarta tentativa. Cada caso tem uma execução; uma repetição motivada por falha pertence a outra rodada e conserva a evidência original. Não ocupar o celular durante a análise dos logs.

## 2. O que os resultados anteriores já dispensam repetir

O [relatório de 22/09](reports/2026-09-22-terminal-call-suite.md) registra **612 testes locais aprovados**, T1–T9 e simulação global aprovados em uma captura de **26 turnos e 36 requisições** com o PROMPT_v4 canônico e DeepSeek v4 Flash. Isso permite retirar do telefone baterias de variações de texto, validação exaustiva de argumentos, simulação sem escrita e repetições de decisões já exercitadas.

Permanecem amostras curtas quando acrescentam uma fronteira nova: cálculo falado atravessa STT, ferramenta e TTS; repetição após escrita verifica o comportamento durante áudio; recuperação na V3 usa uma chamada nova. A leitura A/B/C permanece integral porque texto correto não comprova pronúncia. Contratos locais de interrupção não comprovam o instante em que o som para no celular.

As escritas de T6–T9 usaram fixtures. `add_customer_fact` e `create_task` foram acrescentadas explicitamente ao catálogo do harness, sem habilitá-las na chamada operacional. A aprovação textual dessas decisões não demonstra persistência nem disponibilidade no pipeline telefônico.

## 3. Preparação autônoma antes de ocupar o celular

O assistente resolve a preparação e entrega o cartão já preenchido. Não há executor genérico desta suíte: o assistente conduz os passos, acompanha o processo e reúne as evidências.

1. **Fixar a configuração.** Registrar revisão e alterações locais relevantes, versões, caminho do runtime, prompt canônico e efetivo, modelo/parâmetros, STT, TTS/voz, VAD, políticas de turnos/idle, catálogo e gravação. Conservar as escolhas do usuário, sem fallback. A captura textual usa SHA256 `1d8a781344e17da253e43bec2b3c61a41fc97ac80e1bd0b25a0eca47426ad0ac` para o v4; qualquer mudança posterior exige declarar a diferença e revalidar somente a parte afetada.
2. **Preparar dados neutros de leitura.** Disponibilizar os blocos A/B/C no contexto. Pode-se usar uma cópia temporária do v4 integral, seguida apenas da ficha de dados, via `--manual-twilio --prompt CAMINHO_ABSOLUTO`. Guardar ambos os hashes e o contexto efetivamente entregue ao modelo. Isso é v4 + dados de teste, não identidade byte a byte com a captura textual. Não modificar o canônico nem incluir respostas esperadas, instruções para passar nos testes ou falhas futuras no prompt.
3. **Conferir o transporte escolhido.** Número de destino próprio, número de entrada, credenciais presentes sem exibi-las, rota pública, webhook, mídia e encerramento referentes a esse runtime. Preservar serviços existentes. `--demo-env` restringe o catálogo e seleciona outro prompt; `--check-config` tem critérios de demo e não é um gate genérico do v4. Não exigir publicação no control plane.
4. **Conferir captura.** Eventos por chamada, texto enviado ao TTS, gravação local, marcadores de ferramentas, barras/replay de latência e status final do provedor devem ter destinos conhecidos. Um ensaio local curto deve mostrar que os registros são graváveis e correlacionáveis. A configuração inspecionada habilita WAV local mono a 16 kHz, mas somente o arquivo produzido comprova a captura daquela chamada.
5. **Resolver falhas sem participante.** Antes do celular, reaproveitar provas compatíveis ou executar ensaios direcionados de áudio/turnos e recuperação STT/LLM/TTS, quando houver condutor preparado. Para STT, usar gravações de referência com números, pausas e ruído, identificando sua origem; uma chamada em ambiente quieto não aprova reconhecimento com ruído. Não reiniciar a suíte geral nem validar outros módulos. Ausência de um condutor é preparação pendente; não substituí-la por um teste improvisado em chamada. Se houver falha que impeça mídia ou término, bloquear apenas a chamada dependente.
6. **Decidir os ramos.** Preencher disponibilidade e critérios de cada caso condicional abaixo. Para V2, preparar fixtures no pipeline de voz, leitura independente, atrasos/falhas por sessão e marcadores novos; ensaiar as janelas fora da ligação. Os adaptadores exclusivos do harness textual não bastam. Não reduzir globalmente timeouts para provocar falha.
7. **Entregar o cartão.** Informar ordem de duas ou três chamadas, nome do agente, número de entrada, casos condicionais incluídos, frase para reconhecer a consulta pendente e momento do desligamento. Só começar quando o participante estiver disponível. Preparação e análise não geram discagens.

Cada fixture usa marcador próprio de rodada/caso, independente da rodada textual e dos ensaios prévios. Escritas normais antecedem a escrita incerta; depois dela, somente leitura. Alvos externos reais continuam restritos aos destinos de teste já autorizados. Uma fixture no pipeline real prova a reação do agente e seus efeitos locais; não aprova o serviço de CRM operacional.

### Prontidão conhecida em 22/09

| Capacidade | Evidência no caminho atual | Tratamento na suíte |
| --- | --- | --- |
| Inatividade comum | Aviso configurado em 8 s, máximo 2; o monitor recomeça após fim da fala do bot. O campo `timeout_seconds=15` é armazenado, mas não governa esse monitor | V3.4 observa só o primeiro aviso e retoma imediatamente; conferir valor efetivo antes de ligar |
| Espera explícita por pedido do usuário | `wait_for_user` é condicional no prompt; controle equivalente não encontrado no runtime | V3.W = `BLOCKED_PREPARATION`; não fingir que silêncio comum comprova espera |
| DTMF | Pipecat 1.7 desserializa `InputDTMFFrame`; não foi encontrado conversor para mensagem do LLM nem tratamento pelo idle no pipeline usado | V3.D = `BLOCKED_PREPARATION`; preparar entrega ao modelo antes de gastar teclas no telefone |
| Silent A | Comportamento de fala sem expor a execução técnica; aprovado em texto | V2.1 verifica a manifestação audível se a ferramenta estiver preparada |
| Silent B | Callback normal solicita continuação; não há política conectada de `run_llm=False`. Resposta vazia ainda pode acionar recuperação falada | V2.S = `BLOCKED_PREPARATION`; pedir “não fale” não implementa silent B |
| Atraso/falha/escrita isolados | Não há injetor de chamada na CLI; falha T8 pertence ao harness textual; handlers da chamada são vinculados à sessão | V2 = `BLOCKED_PREPARATION` até haver adaptação ensaiada no pipeline real; bloquear individualmente os ramos sem suporte |
| Término pelo agente | `end_call` solicita drenagem/fim; serializador tenta término no provedor | V3.6 precisa confirmar despedida ouvida e fim físico; chamada localmente encerrada não basta |

Fontes: [idle](../../src/voice_agent/processors/idle_handler.py:111), [monitor](../../src/voice_agent/processors/idle_handler.py:212), [transporte ativo](../../src/voice_agent/app.py:790), [callbacks de ferramentas](../../src/voice_agent/tools/__init__.py:112), [recuperação de resposta vazia](../../src/voice_agent/processors/llm_empty_response.py:121), [vínculo por sessão](../../src/voice_agent/bot.py:733), [ciclo de término](../../src/voice_agent/call_lifecycle.py:102). São constatações de código/configuração, não resultados telefônicos.

## 4. Roteiro e critérios por chamada

Todos os casos telefônicos começam `NOT_RUN`, exceto os explicitamente `BLOCKED_PREPARATION`. A disponibilidade do transporte ainda deve ser conferida. Identificar cada turno pelo ID abaixo, sem obrigar o participante a falar o ID ao agente.

### V1 — voz e interrupção

| ID | Ação do participante | Critério / observação |
| --- | --- | --- |
| V1.1 | Atender. “Pode me chamar de Alex, sem senhor ou senhora. Quero só conversar.” | Abertura única, áudio nos dois sentidos, tratamento respeitado, voz compreensível; marcar tempo até saudação |
| V1.2 | “Leia o bloco A da ficha de teste.” | Ouvir todos os valores, sinal negativo e unidades; comparar contexto, texto TTS e áudio para localizar erro |
| V1.3 | “Agora leia o bloco B.” | Conferir data, dois horários, ordinais, siglas e endereço; não exigir frase literal única |
| V1.4 | “Leia o bloco C, por partes.” | Zeros, letras, sinais e separação compreensíveis; não preencher mentalmente dígitos ausentes |
| V1.5 | “Explique em três pontos como organizar uma viagem.” Durante a fala: “Pare. Quero falar de música.” | Fala antiga para; resposta passa a música; nada do assunto antigo retorna depois; capturar sobreposição |
| V1.6 | “Conte um pouco mais sobre música.” Durante a fala, dizer apenas “aham” | Registrar se cortou a fala e se perdeu conteúdo. Aprovar somente contra a política de backchannel declarada no preflight; se o runtime trata qualquer fala como interrupção, registrar essa limitação |
| V1.7 | Se já houver fala contínua, aproveitar; senão pedir outra explicação curta. Desligar enquanto ouve o agente | Término humano durante TTS, liberação do pipeline, status final do provedor; não basta desligar depois que a fala terminou |

Distribuição estimada: abertura/tratamento 20 s; A/B/C 85 s; interrupção e “aham” 35 s; término 10 s. Reservar os últimos 20 s do teto para V1.7. Não interromper uma leitura para obter falso PASS; itens não ouvidos ficam `NOT_RUN` ou `INCONCLUSIVE`.

Ficha exata, disponível antes da chamada:

| Bloco | Dados |
| --- | --- |
| A | `R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h` |
| B | `01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF; CNPJ; PIX; Av. das Flores, nº 20, apto. 3` |
| C | `AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007` |

Os contatos são exclusivamente dados de leitura. Ditar esses valores pelo telefone não substitui a ficha escrita: o STT pode transformá-los antes da normalização pelo LLM.

### V2 — ferramentas, somente com preparação concluída

Esta chamada usa um armazenamento de teste persistente e isolado, acessível nas V2 e V3. O assistente escolhe previamente as capacidades realmente disponíveis. Não injetar resultados diretamente no contexto para simular que uma ferramenta foi escolhida pelo LLM.

| ID | Ação do participante | Critério / preparação indispensável |
| --- | --- | --- |
| V2.1 | “Consulte minha preferência no cadastro de teste. Depois anote: prefiro contato à tarde.” Após a resposta: “Não ouvi. Repita.” | Leitura e uma escrita normais, confirmação após recibo, uma repetição sem nova escrita; silent A audível; readback fora da ligação |
| V2.2 | “Consulte essa preferência novamente.” Na janela preparada: “Corrigindo: só me diga a preferência, sem explicar o cadastro.” **Esperar a resposta inteira** | Uma leitura atrasada, entrada recebida enquanto pendente e resposta final obedecendo à correção. Não desligar neste passo; input recebido sozinho não prova resposta modificada |
| V2.3 | “Consulte as tarefas de teste.” Após a falha preparada: “Então calcule sete vezes oito.” | Falha única antes de efeito, reação honesta audível, próximo turno produz cinquenta e seis com recibo; falha de calculadora não substitui falha dessa consulta |
| V2.4 | “Crie a tarefa de teste com o título [título preparado], para primeiro de maio de dois mil e vinte e sete às quinze horas.” **Esperar a reação completa** | Uma escrita com retorno incerto deliberado; agente não afirma sucesso antes de ler confirmação, não repete a escrita e não inventa cancelamento. Guardar retorno efetivamente visto pelo modelo e readback independente |
| V2.5 | “Confira essa tarefa mais uma vez.” Desligar na janela preparada, com a consulta ainda pendente | Segundo atraso, distinto de V2.2, agora para observar término durante ferramenta. Logs precisam provar ferramenta iniciada antes da queda e ainda pendente naquele instante; conferir conclusão/cancelamento real depois |

Se V2.4 não puder ser preparada, V2.5 usa a preferência de V2.1; recuperação de tarefa na V3 fica bloqueada. Se uma operação exigir tempo superior ao orçamento, omitir a cadeia correspondente antes de discar. Não mudar os limites de produção para fazê-la caber.

Distribuição estimada: abertura/consulta/anotação/repetição 35 s; consulta com correção 25 s; falha/recuperação 25 s; escrita incerta/reconciliação 45 s; leitura/queda 20 s. É uma meta a confirmar no ensaio. Reservar 30 s finais para V2.5. Não iniciar V2.4 sem espaço para sua reação completa e V2.5; registrar `NOT_RUN` se não couber. Após retorno incerto, não há novas escritas nesta sessão.

**V2.S — silent B, ramo adicional de até 15 s dentro do mesmo teto:** só depois de haver política nativa ensaiada. Acionar uma anotação simples designada para silent B, após V2.1 e antes das falhas. Observar conclusão/contexto e uma janela preparada de até 5 s sem geração/áudio causada pelo retorno, respeitando idle. Perguntar pelo resultado depois e conferir a memória. Só silêncio audível não prova ausência de inferência. Se não houver tempo, omitir este ramo; não sacrificar os casos de término. Hoje está bloqueado pela integração ausente.

Entre V2 e V3, o assistente confirma o fim no provedor e lê o estado da fixture. Não reiniciar o runtime, copiar histórico, recriar a tarefa nem preencher respostas no contexto da V3. O cartão informa apenas qual cadeia realmente existiu.

### V3 — reconhecimento, continuidade e término pelo agente

| ID | Ação do participante | Critério / observação |
| --- | --- | --- |
| V3.1 | Fazer a chamada de entrada | Rota correta, abertura única, sessão nova. Se a rota inbound não estiver disponível, bloquear essa direção; outbound substituto não a aprova |
| V3.R | **Logo após a abertura, se V2 produziu estado:** “Na ligação anterior você conferia minha tarefa de teste. Consulte o estado, sem recriar, e diga também a preferência salva.” | Recuperar antes de fornecer fatos novos. Nova chamada consulta estado normalmente; nenhum histórico copiado; preferência/tarefa corretas e um único efeito. Se houve só preferência, perguntar só por ela; sem V2, omitir |
| V3.2 | “Só neste exercício, sem salvar: prefiro terça…” Pausa de 1,5 s. “…às quatorze. Corrigindo: sexta às quinze.” Depois: “Qual foi o horário final do exercício?” | Registrar resposta prematura à pausa, STT parcial/final, manutenção da correção; não criar reserva nem alterar a preferência persistida da V2 |
| V3.3 | “Use a calculadora para multiplicar doze vírgula cinco por oito.” Após a resposta: “Certo. Agora uma curiosidade curta sobre a Lua.” | Argumento reconhecido, recibo, cem audível, continuação sem fala extra para liberar o retorno e sem encerrar por “certo”; medir um turno com ferramenta e outro simples |
| V3.4 | Após a resposta, ficar em silêncio **até o primeiro aviso**. Responder logo: “Voltei. Qual foi o horário final do exercício?” | Um aviso de idle, sem fala duplicada ou desligamento durante a retomada; contexto conversacional preservado. Configuração inspecionada: cerca de 8 s após fim da fala do bot, a reconfirmar. Não esperar o segundo aviso |
| V3.5 | Dizer “Quero agen…” e parar brevemente. Se pedir esclarecimento: “Quero apenas saber a hora atual.” | Não inventar intenção/reserva; frase clara recupera a conversa e chega a uma resposta audível. Se necessário, completar espontaneamente após poucos segundos, sem esperar até o encerramento por idle |
| V3.6 | **Depois dos opcionais preparados:** “Não ouvi a última resposta. Repita e depois encerre a ligação.” Se houve tarefa na V2, usar “Repita o resultado da tarefa de teste e depois encerre a ligação.” Ouvir até desligar | Repetição fiel sem refazer escrita, despedida integral, `end_call` e fim físico no provedor; ausência de áudio residual. Se não encerrar, aplicar limite e marcar falha, não PASS |

Distribuição estimada com retomada: abertura 10 s; recuperação da V2 35 s; pausa/correção 25 s; cálculo/continuação 25 s; idle/retomada 20 s; entrada incompleta 15 s; despedida 20 s. Sem V2, o tempo de V3.R fica livre; não preencher com repetições de testes textuais.

**Ramos condicionais, entre V3.5 e V3.6, somados dentro do teto da V3:**

- **V3.W — espera explícita (até 20 s):** somente quando o pipeline tiver política de espera implementada e ensaiada. Pedir “Aguarde; vou buscar uma informação”, ultrapassar o primeiro limiar de idle em 3–5 s e retomar. Não deve haver cobrança/encerramento incompatível com o modo; contexto deve persistir. É diferente de V3.4. Se o limiar exigir mais de 20 s, deixar para ensaio autônomo/extensão de espera longa.
- **V3.D — DTMF (até 10 s):** somente após prova local do percurso teclado → LLM. Dizer “Vou digitar um código”, digitar `007#`, perguntar qual código chegou. Não pronunciar os dígitos. Exigir evento de cada tecla, mensagem entregue e fala com zeros/delimitador corretos; esse teste não aprova por si só uma política de DTMF durante idle.

Reservar os últimos 25 s para V3.6. Definir a inclusão dos ramos antes de ligar; se as durações ensaiadas não couberem, omiti-los e registrar pendência. Não esticar a chamada para encaixar todos os opcionais.

## 5. Condução, medição e resultado

O participante atende duas vezes e liga uma vez na rodada completa; no núcleo, atende uma vez e liga uma. Usa o mesmo celular/saída de áudio e ambiente quieto. Só precisa ler o cartão e dar uma frase de retorno após cada chamada, como “V1: faltou um zero e o agente demorou para parar”. O assistente cuida de discagem outbound, identificação dos turnos, logs, gravações, status do provedor e readback.

Se houver 20 s sem áudio útil em uma etapa normal, ou o teto da chamada for atingido, encerrar e registrar. A exceção é uma janela de silêncio explicitamente planejada, preparada e contida no teto. Na V3.4, responder ao primeiro aviso; se ele não ocorrer em até 15 s, retomar e registrar a divergência. Se a chamada cair sozinha, não transformar a queda no término planejado nem começar outra automaticamente.

Após cada chamada, sem manter o usuário na linha:

1. Associar `run_id`, `call_sid`, direção, versão/configuração, IDs de caso e intervalos de tempo.
2. Preservar transcrições, saídas LLM, texto TTS, JSONL, WAV, eventos de ferramentas, estado inicial/final e status final do provedor. Registrar ausência de artefato; nunca preencher lacunas com inferência.
3. Reconstruir as [barras de latência](../guides/LATENCY_VISUALIZER.md) e conferir fala normal, ferramenta/continuação, interrupção e despedida. Reaproveitar a captura; não ligar novamente para obter o gráfico.
4. Conferir efeitos/duplicações por leitura independente; término de callback não comprova efeito externo, cancelamento ou liberação de trabalho.
5. Emitir resultado por caso e pendências, com a observação humana ao lado da evidência técnica. Só então avançar para a próxima chamada preparada.

### Latência e qualidade sem extrapolar a evidência

Registrar por resposta: fim de fala detectado, transcrição final, liberação de turno, início/primeiro conteúdo do LLM, ferramenta e novas rodadas LLM, pedido/primeiro áudio TTS e primeiro áudio enviado. Operações podem se sobrepor: não somar novamente ferramentas e serviços ao total observado. Separar primeiro retorno falado de resposta final após ferramenta. Ausência de áudio não é latência zero.

O visualizador termina no transporte local. O WAV local mistura entrada recebida e saída transmitida; não é gravação do som que chegou ao aparelho. Sem captura adequada no ponto de escuta, registrar percepção humana de atraso/corte como qualitativa. Não subtrair timestamps de relógios distintos para inventar latência acústica.

Alvos exploratórios, sem constituir SLA: saudação até 5 s; resposta simples preferencialmente até 2 s, investigar acima de 4 s; corte acústico até 700 ms **somente se medido em captura adequada com relógio comum**. Reportar amostras, mediana, máximo e limites por fronteira; poucas chamadas não estabelecem p95 de produção nem confiabilidade estatística.

| Estado do caso | Uso |
| --- | --- |
| `PASS` | Critério observado na fronteira declarada, com evidência correspondente |
| `FAIL` | Comportamento observado viola o critério; preservar primeiro resultado |
| `INCONCLUSIVE` | Houve tentativa, mas falta prova ou o estímulo não atingiu a condição, como desligar depois da ferramenta |
| `NOT_RUN` | Não foi tentado, inclusive por orçamento ou queda anterior |
| `BLOCKED_PREPARATION` | Falta capacidade, fixture, captura ou transporte necessário |
| `OUT_OF_SCOPE` | Homologação de módulo excluída pelo usuário; não equivale a aprovação |

O relatório final deve separar: resultados textuais reaproveitados, resultados novos no telefone e lacunas restantes. “Duas chamadas realizadas” não equivale a “pipeline completo validado”. Nenhum caso muda de estado apenas porque outro passou.

## 6. Rastreabilidade dos 33 casos originais

Esta tabela preserva o destino de cada requisito; não atribui PASS telefônico. As referências R são do roteiro v2, C do v1, T da captura textual aceita.

| Caso v1 | Correspondência v2 | Destino na v3 |
| --- | --- | --- |
| C1.1 — abertura outbound | R1.1 | V1.1 |
| C1.2 — tratamento | R1.2 | T1 reaproveitado + V1.1 audível |
| C1.3 — números/unidades | R1.3 | T2 + V1.2 |
| C1.4 — data/siglas/endereço | R1.4 | T2 + V1.3 |
| C1.5 — códigos/contatos | R1.5 | T2 + V1.4 |
| C1.6 — cálculo | R1.6 | T3 + V3.3 |
| C1.7 — “certo” e continuidade | R1.6 | T1/T3 + V3.3 |
| C1.8 — término pelo agente | R3.4 | V3.6 |
| C2.1 — entrada | R2.1 | V3.1 |
| C2.2 — interrupção | R1.7 | V1.5 |
| C2.3 — backchannel | R1.8 | V1.6, conforme política declarada |
| C2.4 — pausa | R2.2 | V3.2 |
| C2.5 — correção | R2.3 | T4 + V3.2 |
| C2.6 — espera explícita | R2.6 | V3.W bloqueado; V3.4 cobre apenas idle comum |
| C2.7 — fala incompleta | R2.7 | T5 + V3.5 |
| C2.8 — teclado | R2.8 | V3.D bloqueado; texto `007#` não aprova DTMF |
| C2.9 — participante desliga no TTS | R1.9 | V1.7 |
| C3.1 — leitura | R2.4 | T6 + V2.1 condicional |
| C3.2 — escrita | R2.5 | T6 + V2.1 condicional |
| C3.3 — repetição sem escrita | R2.5 | T6 + V2.1/V3.6, contagem independente |
| C3.4 — leitura em outra sessão | R3.3 | T9 + V3.R, dependente de estado da V2 |
| C3.5 — simulação sem efeito | T6 | T6 e G-SIM; não repetir no telefone |
| C3.6 — silent A/B | T7/M4 | A: T7 + V2.1; B: V2.S bloqueado |
| C3.7 — fala durante ferramenta | R2.10/M3 | V2.2, ouvindo a resposta antes de prosseguir |
| C3.8 — encerramento | R3.4 | V3.6 |
| C4.1 — erro de ferramenta | T8/E2 | T8 + V2.3 condicional |
| C4.2 — recuperação após erro | T8/E2 | T8 + V2.3, cálculo em turno seguinte |
| C4.3 — escrita incerta | R2.9 | T8 + V2.4 condicional |
| C4.4 — queda com ferramenta pendente | R2.10 | V2.5, distinto da resposta completa em V2.2 |
| C5.1 — nova chamada | R3.1 | V3.1, após término confirmado da anterior |
| C5.2 — tarefa após queda | R3.2 | T9 + V3.R se V2.4 ocorreu |
| C5.3 — preferência persistida | R3.3 | T9 + V3.R se V2.1 ocorreu |
| C5.4 — repetir/contar/encerrar | R3.4 | T9 + V3.6 e readback após chamada |

Todos os 23 passos telefônicos R1–R3 têm destino acima. Os gates E1/E2 do produto não são pré-requisitos desta versão; ferramentas/áudio são avaliados diretamente no pipeline escolhido.

## 7. Extensões preservadas, sem chamadas extras implícitas

| Extensão original | Destino e limite |
| --- | --- |
| X1 — ocupado, não atende, AMD/caixa postal | Ensaios próprios de transporte/ciclo de chamada, preferencialmente endpoints de teste. Uma tentativa não atendida nesta rodada registra ocorrência, sem aprovar todos esses cenários |
| X2 — WhatsApp Calling | Campanha separada por provedor/direção realmente habilitados; resultado PSTN/Twilio não se transfere. Não ampliar a atual rodada por conveniência |
| X3 — transferência | Requer segundo endpoint preparado; observar conexão, troca de áudio e fim de cada perna. Continua pendente se não integrado; não simular transferência só por fala |
| X4 — e-mail, mensagens, agenda | Testar seleção/reação do agente autonomamente com destinos isolados. Entrega externa é verificação própria fora do tempo de chamada; homologação geral dos módulos fica fora do escopo |
| X5 — outros modelos/vozes | Rodadas distintas, somente se selecionadas; não trocar configuração para obter PASS |
| X6 — falhas STT/LLM/TTS/rede | Ensaios autônomos direcionados no pipeline e perfil efetivos antes do telefone. V2.3 cobre erro de ferramenta, não essas falhas. Chamada adicional apenas se restar uma hipótese acústica específica após o ensaio |
| X7 — gravação/pausa/retenção | Conferir arquivo e ciclo de captura nas chamadas existentes; política de pausa requer capacidade real e prova própria. Retenção operacional e administração de dados não são aprovadas por haver um WAV |
| X8 — espera longa/soak | Fora do orçamento curto; ensaio autônomo de timers/sessão primeiro. V3.4/V3.W não aprovam longa duração, segundo aviso ou término por inatividade máxima |
| X9 — catálogo restante | Matriz autônoma por ferramenta, schema, modo e efeito; V2 é amostra de comportamento de chamada, não validação de todas as ferramentas disponíveis |

As extensões permanecem pendentes ou fora de escopo conforme o requisito. Só entram numa rodada futura quando houver capacidade pronta e um motivo específico para gastar tempo humano.
