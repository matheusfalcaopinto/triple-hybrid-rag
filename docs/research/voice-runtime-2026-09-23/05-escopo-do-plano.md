# Escopo inicial de estabilização do runtime de voz

Data: 23/09/2026. Estado: proposta de escopo sustentada por pesquisa; implementação e aceite telefônico ainda pendentes. A chamada **V1** é um roteiro de teste da suíte v4; os números das etapas abaixo não são versões do agente nem novas suítes.

## 1. Resultado pretendido e fronteira

O interlocutor deve poder acompanhar com “aham”, interromper com um comando curto, corrigir uma informação e continuar o assunto sem perder conteúdo. O agente deve aguardar frases completas, responder com latência previsível, reproduzir áudio contínuo e encerrar sem deixar trabalho ou fala antiga em circulação.

A primeira aplicação é o caminho Pipecat/Twilio realmente usado na V1 em `voice-agent-v5`. A arquitetura de produto mantém Hermes/OpenCall como proprietário de mídia e ciclo da chamada. A especificação dos comportamentos e os testes devem ser reutilizáveis nessa fronteira; uma migração de engine não faz parte desta correção. Essa decisão respeita o [ADR existente](../../adr/0001-call-engine-boundary.md).

Base de evidências: [runtime e chamadas](01-runtime-e-evidencias.md), [turnos](02-turnos-interrupcao-retomada.md), [áudio](03-audio-playback-latencia.md) e [STT e avaliação](04-stt-comandos-avaliacao.md). O estado do checkout inclui alterações anteriores não commitadas; `HEAD` sozinho não reproduz o runtime.

## 2. Modelo técnico para orientar as mudanças

Há seis observações diferentes: atividade acústica, hipótese de transcrição, intenção de assumir a conversa, conclusão do turno, trabalho gerado e reprodução da resposta. O projeto deve conservar a identidade e o tempo de cada uma. Silêncio não demonstra frase completa; transcrição final de um segmento não demonstra fim de turno; áudio enviado não demonstra audição no celular.

Uma única sequência “escutando → pensando → falando” é insuficiente para as sobreposições da V1. Propomos representar duas dimensões coordenadas: estado da entrada do usuário e estado da resposta do agente. Enquanto o agente fala, a entrada pode conter ruído, acompanhamento, correção ou comando. A decisão usa essas dimensões, sem impedir a captura contínua.

```mermaid
flowchart LR
    A[Áudio e sequência de entrada] --> B[VAD e transcrição]
    B --> C[Decisão de turno e intenção]
    D[Estado da resposta e reprodução] --> C
    C --> E[Continuar / aguardar / interromper]
    E --> F[Coordenação existente de geração e ferramentas]
    F --> G[LLM e TTS]
    G --> H[Envio e marcação de áudio]
    H --> D
```

O diagrama é uma divisão de responsabilidades, não uma proposta de criar um novo serviço para cada caixa. Reutilizar os agregadores, estratégias e coordenador atuais; uma única autoridade efetiva deve publicar a decisão de turno e invalidar a geração.

Neste plano, **epoch** significa um contador que distingue uma geração válida das antigas; **checkpoint** é o ponto conhecido de continuação de uma resposta; **holdout** é a parte do corpus reservada para avaliação, sem ajuste de parâmetros sobre ela. O registro de reprodução também aparece nos estudos como *ledger*: é estado associado à chamada, sem exigir um novo banco ou serviço.

## 3. Invariantes da solução

1. Uma resposta obsoleta não pode voltar a falar depois de interrupção confirmada, troca de assunto ou término da chamada.
2. Um backchannel durante uma explicação deve normalmente preservar a fala em andamento. “Sim” em resposta a uma pergunta e “obrigado” no encerramento continuam sendo entradas legítimas.
3. Comandos curtos devem funcionar sem exigir três palavras. O reconhecimento de comandos críticos precisa de negativos acústicos e contextuais.
4. Uma transcrição posterior não pode desaparecer porque uma hipótese anterior já iniciou uma resposta. Revisões, segmentos e decisão de commit precisam de relação explícita.
5. Retomar fala não pode repetir uma operação de ferramenta. O resultado de uma escrita já iniciada continua tendo seu próprio estado, inclusive quando o resultado é incerto.
6. Contexto gerado, contexto falado localmente e reprodução confirmada são evidências distintas. Não declarar que o usuário ouviu texto apenas porque foi sintetizado.
7. As filas e esperas têm limites e limpeza no cancelamento. O fim normal drena o que deve terminar; desconexão invalida o trabalho que não pode continuar.
8. Uma melhoria de latência só é aceita se mantiver os critérios de integridade e intenção. Mudar o modelo selecionado pelo usuário não faz parte de uma otimização implícita.

Essas invariantes são requisitos propostos para este projeto. Para cancelamento Python, a base técnica é a propagação de `CancelledError` após limpeza e a espera do término das tarefas; pedir cancelamento não significa término instantâneo. [Documentação Python 3.13](https://docs.python.org/3.13/library/asyncio-task.html#task-cancellation).

## 4. Etapas, entregáveis e critérios de saída

### Etapa 0 — baseline reproduzível e propriedade das decisões

**Objetivo:** garantir que cada comparação use a configuração efetiva da chamada.

**Entregáveis:** manifesto por execução com hashes dos arquivos relevantes e prompt, Python/Pipecat/modelos, parâmetros efetivos de VAD/Smart Turn/STT/TTS, flags do launcher, limites de recursos, casos e identificadores dos áudios. Registrar configuração por allowlist; nunca copiar `.env` nem credenciais. Tornar explícito no manifesto o Smart Turn que hoje é instalado por default. Preservar o baseline da última V1 e o corpus original.

**Saída:** uma execução pode ser reconstruída sem adivinhar overrides; log e manifesto concordam sobre o modelo e as estratégias realmente usados. Documentar a autoridade de turno e a fronteira com Hermes antes de mudar políticas.

O artefato de decisão deve nomear os pontos atuais: `UserTurnStrategies` em `bot.py`, `StopCommandUserTurnStartStrategy` em `processors/call_turn_start.py`, guard do agregador em `processors/call_continuation.py`, estratégia Smart Turn e wrapper STT. Registrar precedência e resultado de cada condição: parada confirmada, resposta breve legítima, acompanhamento, solicitação nova, fim semântico e prontidão textual. A lista de estratégias atual oferece disparos alternativos; não é votação. O contrato deve impedir que um fallback de transcrição contorne a rejeição de um backchannel. Início/interrupção, fim do turno e autorização de nova geração permanecem responsabilidades distintas, coordenadas por esse contrato.

### Etapa 1 — observabilidade causal e replay

**Objetivo:** localizar perda de áudio, decisão incorreta e atraso na fronteira em que ocorrem.

**Entregáveis:** estender os observadores existentes com decisão/motivo de turno e interrupção, revisão/segmento de STT, finalize/flush, predição de Smart Turn, resultado do envio, `mark`/`clear` e estado de reprodução. Correlacionar chamada, stream, turno, geração e trecho de saída. Usar relógio monotônico para durações locais e contagem de amostras para posição de áudio; timestamps de processos diferentes exigem alinhamento, não subtração direta.

Acrescentar um registro de saída com estados `gerado`, `enfileirado`, `enviado`, `confirmado`, `descartado` e `desconhecido`. Se houver `clear`, as marcas pendentes não devem virar “ouvido”. Timeout de uma marca resulta em incerteza observável. A confirmação Twilio continua sendo uma fronteira anterior à audição no aparelho.

A integração pertence ao caminho construído em `src/voice_agent/app.py`: `ValidatedTwilioFrameSerializer` com `FastAPIWebsocketTransport`, e aos observadores existentes. O transporte alternativo `transports/twilio_transport.py` não é a instância ativa da V1. Inserir marcas na mesma ordem da mídia correspondente; não bloquear cada quadro à espera de ACK nem usar envio urgente que ultrapasse a fila de áudio.

Replay deve preservar intervalos do áudio e ordem causal dos eventos. Execução batch serve ao diagnóstico acústico; replay em tempo real é necessário para avaliar a política de turnos. Criar pares com transcrição igual e contexto diferente, por exemplo “aham” durante explicação e após pergunta de confirmação.

**Saída:** reproduzir os incidentes selecionados e atribuir cada decisão a uma causa; um erro de envio não pode gerar recibo de entrega. Exercitar marca tardia, duplicada, após `clear` e de geração antiga. Nenhuma alteração de comportamento deve ser promovida sem esse baseline.

### Etapa 2 — política de interrupção contextual

**Objetivo:** reduzir interrupções indevidas preservando comandos curtos e correções.

**Entregáveis:** adaptar a estratégia de início e o guard atuais para uma decisão com evidências: tipo de entrada, contexto da última pergunta, atividade acústica, transcrição disponível e estado da reprodução. Acumular segmentos pertencentes à mesma fala quando necessário; contar palavras de um frame isolado não deve decidir sozinho o destino do turno.

Classes iniciais propostas: acompanhamento, resposta curta válida, comando explícito, nova solicitação/correção, ruído provável e ambíguo. A política deve conservar a entrada bruta e emitir o motivo da decisão. Acompanhamento reconhecido mantém a resposta. Um comando confirmado interrompe. Ambiguidade exige uma janela limitada ou confirmação adequada ao contexto, sem descartar automaticamente frases curtas.

Começar com regras contextuais pequenas e mensuráveis. Um classificador acústico, KWS ou segunda transcrição entra como experimento apenas para erros residuais que justifiquem custo e atraso. Não depender de probabilidade por palavra se o provedor não a oferece. Não corrigir toda transcrição “Fim” para “Pare”, nem bloquear todo “obrigado”.

**Saída:** corpus com backchannels, comandos de uma palavra, respostas “sim/não”, negações, ruído, voz baixa e fala sobreposta. Reduzir falsa interrupção sem aumentar perda de comandos; decisão deve permanecer correta quando o mesmo token aparece em outro contexto. Medir atraso de interrupção separadamente do tempo de resposta comum.

### Etapa 3 — recuperação e retomada coerentes

**Objetivo:** recuperar uma interrupção indevida sem perguntar novamente o assunto nem repetir a resposta inteira.

**Entregáveis:** estado de resposta suspensa vinculado à coordenação existente: intenção/tema, texto já produzido, trechos com confirmação, limite de incerteza de reprodução e geração válida. Definir política para cada causa: acompanhamento preserva; interrupção indevida pode retomar; “pare” mantém parada; correção ou mudança de tema invalida a continuação antiga.

Retomar em uma fronteira textual segura, normalmente frase ou oração. Precisão em palavra depende de alinhamento disponível e confirmação; não prometer retomada no fonema exato. Se a última oração tem reprodução incerta, a escolha entre repetir um trecho curto e reformular deve ser explícita e avaliada. Se o restante ainda não foi gerado, fornecer ao LLM um estado de continuação verificável, sem reenviar ferramentas como ações novas.

**Dependência obrigatória:** registro mínimo de reprodução da etapa 1. O primeiro alvo é retomada por frase com incerteza explícita. Retomada por palavra fica condicionada a validar os timestamps do TTS depois da remoção de silêncio e sua relação com marks; o risco de desalinhamento descrito no estudo 03 precisa ser resolvido primeiro.

**Saída:** zero retomada antiga depois de comando de parada, zero efeito duplicado de ferramenta, nenhuma pergunta “sobre o que estávamos falando” quando o checkpoint válido existe, conteúdo obrigatório preservado. Incluir interrupções consecutivas, resultado de ferramenta tardio e desligamento enquanto a retomada está pendente.

### Etapa 4 — fechamento de turno e integridade da frase

**Objetivo:** aguardar o conteúdo necessário e reduzir espera redundante.

**Entregáveis:** experimento com parâmetros explícitos do Smart Turn/VAD e TTFS medido no nosso áudio. Separar final de segmento STT, ACK de flush e conclusão conversacional. Uma barreira de flush, se adotada, deve ser limitada e correlacionada ao pedido correto; não converte sozinha um ACK em autorização para responder.

Diagnóstico antes de buffer adicional: verificar se a frase completa chegou ao ponto de entrada do STT. Se falta áudio, localizar a fronteira de captura/envio e avaliar pré/pós-margem. Se o áudio está íntegro e a transcrição não, avaliar ASR. Se o texto chegou e foi descartado, corrigir agregação/fechamento. O fluxo atual já envia áudio continuamente; reenviar uma margem indiscriminadamente pode duplicar fala.

**Saída:** frases com pausas internas, hesitação, conjunção incompleta e final pronunciado mais baixo chegam completas à decisão; reconhecimento tardio não é perdido; ausência de ACK não trava a chamada. A redução do tempo até primeiro áudio deve vir sem regressão desses casos.

### Etapa 5 — continuidade e custo da saída

**Objetivo:** determinar a origem dos cortes percebidos e corrigir apenas a camada responsável.

**Entregáveis:** comparação por posição de amostra entre áudio produzido pelo TTS, após transformação e submetido ao transporte. Relacionar descontinuidades com fronteiras de contexto TTS, tokens/frases, silêncio removido, underrun, `clear`, envio e confirmação.

O transporte já regula o envio; não acrescentar um segundo pacing ou trocar o transporte antes de demonstrar falha. Se houver diferença de forma de onda, corrigir flush/resampling/trim na fronteira comprovada. Se faltar áudio durante geração, avaliar agregação e buffering com um único parâmetro por vez. Pequenos fades não recuperam sílabas perdidas e só fazem sentido se um clique de junção for reproduzido no sinal.

**Saída:** trechos de referência preservados, cauda da última sílaba enviada, ausência de perda/duplicação de amostras por lógica local, erro de rede identificado e recuperação limitada. Confirmar percepção no celular; waveform local sozinha não certifica experiência telefônica. Manter a pronúncia já aceita como regressão obrigatória.

### Etapa 6 — qualificação e incorporação ao runtime

**Objetivo:** transformar melhoria observada em comportamento repetível.

**Entregáveis:** suíte de replay com holdout por chamada/locutor, testes de concorrência e falhas, relatório por caso e matriz de compatibilidade da configuração. Executar V1 após os critérios locais; revalidar cenários afetados de V2 e V3, principalmente fala durante ferramentas, escrita com resultado incerto, resposta silenciosa, espera/retomada, DTMF e desconexão.

Promover cada alteração isoladamente, com flag limitada e rollback da configuração. Evitar acumular flags experimentais no perfil estável. Após qualificação no runtime da V1, portar o contrato comportamental e seus testes para o engine canônico quando essa integração entrar no escopo.

**Saída:** evidência por fronteira e configuração, resultado dos casos críticos e estatística com denominadores. A conclusão é “qualificado neste perfil/corpus”, não uma porcentagem genérica de maturidade ou certificação de produção.

## 5. Métricas e aceite propostos

As metas abaixo orientam o primeiro experimento; não são SLOs já acordados nem desempenho demonstrado. O corpus e os limites devem ser congelados antes de olhar o holdout.

| Dimensão | Medida primária | Critério inicial |
|---|---|---|
| Backchannel | Interrupções indevidas / acompanhamentos anotados | Zero nos incidentes críticos reproduzíveis; melhoria no holdout com intervalo de confiança |
| Comando | Recall de comandos e falsos disparos por hora de negativos | Nenhum comando crítico da regressão perdido; falsos disparos não podem crescer para esconder misses |
| Contexto | Decisão correta em pares de mesmo token/contextos diferentes | Acertar ambos os membros; “ignorar sempre” e “interromper sempre” falham |
| Frase completa | Turnos liberados antes do fim humano; conteúdo omitido | Zero nos casos de frase cortada; medir nos demais sem usar STT como verdade |
| Retomada | Conteúdo omitido/repetido, continuação obsoleta e efeito duplicado | Zero efeito duplicado e zero resposta obsoleta em testes; recuperação sem perda do tema |
| Latência | Fim de fala humana → primeiro áudio útil local; medição telefônica em separado | p50/p95 por cenário; considerar regressão >100 ms ou >10% um gatilho de investigação, não aceite automático |
| Parada | Início e fim acústicos do comando → decisão → envio de `clear`; parada audível em separado | Explorar p95 ≤500 ms do **fim acústico do comando ao envio local de `clear`**; não equivale à parada no celular e não foi provado com STT final |
| Áudio | Underruns, descontinuidades e trechos descartados por causa | Eliminar defeitos reproduzidos; registrar descartes intencionais separadamente |
| Lifecycle | Tarefas/filas/contextos pendentes após término; resultados tardios | Zero vazamento nos cenários determinísticos e nenhuma fala após término |

O alvo exploratório de 500 ms deve ser revisto com o tempo de observação acústica e transporte. Não utilizá-lo para forçar uma política que corta falas legítimas. Latência depende de um caminho crítico com estágios sobrepostos; somar tempos totais de STT, LLM e TTS produziria dupla contagem. [Métricas do Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/metrics) documenta medições por serviço; disponibilidade de cada classe deve ser conferida na versão instalada.

Dados mínimos: áudio humano com transcrição e intervalos revisados, intenção/ação esperada, contexto anterior, versão/configuração e resultado da ação. Separar calibração de holdout por chamada e locutor. Os 14 recortes existentes são um conjunto de diagnóstico, não amostra suficiente para declarar superioridade geral de modelo ou taxa rara de erro.

Para avançar do replay à chamada diagnóstica, o recibo do gate deve listar todos os incidentes conhecidos como reproduzido, não reproduzido ou não avaliável, com motivo; incluir contagem bruta de positivos e negativos por classe; e comprovar ausência de regressão nos casos críticos. Toda classe afetada precisa de ao menos um positivo e um negativo adjudicados no conjunto determinístico — isso é cobertura funcional mínima, não poder estatístico. Um incidente não reproduzível pode avançar para uma chamada explicitamente diagnóstica se tiver hipótese e captura preparadas; ele continua pendente. Promoção de uma política depende de holdout e da evidência humana previstos na etapa 6.

## 6. Experimentos de decisão

| Experimento | Hipótese | Comparação | Decisão que permite |
|---|---|---|---|
| Reprodução e marks | Fim local diverge da cauda remota | Eventos locais + marks + observação no celular | Adotar estado de reprodução na política de backchannel/retomada |
| Regra contextual | MinWords/token blacklist explicam parte dos misses | Política atual vs candidata no mesmo replay | Substituir regra sem trocar ASR |
| TTFS/flush | Parte da espera é redundante ou texto chega tarde | Baseline vs uma alteração de fechamento, com áudio íntegro | Ajustar timeout ou contrato de finalização |
| Comandos curtos | Segunda evidência acústica corrige erros residuais | Mesmos positivos e negativos, classificador desligado/ligado | Adotar KWS/segunda análise apenas se ganho superar custo |
| TTS e chunks | Cortes acompanham uma fronteira local específica | Mesmo texto e voz, uma opção de agregação/trim por vez | Corrigir camada identificada |
| Ruído e VAD | Falsos inícios vêm de ruído do canal | Original vs filtro, mesma política/ASR | Adotar filtro somente com ganho em voz baixa e fala curta |

Transcrição em lote e replay streaming medem coisas diferentes. O experimento streaming precisa usar a mesma cadência, finalização e contrato do runtime. KWS, filtro e classificador não devem ser calibrados exclusivamente nas palavras do roteiro V1.

## 7. Decisões já sustentadas e decisões abertas

**Sustentadas:** manter o baseline como controle; explicitar Smart Turn já ativo; priorizar observabilidade de reprodução e política contextual; preservar entrada contínua; criar estado de retomada se a política ainda permitir interrupções recuperáveis; usar corpus com negativos e falhas de concorrência; conservar as fronteiras entre runtime da V1 e engine de produto.

**Abertas por experimento:** valores VAD/TTFS, tolerância de pausa, uso de segunda análise acústica, tamanho de trecho para marks, granularidade de checkpoint, filtro de ruído e alteração de agregação TTS. Precisão de alinhamento texto/áudio e latência ao aparelho limitam a retomada exata.

**Fora da primeira implementação:** migração de framework/engine, mudança silenciosa de modelo, modelo full-duplex ponta a ponta, novo serviço de decisão, treino de um classificador grande e adoção de recurso sem suporte PT-BR demonstrado. Essas alternativas podem ser reabertas por evidência de limitação do caminho incremental.

## 8. Primeira fatia executável sugerida

Esta é a decomposição inicial, em ordem de dependência; os nomes identificam entregáveis dentro das etapas, sem criar novas versões de suíte:

| Entregável | Pontos prováveis de integração | Prova para encerrar |
|---|---|---|
| Manifesto e contrato de decisão | `scripts/run_local.py`, `bot.py`, `config.py`; contrato documental de precedência | Valores pós-override conferidos e proprietário de cada decisão identificado |
| Eventos de entrada e decisão | `observability/call_events.py`, wrapper STT, estratégias e agregador | Um caso permite reconstruir VAD, Smart Turn, segmentos, finalize/ACK e liberação de turno |
| Registro mínimo de saída | Serializer validado e integração do transporte ativo em `app.py` | Ordem mídia/mark, erro de envio, clear, ACK tardio e timeout verificados |
| Replay dos incidentes | Harness existente, artefatos de captura e relógio controlado | Sequências reproduzidas ou lacunas documentadas; comparação usa a mesma configuração |
| Regressão de comandos e acompanhamento | Testes de turnos/agregador/coordenador | “Leia o” + “bloco C”, parada curta, resposta breve, acompanhamento e negativos mantêm a intenção esperada |

Os testes de entrada podem ser preparados enquanto se desenvolve o registro de saída, mas o gate integrado precisa de ambos. Essa fatia deixa a hipótese de playback e o comportamento de MinWords verificáveis antes de alterar timeout ou VAD. Em seguida, implementar política contextual e retomada com os mesmos casos. Ao final de cada fatia, registrar o que foi demonstrado localmente e o que ainda depende da chamada no celular.

## 9. Fundamento de avaliação contextual

Há suporte de pesquisa para combinar informação acústica e contexto: Wang et al. encontraram ganhos ao fundir essas modalidades no Switchboard. Isso sustenta a hipótese de um decisor híbrido, mas não certifica o algoritmo em português telefônico. [Estudo ICASSP 2024](https://arxiv.org/abs/2401.14717).

O benchmark ECHO propõe pares com a mesma transcrição de sobreposição e contextos que exigem ações opostas. A ideia é útil para impedir que uma regra que sempre interrompe ou sempre ignora pareça boa. É um preprint recente, voltado ao chinês, portanto usamos o desenho experimental como inspiração, sem transportar seus resultados para a V1. [ECHO, 15/09/2026](https://arxiv.org/abs/2609.17360).

Roddy e Harte mostram que a percepção de naturalidade do tempo de resposta depende do contexto da conversa. A implicação para este plano é medir latência por cenário e preservar o momento apropriado de responder, em vez de minimizar todo silêncio indistintamente. [ACL 2020](https://arxiv.org/abs/2005.09128).
