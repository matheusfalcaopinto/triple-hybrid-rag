# Pesquisa técnica: estabilidade e latência do runtime de voz

Pesquisa de 23/09/2026. Referência local: Python 3.13.5, Pipecat 1.7.0, chamadas diagnósticas V1 no runtime de compatibilidade de `voice-agent-v5`. Este pacote reúne investigação e proposta inicial de escopo; não registra uma implementação nova nem aprovação telefônica.

## Leitura recomendada

| Documento | Conteúdo |
|---|---|
| [01 — Runtime e evidências](01-runtime-e-evidencias.md) | Caminho ativo, versões e configuração, tentativas 1–8, latência recalculada, cobertura existente e hashes do snapshot |
| [02 — Turnos, interrupção e retomada](02-turnos-interrupcao-retomada.md) | VAD, Smart Turn já ativo, estratégias Pipecat, finalização STT, backchannels e controle de continuação |
| [03 — Áudio, reprodução e latência](03-audio-playback-latencia.md) | Contrato Twilio, filas, marks/clear, ritmo de envio, continuidade do sinal e fronteiras de medição |
| [04 — STT, comandos e avaliação](04-stt-comandos-avaliacao.md) | Cartesia atual, alucinação e falas curtas, confirmação/KWS, corpus e critérios estatísticos |
| [05 — Escopo inicial do plano](05-escopo-do-plano.md) | Requisitos, invariantes, etapas, entregáveis, experimentos, aceite e primeira fatia de execução |
| [06 — Prioridades de latência](06-prioridades-latencia.md) | Ranking de impacto/complexidade, tempos por etapa e evidência de cache de prompt já efetivo |

## Conclusão técnica

Os incidentes pertencem a diferentes camadas e podem se combinar. Um reconhecedor pode errar “Pare”; uma política baseada em número de palavras pode descartar “bloco C”; o fechamento do turno pode liberar texto incompleto; a interrupção pode cancelar a resposta sem guardar uma continuação; o estado local pode indicar fim da fala enquanto ainda existe áudio remoto. A solução inicial deve tornar essas fronteiras observáveis e corrigir seus contratos, preservando um baseline comparável.

A pesquisa favorece evolução incremental do runtime existente. Há componentes úteis já implementados — Silero, Smart Turn, estratégias de turno, coordenação de ferramentas e geração, eventos e captura PCM. A prioridade é integrá-los com semântica explícita e verificar as condições de corrida, em vez de acumular novos modelos e heurísticas sem uma métrica comum.

## Achados que mudam a proposta anterior

| Achado | Evidência e confiança | Implicação |
|---|---|---|
| **Smart Turn já está ativo** pelo default de `UserTurnStrategies` | Código instalado 1.7.0 e log de execução; alta | Registrar sua configuração/predição e avaliar sua integração; não tratar ativação como recurso ausente |
| **MinWords opera sobre frames individuais** | Microexperimento local descrito no estudo de turnos; alta para o comportamento, atribuição aos incidentes ainda aberta | Testar frases divididas em segmentos antes de manter a regra de três palavras como proteção geral |
| **Final STT, flush e fim de turno têm significados diferentes** | Adapter e estratégia instalados; alta | Não mapear `is_final` indiscriminadamente para `finalized`; testar barreira correlacionada e bounded timeout |
| **Não há confirmação de reprodução consumida no caminho ativo** | Serializer/transporte atuais; alta | Introduzir rastreamento de saída e tratar incerteza; estado local não basta para cursor de retomada |
| **O transporte já regula o envio e drena caudas parciais** | Fonte instalado comparado ao tag upstream; alta | Segundo pacing, ring buffer e crossfade exigem defeito correspondente demonstrado |
| **Retomada de fala é um estado ausente** | Coordenador atual não mantém resposta suspensa/cursor; alta | Estender o coordenador existente preservando geração, ferramenta e causa de interrupção |
| **Recursos novos não equivalem a suporte PT-BR** | Cartesia Ink 2/preview e Krisp IP têm limites de idioma/versão; ver estudos 02/04 | Candidatos experimentais precisam provar idioma, integração e custo antes de entrar no plano principal |
| **A última mediana local é 3,286 s** | Nove respostas LLM da tentativa 8; alta para a amostra local | O relatório de 3,138 s é da tentativa 4; nenhuma dessas medidas é latência ouvida no celular |

Essas conclusões corrigem duas recomendações excessivamente genéricas: aumentar a espera do STT não garante recuperar palavras que o provedor nunca transcreveu; adicionar uma pequena margem de áudio não corrige um fluxo que já enviou a frase completa. A fronteira de perda deve determinar a intervenção.

## Base conceitual

**Detectar voz não é decidir quem deve falar.** O VAD estima atividade acústica. O detector de fim de turno estima conclusão. O decisor de interrupção usa contexto para distinguir acompanhamento de pedido para tomar a conversa. “Aham” pode acompanhar uma explicação ou responder a uma pergunta; uma lista de tokens não resolve ambos os casos. A documentação do [Pipecat sobre entrada e turnos](https://docs.pipecat.ai/pipecat/learn/speech-input) e a pesquisa de [fusão acústica e contexto](https://arxiv.org/abs/2401.14717) sustentam essa separação. O estudo empírico citado usa Switchboard, sem validação do nosso português telefônico.

**Uma interrupção precisa de uma política de consequência.** Interromper geração, limpar áudio, atualizar contexto e retomar são operações diferentes. A documentação de [interrupções do Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/interruptions) explica o cancelamento de geração e áudio pendente. O código da aplicação ainda precisa decidir quando o restante continua válido. A regra proposta é preservar acompanhamento, respeitar parada e invalidar conteúdo obsoleto após correção ou mudança de tema.

**Entrega possui fronteiras.** “Gerado”, “submetido ao transporte”, “confirmado pelo provedor” e “ouvido no aparelho” não são estados equivalentes. A [Twilio documenta](https://www.twilio.com/docs/voice/media-streams/websocket-messages) confirmação de marcas e devolução de marcas pendentes quando o buffer é limpo. Uma marca devolvida após `clear` não prova reprodução; uma confirmação de término do trecho também não mede diretamente quando o primeiro som chegou ao celular.

**O objetivo de latência é responder no momento apropriado.** A [pesquisa de tempo de resposta em diálogo](https://arxiv.org/abs/2005.09128) relaciona naturalidade ao contexto. Neste projeto isso implica medir latência e integridade juntas: responder mais cedo usando uma frase truncada falha no objetivo. Estágios STT/LLM/TTS podem se sobrepor; o estudo 03 define medições pelas fronteiras causais, sem somar tempos de processamento completos.

## Proposta inicial de sequência

| Etapa | Resultado concreto | Dependência |
|---|---|---|
| 0. Baseline | Configuração efetiva, hashes, versões e autoridade de turno explícitos | Evidência existente |
| 1. Observabilidade e replay | Linha temporal causal, confirmação/erro de saída, corpus reproduzível | Baseline |
| 2. Interrupção contextual | Preservar backchannels sem perder comandos curtos | Replay e decisões instrumentadas |
| 3. Retomada | Continuação coerente, sem repetir efeito de ferramenta nem resposta obsoleta | Política de interrupção + registro da saída |
| 4. Fechamento do turno | Frases completas com espera calibrada | Corpus temporal e integração STT/Smart Turn observável |
| 5. Continuidade da saída | Correção na camada em que o corte for reproduzido | Comparação do sinal e transporte |
| 6. Qualificação | Regressão local, V1 no celular e cenários V2/V3 afetados | Candidatos que passaram pelos critérios anteriores |

As etapas 2, 4 e o diagnóstico da etapa 5 podem ter experimentos independentes depois da etapa 1. Integrar e qualificar alterações em sequência para preservar atribuição causal. O [escopo detalhado](05-escopo-do-plano.md) define entradas, saídas e decisões abertas de cada etapa.

A primeira fatia sugerida entrega observabilidade e regressões dos incidentes existentes, incluindo o descarte por MinWords e a diferença entre emissão local e reprodução. Em seguida, a política contextual e a retomada tornam-se mudanças pequenas e verificáveis. VAD alternativo, filtro, KWS ou segundo STT entram apenas se o corpus demonstrar um erro residual que esses mecanismos possam corrigir.

## O que a pesquisa ainda não demonstra

- A causa dos cortes percebidos no celular: há hipóteses de TTS/filas/clear/transporte, mas falta correlação suficiente para apontar uma delas como causa confirmada.
- A melhor configuração VAD/Smart Turn/TTFS para este canal e locutor. Defaults e benchmarks de outros ambientes não são calibração local.
- Uma retomada exata por palavra: alinhamento TTS, remoção de silêncio e incerteza de playback precisam ser testados.
- Superioridade geral de um STT. Os 14 recortes atuais são diagnóstico de uma chamada; batch e streaming não são o mesmo experimento.
- Suporte eficaz em PT-BR dos classificadores comerciais candidatos. Disponibilidade de classe Python ou anúncio comercial não prova essa capacidade.
- Correção do engine Hermes ou prontidão de produção. A evidência da V1 pertence ao runtime de compatibilidade e à configuração registrada.

## Método e rastreabilidade

A investigação cruzou artefatos locais, fontes instaladas, fontes upstream com tag, documentação oficial e estudos originais. Evidência de comportamento local, hipótese causal e proposta de implementação são indicadas separadamente. Páginas live podem descrever APIs posteriores à versão 1.7.0; onde houve diferença, o código instalado definiu a análise do runtime atual.

Cada estudo registra fontes e limitações de aplicação. URLs externas foram consultadas em 23/09/2026. Referências locais são do working tree desse dia; os hashes relevantes estão no estudo 01. Arquivos em `data/`/`logs/` podem ser ignorados pelo Git e precisam ser preservados junto do manifesto de experimento.

Esta etapa produziu documentos de pesquisa e um microexperimento local de comportamento de estratégia. Não executou novas chamadas nem alterou configurações do agente. Testes históricos são identificados como históricos; a pesquisa não substitui os critérios de qualificação propostos.

Verificação do pacote inicial: seis documentos, 65 links locais conferidos sem referências quebradas, oito hashes do snapshot novamente conferidos e ausência de erros de whitespace. O microexperimento de MinWords foi repetido pelo integrador com o mesmo resultado; o comando está no apêndice do estudo 02. A revisão crítica independente do escopo foi incorporada, incluindo precedência de decisões, ordem dos entregáveis, caminho ativo do transporte e dependência de reprodução para retomada. As 66 URLs externas distintas estão distribuídas junto às afirmações e foram usadas como referências de pesquisa, sem substituir a verificação da versão instalada.

O adendo 06 acrescenta a priorização de latência e a verificação de cache efetivo nas métricas da tentativa 8. Trata-se de análise adicional, sem mudança de runtime.
