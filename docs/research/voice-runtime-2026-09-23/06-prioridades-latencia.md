# Prioridades de otimização da latência

Atualizado em 23/09/2026. Escopo: V1 no runtime Pipecat 1.7.0, Cartesia Ink-Whisper/Sonic-3 e GPT-6 Luna. Proposta baseada na tentativa 8; nenhuma configuração foi alterada e nenhuma nova chamada foi realizada nesta análise.

## Recomendação

Priorizar a liberação segura do turno. Em paralelo, avaliar um perfil menor e estável de prompt/ferramentas. Para falas realmente fixas, um caminho determinístico com áudio validado oferece grande ganho por ocorrência. Depois, comparar configurações de TTS. Geração especulativa depende de cancelamento e retomada confiáveis e fica para uma etapa posterior.

**Correção em relação à conversa anterior: o cache de prompt já está funcionando.** As oito respostas após a primeira tiveram 99,0–99,8% da entrada em cache. Ainda há geração, comunicação e possíveis filas dentro do tempo até o primeiro conteúdo; não atribuir os 1,35 s inteiramente ao processamento do prompt.

## 1. Baseline medido

Fonte: nove eventos `response_latency`, `origin=llm`, `phase=first_audio`, em [JSONL da tentativa 8](../../../logs/calls/CAe1876902c7c345f8481b1460df1dee3c.jsonl). Valores recalculados por resposta e depois agregados.

| Etapa | Mediana | Intervalo observado | Interpretação |
|---|---:|---:|---|
| Fim estimado da voz → VAD stop | 300 ms | 300–300 ms | Parcela definida pela configuração/âncora VAD; não é medição independente do fim acústico humano. |
| VAD stop → transcrição final observada | 195 ms | 79–233 ms | Residual; o STT já processa durante a fala. |
| Transcrição → liberação do turno | 1.203 ms | 974–1.204 ms | Espera controlável candidata; não é toda automaticamente removível. |
| Início LLM → primeiro conteúdo | 1.350 ms | 865–2.048 ms | Inclui serviço e comunicação; não separa rede, fila, prefill e decode. |
| Primeiro conteúdo → pedido TTS | 1,3 ms | 1,1–191,9 ms | Encaminhamento já rápido na maioria dos turnos. |
| Pedido TTS → primeiro PCM não zerado | 314 ms | 279–377 ms | Inclui geração, comunicação e buffering desse caminho. |
| Primeiro PCM → entrega local | 1,5 ms | 1,2–1,9 ms | Não inclui reprodução remota. |
| Entrega local → som no celular | Desconhecida | — | Requer evidência de transporte e medição na ponta. |

Total fim estimado da fala → saída local: **mediana 3.286 ms**, intervalo 2.806–4.031 ms. Somar medianas das linhas não reproduz necessariamente a mediana total. Somando parcelas dentro de cada resposta, a mediana até liberar o turno é **1.611 ms**; primeiro conteúdo → áudio local é **318 ms**. Nove respostas não sustentam p95/p99 de produção.

Já ativos: streaming STT/LLM/TTS, Silero, Smart Turn v3.2 implícito, token TTS com buffer máximo de 100 ms, trim de silêncio inicial, saída a 8 kHz, envio ritmado de 40 ms, preload e saudação pré-gravada. Esses benefícios já estão incorporados ao baseline.

## 2. Entrada e cache da LLM

Todas as nove requests enviaram **25 ferramentas**, system de **51.626 caracteres** e schemas de **10.411 caracteres** em JSON Unicode. System e schemas permaneceram idênticos. O histórico fora do system cresceu de 59 para 1.370 caracteres: nesta chamada, truncar o histórico atacaria a menor parcela da entrada.

| Resposta | Tokens de entrada | Tokens de entrada em cache |
|---|---:|---:|
| 1 | 12.897 | 0 |
| 2 | 12.935 | 12.894 |
| 3 | 12.957 | 12.932 |
| 4 | 13.029 | 12.954 |
| 5 | 13.157 | 13.026 |
| 6 | 13.213 | 13.154 |
| 7 | 13.247 | 13.210 |
| 8 | 13.274 | 13.244 |
| 9 | 13.320 | 13.271 |

Fonte: [pipecat_latency.jsonl](../../../logs/pipecat_latency.jsonl), linhas 10234, 10257, 10283, 10305, 10328, 10351, 10377, 10399 e 10442. Requests verificadas em memória no [log do runtime](../../../data/call-validation/rodada-v1-diagnostica-20260923/runtime-revision4-luna-fixed.log), linhas 1014 a 10459, sem reproduzir conteúdo sensível.

`reasoning_effort=none`, zero tokens de raciocínio e `stream=true` confirmados. Saída real: 6–116 tokens; limite de 4.096 não significa que esse volume foi gerado. As respostas tratam de tarefas distintas: comparar a primeira sem cache com as seguintes não isola causalmente o ganho do cache.

## 3. Ranking por benefício, alcance e complexidade

Baixa: configuração ou mudança isolada. Média: lógica de aplicação e regressões. Alta: concorrência, protocolo, cancelamento ou entrega. A ordem pondera alcance, evidência e custo; uma melhoria condicional pode superar outra somente nos seus cenários elegíveis.

| Ordem | Otimização | Impacto esperado e limite | Complexidade |
|---|---|---|---|
| 1 | Liberação por prontidão STT + Smart Turn, com timeout calibrado | Alto e abrangente. Reduzir 0,5–1,0 s em turnos elegíveis é hipótese experimental, não resultado. | Média–alta |
| 2 | Perfil enxuto e estável de prompt/ferramentas por tipo de chamada | Moderado/incerto, sobretudo no primeiro turno. Cache quase integral limita expectativa nos seguintes. | Média |
| 3 | Seleção determinística de texto/áudio para falas fixas | Alto por ocorrência: evita LLM; áudio pronto também evita TTS. Cobertura restrita. | Média |
| 4 | TTS: comparar buffer e agrupamento de texto | Orçamento menor, hoje cerca de 314 ms. A/B de 0/50/100 ms e token versus frase. | Baixa para configurar; média para validar |
| 5 | VAD/finalização STT calibrados com corpus | Incremental e dependente da prioridade 1. Reduzir silêncio em 100 ms não garante reduzir a resposta em 100 ms. | Média |
| Condicional | Consultas independentes em paralelo, cache de leitura e menos rodadas LLM/ferramenta | Pode ser alto em fluxos com consultas; contribuição não isolada nas nove respostas da V1. | Média |
| Condicional | Reduzir RTT, filas, conexões frias e distância entre serviços | Desconhecido até medir. Preservar conexões; avaliar o percurso completo. | Baixa–média para medir; média para mudar implantação |
| Posterior | Geração especulativa antes da confirmação do turno | Potencial alto por sobreposição; depende de cancelamento e pode desperdiçar geração. | Alta |
| Posterior | Classificador especializado ou outra configuração de modelo/serviço | Deve superar baseline em PT-BR e latência completa; classificador adicional acrescenta espera. | Média–alta |

## 4. Implementação recomendada por camada

### Turno e STT

Associar a decisão ao ciclo atual de fala/finalização. Juntar deltas, reconhecer prontidão textual e conclusão semântica e invalidar conclusões antigas diante de nova voz ou revisão. Preservar fallback limitado. `flush_done` isolado não estabelece fim de intenção. Replay deve incluir ACK atrasado, retomada, várias finalizações e última palavra tardia.

Calibrar TTFS com o VAD real e corpus maior; nove eventos não estimam p99. Valores baixos podem perder texto, e altos acrescentam espera. [Pipecat: STT Latency Tuning](https://docs.pipecat.ai/pipecat/fundamentals/stt-latency-tuning).

Manter fluxo contínuo e finalizações adequadas. A Cartesia documenta deltas finais e erros ao finalizar durante fala. Trocar STT somente para reduzir os 195 ms residuais tem prioridade menor que resolver a espera posterior; reconhecimento é critério separado. [Cartesia: manual STT](https://docs.cartesia.ai/use-the-api/stt/troubleshooting/manual).

### LLM, prompt e ferramentas

Comparar perfil atual com o mínimo completo para o cenário: instruções essenciais, estado e ferramentas aplicáveis. Reusar allowlist/tier em [policy.py](../../../src/voice_agent/tools/policy.py) e [server.py](../../../src/voice_agent/tools/server.py). O system estático já precede contexto variável em [context.py](../../../src/voice_agent/context.py).

Preservar prefixo e ordem de ferramentas. Reconstruir catálogo com classificador remoto a cada turno acrescenta uma consulta e pode reduzir cache. A documentação requer prefixo exato; disponibilidade pode ser restringida preservando catálogo, conforme suporte de `allowed_tools` no endpoint/adapter. [OpenAI: prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching).

Reduzir entrada não reduz TTFT proporcionalmente. Reduzir saída afeta sobretudo duração da geração e fala. Avaliar primeira frase útil e curta, preservando informações obrigatórias; evitar sumarização síncrona do histórico curto da V1. [OpenAI: latency optimization](https://developers.openai.com/api/docs/guides/latency-optimization).

Manter Luna como baseline. Raciocínio já está desabilitado. Alternativas exigem tarefas idênticas, cache frio/quente separado e acurácia por intenção. Não atribuir TTFT inteiramente ao modelo sem separar comunicação/fila.

### Falas fixas e consultas

Começar por falas com seleção inequívoca no estado atual e reusar a infraestrutura existente de áudio. Cache deve identificar versão do texto, voz/modelo, idioma, formato e pronúncia. Dados de cliente precisam de escopo e invalidação corretos. Interrupção/retomada deve funcionar também no áudio pronto.

Evitar LLM+TTS pode economizar cerca de 1–1,5 s em falas elegíveis se seleção/acesso forem rápidos. É orçamento inferido, não A/B. Texto pronto ainda paga TTS; cache de prompt ainda paga geração e TTS. Os ganhos se sobrepõem.

**Não usar áudio pronto para aprovar o teste de geração/pronúncia TTS da V1.** Avaliar desempenho com cache em cenário identificado, preservando o diagnóstico que exercita o caminho original.

Paralelizar somente consultas independentes e reutilizar resultados com validade explícita. Duas consultas podem esperar aproximadamente pela mais lenta em vez da soma, acrescida a coordenação. Dependências e ações que mudam dados permanecem ordenadas. Pré-busca de leitura durante escuta pode aproveitar identificadores já conhecidos e deve descartar resultados obsoletos.

### TTS, transporte e abertura

O token já segue ao TTS em aproximadamente 1,3 ms na maioria dos turnos. O buffer de 100 ms pertence ao provedor e está dentro da etapa medida; não acrescentá-lo outra vez ao total. Comparar áudio, início e pausas com entradas idênticas. Medir primeiro áudio útil: confirmação genérica não substitui resposta.

A integração instalada oferece agregação/buffer, contextos e cancelamento. [Pipecat Cartesia 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/services/cartesia/tts.py). Preservar correlação entre trim e timestamps para retomada, conforme [estudo de áudio](03-audio-playback-latencia.md).

Passagem local final de 1,5 ms não justifica reescrever transporte. Instrumentar fila, escrita e `mark`/`clear` antes de alterar chunks de 40 ms. Marcas devolvidas após `clear` não provam reprodução. Não esperar ACK por pacote, o que introduziria dependência serial de rede. [Twilio: WebSocket messages](https://www.twilio.com/docs/voice/media-streams/websocket-messages).

Preload e saudação já ajudam a abertura. Aquecer outros componentes pode melhorar a primeira interação, sem justificar ganho em todas as respostas.

### Especulação

Iniciar trabalho com hipótese de transcrição e ID de geração; liberar áudio/efeitos somente após confirmar turno. Nova fala invalida a hipótese e seus resultados. Medir descarte, custo, latência e ausência de ações repetidas. Implementar depois do contrato de cancelamento/retomada, no coordenador existente.

Esse desenho difere de `Predicted Outputs` da API, cuja documentação consultada não lista Luna e limita uso com ferramentas. [OpenAI: Predicted Outputs](https://developers.openai.com/api/docs/guides/predicted-outputs).

## 5. Sequência e aceite

1. Consolidar baseline: primeiro conteúdo/áudio útil, cache frio/quente, decisões Smart Turn/STT, ferramentas e fila. Métricas/hashes bastam; evitar conteúdo integral de requests.
2. Replay de turno: preservar últimas palavras, pausas, comandos e uma resposta por turno.
3. A/B de prompt/perfil estável, mesmo modelo e pedidos; comparar TTFT e erros.
4. Ensaios separados para áudio fixo e consultas; validar invalidação e cancelamento.
5. Pequena grade TTS, avaliação auditiva e PCM; equilibrar início e continuidade.
6. Celular: V1 e cenários V2/V3 afetados. Medir também tempo para parar/retomar.

Objetivo experimental inicial: levar a mediana local de 3,29 s à faixa de **2,3–2,8 s** pela espera do turno. É hipótese a rejeitar se texto/semântica ainda exigirem a espera. Não somar ganhos máximos de cache, áudio e especulação: atuam sobre parcelas compartilhadas.

Esta etapa entregou análise e prioridades. Permanecem pendentes A/B de implementação, distribuição sob carga, qualidade auditiva e latência no celular. Nenhum desempenho novo foi apresentado como medido.
