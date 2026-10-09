# Turnos, interrupção e retomada: investigação técnica

Data de pesquisa: 23/09/2026. Escopo: runtime Pipecat da V1, decisões de início/fim de turno, backchannels e continuidade da resposta. Este documento é insumo de planejamento; não altera o runtime e não certifica comportamento em produção.

## 1. Conclusões que mudam a proposta anterior

1. **Smart Turn já existe no runtime atual.** `bot.py` configura apenas `start` em `UserTurnStrategies`; no Pipecat **1.7.0 instalado**, `stop=None` cria `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3())`. O arquivo incluído no pacote é `smart-turn-v3.2-cpu.onnx`. Portanto, propor simplesmente adicionar um detector semântico duplicaria uma capacidade existente. O trabalho necessário é tornar sua configuração explícita, registrar suas decisões e avaliar sua integração com o STT. Fontes: [configuração local](../../../src/voice_agent/bot.py#L164), [default upstream v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_turn_strategies.py), [analisador upstream](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/turn/smart_turn/local_smart_turn_v3.py).
2. **`is_final`, `finalized`, `flush_done` e fim de turno são sinais diferentes.** Confundi-los pode reduzir a espera aparente enquanto volta a cortar frases. O adapter Cartesia produz `TranscriptionFrame` para um segmento final, mas não marca `finalized=True`; a estratégia espera o detector semântico e, normalmente, o orçamento TTFS. `flush_done` confirma um `finalize`; não prova que a pessoa concluiu sua intenção. Fontes: [adapter instalado/upstream](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/services/cartesia/stt.py), [protocolo Cartesia](https://docs.cartesia.ai/api-reference/stt/websocket), [estratégia de fim de turno](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_stop/turn_analyzer_user_turn_stop_strategy.py).
3. **A regra de três palavras tem um problema verificável com transcrições divididas.** Conta palavras do frame atual; quando insuficientes, pede limpeza da agregação. Dois segmentos de duas palavras não viram um comando de quatro palavras. Isso é comportamento confirmado em teste isolado; ainda não prova que causou um incidente específico da V1. Fonte: [MinWords v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_start/min_words_user_turn_start_strategy.py).
4. **Krisp Interruption Prediction não é uma solução pronta comprovada para PT-BR.** O artigo técnico oficial do IP v1 declara inglês; a página comercial atual generaliza suporte multilíngue. A contradição deve ser resolvida por versão do modelo e avaliação PT-BR antes de adoção. O Turn Prediction v3 é outro modelo e lista português. Fontes: [artigo técnico, maio/2026](https://krisp.ai/blog/voice-ai-turn-taking-interruption-prediction/), [página comercial](https://krisp.ai/developers/).
5. **A retomada pertence ao estado da conversa e da reprodução.** O Pipecat cancela a geração em andamento numa interrupção. O contexto associado à saída local ajuda, mas não estabelece sozinho o que já tocou na rede telefônica. A extensão deve aproveitar `CallContinuationCoordinator` e sua identidade de geração, sem criar outro controlador concorrente. Fontes: [interrupções Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/interruptions), [coordenador local](../../../src/voice_agent/processors/call_continuation.py#L98).

## 2. Proveniência, versão e estado observado

Foi confirmada a versão 1.7.0 com `importlib.metadata.version('pipecat-ai')`, em Python 3.13.5. `uv.lock` fixa 1.7.0; `pyproject.toml` aceita `>=1.7.0,<2`. Os hashes SHA-256 de três arquivos decisivos — `user_turn_strategies.py`, `turn_analyzer_user_turn_stop_strategy.py` e `local_smart_turn_v3.py` — conferiram com o `RECORD` da distribuição instalada. Não foi feito upgrade nem edição de dependência.

| Componente | O que o código atual estabelece | Consequência para o plano |
|---|---|---|
| Silero | `start_secs=0.2`, `stop_secs=vad_min_silence_ms/1000`; defaults locais de confiança 0.4, silêncio 300 ms e volume 0.005 | Tratar valores como configuração do projeto; registrar os valores efetivos de cada chamada antes de comparar |
| Início do turno | Com proteção habilitada: comando textual de parada + `MinWords(min_words=3,use_interim=False)` | Interrupções comuns aguardam final do STT e três palavras no mesmo frame |
| Fim do turno | Smart Turn v3.2 por default implícito | Medir decisões e timeout, tornar versão/modelo explícitos |
| STT | Cartesia manual, `ink-whisper`, PCM 8 kHz; TTFS configurável, default local 1.5 s | Endpointing local e protocolo de finalização precisam ser avaliados juntos |
| Proteção de backchannel | Suprime tokens de acompanhamento durante fala local e, sob proteção, janela recente; também `obrigado/obrigada` | Heurística contextual existente; não adicionar outra lista independente |
| Continuação | Coordenador já arbitra geração, revisão de contexto e resultados de ferramentas | Incorporar suspensão/retomada ao mesmo estado e aos mesmos IDs |

Referências locais: [bot.py](../../../src/voice_agent/bot.py#L134), [config.py](../../../src/voice_agent/config.py#L130), [comando de parada](../../../src/voice_agent/processors/call_turn_start.py#L10), [supressão no agregador](../../../src/voice_agent/processors/call_continuation.py#L913).

**As páginas de documentação live não são um contrato exato de 1.7.0.** Por exemplo, a referência atual apresenta `ExternalUserTurnStrategies(enable_interruptions=...)` e o marcador `●` na filtragem de turnos incompletos. A distribuição instalada tem outra assinatura para a primeira classe e documenta `✓` na segunda. A referência live também descreve recursos eager que não aparecem nesse módulo instalado. Qualquer proposta dependente deles exige uma matriz de compatibilidade e, se necessário, uma atualização avaliada separadamente. [Referência live de estratégias](https://docs.pipecat.ai/api-reference/server/utilities/turn-management/user-turn-strategies), [fonte v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_turn_strategies.py).

## 3. Separar quatro decisões

Os conceitos necessários são independentes:

- **Há voz?** VAD classifica atividade acústica.
- **A pessoa quer tomar a palavra?** Política de interrupção distingue acompanhamento de comando/pergunta.
- **A pessoa terminou o que queria dizer?** Endpointing semântico avalia o fim do turno.
- **O sistema recebeu a transcrição e reproduziu a resposta?** Protocolo STT e transporte de saída tratam entrega, não intenção.

A distinção é consistente com as interfaces de início/fim de turno do Pipecat e com a separação explícita entre Turn Prediction e Interruption Prediction no artigo técnico da Krisp. A máquina abaixo é **proposta de aplicação**, não um comportamento já implementado:

```mermaid
flowchart LR
    A[Áudio de entrada] --> B[VAD: candidato de voz]
    B --> C{Estado da resposta}
    C -->|Agente falando| D[Classificar intenção de interrupção]
    D -->|Acompanhamento| E[Manter resposta em curso]
    D -->|Comando ou nova intenção| F[Cancelar geração e reconciliar reprodução]
    D -->|Incerto| G[Observar janela limitada e preservar áudio]
    C -->|Agente ouvindo| H[Agregar fala e segmentos STT]
    F --> H
    H --> I[Fim semântico + transcrição disponível]
    I --> J[Uma geração autorizada pelo coordenador]
```

Fonte conceitual: [Speech Input & Turn Detection](https://docs.pipecat.ai/pipecat/learn/speech-input). A lista de estratégias Pipecat funciona como alternativas de disparo; não deve ser interpretada como votação ou requisito de consenso. Adicionar um fallback incondicional de transcrição a um classificador de backchannel pode permitir que o fallback interrompa justamente o evento rejeitado pelo classificador. Isso decorre do [controle de estratégias em 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_turn_controller.py).

## 4. VAD e Smart Turn: capacidades e limites reais

Silero suporta 8 e 16 kHz e tem licença MIT. O wrapper instalado usa janelas de 256 amostras a 8 kHz e 512 a 16 kHz: ambas são de 32 ms. Seus tempos configurados são convertidos para contagens de janelas, portanto não são temporizadores contínuos com precisão de 1 ms. A atividade depende simultaneamente de confiança e volume suavizado. `min_volume` é um valor normalizado pelo utilitário de loudness do Pipecat, e não um RMS linear em PCM; não se deve transportar um limiar de outro VAD sem conversão. Fontes: [Silero upstream](https://github.com/snakers4/silero-vad), [wrapper Pipecat](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/vad/silero.py), [VADAnalyzer](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/vad/vad_analyzer.py), [utilitário de áudio](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/utils.py).

Smart Turn v3 usa encoder Whisper Tiny e classificador, com modelo ONNX pequeno e licença BSD-2-Clause. O projeto declara 23 idiomas, incluindo português, entrada mono a 16 kHz e contexto de até oito segundos. Isso o qualifica como candidato para nosso domínio; não constitui validação de sotaque brasileiro, μ-law telefônico, ruído e hesitações do nosso usuário. [Model card](https://huggingface.co/pipecat-ai/smart-turn-v3), [repositório oficial](https://github.com/pipecat-ai/smart-turn).

O Pipecat instalado **já reamostra** áudio de 8 kHz para 16 kHz via `soxr` antes da inferência, com preservação dos últimos oito segundos e preenchimento à esquerda para amostras menores. Não há necessidade de alterar toda a chamada para 16 kHz apenas para fazê-lo funcionar. A reamostragem adapta o formato; não restaura frequências que a telefonia não transportou. O limiar 0.5 é aplicado dentro de `_predict_endpoint`; não é exposto como parâmetro comum do construtor nessa versão. [Fonte do analisador v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/turn/smart_turn/local_smart_turn_v3.py).

O `BaseSmartTurn` analisa no stop do VAD; se considerar a fala incompleta, mantém o turno aberto até nova evidência ou o teto de silêncio de três segundos. Tem buffer anterior à voz de 500 ms, somado ao atraso de início do VAD, e emite `TurnMetricsData` com probabilidade, decisão e tempo de inferência. Esses dados permitem descobrir se uma demora veio do modelo, do timeout ou do STT. Fonte: [BaseSmartTurn v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/turn/smart_turn/base_smart_turn.py).

**Aplicação proposta:** primeiro observar essa combinação já presente. Só depois testar pequenas grades de `start_secs`, `stop_secs` e confiança com áudio idêntico e rótulos humanos. Reduzir `start_secs` pode recuperar palavras curtas e antecipar a detecção, mas também aumenta candidatos de ruído; aumentar `stop_secs` tolera pausas e adia finalização. Nenhum ajuste resolve sozinho a diferença semântica entre “aham” e “pare”.

## 5. Finalização STT e orçamento de latência

O estado observado pode ser representado assim:

| Sinal | O que permite concluir | O que não permite concluir |
|---|---|---|
| VAD stop | O detector observou a janela de silêncio configurada | A pessoa terminou a intenção |
| Cartesia `is_final` | O segmento textual está finalizado segundo o provedor | Toda a fala do turno chegou |
| Cartesia `flush_done` | Houve confirmação do comando `finalize` | O usuário não voltará a falar após uma hesitação |
| Pipecat `TranscriptionFrame.finalized` | A estratégia pode liberar sua espera de transcrição quando o detector também concordar | Uma palavra incorreta passou a estar correta |
| Smart Turn COMPLETE | O classificador estimou fim do turno | O STT entregou todas as palavras |

A estratégia instalada calcula o prazo STT a partir de `timestamp_vad_stop - stop_secs + ttfs_p99_latency`. Com 1.5 s de TTFS e 0.3 s de janela VAD, sob as demais condições satisfeitas, resta aproximadamente **1.2 s após o VAD stop**. A análise semântica participa desse prazo, não deve ser somada duas vezes. Segmentos `finalized=True` podem antecipar a liberação; texto precisa existir. Nova voz e interims invalidam conclusões antigas. Fonte: [TurnAnalyzerUserTurnStopStrategy 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_stop/turn_analyzer_user_turn_stop_strategy.py).

Há exemplo concreto na chamada `CAe1876902c7c345f8481b1460df1dee3c`: VAD stop em 20:46:15.717992, `flush_done` em 20:46:15.913795 e `user_turn_stopped` em 20:46:16.918507 UTC. São cerca de **1.005 s entre ACK e fim do turno**. Isso demonstra espera depois do ACK naquele evento, mas não estabelece sozinho que toda essa espera seja removível com segurança. [Log local](../../../logs/calls/CAe1876902c7c345f8481b1460df1dee3c.jsonl#L22).

O Pipecat recomenda medir TTFS no ambiente efetivo; os defaults upstream foram medidos com `stop_secs=0.2`. Ajustar somente o número sem reavaliar frases interrompidas pode piorar completude. Fontes: [STT Latency Tuning](https://docs.pipecat.ai/pipecat/fundamentals/stt-latency-tuning), [benchmark oficial](https://github.com/pipecat-ai/stt-benchmark).

**Correção da proposta de “aguardar flush”:** não transformar ACK em fim semântico. Uma futura ponte entre ACK e prontidão textual deve manter o detector de fim de turno, associar ACK ao ciclo correto de voz/finalização/conexão, invalidar ACK obsoleto após retomada de fala, agregar deltas sem duplicá-los e possuir timeout. O wrapper local já rastreia ACK, mas seu `wait_for_flush` não é usado pela estratégia de turno. Essa extensão tem potencial para reduzir espera; requer replay com corridas de eventos antes de uma chamada.

Outro experimento possível é coordenar melhor **quando** enviar `finalize`. Hoje ele é enviado em cada VAD stop, mesmo se Smart Turn classificar a pausa como incompleta. A documentação Cartesia adverte contra finalizar durante fala. Deve-se medir se pausas internas frequentes fragmentam contexto ASR, comparando o comportamento atual com uma política consciente do turno; não presumir que atrasar toda finalização será melhor. Fontes: [wrapper local](../../../src/voice_agent/services/cartesia_stt.py#L99), [troubleshooting manual Cartesia](https://docs.cartesia.ai/use-the-api/stt/troubleshooting/manual).

## 6. Política de interrupção e acompanhamento

Foi executado um microexperimento sem chamada ou edição de código: `MinWords(3,use_interim=False)` recebeu `BotStartedSpeakingFrame`, seguido de finais “Leia o” e “bloco C”. Resultado: dois eventos de reset, nenhum início de turno. Depois de `BotStoppedSpeakingFrame`, a transcrição “C” iniciou o turno. O fonte do agregador adiciona a transcrição antes de passar o frame ao controlador, e `_on_reset_aggregation` chama `reset()`. Portanto, a limpeza da agregação é demonstrável; a relação causal com erros específicos da V1 exige reprodução das sequências reais. Fontes: [MinWords v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/turns/user_start/min_words_user_turn_start_strategy.py), [agregador v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/processors/aggregators/llm_response_universal.py).

**Proposta incremental de política:** usar um acumulador de candidato com identidade de segmento/turno, janela limitada e histórico de deltas. Avaliar quatro resultados: acompanhamento, comando urgente, nova intenção e incerto. Comandos curtos devem ter um caminho próprio; frases substantivas não devem depender de três palavras no mesmo frame. O reconhecimento “Pare” como “Fim” exige evidência acústica adicional ou uma confirmação adequada; nenhuma regex textual recupera com certeza a palavra original.

Para os casos incertos, a política precisa explicitar seu custo: observar por mais tempo mantém o agente falando sobre uma eventual interrupção; parar imediatamente cria falsos cortes. A avaliação deve apresentar **tempo para interromper versus falsos cortes de backchannel**, além da taxa de comandos perdidos. Uma média de latência isolada não decide o melhor ponto de operação.

Krisp fornece um detector acústico de intenção integrado como `KrispVivaIPUserTurnStartStrategy`; requer SDK, modelo `.kef`, chave e conta do desenvolvedor. A instalação local de Pipecat inclui o adaptador, não prova licença, disponibilidade do SDK Python 3.13 nem qualidade em português. A documentação exemplifica `TranscriptionUserTurnStartStrategy` como fallback: no nosso caso esse fallback precisa ser condicionado, pois transcrição simples pode contornar a filtragem acústica. [Integração oficial Pipecat](https://docs.pipecat.ai/pipecat/features/krisp-viva).

O artigo técnico da Krisp fornece uma metodologia útil de curva latência/erro, mas seus números de IP v1 são de um modelo documentado para inglês. Não importar a taxa anunciada de falsos positivos como meta já atingível em PT-BR. Os preços VIVA consultados dependem de plano/acesso; esta pesquisa não estabeleceu custo unitário contratado. [Artigo técnico](https://krisp.ai/blog/voice-ai-turn-taking-interruption-prediction/), [preços oficiais](https://krisp.ai/pricing/).

Uma alternativa de pesquisa é Voice Activity Projection, que prevê a atividade futura dos dois interlocutores e modela turnos e backchannels a partir do áudio. O trabalho original e sua demonstração em tempo real dão base para usar prosódia/contexto, mas não validam uma integração pronta na V1. O estudo multilíngue consultado cobre inglês, mandarim e japonês e mostra queda ao transferir modelos monolíngues entre línguas; é motivo concreto para exigir dados PT-BR. [VAP, 2022](https://arxiv.org/abs/2205.09812), [tempo real, 2024](https://arxiv.org/abs/2401.04868), [transferência multilíngue, 2024](https://arxiv.org/abs/2403.06487).

`AlwaysUserMuteStrategy` descarta entrada enquanto o agente fala; outras estratégias limitam o mute à primeira fala ou execução de ferramenta. Isso pode ser útil para um trecho explicitamente não interrompível, mas conflita com a necessidade V1 de aceitar “Pare”. Mute não é pausa nem buffer para responder depois. [User Input Muting](https://docs.pipecat.ai/pipecat/fundamentals/user-input-muting).

## 7. Retomada: preservar intenção, entrega e identidade

Uma interrupção Pipecat cancela trabalho em andamento, limpa buffers TTS e descarta saída pendente. Seu contexto de assistente é atualizado a partir do texto sincronizado com a saída do transporte local. Esse é um limite importante na telefonia: a documentação descreve o fluxo Pipecat, enquanto Twilio possui sua própria fila. Não chamar esse texto de “ouvido no celular” sem evidência adicional. [Interrupções Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/interruptions), [protocolo Twilio](https://www.twilio.com/docs/voice/media-streams/websocket-messages).

**Desenho candidato:** estender o coordenador existente para manter, por geração, intenção/tópico ativo, unidades de fala, texto gerado, trecho enviado, confirmação de reprodução conhecida e motivo da suspensão. O cursor precisa distinguir `gerado`, `enviado`, `confirmado pela Twilio` e `descartado`; confirmação após `clear` não deve avançar o cursor como se houvesse reprodução. Ao confirmar backchannel após um corte, continuar a unidade pendente; ao confirmar mudança de assunto ou parada, cancelar a continuação. Expirar a possibilidade de retomada se o estado da conversa mudar ou a sessão encerrar.

A retomada deve possuir invariantes verificáveis: no máximo uma continuação autorizada por geração; nenhum resultado antigo recupera uma resposta cancelada; nenhuma ferramenta é executada novamente só para reconstruir fala; contexto não recebe texto descartado como já entregue. Em trechos roteirizados da V1 é possível um checkpoint por frase. Para respostas abertas e canceladas antes de terminar a geração, o restante ainda pode não existir: continuar exige uma nova inferência com objetivo e ponto explícitos, sem prometer reprodução textual idêntica.

“Pausar antes de decidir” tem escopo diferente de interromper. O Pipecat dispõe de frames para pausar processamento de um processador, mas isso não suspende automaticamente áudio já enviado à Twilio nem cria um protocolo de retomada remota. Assim, não basta substituir `InterruptionFrame` por um frame de pausa. A proposta inicial deve priorizar classificação antes do cancelamento quando viável; pausa de saída deve ser um experimento separado com limites de fila, atraso e watchdog. [Frames v1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/frames/frames.py), [Media Streams Twilio](https://www.twilio.com/docs/voice/media-streams/websocket-messages).

## 8. Experimentos falsificáveis e ordem proposta

| Ordem | Hipótese | Experimento e resultado que a refuta |
|---|---|---|
| 1 | Parte da espera atual é timeout de transcrição, não trabalho útil | Registrar Smart Turn, VAD, segmento final, finalize/ACK e início LLM na mesma linha do tempo; refuta se o detector ainda estiver INCOMPLETE ou houver texto tardio necessário durante a janela |
| 2 | Segmentação + MinWords perde comandos legítimos | Replay dos deltas reais e do caso de duas partes, comparando política atual com acumulador; refuta a atribuição V1 se as falhas reais ocorrerem antes desse componente ou com frames acima do limiar |
| 3 | Um ACK correlacionado pode reduzir espera sem truncamento | Injetar retomada antes/depois do ACK, ACK atrasado, múltiplos finalize, reconexão e último delta tardio; reprovar qualquer turno liberado com epoch antigo, palavra omitida ou geração duplicada |
| 4 | Calibrar VAD melhora frases curtas sem excesso de ruído | Repetir corpus 8 kHz com pausas internas, volume baixo, “pare”, “não”, “aham”, tosse e ruído; comparar fronteira de falsos disparos e comandos perdidos, não só acurácia global |
| 5 | Política de acompanhamento melhora a interrupção | Medir falsos cortes de “aham”, recall de “pare/espera”, tempo de parada e perda de fala por classe/contexto; reprovar se a melhora em backchannels vier de ignorar comandos curtos |
| 6 | Retomada por checkpoint mantém coerência | Interromper em fronteiras variadas, confirmar acompanhamento ou mudar assunto, atrasar `mark`/`clear`; reprovar repetição indevida, salto de conteúdo, continuação obsoleta ou pergunta “sobre o quê?” com resposta ativa conhecida |
| 7 | Algoritmo acústico novo supera baseline PT-BR | Avaliar em sombra, sem controlar a chamada; promover somente se melhorar curva latência/erro em falas de teste independentes e custo/dependência aceitáveis |

O corpus precisa preservar silêncios, o áudio de ambos os lados quando disponível e a ordem temporal original; recortes apenas da palavra eliminam pistas de prosódia e de tomada de turno. Separar desenvolvimento e teste por chamada/locutor reduz memorização dos exemplos da V1. As etiquetas humanas devem registrar intenção e limites aproximados de fala, deixando ambiguidades explícitas.

A aceitação inicial deve exigir: zero regressões nos casos críticos rotulados do corpus de regressão, contagens brutas por classe, mediana/p95 de latência e distribuição de falhas. Uma amostra pequena com zero erros não certifica uma taxa de erro baixa; ampliar coleta quando se quiser sustentar uma meta probabilística. O teste no celular permanece necessário para validar reprodução e conforto da conversa.

## 9. Limites e handoff

Não houve inferência comparativa de novos detectores nesta pesquisa. Suporte declarado a português não estabelece PT-BR telefônico. Benchmarks de fornecedores não são comparações independentes do nosso fluxo. O Smart Turn v3.0 possui benchmark público por português, mas não deve ser usado como resultado do modelo v3.2 instalado; foi excluído de qualquer conclusão quantitativa local. O corpus V1 concentra um usuário e situações dirigidas, limitando generalização.

O plano inicial deve priorizar observabilidade e contratos de estado, explicitar os componentes já ativos, substituir a contagem por frame por uma política avaliada, e só então experimentar outro detector. O controller continua dono dos turnos; o coordenador existente continua dono das gerações; o ledger de reprodução informa a entrega. Novas APIs externas que controlam turnos exigem uma alternativa exclusiva ao detector local, compatível com o idioma e a versão instalada.

Todas as referências externas acima foram consultadas em **23/09/2026**. Fontes primárias usadas: documentação Pipecat, fonte upstream `v1.7.0`, documentação Cartesia/Twilio, repositórios e model card dos autores, artigos originais VAP e documentação técnica/comercial Krisp. Páginas live são datadas pelo acesso; contratos locais foram conferidos na distribuição instalada. Nenhum custo contratado, licença comercial, qualidade de playback no celular ou suporte PT-BR de IP comercial foi presumido.

## Apêndice A — Reprodução do comportamento de MinWords

Executado em 23/09/2026 com **Pipecat 1.7.0 / Python 3.13.5**. Rodar a partir de `/mnt/nvme1tb/repos/voice-agent-v5`, usando a `.venv` desse checkout. O código apenas instancia a estratégia e entrega frames sintéticos; não conecta provedores, não faz ligação e não modifica configuração.

```bash
.venv/bin/python - <<'PY'
import asyncio
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, TranscriptionFrame
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy

async def main():
    s = MinWordsUserTurnStartStrategy(min_words=3, use_interim=False)
    events = []

    @s.event_handler('on_user_turn_started')
    async def started(*args):
        events.append('start')

    @s.event_handler('on_reset_aggregation')
    async def reset(*args):
        events.append('reset')

    await s.process_frame(BotStartedSpeakingFrame())
    for text in ['Leia o', 'bloco C']:
        await s.process_frame(TranscriptionFrame(text, '', ''))
    print('bot_speaking_fragments_Leia_o__bloco_C', events)

    events.clear()
    await s.process_frame(BotStoppedSpeakingFrame())
    await s.process_frame(TranscriptionFrame('C', '', ''))
    print('bot_stopped_C', events)

asyncio.run(main())
PY
```

Saída exata em stdout na execução observada:

```text
bot_speaking_fragments_Leia_o__bloco_C ['reset', 'reset']
bot_stopped_C ['start']
```

O Pipecat também emite logs de inicialização e depuração em stderr, com timestamps variáveis. Os dois frames de duas palavras produziram cada um `should_trigger=False`, `min_words=3`, `bot_speaking=True`; o frame final de uma palavra produziu `should_trigger=True`, `min_words=1`, `bot_speaking=False`.

**O que isso prova:** a estratégia conta palavras por frame e emite reset para cada fragmento abaixo do limiar enquanto considera o bot falando. A limpeza efetiva da agregação é estabelecida pela ligação desses eventos ao método `_on_reset_aggregation` do agregador, inspecionada na seção 6; este microexperimento não instancia o pipeline inteiro. **O que continua hipótese:** que esse mecanismo causou uma ocorrência específica de “bloco B/C” ou perda de palavras na V1. Essa atribuição depende do replay da sequência real de frames e do estado da reprodução naquela ocorrência.
