# Áudio, reprodução e latência: base técnica para o plano

Pesquisa em 23/09/2026. Escopo: caminho Twilio → Pipecat → Cartesia TTS → Twilio, continuidade, contabilização de reprodução, cancelamento e medição. Este documento propõe trabalho; não altera o runtime nem constitui validação de uma correção.

## Resultado principal

A primeira intervenção deve ser fechar a lacuna entre áudio produzido, emissão local e reprodução remota. O transporte ativo já implementa ritmo de envio e preservação de cauda parcial. Os registros da última V1 não demonstram um defeito de divisão dos pacotes, embora o relato auditivo de corte continue válido. Substituir transporte, acrescentar outro buffer ou aplicar crossfade antes de localizar a descontinuidade pode aumentar latência e esconder a causa.

Há quatro marcos distintos:

| Marco | Evidência disponível ou necessária | Limite |
|---|---|---|
| Gerado | PCM retornado pelo TTS, contexto e contagem de amostras | Pode estar à frente da reprodução por vários segundos. |
| Emitido localmente | Evento de passagem pelo transporte; idealmente sucesso da chamada WebSocket e bytes serializados | O evento atual não é confirmação do provedor. |
| Reprodução concluída na Twilio | `mark` correlacionado e não invalidado por `clear` | Não mede diretamente alto-falante, Bluetooth ou rede móvel do celular. |
| Ouvido pelo avaliador | Gravação controlada na ponta ou avaliação humana correlacionada | Não pode ser inferido de HTTP 200, duração da chamada ou PCM local. |

## Versão e caminho efetivamente inspecionados

- `uv.lock` e ambiente `.venv`: **pipecat-ai 1.7.0**, Python 3.13.5, websockets 15.0.1, soxr 1.0.0.
- Comparação em memória contra a tag upstream `v1.7.0`: `transports/websocket/fastapi.py`, `transports/base_output.py`, `serializers/twilio.py`, `services/cartesia/tts.py` e `audio/resamplers/soxr_stream_resampler.py` são byte a byte iguais aos arquivos instalados. Portanto, os achados abaixo não dependem de presumir um patch local da biblioteca.
- A aplicação instancia `FastAPIWebsocketTransport` com `ValidatedTwilioFrameSerializer` em [app.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:828). O transporte alternativo em `transports/twilio_transport.py` contém mecanismos de `mark`, mas não é o caminho utilizado nesta chamada.
- Pipeline de entrada e saída a 8 kHz em [bot.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:798). O log da chamada confirma PCM gerado e entregue localmente a 8 kHz, mono. A configuração de TTS usa agregação por token e buffer de 100 ms, conforme [config.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:142) e configuração local consultada por chaves específicas.
- O adaptador Cartesia 1.7.0 usa API `2026-03-01` por padrão. A documentação pública atual mostra exemplos de versão mais recente; uma funcionalidade documentada hoje deve ser conferida contra a versão efetiva antes da implementação. Não se propõe atualização implícita de API.

## Contrato do transporte e lacunas concretas

Twilio exige áudio de saída μ-law, 8 kHz, base64, sem cabeçalho de arquivo. O áudio é reproduzido na ordem recebida. `mark` informa término de reprodução do material anterior; `clear` esvazia a fila e também faz retornar marcas pendentes. As mensagens recebidas oferecem `sequenceNumber`; mídia oferece `chunk` e timestamp relativo ao início do stream. Essas propriedades permitem rastreamento, mas o ACK não contém uma distinção pronta entre “reproduzido” e “devolvido por limpeza”. [Contrato oficial](https://www.twilio.com/docs/voice/media-streams/websocket-messages).

No serializer instalado, `InterruptionFrame` vira `clear`; PCM vira `media`; mensagens de transporte podem enviar JSON arbitrário. Entretanto, `deserialize` trata mídia e DTMF e ignora `mark`. Também não preserva o timestamp, número da sequência e número do chunk no frame PCM. O wrapper do projeto valida a identidade do stream inclusive para `mark`, mas delega à implementação que o ignora. Existe, portanto, uma extensão pequena e bem delimitada possível no wrapper ativo. [Upstream 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/serializers/twilio.py), [wrapper local](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/validated_twilio_serializer.py:26).

O transporte WebSocket já simula um dispositivo de áudio: divide/envia quadros e mantém um relógio de envio. Com os defaults usados, cada quadro de PCM possui 40 ms. O parâmetro opcional de packetização binária não se aplica ao JSON textual produzido pelo serializer Twilio. Há um limite de observabilidade: `send` captura exceções e apenas registra aviso; a escrita de áudio pode retornar sucesso lógico mesmo após essa captura. Não há evidência de que ocorreu uma exceção nesta V1; o ponto é que a captura depois do transporte, sozinha, não certifica a entrega. [Upstream 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/transports/websocket/fastapi.py).

A Twilio documenta descarte quando sua fila excede dez minutos e recomenda controlar o ritmo e acompanhar marcas. Esse limite é proteção extrema, inadequada como orçamento aceitável para conversa. Para este produto, precisamos monitorar atraso em centenas de milissegundos e crescimento da fila. Não aplicar espera por ACK a cada quadro de 40 ms: isso acrescentaria o tempo de ida e volta ao fluxo e pode criar subalimentação da reprodução. [Aviso 31931](https://www.twilio.com/docs/api/errors/31931).

## O que os cortes podem representar

| Hipótese | Como distinguir | Prioridade atual |
|---|---|---|
| Silêncio já presente no TTS | Escutar/medir PCM original por contexto e comparar ao pós-processamento | Alta: separa geração de entrega. |
| TTS sem áudio novo enquanto a fila esvazia | Correlacionar chegada de chunks, duração acumulada e espera da fila | Alta: tokenização/buffering podem influenciar. |
| Cancelamento real ou repetido | Relacionar decisão de interrupção → `clear` → contexto descartado | Alta: problema conhecido de controle de turno. |
| Pausa natural entre frases | Comparar alinhamento de texto e áudio; não contar toda pausa como defeito | Alta: evita “corrigir” prosódia legítima. |
| Perda de cauda parcial | Teste de tamanho não múltiplo de 40 ms, `TTSStoppedFrame`, `EndFrame` e interrupção | Gate de regressão; parte do suporte já existe. |
| Artefato de conversão ou reset de filtro | Comparar taxas, amostras e estado do resampler | Baixa para esta V1 a 8 kHz; relevante ao mudar taxas. |
| Atraso/efeito depois do servidor | PCM local correto, marcas e teste controlado na ponta | Ainda não medido. |

O `base_output` 1.7.0 já completa o último chunk parcial com silêncio antes de `TTSStoppedFrame`. Em interrupção, descarta o restante intencionalmente. `BotStoppedSpeakingFrame` nasce do fluxo local, incluindo uma saída por timeout se faltarem frames; não é uma confirmação da Twilio. Logo, é necessário distinguir término local, conclusão da geração e reprodução remota estimada. [Upstream 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/transports/base_output.py).

A última chamada possui 2.406 quadros de saída local, somando 96,24 s. Nos resumos de resposta, o maior intervalo descoberto informado foi 11,81 ms; os demais ficaram abaixo de 1,88 ms. Isso enfraquece a hipótese de grandes buracos na emissão local, sem excluir silêncio dentro do PCM, erro de atribuição de contexto, cancelamento ou problema posterior ao servidor. Fonte: [log da chamada](/mnt/nvme1tb/repos/voice-agent-v5/logs/calls/CAe1876902c7c345f8481b1460df1dee3c.jsonl) e [avaliação V1](/mnt/nvme1tb/repos/voice-agent-v5/data/call-validation/rodada-v1-diagnostica-20260923/attempt-8.md).

O resampler de streaming mantém histórico e retorna os bytes sem conversão quando entrada e saída possuem a mesma taxa; é o cenário documentado nesta chamada. Quando houver conversão real, deve-se testar atraso interno, drenagem no término e reset na interrupção: a API SoXR possui atraso de filtro, `last=True` para encerrar uma sequência e `clear()` para reset. O wrapper Pipecat analisado usa `resample_chunk` sem sinal de fim e pode limpar histórico após inatividade. Isso é um risco a investigar para outras configurações, não uma causa comprovada dos cortes presentes. [Pipecat 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/audio/resamplers/soxr_stream_resampler.py), [API SoXR](https://python-soxr.readthedocs.io/en/stable/soxr.html) — página atual 1.1.0, enquanto o pacote local é 1.0.0.

## TTS, texto falado e continuidade

Cartesia expõe contextos, cancelamento, conclusão de geração e timestamps de palavras. O término de geração não significa término de reprodução. Seu `flush_id` pode identificar fronteiras de submissões dentro de um mesmo contexto; não é recibo de reprodução. [WebSocket TTS](https://docs.cartesia.ai/api-reference/tts/websocket), [context flushing](https://docs.cartesia.ai/api-reference/tts/working-with-web-sockets/context-flushing-and-flush-i-ds).

O adaptador Pipecat usa esses contextos e timestamps, ignora respostas para contextos que já não estão disponíveis e atualmente não precisa de `flush_done` para encerrar cada submissão. Agregação por token oferece menor espera por pontuação, mas altera o material disponível para o provedor decidir prosódia. Comparar token/100 ms com sentence/0 ms e, se necessário, um pequeno conjunto de buffers é um experimento adequado. Não há base para declarar que reduzir o buffer a zero melhora a chamada. [Adaptador 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/services/cartesia/tts.py).

O processador local de remoção de silêncio inicial mantém 20 ms antes da primeira amostra acima do limiar, por contexto. Depois de detectar voz, deixa o restante passar. Ele não remove deliberadamente pausas internas. Entretanto, preserva `pts` e não corrige timestamps de palavras pelo tempo removido. Como a biblioteca ancora timestamps quando recebe o primeiro áudio, há uma hipótese concreta de desalinhamento entre áudio encurtado e texto contabilizado como falado. Antes de usar esses timestamps como cursor preciso de retomada, testar frases com silêncio inicial conhecido e interrupções antes/depois da primeira palavra. Não foi demonstrado que esse risco causou as falhas atuais. [Processador local](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/tts_leading_silence.py:69), [sequenciamento TTS 1.7.0](https://github.com/pipecat-ai/pipecat/blob/v1.7.0/src/pipecat/services/tts_service.py).

## Instrumentação mínima proposta

Evoluir o [observador existente](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/observability/call_events.py:350), preservando a distinção `played=false` já registrada para eventos locais.

1. **Identidade:** `call_id`, `stream_id`, `turn_id`, `response_id`, `generation_epoch`, `tts_context_id`, intervalo de amostras e nome único da marca. Preservar metadados antes das recriações de frames no transporte; o frame reconstruído na saída perde parte da identidade original.
2. **Entrada:** recepção monotônica, timestamp relativo Twilio, sequência/chunk, bytes e lacunas. Não subtrair diretamente relógios do provedor e do processo. Ajustar uma origem comum e registrar a incerteza.
3. **Saída:** TTS gerou; trim removeu N amostras; transporte enfileirou; serializou; escrita retornou ou falhou; marca foi enviada/recebida; `clear` foi enviado. Distinguir tentativa de escrita e confirmação do protocolo.
4. **Livro de reprodução:** marcas periódicas inicialmente a cada 200–400 ms e no fim de uma unidade falada, como faixa experimental. Inserir marca na mesma fila ordenada da mídia correspondente; uma mensagem urgente poderia ultrapassar áudio ainda não enviado. Não pressupor que uma marca emitida quando o TTS terminou vem depois da mídia ainda na fila.
5. **Estado após limpeza:** toda marca ainda pendente na emissão de `clear` vira `cancelled_or_unknown`; ACK posterior não a transforma em “ouvida”. Uma corrida ACK/clear impede certeza sobre o último trecho; conservar essa incerteza. Marcas antigas ou duplicadas não podem concluir a geração nova.
6. **Métricas:** duração produzida, duração emitida, atraso de fila local, duração pendente de confirmação remota, tempo de escrita, RTT aparente das marcas, lacunas não cobertas pelo áudio, bytes descartados por motivo, interrupção→clear e última confirmação→encerramento. Marcas medem conclusão, não o instante exato do primeiro som no telefone.

Um estado útil possui eixos separados: geração ativa, áudio local pendente e reprodução remota pendente/incerta. Usar um timer único de `bot_speaking` ou estender arbitrariamente a janela de “aham” encobre divergências. Na ausência de ACK, entrar em estado desconhecido com timeout limitado; não manter a chamada ocupada indefinidamente nem declarar reprodução concluída.

## Invariantes de ciclo de vida

As seguintes regras são proposta de engenharia a validar, aproveitando os IDs e estados já presentes no coordenador de continuação:

- Incrementar `generation_epoch` em interrupção aceita, substituição de resposta e encerramento. Todo resultado tardio de LLM/TTS/ferramenta é confrontado com sua origem antes de gerar fala.
- Cancelamento deve ser idempotente: repetição de eventos não gera múltiplas retomadas, novos `clear` desnecessários ou fechamento de contexto novo.
- Solicitar cancelamento de uma coroutine e observar `CancelledError` não prova que uma chamada HTTP, thread de inferência ou trabalho no provedor parou. Registrar separadamente cancelamento solicitado, tarefa local encerrada e resultado tardio descartado. O bloqueio por epoch continua necessário após cancelar o await.
- Um resultado tardio de ferramenta pode ser útil ao estado de negócio sem autorizar fala tardia. Respeitar a semântica de cancelamento de cada ferramenta e impedir repetição de efeitos externos durante retomada.
- Separar concluir geração, drenar saída e encerrar chamada. Encerramento normal espera o último marco de reprodução com limite; desconexão do usuário cancela imediatamente tarefas e limpeza local, sem esperar confirmação inalcançável.
- Para retomada, preferir inicialmente uma fronteira de frase com confirmação conservadora. Se a limpeza ocorreu entre marcas, pode ser necessário repetir um pequeno trecho. Não prometer retomada no fonema exato, nem deduzir “ouvido” de todo o texto gerado. Não retomar automaticamente após “Pare” ou mudança real de assunto.

Pipecat já cancela processamento e limpa áudio ao interromper; o estado de retomada exigido pelo produto precisa ser explícito e coexistir com essa semântica. [Interrupções no Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/interruptions).

## Latência: medir caminho crítico, sobreposição e limites

Na chamada `CAe1876902c7c345f8481b1460df1dee3c`, as nove respostas de origem LLM apresentaram mediana de **3,286 s**, mínimo 2,806 s e máximo 4,031 s até o primeiro PCM não silencioso entregue ao transporte local. A saudação foi excluída porque não tem a mesma âncora de fim de fala. É uma amostra diagnóstica pequena; não estima p95 de produção.

As medianas por etapa foram VAD 300 ms; espera residual pela transcrição 195 ms; espera posterior para liberar turno 1.203 ms; primeiro conteúdo LLM 1.350 ms; primeiro áudio TTS 314 ms; passagem local final 1,53 ms. **Somar medianas de etapas não reproduz necessariamente a mediana total.** O STT já processa durante a fala, e a geração restante de LLM e TTS se sobrepõe à reprodução. Só somar intervalos consecutivos da mesma resposta no caminho até o primeiro som; apresentar spans completos à parte.

Plano experimental de orçamento, condicionado a preservar reconhecimento e turnos:

| Componente | Meta inicial para investigar, não garantia |
|---|---|
| Fim de fala → liberação do turno | Mediana de 0,5–0,9 s, medida no corpus; comparar à espera atual de aproximadamente 1,7 s. |
| Liberação → primeiro conteúdo LLM | Medir por modelo/configuração; inicialmente manter a distribuição observada como referência. |
| Primeiro texto utilizável → PCM não silencioso | 0,2–0,45 s como faixa experimental, com áudio e pronúncia aprovados. |
| PCM → escrita local | p95 inferior a um chunk de 40 ms sob carga prevista. |
| Fim de fala → saída local | Buscar mediana de 2,0–2,7 s antes de prometer um SLO; depende da redução segura de espera de turno. |
| Saída local → celular | Medir separadamente. Sem orçamento validado atualmente. |

Evitar “otimizar” início precoce respondendo antes de terminar a frase. Medir também taxa de resposta prematura, corte de palavra, interrupção falsa e retomada incorreta, pois uma queda de latência que aumenta esses erros é regressão.

## Testes necessários para autorizar mudanças

| Teste | Prova requerida |
|---|---|
| Stream de PCM repartido em tamanhos aleatórios | A sequência reconstruída preserva amostras, ordem e duração; último fragmento não desaparece. |
| TTS termina, fila ainda cheia, depois marca | A marca fica depois do áudio correspondente, mesmo com tarefas concorrentes. |
| `clear` cruza ACK e chega ACK antigo/duplicado | Não contabiliza material cancelado como ouvido e não encerra resposta nova. |
| Interrupção antes do primeiro chunk e durante a cauda | Áudio tardio do contexto cancelado não escapa; próxima resposta começa limpa. |
| Await cancelado, worker/provedor continua | Resultado chega depois de `CancelledError` e é descartado pelo epoch; não emite áudio nem repete ferramenta. |
| Fim normal versus desligamento remoto | Fim normal drena dentro do prazo; desligamento libera recursos sem deadlock. |
| Falha de `send_text` | Telemetria distingue falha de emissão; não declara entrega remota. |
| Silêncio inicial + timestamps | Trim não desloca o cursor de texto em relação ao áudio real. |
| Taxas iguais e conversão real | 8→8 preserva bytes; outros pares validam atraso e drenagem do filtro. |
| Token/sentence com pausas e números | Comparação auditiva e de waveform, incluindo uma frase contínua e pausas legítimas. |
| Replay com relógio controlado | Reproduz corridas com agendas determinísticas, sem depender de sleeps aleatórios. |
| Celular V1 controlada | “Aham” no meio, perto do fim e após o fim; “Pare”; mudança de assunto; desligamento durante fala. Correlacionar feedback com marcas e áudio. |

Adicionar ring buffer só se a telemetria demonstrar subalimentação e se o atraso introduzido couber no orçamento. Aplicar fade/crossfade apenas diante de descontinuidade de waveform comprovada: sobrepor pacotes de fala pode remover/duplicar fonemas. Reduzir chunk size ou trocar o transporte exige uma comparação com o padrão de 40 ms e validação de CPU, taxa de mensagens, interrupção e drenagem.

## Decisões sugeridas para o plano geral

1. Instrumentar o caminho ativo e definir semântica de reprodução antes de afirmar que o segundo “aham” ocorreu depois do áudio ouvido.
2. Introduzir ledger de marcas e testes de cancelamento como base para retomada conservadora; manter incerteza explícita após `clear`.
3. Usar replay e A/B pequeno para TTS/trim; corrigir somente a etapa que reproduzir o defeito.
4. Reduzir espera de turno em trabalho coordenado com STT/VAD; transporte local já representa parcela mínima da latência inicial observada.
5. Tratar suporte a novas taxas, troca de transporte e algoritmos de suavização como trabalho condicionado a evidência, evitando ampliar o runtime antes de estabilizar seus contratos.

Fontes consultadas são documentação oficial, código upstream com versão e artefatos locais. Permanecem desconhecidos o instante exato de reprodução no celular, a causa dos cortes percebidos e a precisão de retomada por palavra após trim/cancelamento; esses pontos têm testes definidos acima.
