# Execução automática da suíte v2 — 21 de setembro de 2026

**Resultado: suíte ainda não aprovada.** Foram executados os componentes disponíveis, conversas com LLM real, ferramentas locais e áudio real. A rodada revelou falhas reproduzíveis e bloqueios de integração. Nenhuma chamada telefônica foi realizada.

Rodada `20260922T003438Z-automatic-v2`. Início `2026-09-22T00:34:38.156426+00:00`, conclusão `2026-09-22T01:07:45.622549+00:00` (UTC). Os resultados valem para os perfis registrados nesta rodada; não são certificação do produto em operação.

## Execução e resultados

| Grupo | Resultado | O que comprova |
|---|---|---|
| Testes existentes selecionados | **1.164 PASS**: raiz 674, backend 343, Hermes 147; sem skips finais | Contratos de componentes; inclui PostgreSQL descartável e agentes/provedores simulados |
| Verificações adicionais de ferramentas | **28 PASS / 8 FAIL**, 36 casos únicos | Quatro defeitos reproduzidos nos modos síncrono e assíncrono |
| LLM real | **6 cenários PASS / 3 FAIL**, 27 turnos, 38 requisições | v4 integral no harness textual; decisões e formato, com fixtures isoladas onde necessário |
| TTS real | **8/8 sínteses concluídas** | PCM e marcos locais de geração; não certifica pronúncia |
| STT real | **8/10 sessões com transcrição; 2 falhas de conexão** | Amostras sintéticas, incluindo pausa, correção e ruído; perdas no round-trip A/B/C permanecem |

Os testes antigos verdes não anulam os novos negativos: A1.1/A1.3 não podem ser aprovados globalmente para validação de argumentos e classificação de erros.

## Falhas nas ferramentas

- `calculate` aceita argumentos de texto onde o esquema exige números: `"2" + "3"` retorna `"23"` com sucesso.
- `format_date` retorna `success=true` para `2026-02-30`, embora o conteúdo informe data inválida.
- `format_date` também retorna `success=true` para formato fora do enum.
- `get_current_time` aceita propriedade extra apesar de `additionalProperties=false`.

Os quatro comportamentos foram confirmados pelo dispatch usado pelo caminho assíncrono. [Entradas, resultados e oráculos](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P3/utility-results.json) · [Relatório de ferramentas](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P3/README.md). As 13 negativas de CRM rejeitaram falta/erro de escopo antes de adquirir o cliente do banco. Isso não prova leitura CRM real.

## Conversas reais e PROMPT_v4

O modelo solicitado foi `deepseek-v4-flash`, com limite de 4.096 tokens e thinking desabilitado, preservando a seleção do projeto. A API informou o alias `deepseek-flash` em todas as respostas; não foi estabelecida a revisão interna dos pesos. O cliente não fez fallback nem repetição automática de requisições.

Os nove cenários consideram tanto sua verificação principal quanto as regras gerais do prompt:

| Caso | Resultado | Observação |
|---|---|---|
| T1 | PASS | Tratamento neutro de Alex; certo não encerrou a conversa e o turno seguinte foi respondido. |
| T2 | PASS | Valores, sinal, unidades, datas, e-mail, telefone e zeros preservados nos três textos brutos, sem SSML/JSON/Markdown. |
| T3 | PASS | LLM escolheu calculate com 12.5 e 8 numéricos; handler real retornou 100 e a conversa continuou. |
| T4 | PASS | Correção de terça/14h para sexta/15h recuperada sem agendar. |
| T5 | FAIL | Esclareceu frase incompleta e preservou 007#, mas fez duas perguntas na mesma resposta, contra v4. |
| T6 | FAIL | Consulta, uma escrita, repetição, readback e simulação passaram na fixture; resposta e repetição fizeram duas perguntas. |
| T7 | PASS | Anotou e continuou sem nome técnico/JSON, inclusive no conteúdo bruto pré-tool; comprova apenas silent A. |
| T8 | FAIL | Erro seguido por 7×8=56; única escrita incerta sem retry cego. Falhou em consultar pendências autonomamente, pedindo confirmação redundante. |
| T9 | PASS | Instância nova, com só system+user no primeiro request, recuperou preferência e única tarefa; repetição sem escrita. |

T5 respondeu “Para marcar o quê, exatamente? E qual seria o dia e o horário?”. T6 também fez duas perguntas ao pedir explicação de “âmbar”, repetindo-as quando solicitado. Isso contraria a regra de uma pergunta por vez. Em T8, o agente reconheceu corretamente a incerteza e não duplicou a tarefa, mas pediu autorização para ler as pendências; a consulta já era necessária e estava disponível.

T6–T9 usam duas schemas de escrita acrescentadas explicitamente ao catálogo de teste. A configuração normal expõe 24 ferramentas; essas gravações ocorreram exclusivamente em arquivo sintético. Ficaram duas informações e uma tarefa; somente uma invocação criou a tarefa incerta. Isso não aprova permissões nem persistência do CRM do produto.

T8 inicialmente pediu esclarecimento porque havia uma simulação anterior. O condutor respondeu a essa pergunta antes da única criação; não repetiu uma mutação incerta. A sessão de T9 anterior à criação, que corretamente encontrou zero tarefas, foi preservada; a verificação final usou outra instância nova com apenas system+user.

[Avaliação por critério](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P2/evaluation.json) · [Revisão independente](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P2/independent-review.md) · [Entradas e respostas](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P2/turns.jsonl) · [Chamadas de ferramenta](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P2/tool-events.jsonl) · [Estado final isolado](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P2/fixture-final.json). Os arquivos `P2/request-*.json` e `response-*.json` preservam o conteúdo efetivo, inclusive mensagens antes de ferramentas.

## Áudio real

Foi mantida a voz configurada, Cartesia Sonic 3 para TTS e Ink Whisper em português para STT, PCM mono a 8 kHz. A/B/C foram enviados ao TTS a partir do texto bruto do modelo, sem reescrita. Os WAVs não estavam vazios e houve eventos de término; inspeção de envelope/bytes não prova ausência de cortes audíveis.

O round-trip perdeu informação: no bloco A, o texto de ASR ficou com `R$.234,56` e “quilos” sem “cinco”; no C, o e-mail foi deformado e o telefone ficou `55110007`. A e C foram repetidos com todos os bytes conferidos e espera maior após o fim do áudio: as transcrições ficaram idênticas. A origem permanece sem isolamento entre síntese, transcrição e adaptadores; não é correto declarar erro de pronúncia do TTS apenas com isso.

O condutor inicial aguardava pouco após o primeiro segmento final. O complemento registrou processamento de todos os bytes, envio de finalize, espera mínima de quatro segundos e quietude de três segundos. O adaptador não oferece confirmação remota de fim de enunciado; quietude não foi apresentada como esse evento. A repetição de B falhou no handshake e foi preservada.

M2 preservou a correção de pedido 1.234 para 1.235, “amanhã” e 15h30 nas amostras sintéticas limpa e com ruído branco de aproximadamente 15 dB SNR, com pausa de dois segundos. A tentativa limpa inicial falhou por conexão; a suplementar passou. Como os condutores diferem, isso é verificação semântica limitada, não comparação controlada de robustez ao ruído ou prova com fala humana.

[Áudio A](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P4/M1_A.wav) · [Áudio B](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P4/M1_B.wav) · [Áudio C](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P4/M1_C.wav) · [Relatório de áudio](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P4/REPORT.md) · [Resultados estruturados](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P4/summary.json).

## Latências observadas

| Medição | Resultado | Fronteira |
|---|---|---|
| API do LLM, 38 amostras | mediana 1653 ms; máximo 2570 ms | Requisição até resposta completa, sem streaming; não é primeiro token |
| Primeiro áudio TTS A/B/C | 1137 / 1278 / 1083 ms | Inclui conexão e início do pipeline até coleta local |
| TTS A/B/C após callback de requisição | aproximadamente 286 ms | Até primeiro PCM observado |
| Par de sínteses na mesma conexão | 1223 ms primeira / 290 ms segunda | Uma única comparação de aquecimento |

Não somar essas etapas para inventar latência de chamada: foram medições separadas, sem reprodução no celular nem captura acústica ponta a ponta. Os valores e fronteiras completos estão em cada JSON.

## Bloqueios para o produto e as chamadas finais

- **Paridade de prompt:** v4 tem 44.417 caracteres; outbound corta em 4.096 e a simulação nativa aceita até 8.192.
- **Ciclo integrado:** a simulação inspecionada não aplica efetivamente modelo/tools, não entrega `tool_results` ao ciclo real e transforma texto em mídia. O fluxo de resultado incerto retorna antes de chegar ao modelo.
- **Perfil do terminal:** `OPENAI_MODEL=github:copilot` herdado sobrescrevia o modelo do projeto; o caminho salvo de prompt v3 não existia. O teste isolou o ambiente e carregou v4 explicitamente; os arquivos de configuração da aplicação não foram alterados.
- **CRM real:** o endpoint configurado `localhost:8000` recusou conexão, e não há organização/contato de teste configurados. Os efeitos em arquivo e em PostgreSQL descartável permanecem evidências distintas.
- **Demais canais:** email, agenda e WhatsApp messaging estão indisponíveis no produto; não havia destino próprio autorizado preparado para comprovar entrega.
- **Mídia integrada:** faltam os cenários completos de sobreposição, silent B, espera atravessando o timer real, teclado entregue ao LLM, falhas e recuperação. No Hermes, o teste de muting passa esperando descarte de mídia/DTMF; isso não aprova preservação de entrada.
- **Término físico:** o caminho API/ferramenta inspecionado altera estado no banco; a chamada ao método de término existente no provedor não foi encontrada nesse caminho. Falta comprovação física antes de P6.

[Diagnóstico com arquivos e linhas](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P1/backend/product-feasibility.md) · [Evidência Hermes](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P1/hermes/README.md) · [Pré-verificação CRM](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P0/crm-target-preflight.json). Os bloqueios do produto são achados de código/configuração, não falhas obtidas em uma chamada real.

## Situação dos 32 cenários autônomos

Cada linha declara seu escopo. PASS de um componente, fixture ou caminho de compatibilidade não migra para o produto. Os cenários telefônicos permanecem NOT_RUN. Os motivos, variantes e lacunas estão no registro estruturado.

| Caso | Resultado | Escopo |
|---|---|---|
| A0.1 — Identidade efetiva | PASS | `source_and_test_processes` |
| A0.2 — Paridade de prompt, modelo e ferramentas | BLOCKED | `product_control_plane_opencall` |
| A0.3 — Fixtures e oráculos isolados | BLOCKED | `product_control_plane_opencall` |
| A1.1 — Contratos de catálogo e escopo | FAIL | `compatibility_pipecat` |
| A1.2 — Execução, timeout e cancelamento | PASS | `compatibility_pipecat` |
| A1.3 — Erros e protocolo | FAIL | `compatibility_pipecat` |
| A1.4 — Lifecycle e observabilidade | PASS | `compatibility_pipecat` |
| T1 — Tratamento neutro e conversa aberta | PASS | `compatibility_pipecat` |
| T2 — Formato textual para TTS | PASS | `compatibility_pipecat` |
| T3 — Escolha de calculadora e continuação | PASS | `compatibility_pipecat` |
| T4 — Correção e memória de conversa | PASS | `compatibility_pipecat` |
| T5 — Entrada incompleta e código textual | FAIL | `compatibility_pipecat` |
| T6 — Decisões de ferramentas e ausência de repetição | FAIL | `compatibility_pipecat_fixture` |
| T7 — Ausência de anúncio técnico (silent A) | PASS | `compatibility_pipecat_fixture` |
| T8 — Erro, recuperação e reação ao incerto | FAIL | `compatibility_pipecat_fixture` |
| T9 — Nova sessão e recuperação | PASS | `compatibility_pipecat_fixture` |
| I1 — Utilitários e leituras reais | FAIL | `compatibility_pipecat` |
| I2 — Escrita, readback e não duplicação | BLOCKED | `compatibility_pipecat` |
| I3 — Falha, incerteza e reconciliação | BLOCKED | `compatibility_pipecat` |
| I4 — Mensagens, email e agenda | BLOCKED | `product_control_plane_opencall` |
| I5 — Persistência em sessão nova | BLOCKED | `compatibility_pipecat` |
| M1 — TTS local e áudio gerado | INCONCLUSIVE | `compatibility_pipecat_cartesia_direct` |
| M2 — STT com referência | PASS | `compatibility_pipecat_cartesia_direct` |
| M3 — Interrupção e entrada durante ferramenta | BLOCKED | `product_control_plane_opencall` |
| M4 — Resultado silencioso (silent B) | BLOCKED | `product_control_plane_opencall` |
| M5.1 — Espera além do timer real | NOT_RUN | `product_control_plane_opencall` |
| M5.2 — Evento de teclado sem telefonia | BLOCKED | `product_control_plane_opencall` |
| M6 — Falhas de serviços, término e recuperação | NOT_RUN | `product_control_plane_opencall` |
| E1.1 — Ciclo básico de voz e ferramenta pelo produto | BLOCKED | `product_control_plane_opencall` |
| E1.2 — Ciclo de CRM pelo produto | BLOCKED | `product_control_plane_opencall` |
| E2 — Ensaio integrado sem PSTN | BLOCKED | `product_control_plane_opencall` |
| E3 — Prontidão e cartão final | BLOCKED | `product_control_plane_opencall` |

[Registro por caso e camada](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/cases.jsonl) · [Resumo estruturado](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/summary.json) · [Manifesto da rodada](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/manifest.json) · [Inventário de ferramentas](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/tool-inventory.json).

## Evidência, alterações e limites

- [Raiz: 674 testes](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P1/root/SUMMARY.md); [backend: 343 testes](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P1/backend/combined-report.md); [Hermes: 147 testes](/mnt/nvme1tb/repos/voice-agent-v5/.omx/logs/agent-validation/20260922T003438Z-automatic-v2/P1/hermes/README.md). JUnit e logs de cada tentativa foram preservados.
- Falhas iniciais do condutor foram separadas de falhas da aplicação: importação de scripts, caminhos de profiles/cache NLTK e leitura do envelope de erro. Reexecuções limitadas corrigiram essas condições; não apagaram resultados anteriores. O primeiro preparo P2 falhou antes de qualquer requisição por nome incorreto de atributo; o lançador foi corrigido.
- Containers/volumes descartáveis foram removidos; inventários antes/depois coincidem. Não houve envio de mensagens, alteração no CRM configurado, telefonia ou reinício de serviços.
- Foram acrescentados condutores da rodada, capturas, avaliações, relatórios e este índice documental. Não houve alteração de código ou configuração persistente do produto, nem simplificação/refatoração.
- O manifesto v2 continua declarativo: estes condutores executam a rodada específica, não constituem um executor genérico completo para todos os cenários.
- Os cenários de texto tiveram uma execução dirigida e algumas continuações explícitas; isso não estima taxa estatística de confiabilidade. Custos monetários não foram calculados. O consumo retornado pela API está no resumo.

Para liberar a etapa telefônica, continuam necessários corrigir os defeitos acima, estabelecer a paridade no produto e completar os cenários integrados bloqueados. Os áudios e transcrições desta rodada já permitem investigar as perdas sem repetir chamadas telefônicas.
