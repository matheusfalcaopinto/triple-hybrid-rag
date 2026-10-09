# Escopo corrigido: validação do pipeline do agente de voz

Em 22/09/2026, o usuário esclareceu que o objetivo é testar e validar os elementos e integrações inerentes ao pipeline do voice agent, e não a integração entre módulos do sistema, como OpenCall, backend e frontend. Esta orientação prevalece sobre os gates intermodulares acrescentados ao plano v2 e à campanha de remediação.

**Goal textual concluído:** foram finalizados os testes de fluxo de chamada possíveis no harness de texto/terminal, usando `scripts/run_local.py`; [resultado e limites](reports/2026-09-22-terminal-call-suite.md). A lista abaixo descreve o pipeline de interesse. Os testes locais de eventos usam entradas controladas e comprovam apenas seus contratos.

**Etapa atual, solicitada depois desses resultados:** ampliar a suíte manual para incluir as pendências e relatar seus gaps de integração. O [plano v4](manual-call-suite-v4.md), o [cartão do celular](../guides/LIVE_CALL_TEST_CARD.md) e o [relatório dos gaps](reports/2026-09-22-call-suite-integration-gaps.md) especificam três chamadas V1/V2/V3, com preparação autônoma. Espera explícita, DTMF e silent B são obrigatórios para aceite completo, ainda bloqueado pelas integrações descritas. Esta revisão é documental, não uma execução ou reabertura do goal concluído. Não altera a exclusão das integrações entre módulos.

## O que pertence ao objetivo

- STT: reconhecimento, pausa, correção, números, ruído e recuperação de falhas.
- LLM e prompt: contexto efetivo, tratamento, conversa aberta, memória, decisões, fidelidade e formato textual adequado ao TTS.
- Ferramentas dentro do atendimento: catálogo efetivo, seleção, argumentos, retorno, continuidade, modos silenciosos, espera, timeout, falha, incerteza e ausência de duplicação. Usar alvos isolados ou respostas controladas, identificando exatamente o que cada teste comprova.
- TTS: modelo e voz selecionados, texto efetivamente enviado, áudio, segmentação, silêncio e falhas. Avaliação automática não substitui percepção humana.
- Pipeline em tempo real: VAD, turnos, interrupção, cancelamento/descarte de áudio, entrada durante ferramentas, teclado quando suportado, encerramento e recuperação.
- Observabilidade: eventos e decomposição de latência do atendimento, sem transformar uma medição local em latência percebida no telefone.
- Transporte necessário às chamadas finais: conexão, áudio nos dois sentidos, eventos e término no provedor realmente utilizado.

Na rodada textual concluída entraram T1–T9 e o negativo global de simulação, mais os contratos locais de ferramentas, contexto, turnos, cancelamento e latência. A execução textual reutiliza `PipecatChatAgent`, o modelo e o prompt selecionados pelo ambiente do `run_local`. Ferramentas de escrita usam fixtures locais. Concluir a execução da suíte não equivale a aprovar respostas que falharam nos critérios.

STT real, síntese e pronúncia audível, tempo até ouvir a resposta, interrupção acústica, DTMF físico e telefonia ficaram explicitamente sem comprovação na captura textual. A v4 organiza essa etapa posterior e transforma as pendências antes condicionais da v3 em critérios explícitos de integração, preparação e aceite.

## O que não é critério de aprovação desta suíte

- Integração frontend → backend → OpenCall ou homologação do produto completo.
- Publicação/versionamento de agentes no control plane, seus tenants, migrações e APIs administrativas.
- Validação geral dos módulos de CRM, campanhas, agenda, mensagens ou e-mail como produtos independentes.
- Preparação de uma implantação completa do sistema apenas para testar o comportamento do pipeline.

Uma ferramenta do agente pode depender de um desses módulos. Nesse caso, testar o contrato e a reação do agente é parte do pipeline; homologar todo o módulo não é. Entrega externa real, quando pertinente a um teste específico, conserva sua exigência de destino autorizado e evidência própria, mas não bloqueia todos os demais testes de voz.

## Referência concreta de execução

Na inspeção do checkout, `scripts/run_local.py` inicia `voice_agent.app:app`, e as rotas de chamada chegam a `voice_agent.bot.run_bot`. O `.env` da raiz seleciona `deepseek-v4-flash`, thinking desabilitado, `PROMPT_v4.md`, Cartesia Sonic3 e Ink Whisper em português. Isso é evidência de código/configuração, não uma captura de chamada em execução.

O pipeline efetivamente escolhido para a chamada deve ser a referência para os testes. Não substituir esse caminho por uma simulação administrativa do produto. Se uma implementação do pipeline estiver no OpenCall, ela pode ser testada diretamente; sua presença nesse repositório não torna a integração com backend/frontend parte do objetivo.

Antes de nova inferência, vincular as evidências ao caminho, prompt, modelo e políticas efetivos. Ensaios com Gemma ou com outra candidata não aprovam nem reprovam automaticamente o caminho configurado no `run_local`. O modo `--text-suite` não inicia servidor HTTP nem dispositivos de áudio: é uma entrada do launcher para o harness textual, e não uma chamada simulada ponta a ponta.

## Como o plano anterior foi recortado para o goal textual concluído

- P0/P1: identificar e verificar o pipeline avaliado, sem exigir a identidade de todo o produto.
- P2: aproveitar T1–T9 para comportamento do modelo; efeitos controlados provam comportamento, não banco operacional.
- P3: nesta rodada, verificar seleção, argumentos, recibos, falhas e efeitos nas fixtures; entrega externa e homologação de módulos ficam fora.
- P4: nesta rodada, somente contratos locais de eventos e falhas que podem ser comprovados pelo terminal. Não atribuir resultados a áudio ou percepção humana.
- P5/E1/E2/E3 e P6: ensaios de mídia, transporte e chamadas reais ficam para depois; não são requisitos de conclusão deste goal textual.

Os IDs e recibos anteriores permanecem como histórico. Uma atividade fora do escopo passa a ser classificada como tal, nunca como PASS. Os 2.370 componentes da investigação ampliada não representam o progresso quantitativo deste escopo corrigido.

## Registro da transição e conclusão textual

As tarefas de revisão/preflight e novas capturas entre backend e OpenCall foram interrompidas. As lanes confirmaram ausência de serviços ou processos próprios ativos que exigissem limpeza. Os dois probes Gemma já concluídos permanecem preservados como falha da candidata1307 naquele contexto; não houve nova execução após a correção de escopo.

Código, resultados e falhas já produzidos são preservados. Não há reversão automática de alterações nos repositórios. A rodada textual foi concluída com recibos dos contratos locais, execução limitada dos cenários no perfil configurado e avaliação das respostas. Não incluiu uma nova campanha de correção de prompts, integração de módulos ou homologação telefônica. O novo plano manual aproveita essas evidências sem atribuir a elas aprovação de áudio.
