# Raio-x da validação automática — 22 de setembro de 2026

> Retrato histórico anterior à correção de escopo pelo usuário. Para os critérios vigentes do pipeline de voz, consultar o [escopo corrigido](../voice-pipeline-scope.md). Pendências intermodulares listadas abaixo não são gates atuais da tarefa.

**A suíte completa ainda não está aprovada.** O código tem uma base de componentes verificada; o último roteiro textual do produto passou nos critérios originais, mas revelou uma falha adicional de preparação da fala. A configuração final ainda precisa passar pelo ensaio de mídia e pela síntese. Nenhuma chamada telefônica foi realizada.

Este retrato foi consolidado após o pedido de status, por volta de 19h45 de Brasília. Os dois probes da candidata mais recente estavam preparados, com revisão estática aprovada e **zero POSTs**. O objetivo permanece aberto; não foi declarada conclusão nem aprovação para chamadas.

## O que está comprovado

| Camada | Resultado verificado | Limite da evidência |
| --- | --- | --- |
| Compatibilidade Pipecat/terminal | 983 testes únicos aprovados | 972 reaproveitados com fontes inalteradas e 11 verificações novas do contrato publicado |
| Backend do produto | 651 testes únicos aprovados | Contratos e integrações com dados descartáveis; não representa entrega por provedores externos |
| Hermes/OpenCall | 736 testes únicos aprovados | Componentes e integrações isoladas; não representa uma chamada física |
| Total de componentes | **2.370 aprovados, zero falhas, erros ou skips** | Seleções deduplicadas, com identidade do código conferida; não são 2.370 conversas nem aprovação dos 32 cenários |
| Produto textual, revision-05 | **23 estímulos, 34 requisições reais, T1–T9 originais aprovados** | Gemma, candidata272ae, perfil experimental low/4096 e fuso America/Sao_Paulo; formato falado global ainda reprovado |
| Terminal textual, candidata c6 | 26 turnos e 36 requisições; critérios originais aprovados | Outra candidata e outro modelo; não transfere aprovação ao produto ou às candidatas seguintes |
| Ferramentas de leitura/utilidade | 23 da raiz e 12 do gateway aprovadas na seleção direta | Leituras comparadas ao estado independente; não prova que o LLM escolhe corretamente todas as ferramentas |
| Mídia em capturas anteriores | Lote de ferramentas, interrupção, espera e recuperação tiveram provas positivas | Perfis e camadas registrados; a combinação final ainda precisa de execução própria |

Os recibos estão na [conferência final-12](../../../.omx/logs/agent-validation/remediation-20260922/component-verification-final-12.json) e nas [notas temporais](../../../.omx/logs/agent-validation/remediation-20260922/component-verification-final-12-temporal-notes.json). Não houve snapshot imediato anterior de todos os arquivos em todas as execuções; essas diferenças de proveniência estão documentadas, sem inventar medições.

## Falhas expostas e correções implementadas

| Problema encontrado | Correção e comprovação atual |
| --- | --- |
| Calculadora aceitava texto como número; datas inválidas eram classificadas como sucesso; argumentos extras passavam | Validação antes do handler e classificação de erro corrigidas; regressões síncronas/assíncronas incluídas nos componentes |
| Prompt integral era cortado em caminhos do produto | Limites e percurso corrigidos; requests reais comprovam o prompt integral, com hash do texto original e do contexto composto |
| Configuração herdada do terminal podia selecionar outro modelo; caminho de prompt inexistente | Configuração do projeto e falha explícita para prompt ausente; sem fallback silencioso |
| Simulação textual não exercitava corretamente modelo, ferramentas e resultados | Ciclo nativo integrado; revision-05 percorre backend, engine, modelo, ferramentas e estado descartável real |
| Escrita incerta não era seguida autonomamente de consulta | Runtime exige a leitura correspondente, aguarda o recibo no contexto e impede repetição da gravação. Revision-05 comprova uma única tarefa no SQL e confirmação só depois da leitura |
| Resultado de um lote podia ficar fora da continuação; havia geração extra com ID reutilizado | Ordenação e barreira de resultados corrigidas, com negativos preservados e revisões independentes |
| Entrada/teclado podiam ser perdidos durante ferramentas | Preservação e continuação corrigidas e testadas; provas de teclado e resultado silencioso permanecem delimitadas ao engine nativo |
| Timer de espera podia encerrar enquanto o agente ainda trabalhava | Espera humana separada do trabalho em andamento; testes mantêm 15 s de espera e 60 s sem progresso, sem aumentar timeouts para esconder falhas |
| Encerramento e limpeza podiam deixar trabalho ativo ou estado divergente | Propagação terminal e obrigações de limpeza corrigidas; provas locais não equivalem a desligamento físico na operadora |
| Fuso do estabelecimento não chegava ao modelo | Valor validado, persistido por sessão e enviado ao engine; revisão-05 preserva o instante UTC e informa quinze horas no fuso configurado |
| Algumas candidatas faziam duas perguntas, omitiam títulos ou apresentavam explicação matemática incorreta | Negativos preservados. Esses critérios passaram na última amostra textual do produto; a nova candidata ainda precisa de revalidação própria |

As alterações centrais estão em `src/voice_agent/tools/`, `scripts/pipecat_chat.py`, `src/voice_agent/context.py`, nos serviços de simulação/fuso do backend e nos pipelines de texto/mídia de `hermes-call-engine`. As instruções candidatas ficam separadas em `.omx/logs/agent-validation/remediation-20260922/text/`. Não se atribuem à tarefa todas as alterações preexistentes dos repositórios.

## Última conversa real com o modelo

A [revisão independente da revision-05](../../../.omx/logs/agent-validation/remediation-20260922/backend/product-text-final/revision-05/independent-review/review.md) confirmou tratamento neutro, abertura sem pergunta extra, leitura dos blocos numéricos, calculadora, memória/correção, esclarecimento, ausência de escrita duplicada, simulação sem salvar, anotação sem anúncio técnico, recuperação após erro, reconciliação e recuperação em sessão nova.

**O bloqueio restante dessa captura é concreto:** o modelo recuperou o título completo, mas emitiu algo como `Retorno ALFA-1f62335be1` diretamente para a fala. Preservar o código atende à fidelidade do conteúdo; o prompt também exige soletrar seus caracteres para o TTS. Portanto, o conteúdo passou e o contrato global de fala falhou. Isso ainda não é uma demonstração de erro acústico do sintetizador.

A candidata seguinte, `13070001…`, esclarece a separação entre valor exato nos registros e representação falada. Tem revisão estática aprovada e dois probes preparados com requests arquivados, sem novas gravações. **Nenhum desses dois probes foi executado até este retrato.** O `prompts/PROMPT_v4.md` canônico permanece separado; nenhuma dessas candidatas finais foi adotada.

## Falhas dos próprios condutores de teste

Essas falhas são separadas das falhas da aplicação:

- O verificador M1 aceitava um contexto errado se os hashes declarados fossem recalculados. Agora exige igualdade com a composição feita pelo helper real. Também foram corrigidos caminhos relativos, auto-hash inválido e ausência de fontes no manifesto. A preparação passou em 16 testes autorais repetidos pelo coordenador e duas provas adicionais de composição; **ainda não houve síntese desse perfil final**.
- O adapter de mídia tentava enviar o fuso em um campo proibido do pedido HTTP. Foi corrigido para persistir o fuso no estabelecimento descartável antes de criar a sessão e conferir sua origem com SQL independente.
- A revisão complementar encontrou uma checagem de contexto de mídia baseada só em prefixo/marcadores. A r3 exige a composição exata e inclui o helper no manifesto.
- O full preflight r2 falhou antes de criar sessões: o condutor herdado aceitava até 16 requisições/720 s, enquanto a preparação previa 19/1.200 s. Foram **zero sessões, zero inferências e zero sínteses**; os 25 containers preexistentes permaneceram intactos. A r3 corrige essa compatibilidade e passou em 14 testes offline, lint e compilação, mas ainda aguarda revisão e nova execução completa.

Evidências: [M1 revisado](../../../.omx/logs/agent-validation/remediation-20260922/media/selected-voice-binding/product-profile-low-independent-review/review.md), [falha do preflight](../../../.omx/logs/agent-validation/remediation-20260922/media/final-profile-low-timezone-preparation/full-preflight-r2-01/failure-preflight-r2-01.json) e [freeze r3](../../../.omx/logs/agent-validation/remediation-20260922/media/final-profile-low-timezone-preparation/freeze-r3-composition.json).

## Áudio, desempenho e riscos ainda abertos

- A rodada inicial concluiu oito sínteses reais. Houve transcrição em oito de dez sessões STT; duas tiveram falha de conexão. Algumas sequências de valores, e-mail e telefone se perderam no percurso TTS→STT. A origem não foi isolada; não se atribui automaticamente o erro ao TTS.
- Há evidência positiva de interrupção com descarte do áudio antigo, entrada durante ferramenta, espera além do timer, recuperação de serviços e término local. Resultado silencioso e teclado também têm evidência nativa. Os perfis diferem; ainda falta a execução no conjunto final de prompt e configuração.
- O perfil final de áudio pretende usar a voz selecionada, Sonic3, segmentação por frase, normalização desativada e buffer zero. Capturas anteriores por token/com normalização não certificam essa combinação.
- A última rodada Gemma informou 479.505 tokens, dos quais 5.519 de raciocínio. A resposta completa levou em média 2,559 s, com máximo de 13,815 s. Não são tempo até o primeiro token, primeiro áudio ou latência percebida no celular. O perfil low/4096 continua experimental; não foi comprovado como melhor equilíbrio de latência.
- Há avisos estáticos pendentes: a análise do trecho de reconciliação registrou zero erros e 281 avisos, incluindo 77 novos. Eles foram mantidos visíveis; os testes verdes não tornam a tipagem livre de avisos.
- As capturas são evidências dirigidas, não uma estimativa estatística de confiabilidade em produção.

O acumulado registrado da campanha textual da raiz é **581 tentativas, 580 respostas, 414 turnos e 9.715.243 tokens reportados**. Esse número reúne revisões e diagnósticos, inclui uma tentativa sem resposta e não inclui toda a campanha Gemma/áudio. Não é o custo de uma única execução nem um total monetário. [Contabilidade](../../../.omx/logs/agent-validation/remediation-20260922/text/capture-accounting.json).

## O que falta, em ordem

1. Executar os dois probes da nova orientação de soletração e revisar as respostas brutas.
2. Se passarem, executar o roteiro completo do produto e a regressão do terminal com a mesma candidata, sem escolher só respostas favoráveis.
3. Revisar a r3 do condutor de mídia e repetir o preflight completo sem inferência.
4. Executar mídia integrada no perfil final: ferramentas, reconciliação, interrupção, espera, falhas, recuperação e término.
5. Sintetizar os três blocos A/B/C a partir das saídas aceitas, sem reescrevê-las, com a voz/configuração selecionadas.
6. Consolidar a matriz dos 32 casos, os limites e a decisão de adoção do prompt/configuração final.
7. Resolver separadamente os bloqueios de integração externa e de prontidão operacional antes das chamadas.

**Integrações externas:** mensagens, e-mail e agenda ainda precisam de configuração aplicável, destinos próprios autorizados e prova de entrega/estado final. Credencial presente, mock ou resposta HTTP não encerram essa validação.

**Prontidão telefônica:** a inspeção anterior de 22/09 às 03h30 UTC registrou pendências de serviços/rota pública, vínculo gateway/ingestão, destino, participante, tenant/agente/versão e limites de toque/custo. É uma inspeção datada, não uma nova checagem de saúde atual. [Registro E3](../../../.omx/logs/agent-validation/remediation-20260922/backend/e3-readiness-inspection.md).

**Percepção humana:** pronúncia, prosódia, inteligibilidade, experiência de interrupção e atraso percebido no aparelho continuam reservados às chamadas finais. A suíte possui 32 casos autônomos e 23 verificações planejadas nas três chamadas. O manifesto ainda é declarativo; os condutores desta campanha não formam um executor genérico único de toda a suíte.

As correções estão no código de trabalho e foram exercitadas em ambientes isolados. Não houve certificação da instalação operacional, alteração dos modelos escolhidos por fallback, envio a terceiros ou chamada telefônica. O [relatório de remediação](2026-09-21-automatic-remediation.md) preserva a sequência completa de resultados e falhas.
