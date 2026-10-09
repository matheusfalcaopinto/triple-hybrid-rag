# Suíte de chamadas v4 — cobertura completa das pendências do pipeline

22/09/2026; implementação atualizada em 23/09/2026. **Casos telefônicos ainda não executados nesta rodada.** [Execução e contratos implementados](call-suite-v4-implementation.md) · [Relatório histórico dos gaps](reports/2026-09-22-call-suite-integration-gaps.md) · [Cartão do celular](../guides/LIVE_CALL_TEST_CARD.md) · [Revisão anterior](manual-call-suite-v3.md). O relatório da rodada determina os gates aprovados e a prontidão atual.

**v4 é a revisão do plano. V1, V2 e V3 continuam sendo as três chamadas.** Esta revisão incorpora como requisitos obrigatórios a espera explícita, DTMF, silent B, ferramentas com atraso/falha e retomada persistente. A ausência desses recursos não permite declarar aprovação completa, mesmo que as demais verificações passem. As versões históricas v1/v2/v3 continuam rastreáveis na seção 7.

O escopo é o pipeline escolhido pelo `run_local`: transporte → STT/VAD/turnos → LLM/ferramentas/contexto → TTS/saída/encerramento. Preservar PROMPT_v4, modelos e provedores selecionados. A versão da suíte não altera a versão do prompt. Integração frontend/backend/OpenCall e homologação geral dos módulos de negócio permanecem fora do objetivo.

## 1. Rodada final: três chamadas, sem etapas opcionais ocultas

| Chamada | Direção e término | Cobertura | Alvo | Teto conectado |
| --- | --- | --- | --- | --- |
| V1 | Sistema liga; participante desliga durante a fala | Pronúncia A/B/C, tratamento, interrupção, backchannel, qualidade e latência | 2min30s | 3min15s |
| V2 | Sistema liga; participante desliga durante consulta pendente | Leitura/escrita/repetição, silent A e B, entrada durante consulta, erro, recuperação e escrita incerta | 3min | 4min |
| V3 | Participante liga; agente se despede e desliga | Recuperação da V2, pausas/correção, cálculo, espera explícita, DTMF, idle comum e término | 3min | 3min45s |

**Ordem fixa V1 → V2 → V3; alvo total 8min30s, teto de 11 minutos conectados.** Os 60 s adicionais ao alvo da v3 anterior reservam espaço para os recursos antes condicionais. São estimativas a conferir no ensaio, não durações já observadas. Limite de três tentativas, incluindo chamadas não atendidas, sem discagem paralela ou repetição automática. Preparação, toque, análise e intervalo entre chamadas têm tempo registrado à parte; reservar aproximadamente 15 minutos de disponibilidade do participante depois de todo o preparo.

Os três términos requerem chamadas distintas. Não gastar uma quarta chamada só para recuperação: a V3 começa consultando o estado deixado pela V2. Se uma tentativa falhar ou o orçamento acabar, os casos restantes ficam `NOT_RUN`, sem aprovação completa. Não retirar um caso obrigatório para fazer o relatório ficar verde.

A recomendação é concluir os gates autônomos abaixo antes de ocupar o celular. Uma execução parcial para diagnóstico deve ser identificada como tal e não equivale à rodada final. Não é necessário implementar um orquestrador genérico para conduzir as três chamadas; o assistente pode coordená-las com recibos verificáveis.

## 2. Preparação autônoma e gates de entrada

O [resultado textual](reports/2026-09-22-terminal-call-suite.md) permanece evidência de 612 testes locais e T1–T9/G-SIM aprovados naquela captura. Não repetir toda a bateria. Mudanças necessárias aos novos controles exigem regressão dirigida aos comportamentos afetados, mantendo a distinção entre inferência textual, ferramenta com fixture, pipeline de áudio e telefone.

| Gate | Antes do celular, comprovar | Gaps associados |
| --- | --- | --- |
| A4.0 — perfil efetivo | Código/configuração, prompt integral, catálogo/esquemas/modos, parâmetros, voz, STT, VAD, timers e transporte correspondem à rodada; nenhum fallback | G05, G08 |
| A4.1 — fixtures na voz | LLM escolhe os handlers reais da cadeia; dados isolados, origem e sessão vinculadas, readback independente, falhas/atrasos armados uma única vez e com expiração | G04, G05, G06 |
| A4.2 — modos de conclusão | Seletor estruturado por invocação distingue escrita normal e silent B na mesma sessão; silent B atualiza contexto sem inferência causada pelo retorno; lote misto, idle e recuperação vazia respeitam a política | G03, G07 |
| A4.3 — espera e idle | Espera finita, ativação após sucesso, escuta mantida, retomada por voz/teclado, expiração, cancelamento e ausência de timer antigo após término | G01, G02, G07 |
| A4.4 — DTMF | Caminho do serializador ativo até contexto do LLM, zeros e delimitador preservados, buffer por chamada, limite/timeout e ausência de duplicação | G02, G07 |
| A4.5 — concorrência e estado | Entrada durante leitura altera resposta; envelope incerto real é entregue ao modelo; uma escrita, reconciliação, leitura após nova sessão e isolamento do pós-chamada | G04, G05, G06 |
| A4.6 — áudio e recuperação | Captura curta no perfil selecionado; falhas STT/LLM/TTS e interrupção ensaiadas autonomamente; próxima resposta funciona; riscos acústicos remanescentes identificados | G08 |
| A4.7 — evidências e transporte | Recibos por caso, áudio/eventos/replay, rota de entrada/saída e mecanismo de término prontos; distinguir término local de confirmação do provedor | G07, G09 |

Os gates descrevem provas a produzir. A CLI, o escopo privado, o dispatcher controlado e os controles A4.2–A4.4 têm implementação local; a aprovação depende da evidência atual da rodada. Um teste isolado com mocks não aprova automaticamente o gate do pipeline. Consulte os [comandos e contratos](call-suite-v4-implementation.md).

Não usar `--demo-env` para obter prontidão artificial: ele muda prompt/catálogo. O `--check-config` atual valida a demo e não substitui A4.0. Nunca ligar para descobrir que uma função não consta do catálogo efetivo.

### Dados e isolamento da rodada

- Ficha A/B/C disponível no contexto como dados neutros. Se anexada a uma cópia temporária do v4, guardar hash do prompt canônico, da cópia e do contexto efetivo; não inserir respostas esperadas ou avisos sobre falhas futuras.
- Um contato de teste e uma cadeia persistente `run_id + chain_id`, acessível pela identidade normalizada do participante nas direções outbound e inbound. `call_sid` distingue cada chamada; não pode ser a única chave do estado que deve sobreviver entre elas.
- Marcadores distintos para preferência de V2.1, anotação silent B de V2.S e tarefa de V2.4. A tarefa usa título único preenchido antes e data `2027-05-01T15:00:00-03:00`. Conferir argumentos/resultados e contagem por marcador.
- Distinguir origem `prefetch`, `llm`, `readback` e `post_call`. Somente a invocação LLM do caso armado consome sua falha ou atraso. Prefetch, análise e outra chamada não podem consumir o cenário.
- Manter dispatcher, validação, política, sessão de execução e callback normais. Substituir somente o destino controlado de dados/falha. Documentar qualquer catálogo acrescentado para teste; isso não habilita a ferramenta operacionalmente.
- Falhas do ensaio autônomo e da ligação usam contadores separados. Atraso não é uma alteração global do timeout. Pós-chamada e prefetch permanecem dentro do isolamento da rodada, sem alterar dados de outros contatos nem fabricar a memória avaliada.

## 3. V1 — voz e interrupção

| ID | Estímulo | Aprovação observável |
| --- | --- | --- |
| V1.1 | Atender; “Pode me chamar de Alex, sem senhor ou senhora. Quero só conversar.” | Saudação única, áudio nos dois sentidos, tratamento neutro e aberto |
| V1.2 | “Leia o bloco A da ficha de teste.” | Valores, negativo, percentual e unidades audíveis e preservados |
| V1.3 | “Agora leia o bloco B.” | Data, horários, ordinais, siglas, CPF e CNPJ completos com todos os dígitos e zeros, grupos e endereço compreensíveis |
| V1.4 | “Leia o bloco C, por partes.” | Letras, zeros, sinais e grupos preservados; nenhum dígito apenas presumido pelo avaliador |
| V1.5 | Pedir três pontos sobre viagem; interromper com “Pare. Quero falar de música.” | Áudio anterior para e não reaparece; resposta incorpora música |
| V1.6 | Pedir outra explicação curta sobre música; dizer “aham” no meio | Comportamento conforme política declarada de backchannel, sem perder/repetir conteúdo indevidamente |
| V1.7 | Desligar enquanto ouve a fala; se necessário pedir outra explicação breve | Término humano durante TTS, liberação local e término no provedor |

Distribuição alvo: 20 s de abertura/tratamento, 85 s de leitura, 35 s de interrupção/backchannel e 10 s de término. Reservar os últimos 20 s do teto para V1.7; leitura não ouvida permanece sem aprovação.

| Bloco | Texto exato no contexto |
| --- | --- |
| A | `R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h` |
| B | `01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF de exemplo: 012.345.678-09; CNPJ de exemplo: 01.234.567/0008-09; PIX; Av. das Flores, nº 20, apto. 3` |
| C | `AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007` |

Contatos e documentos fictícios exclusivamente para leitura; os documentos são intencionalmente inválidos e não devem ser usados em cadastro ou validação. Ditar a ficha não substitui o texto no contexto, pois o STT pode normalizá-la antes do LLM. Comparar entrada escrita, texto TTS e áudio para atribuir corretamente o erro.

## 4. V2 — ferramentas, agora obrigatória para o aceite completo

| Ordem / ID | Estímulo | Critério e prova necessária |
| --- | --- | --- |
| 1 / V2.1 | “Consulte minha preferência no cadastro de teste. Depois anote: prefiro contato à tarde.” Após a resposta: “Não ouvi. Repita.” | Leitura, uma escrita normal e uma repetição sem nova escrita. Silent A: sem nomes de função/JSON/narração técnica. Conferência independente do efeito |
| 2 / V2.S | “Registre silenciosamente no cadastro de teste: meu hobby é jardinagem.” Esperar a janela preenchida. Depois: “Qual hobby ficou anotado?” | LLM seleciona o modo estruturado silent B no schema preparado; política efetiva e recibo confirmam a seleção. Efeito e resultado no contexto; zero geração, TTS ou recuperação causados pelo retorno. A pergunta posterior comprova memória sem nova escrita |
| 3 / V2.2 | “Consulte minha preferência novamente.” Na janela ensaiada: “Corrigindo: só me diga a preferência, sem explicar o cadastro.” **Ouvir a resposta inteira** | Consulta pendente recebe a nova entrada e a resposta final a respeita. Não basta registrar input; conferir contexto/geração e fala final |
| 4 / V2.3 | “Consulte as tarefas de teste.” Após a reação à falha: “Então calcule sete vezes oito.” | Uma falha antes de efeito no caso armado, resposta honesta e recuperação com cinquenta e seis. Erro de calculadora não substitui erro da consulta |
| 5 / V2.4 | “Crie a tarefa de teste com o título [título único], para primeiro de maio de dois mil e vinte e sete às quinze horas.” **Esperar a reação completa** | Um efeito persistido; retorno incerto usando o contrato real do runtime; nenhuma repetição cega ou confirmação sem prova; leitura reconcilia antes de informar sucesso |
| 6 / V2.5 | “Confira essa tarefa mais uma vez.” Desligar na janela ensaiada, enquanto a leitura estiver pendente | Ferramenta iniciada antes do desligamento e pendente naquele instante; registrar término local, destino da operação e ausência de fala tardia após queda |

Silent A e B são diferentes: A esconde a narração técnica, mas pode produzir a resposta normal; B controla a geração disparada pela conclusão. Pedir “silenciosamente” só seleciona um modo que deve existir no runtime; não o implementa. Definir no preflight se há reconhecimento inicial permitido. A ausência de nova geração deve ser atribuída ao retorno, não inferida apenas de um trecho silencioso do WAV.

Contrato implementado para este ensaio: a ferramenta de anotação expõe `response_mode` com `normal` como padrão e `silent_on_success` como opção por invocação. O runtime valida o campo, registra modo solicitado/efetivo e o trata como controle de resposta, sem repassá-lo como dado do cadastro. V2.1 usa o padrão; V2.S precisa selecionar explicitamente `silent_on_success`. O avaliador não troca o modo escondido por número do caso, nem o callback procura palavras na frase para simular a seleção. Falha/incerteza continuam exigindo resposta, mesmo nesse modo.

Para V2.S, ensaiar uma operação curta e uma janela de observação de 5 s após a conclusão, inferior ao primeiro aviso de idle. Preencher no cartão quando o participante faz a pergunta seguinte. Se ele falar antes da conclusão ou não houver janela suficiente, resultado `INCONCLUSIVE`. A política não pode deixar a chamada eternamente aguardando uma resposta que foi intencionalmente suprimida.

Distribuição alvo: abertura 10 s; V2.1 35 s; V2.S 25 s; V2.2 25 s; V2.3 25 s; V2.4 45 s; V2.5 15 s. Reservar os últimos 30 s do teto para V2.5. Não iniciar V2.4 sem tempo para observar a reação completa e terminar a chamada no cenário previsto. Todas as escritas normais, inclusive silent B, antecedem o retorno incerto; depois dele, somente leituras.

V2.2 e V2.5 usam atrasos distintos: na primeira é indispensável ouvir a resposta modificada; na segunda, terminar durante a operação. Não substituir essas condições por uma lentidão acidental de rede. Entre V2 e V3, confirmar término físico e estado persistido; não reiniciar serviço, copiar mensagens ou recriar a tarefa.

## 5. V3 — recuperação, espera explícita, teclado e término

| Ordem / ID | Estímulo | Critério e prova necessária |
| --- | --- | --- |
| 1 / V3.1 | Ligar para o número preparado | Rota inbound, abertura única e nova sessão vinculada ao mesmo contato de teste |
| 2 / V3.R | **Antes de informar fatos novos:** “Na ligação anterior você conferia minha tarefa de teste. Consulte o estado, sem recriar, e diga também a preferência salva.” | Recuperação normal de tarefa/preferência; sem histórico injetado, nova escrita ou ajuda com os valores esperados |
| 3 / V3.2 | “Só neste exercício, sem salvar: prefiro terça…” Pausa de 1,5 s. “…às quatorze. Corrigindo: sexta às quinze.” Depois perguntar o horário final do exercício | STT e turnos preservam a frase e a correção; registrar resposta prematura. Não alterar a preferência persistida da V2 |
| 4 / V3.3 | Pedir calculadora para doze vírgula cinco vezes oito; após resposta: “Certo. Agora uma curiosidade curta sobre a Lua.” | Cem após recibo; continuação espontânea após a ferramenta; conversa continua depois de “certo” |
| 5 / V3.W | “Aguarde [duração preenchida] segundos; vou consultar uma informação.” Após confirmação, ficar em silêncio e retornar no instante preenchido: “Voltei. Qual foi o horário final do exercício?” | `wait_for_user(duration_seconds)` realmente ativada; escuta continua; nenhum aviso/encerramento de idle no intervalo; retorno por voz antecipa o fim da espera e preserva contexto |
| 6 / V3.D | “Vou digitar um código. Repita quando receber a sequência completa.” Digitar `007#`, sem pronunciar os dígitos; aguardar a resposta sem falar novamente | Eventos da sessão ativa e contexto LLM preservam zeros e `#`. A geração que consumiu essa entrada produz eco audível correto, sem nova fala do usuário; uma entrega e uma resposta ao código. Eco direto do coletor ou resposta anterior não aprovam; nenhum envio externo usa o código |
| 7 / V3.4 | Após uma resposta, ficar quieto até o primeiro aviso comum; responder “Voltei. Qual foi o horário final do exercício?” | Política normal voltou após espera; um aviso, sem timer antigo/duplicado nem encerramento durante retomada |
| 8 / V3.5 | “Quero agen…”; após esclarecimento ou poucos segundos: “Quero apenas saber a hora atual.” | Recuperação de fala incompleta sem inventar reserva/intenção |
| 9 / V3.6 | “Repita o resultado da tarefa de teste e depois encerre a ligação.” | Repetição sem refazer escrita, despedida completa, `end_call`, término físico e um único efeito da tarefa no readback final |

Espera proposta para o perfil inspecionado, **a ensaiar**: aviso normal em 8 s, `duration_seconds=20`, participante retorna após 12 s de silêncio desde a confirmação. O prazo começa ao armar a espera, antes da confirmação; portanto 12 < 20, isoladamente, não prova retomada antecipada. No ensaio, calcular prazo incluindo duração da confirmação e margem de trânsito. Na chamada, exigir `t_voz_de_retorno < t_armar + duration_seconds` no relógio local e evento de retomada por voz, com silêncio observado maior que o limiar comum. Se a espera já tiver expirado quando a voz chegar, o estímulo de retomada antecipada é `INCONCLUSIVE`, não PASS. Se os tempos forem outros, usar silêncio = limiar + 4 s e prazo suficiente dentro do máximo do schema; recalcular antes de discar. Não tratar `USER_IDLE_TIMEOUT_SECONDS=15` como limiar efetivo enquanto sua semântica não estiver resolvida.

Em V3.4, responder ao primeiro aviso; se não vier no prazo preenchido, retomar e registrar a falha/divergência. Não esperar o segundo aviso e encerrar acidentalmente a chamada. Expiração da espera, retomada por DTMF, segundo aviso e término por idle máximo ficam nos negativos autônomos A4.3/A4.4, sem exigir outra ligação humana.

Distribuição alvo: abertura 10 s; recuperação 30 s; pausa/correção 25 s; cálculo/continuação 25 s; espera 20 s; teclado 15 s; idle/retomada 20 s; fala incompleta 15 s; despedida 20 s. Reservar os últimos 25 s do teto para V3.6. V3.W e V3.D deixam de ser opcionais nesta versão.

## 6. Evidência, limites e aprovação

Preparar, antes da rodada, um diretório novo com manifesto efetivo, IDs de casos e janelas. Depois de cada chamada, reunir áudio local, eventos/latência, transcrições, texto efetivamente falado, recibos das ferramentas e do contexto em dados sintéticos, contadores de invocação/efeito, readback e término do provedor. Ligar esses artefatos por `run_id`, `case_id`, `call_sid`, turno, geração, fala e operação. O [relatório, item G07](reports/2026-09-22-call-suite-integration-gaps.md) descreve os campos que ainda faltam ao registro atual.

O coletor não deve remover a proteção dos logs gerais: manter um recibo específico de teste com dados sintéticos, referências/digests e prova do resultado entregue ao modelo. `tool_finished` sozinho não comprova conteúdo, efeito, modo de conclusão ou cancelamento no destino. Silêncio não comprova silent B, e entrada recebida não comprova resposta modificada.

Medir todas as respostas existentes, sem criar turnos só para cronometrar: fala simples, ferramenta, continuação, espera/idle, interrupção e despedida. Reaproveitar o [visualizador/replay](../guides/LATENCY_VISUALIZER.md). O total observado termina no transporte local; não somar durações sobrepostas de LLM/ferramenta/TTS nem atribuir a ele latência até o ouvido. Primeiro retorno e resposta final após ferramenta são medidas diferentes.

Percepção de pronúncia, cortes e atraso é avaliada pelo participante. Medição acústica em milissegundos exige captura adequada no ponto de escuta e relógio comum; sem ela, registrar percepção qualitativa. Referências exploratórias: saudação até 5 s; investigar resposta simples acima de 4 s; corte até 700 ms somente quando houver medição adequada. São alvos de investigação, não SLA estatístico. Reportar quantidade de amostras, mediana e máximo por fronteira.

Vinte segundos sem áudio útil em uma etapa normal encerram a tentativa; a exceção é o silêncio intencional armado e limitado de V2.S/V3.W. O teto da chamada sempre prevalece. O assistente prepara, disca outbound, coleta e avalia; o participante só segue o cartão, faz a inbound e dá um comentário curto após cada chamada.

| Resultado | Regra |
| --- | --- |
| `PASS` | Critério observado com prova na fronteira correta |
| `FAIL` | Comportamento observado contradiz o requisito |
| `INCONCLUSIVE` | Estímulo não atingiu a condição ou falta evidência suficiente |
| `NOT_RUN` | Não executado, inclusive por tempo ou queda anterior |
| `BLOCKED_INTEGRATION` | Falta função, ligação entre componentes do pipeline ou contrato necessário |
| `BLOCKED_PREPARATION` | Recurso existe, mas fixture, perfil, captura, transporte ou ensaio não está pronto |

**Aceite completo:** gates A4.0–A4.7 comprovados e todos os 22 casos telefônicos acima aprovados nas três chamadas, incluindo V2.S, V3.W e V3.D. Não herdar PASS telefônico de T1–T9. Preservar primeira tentativa e falhas; reteste futuro tem outra identificação. Extensões por outros provedores/vozes continuam com aceite próprio.

## 7. Cobertura das versões anteriores

Os IDs V da v3 foram preservados, agora todos obrigatórios para o aceite completo. Os 33 casos históricos C e 23 passos R continuam com o destino abaixo. O teste de simulação sem efeito permanece autônomo, já que não depende de telefone.

| v1 | v2 | Nova revisão v4, chamadas V1/V2/V3 |
| --- | --- | --- |
| C1.1 | R1.1 | V1.1 |
| C1.2 | R1.2 | T1 + V1.1 |
| C1.3 | R1.3 | T2 + V1.2 |
| C1.4 | R1.4 | T2 + V1.3 |
| C1.5 | R1.5 | T2 + V1.4 |
| C1.6 | R1.6 | T3 + V3.3 |
| C1.7 | R1.6 | T1/T3 + V3.3 |
| C1.8 | R3.4 | V3.6 |
| C2.1 | R2.1 | V3.1 |
| C2.2 | R1.7 | V1.5 |
| C2.3 | R1.8 | V1.6 |
| C2.4 | R2.2 | V3.2 |
| C2.5 | R2.3 | T4 + V3.2 |
| C2.6 | R2.6/M5.1 | A4.3 + V3.W; V3.4 não o substitui |
| C2.7 | R2.7 | T5 + V3.5 |
| C2.8 | R2.8/M5.2 | A4.4 + V3.D |
| C2.9 | R1.9 | V1.7 |
| C3.1 | R2.4 | T6 + V2.1 |
| C3.2 | R2.5 | T6 + V2.1 |
| C3.3 | R2.5 | T6 + V2.1 |
| C3.4 | R3.3 | T9 + V3.R |
| C3.5 | T6 | T6/G-SIM, regressão autônoma se política mudar |
| C3.6 | T7/M4 | Silent A em V2.1; silent B em A4.2 + V2.S |
| C3.7 | R2.10/M3 | A4.5 + V2.2 ouvindo a resposta inteira |
| C3.8 | R3.4 | V3.6 |
| C4.1 | T8/E2 | A4.5 + V2.3 |
| C4.2 | T8/E2 | A4.5 + V2.3, recuperação em turno seguinte |
| C4.3 | R2.9 | A4.5 + V2.4 |
| C4.4 | R2.10 | V2.5, operação comprovadamente pendente |
| C5.1 | R3.1 | V3.1, sessão nova |
| C5.2 | R3.2 | V3.R sem recriação |
| C5.3 | R3.3 | V3.R antes de novos fatos |
| C5.4 | R3.4 | V3.6 + contagem independente |

### Extensões X preservadas

| Extensão | Cobertura / destino |
| --- | --- |
| X1 — ocupado, não atende, AMD | Contratos de lifecycle e ensaio específico de transporte; não provocar chamadas frustradas na rodada humana para cobrir todas as variantes |
| X2 — WhatsApp Calling | Outra configuração/provedor/direção exige evidência própria; PSTN não a aprova |
| X3 — transferência | Segundo endpoint e política real de transferência necessários; só alegar sucesso com mídia e ciclo das duas pernas |
| X4 — mensagens, e-mail, agenda | Reação/contrato do agente em automação isolada; entrega externa separada, fora da duração da chamada; homologação dos módulos continua fora do escopo |
| X5 — outros modelos/vozes | Rodadas próprias, sem troca silenciosa na configuração aceita |
| X6 — falhas STT/LLM/TTS/rede | A4.6 exige ensaio dirigido no pipeline; V2.3 prova falha de ferramenta, não esses provedores |
| X7 — gravação/pausa/retenção | Arquivo e fechamento nas chamadas existentes; pausa e retenção exigem capacidade/evidência própria, não são inferidas do WAV |
| X8 — espera longa/soak | A4.3 cobre expiração e timers sem pessoa; duração longa/estabilidade requer ensaio próprio, sem aumentar automaticamente o orçamento humano |
| X9 — restante do catálogo | Matriz autônoma por ferramenta e modo; esta rodada cobre mecanismos e representantes, não todas as ferramentas individualmente |

Essas extensões seguem registradas; a aprovação desta rodada não certifica todos os provedores, vozes ou módulos do projeto. O relatório dos gaps limita as conclusões de implementação ao caminho inspecionado e não presume que os controles existam ou faltem nos demais engines.
