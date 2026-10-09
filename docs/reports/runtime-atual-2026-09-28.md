# Como o voice agent runtime funciona hoje

**Levantamento de 28/09/2026 · runtime Pipecat usado por `run_local`, `setup_ngrok` e `make_call`.**

Este documento explica o sistema do exterior para o interior: primeiro a ligação, depois o processamento de voz, as decisões de conversa, as ferramentas e, por fim, os parâmetros e a evidência disponível. A [referência de parâmetros](/mnt/nvme1tb/repos/voice-agent-v5/docs/reports/runtime-parametros-2026-09-28.md) acompanha o relatório e cobre os **109 campos de `Settings`**, além dos controles externos à classe.

**Roteiro de leitura:** seções 1–6 para formar o mapa geral; 7–11 para entender a conversa em movimento; 12–14 para persistência, diagnóstico e perfis; 15–16 para exemplos e navegação no código. Use o anexo como consulta por nome de variável.

## 1. O que significa “runtime atual” neste relatório

Runtime é o programa que mantém a ligação viva e coordena áudio, reconhecimento, decisões, ferramentas e resposta. O modelo de linguagem é uma peça desse programa. Twilio, Cartesia, banco, arquivos de prompt e modelos locais têm papéis diferentes.

O levantamento combina três tipos de evidência:

| Evidência | O que permite afirmar | Limite |
|---|---|---|
| Código do working tree e bibliotecas instaladas | Como o programa foi implementado e quais caminhos existem | Um caminho implementado pode estar desligado, incompleto ou sem credenciais válidas |
| Configuração salva, carregada pelo mesmo loader do launcher | O que seria selecionado numa próxima inicialização normal, antes de opções de CLI | Não descreve automaticamente um processo iniciado anteriormente |
| Logs e gravação da chamada de 27/09 | O que foi observado naquela execução | Não demonstram ganho das alterações posteriores nem o áudio efetivamente ouvido no celular |

Às **12:39 de 28/09, horário de São Paulo**, não havia listener local nas portas inspecionadas **5050, 4040, 8000 e 8001**. Portanto, não foi possível obter um `/info` de um runtime vivo. O estado abaixo é um retrato de código/configuração e evidência histórica, não uma certificação operacional.

O checkout está na branch `vector-rag`, com HEAD `2961acb77a092ac504241169e7d461eb23d12352`, e contém muitas alterações locais. Este relatório considera também arquivos não rastreados; o commit sozinho não reproduz o estado analisado. A instalação consultada usa Python **3.13.5**, Pipecat **1.7.0**, FastAPI **0.141.1**, Pydantic Settings **2.15.0** e cliente OpenAI **2.54.0**.

Não foram disparadas ligações, consultas autenticadas a provedores ou reinicializações para elaborar este documento. As justificativas arquiteturais apresentadas como “por que” explicam a consequência do desenho; quando representam uma interpretação, isso é indicado.

### Retrato da configuração salva

| Parte | Seleção encontrada | Consequência |
|---|---|---|
| Modelo de conversa | `gpt-6-luna`, endpoint OpenAI, thinking desativado, teto 4096 | Decide respostas e chamadas de ferramentas por texto |
| Reconhecimento de voz | Cartesia `ink-whisper`, idioma `pt` | Transforma áudio recebido em transcrições por streaming |
| Síntese de voz | Cartesia `sonic-3`, voz configurada | Transforma a resposta textual em áudio |
| Telefonia | Twilio Media Streams, mono, μ-law a 8 kHz | Conecta a ligação telefônica ao WebSocket local |
| Detecção de voz | Silero local; confiança 0,4, silêncio 300 ms | Marca atividade acústica; não decide sozinho se a pessoa terminou o raciocínio |
| Detecção semântica de fim | Smart Turn local | Analisa se a fala parece completa |
| Prompt | `PROMPT_v4.md` | Instruções extensas de comportamento e uso de ferramentas |
| Perfil | Runtime `baseline`; três flags de latência `false` | As otimizações recentes permanecem opt-in |
| Ferramentas | 25 expostas pela política `production` | 20 dependem de escopo CRM, atualmente ausente |
| Gravação | Habilitada, WAV a 16 kHz, inclui bot | Guarda uma representação local do áudio |
| Pós-chamada | Flags habilitadas; escopo CRM ausente | A persistência de resumo é pulada nesta configuração |
| Gate Twilio legado | `false` salvo | O launcher precisa de `--manual-twilio` para habilitar esse caminho no processo |

## 2. Existem dois caminhos de arquitetura no repositório

Esta distinção evita atribuir ao runtime manual funções que pertencem ao produto:

```mermaid
flowchart LR
    subgraph Manual["Caminho da ligação manual analisada"]
        CLI["run_local / setup_ngrok / make_call"] --> VA["FastAPI voice_agent.app + Pipecat"]
        TEL["Telefone / Twilio"] <-->|"HTTPS e WebSocket via ngrok"| VA
        VA <-->|"STT e TTS"| CA[Cartesia]
        VA <-->|"Texto e ferramentas"| LM["API do LLM"]
        VA --> DATA["Ferramentas / CRM opcional / arquivos locais"]
    end
    subgraph Produto["Caminho de produto separado"]
        UI["Frontend React"] --> CP["FastAPI control plane"]
        CP <-->|"Contratos versionados"| HE["Hermes / OpenCall"]
    end
```

O caminho manual entra em [voice_agent.app](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py) e constrói o pipeline de [bot.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:726). Ele não passa pelo backend de produto nem pelo Hermes. A separação é descrita na [ADR de fronteira do call engine](/mnt/nvme1tb/repos/voice-agent-v5/docs/adr/0001-call-engine-boundary.md).

Assim, “a ligação manual funcionou” comprova esse caminho de compatibilidade. Não comprova automaticamente o fluxo frontend → control plane → Hermes. Este relatório detalha o primeiro; o segundo aparece apenas para delimitar responsabilidades.

## 3. As cinco peças que costumam ser confundidas como “a IA”

| Peça | Recebe | Produz | Onde executa | Responsabilidade |
|---|---|---|---|---|
| Silero VAD | Áudio | Começo/fim de atividade vocal | Processo local | Distinguir atividade vocal de silêncio/ruído |
| Smart Turn | Trecho de áudio da fala | Estimativa de fala completa/incompleta | Processo local, ONNX/CPU | Ajudar a decidir quando entregar o turno ao agente |
| STT | Áudio por streaming | Texto intermediário/final e eventos do serviço | Cartesia | Reconhecer palavras |
| LLM | Prompt, histórico e schemas de ferramentas | Texto e/ou pedidos estruturados de ferramentas | Endpoint configurado | Interpretar o pedido, escolher ação e formular resposta |
| TTS | Texto em partes | Áudio sintetizado | Cartesia; alternativa local explícita | Dar voz à resposta |

O LLM atual não recebe diretamente o áudio da ligação. Ele recebe texto e resultados de ferramentas. O STT não decide qual ferramenta usar. O TTS não verifica se a resposta está correta. O Smart Turn não produz a transcrição. Essa divisão explica por que um problema pode acontecer mesmo quando “o modelo respondeu rápido”.

Há ainda processamento por LLM no pós-chamada quando os requisitos de persistência são atendidos; ele tem outra finalidade e fica fora do caminho crítico da resposta falada.

## 4. Antes de atender: o que os três scripts fazem

### `run_local`: construir o processo

O [launcher](/mnt/nvme1tb/repos/voice-agent-v5/scripts/run_local.py:562) carrega a configuração, aplica opções de execução e inicia Uvicorn com `voice_agent.app:app`, normalmente em `0.0.0.0:5050`. O [loader de ambiente](/mnt/nvme1tb/repos/voice-agent-v5/scripts/manual_call_config.py:77) lê o `.env` com sobrescrita; depois vêm as sobreposições explícitas do launcher.

Na inicialização da aplicação são preparados o catálogo de ferramentas, os clipes de áudio e o aquecimento do VAD. O aquecimento tenta deslocar custo da primeira chamada para o startup. Falhas de algumas preparações geram avisos; o marcador de startup completo não certifica todos os provedores. Fonte: [lifespan da aplicação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:193).

`--manual-twilio` habilita o gate legado apenas naquele processo. `--twilio-env` sobrepõe as credenciais de telefonia previstas pelo script. `--prompt` seleciona o arquivo de instruções. Essas opções não equivalem a iniciar uma ligação.

### `setup_ngrok`: tornar o servidor alcançável

Twilio precisa acessar um endereço público. O [setup_ngrok](/mnt/nvme1tb/repos/voice-agent-v5/scripts/setup_ngrok.py:127) procura um túnel HTTPS para a porta alvo nas APIs locais do ngrok, podendo iniciar um túnel. Atualiza o domínio público salvo e outras URLs de callback/mídia; normalmente também atualiza o webhook do número Twilio, salvo opção de pular essa etapa.

O domínio público também participa da validação de assinatura. Por isso, servidor carregado com domínio antigo e túnel recém-alterado podem divergir mesmo que o tráfego chegue à máquina. Alterar o `.env` não atualiza o objeto de configuração já importado por um processo antigo.

### `make_call`: solicitar uma ligação

O [make_call](/mnt/nvme1tb/repos/voice-agent-v5/scripts/make_call.py:109) faz verificações de configuração/runtime/conta e pede à API Twilio que disque. O webhook usado para obter instruções é `/outbound-call`, e eventos de progresso vão a `/call-status`. O script não transporta o áudio: depois da solicitação, o provedor e o runtime conversam entre si.

`--dry-run` evita criar a ligação, mas pode realizar consultas externas de preflight. `--skip-preflight` pula verificações e ainda pode criar uma ligação real. O CLI manual não configura AMD, a detecção automática de secretária eletrônica; o serviço de saída usado por outros endpoints possui uma opção separada de AMD. Fonte: [serviço outbound](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/outbound.py:114).

## 5. Do atendimento ao primeiro áudio

```mermaid
sequenceDiagram
    participant CLI as make_call
    participant T as Twilio
    participant A as FastAPI runtime
    participant P as Pipeline por chamada
    participant C as Cartesia
    participant L as LLM
    CLI->>T: Solicitação de chamada
    T-->>A: Webhook outbound-call assinado
    A->>A: Validar assinatura e preparar token
    A-->>T: TwiML com Connect/Stream
    T->>A: WebSocket e evento start com token
    A->>A: Validar CallSid, StreamSid e consumir token
    A->>P: Criar sessão, contexto e pipeline
    P->>C: Abrir serviços STT/TTS
    P-->>T: Áudio de saudação
    T->>P: Áudio da pessoa
    P->>C: Reconhecimento por streaming
    C-->>P: Texto e eventos STT
    P->>P: Decidir conclusão do turno
    P->>L: Contexto e ferramentas
    L-->>P: Texto em streaming
    P->>C: Síntese do texto
    C-->>P: PCM sintetizado
    P-->>T: Áudio μ-law pelo WebSocket
```

### A segurança faz parte da entrada da chamada

O webhook verifica a assinatura Twilio usando URL canônica e parâmetros recebidos. O runtime cria um token aleatório de uso único, associado à chamada e com TTL de **300 segundos**. O TwiML transporta esse token como parâmetro do stream. O servidor guarda seu hash; o WebSocket precisa apresentar uma combinação válida de token e chamada antes de iniciar o pipeline. Fontes: [segurança](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/security.py:30), [tokens de stream](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:99), [admissão WebSocket](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:788).

Não há neste caminho uma validação independente de assinatura HTTP no upgrade WebSocket; sua autorização deriva do token emitido após o webhook validado. O [serializador validado](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/validated_twilio_serializer.py:67) continua verificando a identidade do stream nos eventos subsequentes.

Os endpoints internos protegidos usam bearer token. Na configuração salva esse token está vazio, e a política correspondente falha fechada. Isso é distinto da autenticação dos callbacks Twilio.

### O que pertence a uma chamada

Cada ligação recebe contexto de conversa, serviços STT/TTS, processadores, coordenador de continuação, controles de espera/encerramento e sessão de ferramentas próprios. `CallSid` identifica a ligação no provedor; `StreamSid` identifica a conexão de mídia; IDs de sessão/geração/invocação identificam unidades diferentes dentro do runtime. Eles não são intercambiáveis.

O estado de admissão, os tokens e as sessões ficam em memória. A aplicação usa lock para evitar admissão duplicada da mesma chamada. O `/call-status` atualiza sessões existentes; não constitui um histórico durável completo de chamadas. Fonte: [AppState](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:318).

**Implicação arquitetural:** múltiplos workers sem afinidade ou armazenamento compartilhado podem receber o webhook e o WebSocket em processos diferentes, quebrando a associação do token. O desenho encontrado não demonstra coordenação distribuída. O endpoint de drain também não deve ser interpretado como bloqueio uniforme de todos os caminhos de saída: seu gate está aplicado à entrada correspondente.

### A saudação

Com `GREETING_AUDIO_ENABLED=true`, o runtime tenta enfileirar o clipe `greetings` quando o pipeline inicia. Isso evita pedir ao LLM e ao TTS que inventem/sintetizem a mesma abertura em toda chamada. Se não consegue usar o clipe, existe fallback para uma saudação gerada pelo LLM. Fonte: [início da saudação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:1205).

Esse caminho reduz trabalho após o pipeline estar pronto. Não elimina o tempo anterior de webhook, WebSocket, construção dos serviços ou conexão aos provedores.

## 6. O pipeline real: por onde passam áudio, texto e controles

```mermaid
flowchart TD
    IN["Transporte: entrada de áudio e eventos"] --> CAP["Captura diagnóstica opcional"]
    CAP --> DTMF["Coletor DTMF"]
    DTMF --> START["Sobreposição de startup opcional"]
    START --> STT["Cartesia STT"]
    STT --> IDLE["Controle de inatividade"]
    IDLE --> USER["Agregador do usuário: VAD, turnos e contexto"]
    USER --> LLM["LLM e function calling"]
    LLM --> REC["Recuperação de resposta vazia"]
    REC --> TTS["TTS"]
    TTS --> TRIM["Remoção de silêncio inicial"]
    TRIM --> OUT["Transporte: saída para Twilio"]
    OUT --> BUF["Captura diagnóstica e gravação opcionais"]
    BUF --> ASS["Agregador do assistente: histórico"]
```

Esta é a ordem construída em [bot.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:726). O desenho mostra os lugares dos componentes opcionais, não que todos estejam ligados.

### Um pipeline não é uma sequência de funções que espera a ligação acabar

Pipecat transporta **frames**, mensagens tipadas que podem conter um bloco de áudio, transcrição, pedaço de texto, resultado de ferramenta ou comando de controle. O processamento é assíncrono e incremental: enquanto um serviço recebe áudio, outro pode estar sintetizando texto ou aguardando uma ferramenta.

O STT mantém passagem de áudio para os processadores seguintes, permitindo que o agregador aplique VAD e Smart Turn. Por isso, o VAD efetivamente usado está no agregador do usuário. A existência de um arquivo chamado `vad_frame_processor.py` não significa que ele faça parte desta cadeia.

Frames de sistema têm tratamento prioritário e filas distintas de dados comuns. Consequentemente, não existe uma ordem global simples entre “evento de silêncio”, “texto final” e “interrupção”. Essa característica explica boa parte da complexidade de correlação de turnos.

O agregador do usuário transforma transcrições aceitas em mensagens de contexto e decide quando chamar o LLM. O agregador do assistente registra a resposta no histórico. Ter uma resposta registrada como texto não prova que todas as suas palavras foram reproduzidas no telefone.

## 7. Quando a pessoa começou, parou e terminou de falar

São três perguntas diferentes:

1. **Há voz no áudio?** Silero VAD.
2. **Quais palavras foram reconhecidas?** STT.
3. **Já há evidência suficiente para o agente assumir o turno?** Estratégias de começo/fim, Smart Turn e estado de transcrição.

### 7.1 VAD: atividade acústica

O VAD local está configurado com confiança **0,4**, início após aproximadamente **200 ms** de atividade, parada após **300 ms** de silêncio e volume mínimo **0,005**. Fonte: [construção do VAD](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:138).

Reduzir a janela de parada antecipa o evento acústico, mas pode transformar uma pausa de respiração numa falsa fronteira. Aumentá-la tolera pausas maiores, ao custo de esperar mais em toda resposta. Mesmo com VAD em 300 ms, o turno completo pode demorar muito mais: existem outras condições depois dele.

### 7.2 Smart Turn: completude da fala

O runtime usa `LocalSmartTurnAnalyzerV3`. Na biblioteca instalada, ele carrega o modelo ONNX `smart-turn-v3.2-cpu`, analisa uma janela de até **8 segundos**, trabalha com áudio reamostrado a **16 kHz** e classifica completude com limiar **0,5**. Usa execução local em CPU, com um executor por analisador. O limite de silêncio de **3 segundos** deste componente é outro parâmetro; não é o VAD de 300 ms nem o aviso de inatividade de 8 segundos.

Ele fornece uma estimativa semântica/acústica de completude. Ainda é necessário garantir que o texto correspondente já chegou. Uma previsão de “completo” sem a transcrição final não basta para entregar uma mensagem íntegra ao LLM. Referência da implementação instalada: [Smart Turn V3](/mnt/nvme1tb/repos/voice-agent-v5/.venv/lib/python3.13/site-packages/pipecat/audio/turn/smart_turn/local_smart_turn_v3.py:35).

### 7.3 Início lógico e interrupção

No estado salvo, `STT_AMBIGUOUS_ACK_GUARD=false`: o início lógico usa estratégia baseada em transcrição, que aceita também texto intermediário. Um evento de VAD, isoladamente, não é a decisão final de iniciar esse turno/interromper o agente. **Interpretação do tradeoff:** exigir reconhecimento reduz interrupções por ruído, mas acrescenta dependência da latência do STT.

O agregador também suprime reconhecimentos de backchannels como “aham”, “uhum” e “hum” enquanto há áudio local do bot. É uma lista lexical e uma condição de estado, não compreensão universal de intenção. Com a proteção diagnóstica habilitada, entram uma janela adicional de dois segundos e regras mais restritivas: comandos de parada reconhecidos ou pelo menos três palavras finais. Fontes: [estratégias de início](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/call_turn_start.py:23), [agregador especializado](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/call_continuation.py:1692).

Isso merece atenção especial para respostas curtas: “sim”, “não” e um nome isolado não têm o mesmo comportamento sob todas as combinações de proteção e fala do bot.

### 7.4 Fim lógico: por que existia uma espera de aproximadamente 1,2 s

`CARTESIA_STT_TTFS_P99_LATENCY=1.5` é um **orçamento configurado de espera**, não um P99 medido automaticamente. Na estratégia nativa, a janela de inatividade textual considera esse orçamento e o VAD de 0,3 s: **1,5 − 0,3 = 1,2 s**. Na chamada histórica, o trecho “transcrição final → fim lógico do turno” ficou perto desse valor.

Há caminhos em que o início lógico disparado pela transcrição reinicia estado relevante do detector e a liberação recai nesse timeout. A alteração recente procura preservar o resultado semântico e o prazo corretos, além de correlacionar os recibos STT. Fontes: [estratégia de latência](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/latency_turn_stop.py:61), [STT e ciclos](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/cartesia_stt.py:167).

### 7.5 O que a correlação nova exige

Com `LATENCY_CORRELATED_TURNS=true`, a liberação antecipada depende simultaneamente de:

- Smart Turn indicar completude;
- haver texto não vazio e nenhuma voz nova ativa;
- resultado, transcrição e recibos pertencerem à mesma conexão/ciclo;
- o flush estar confirmado e todos os segmentos cobertos terem sido vistos;
- o rastreamento continuar confiável.

`is_final` significa finalização de um trecho reconhecido. Um ACK de flush confirma uma etapa do protocolo. Smart Turn indica completude provável. Nenhum dos três, sozinho, prova que o turno inteiro está pronto.

Fala retomada invalida a possibilidade de liberar o turno antigo. Reconexão redefine a correlação. ACKs e textos em sequência ambígua desabilitam o caminho rápido e preservam o timeout conservador, podendo permanecer assim até nova conexão. A otimização é deliberadamente condicional; não promete remover 1,2 s em todos os turnos.

## 8. O que chega ao LLM e como ele responde

### Prompt, histórico, contexto de cliente e ferramentas

O pedido ao modelo combina instruções do arquivo de prompt, informação operacional acrescentada pelo runtime, histórico da conversa, resultados de ferramentas e schemas das ferramentas expostas. São fontes distintas: prompt diz como agir; histórico descreve o diálogo; resultado de ferramenta traz dados; schema descreve uma ação executável.

O prompt selecionado é [PROMPT_v4.md](/mnt/nvme1tb/repos/voice-agent-v5/prompts/PROMPT_v4.md). A alternativa [PROMPT_LATENCY.md](/mnt/nvme1tb/repos/voice-agent-v5/prompts/PROMPT_LATENCY.md) reduz redundância de instruções e exemplos: **50.130 → 21.400 caracteres**, aproximadamente **57% menos caracteres**. Ela precisa ser selecionada explicitamente. Isso não equivale a 57% menos tokens do pedido total, pois ferramentas e histórico continuam presentes; tampouco garante redução proporcional de latência.

O [adaptador de opções LLM](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/llm_config.py:26) traduz a seleção atual para `max_completion_tokens=4096` e `reasoning_effort=none`. Para essa combinação específica de modelo/endpoint, ele rejeita `thinking=true`. Isso descreve o contrato imposto pelo código local; não é uma afirmação sobre todas as capacidades possíveis do provedor.

O teto de 4096 permite respostas até esse limite. Não manda o modelo produzir 4096 tokens e não controla sozinho o tamanho da resposta falada. Brevidade ainda depende das instruções e do comportamento do modelo.

### Prefetch de cliente

Quando existe telefone e escopo autorizado, o [contexto](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/context.py:127) procura cliente, fatos, última chamada e tarefas pendentes. Essas quatro consultas são sequenciais dentro do prefetch. `PARALLEL_CONTEXT_PREFETCH=true` sobrepõe esse conjunto à preparação/conversa; não paraleliza automaticamente as quatro consultas entre si.

O orçamento salvo é **2 s**. Quando o contexto chega, o runtime atualiza a mensagem de sistema sem substituir o histórico vivo nem iniciar uma fala espontânea apenas porque a busca terminou. Renderiza até cinco fatos, até três tarefas e até 200 caracteres do resumo anterior. Sem escopo CRM, o prefetch é pulado — situação atual. Fonte: [integração do prefetch](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:940).

### Streaming e function calling

O LLM produz partes da resposta. O runtime pode encaminhar texto para TTS antes de a conclusão inteira acabar. Se o modelo pedir uma ferramenta, o servidor valida e executa a chamada; o resultado volta ao contexto, e uma continuação pode gerar a resposta ao usuário.

Uma chamada de ferramenta é uma estrutura com nome e argumentos, não uma frase que o TTS deveria ler. O coordenador controla quando os resultados justificam uma nova geração. O tempo até o primeiro texto, o tempo total da conclusão e o tempo até o primeiro áudio são métricas diferentes.

Cache de prompt no provedor também é diferente de memória da conversa: o histórico é mantido pelo runtime e enviado no contexto; o cache é um mecanismo do provedor para reutilizar processamento de prefixos. Um alto número de tokens em cache não elimina rede, tempo de geração ou espera de turno.

## 9. Ferramentas: catálogo, autorização e execução

### 9.1 Quatro níveis de disponibilidade

**Encontrada → registrada → exposta ao modelo → operacional para esta sessão.**

Uma ferramenta pode passar pelos três primeiros e ainda não ter escopo, credencial ou serviço disponível. Na importação isolada feita para este relatório, com conexões de rede bloqueadas e sem executar handlers, foram encontradas **72 definições**, recusadas **9 desabilitadas**, registradas **63** e expostas **25**.

| Classificação das registradas | Quantidade | Situação no snapshot |
|---|---:|---|
| `production` | 25 | Expostas |
| `candidate` | 37 | Não expostas pela política atual |
| `mock` | 1 | Não exposta; `get_weather` é simulação |

Os candidates incluem 14 escritas CRM, 10 funções de Google Calendar, quatro de e-mail, oito de WhatsApp e `get_communication_status`. As nove definições recusadas são `get_system_info` e oito do módulo legado `whatsapp_evolution`; o módulo atual `whatsapp` é separado. Fontes: [descoberta](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:197), [classificação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py:70).

### 9.2 As 25 ferramentas expostas

| Grupo | Nomes | Dependência principal |
|---|---|---|
| Utilitários | `get_current_time`, `calculate`, `format_date` | Execução local |
| Chamada | `end_call`, `wait_for_user` | Sessão ativa de chamada |
| Clientes | `get_customer_by_phone`, `get_customer_by_id`, `search_customers` | Escopo e banco CRM |
| Fatos | `get_customer_facts`, `get_facts_by_type`, `search_customers_by_fact` | Escopo e banco CRM |
| Histórico | `get_call_history`, `get_last_call`, `get_calls_by_outcome` | Escopo e banco CRM |
| Tarefas | `get_pending_tasks`, `get_all_pending_tasks`, `get_overdue_tasks` | Escopo e banco CRM |
| Conhecimento | `search_knowledge_base`, `get_knowledge_by_category`, `get_knowledge_by_id`, `list_categories` | Escopo e banco CRM |
| Roteiros | `get_call_script`, `get_all_call_scripts`, `get_objection_handler`, `list_objections` | Escopo e banco CRM |

Na configuração salva, `CRM_DEFAULT_ORG_ID` e o identificador de estabelecimento estão vazios. As **20 ferramentas dependentes de CRM não têm autoridade operacional**. Isso explica por que instruções no prompt sobre “consultar o cliente” não bastam para fazer a consulta funcionar.

`search_knowledge_base` tem um detalhe de contrato: quando não está configurada, pode devolver `success:true`, `provider_available:false` e `results:[]`. Significa que conseguiu representar a indisponibilidade, não que uma pesquisa real retornou vazia. Fonte: [contrato de conhecimento](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:53).

### 9.3 Policy não é autorização por linguagem natural

Ambiente, tiers, allowlists e denylists filtram exposição e execução. Denylist e desabilitação prevalecem. Uma allowlist explícita pode autorizar um candidate mesmo no ambiente `production`; portanto, o rótulo do ambiente sozinho não é uma barreira universal. Fonte: [política](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py:194).

Para os módulos CRM protegidos, o servidor injeta `_crm_scope` internamente e rejeita argumentos reservados vindos do modelo. Esse escopo não nasce de uma frase do usuário ou de um `org_id` inventado pelo LLM. A validação de argumentos verifica tipos, obrigatoriedade, enums e propriedades adicionais sem converter valores arbitrariamente. Fontes: [escopo](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_crm_scope.py:41), [validação JSON](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_arguments.py:20), [injeção no servidor](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:2367).

O prompt orienta consentimento e uso correto, mas não existe um validador semântico universal que prove, para cada operação, que a conversa autorizou seu efeito. Tampouco se deve estender a proteção dos módulos CRM a todos os candidates: Google Calendar tem lógica própria de organização e fallbacks. Atualmente ele não é exposto. Fonte: [configuração de calendário](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/google_calendar.py:338).

### 9.4 O que acontece durante uma execução

| Controle | Valor/comportamento atual | Por que importa |
|---|---|---|
| Timeout comum | 12 s por padrão | Impede aguardar indefinidamente o retorno ao diálogo |
| Utilitários e `end_call` | Teto de 2 s | Mantém operações simples/controle com prazo curto |
| Trabalho comum | 32 admissões, pool de 8 threads | Limita trabalho simultâneo; admissão não significa 32 execuções CPU simultâneas |
| Controle local | Uma admissão/thread separada | Reduz dependência da fila comum para controle da chamada |
| Rate limit | 60/min por tenant + agente + ferramenta | Controle em memória, por processo |
| Escrita | Uma mutação pendente por sessão | Evita efeitos concorrentes sem ordenação clara |
| Repetição | Cache de até 256 registros por sessão | Reutiliza estado da mesma invocação; argumentos divergentes geram conflito |

Fontes: [limites de execução](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_execution.py:122), [reserva de mutação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_execution.py:423).

Uma ferramenta classificada como leitura que excede o prazo pode indicar `retryable:true`; isso não dispara retry automaticamente. Uma escrita já iniciada pode ter produzido efeito mesmo sem resposta. Nesse caso, o runtime publica incerteza, evita retry e bloqueia novas mutações da sessão. Cancelar uma coroutine não desfaz uma transação externa; uma thread em execução não pode simplesmente ser desexecutada.

Mesmo sucesso tardio não remove a incerteza já publicada. Uma leitura posterior pode esclarecer o resultado para a pessoa, mas não limpa automaticamente esse bloqueio interno. Trata-se de defesa conservadora em memória; não é garantia durável de execução exatamente uma vez nem rollback distribuído. A classificação é conservadora: algumas consultas candidate, como calendário, recebem tratamento de `mutation_or_unknown`. Fonte: [resultado tardio e incerteza](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_execution.py:484).

### 9.5 Conhecimento textual não é RAG vetorial

O caminho atual pesquisa a tabela `knowledge_base` com filtros textuais `ILIKE`, organização e categoria, ordenando por `access_count`. `relevance_rank` representa posição nessa lista. O parâmetro legado `use_hybrid` é ignorado.

Não há embeddings, índice vetorial, reranker ou recuperação híbrida nessa função. Fonte: [busca textual](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:71). Isso limita o tipo de pergunta e variação de linguagem que a busca consegue recuperar.

## 10. Da resposta textual ao som no telefone

### Agregação e síntese

O modo salvo de agregação TTS é `token`, com `CARTESIA_MAX_BUFFER_DELAY_MS=100`. O texto pode começar a ser sintetizado incrementalmente. Esse buffer configura uma espera do serviço de síntese; não representa todo o tempo de TTS, rede ou áudio acumulado no telefone. O perfil optimized reduz o valor para **50 ms**. O modo alternativo `sentence` espera unidades de frase e força buffer de servidor a zero. Fonte: [construção TTS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:517).

**Tradeoff esperado:** partes menores podem antecipar som, enquanto mais contexto pode favorecer prosódia e estabilidade. O resultado precisa ser ouvido, principalmente em números, abreviações, nomes e fronteiras de frase.

`TTS_PROVIDER=ai-local` seleciona outro adaptador explicitamente, com endpoint e contrato de streaming próprios. Não é fallback automático quando Cartesia falha. A seleção salva é Cartesia. Fonte: [adaptador local](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/local_tts.py:92).

### Silêncio inicial

O [processador de silêncio inicial](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/tts_leading_silence.py:34) remove apenas o prefixo silencioso do áudio TTS, com limiar **8 em PCM16** e preservação de **20 ms** antes da primeira atividade. Não remove pausas internas nem acelera o áudio inteiro. A intenção é reduzir silêncio do começo sem cortar o ataque da primeira sílaba; esse é um ponto importante para escuta manual.

### Formatos e tamanho dos blocos

Twilio envia eventos JSON com áudio base64 em **μ-law, 8 kHz, mono**. O serializador converte para **PCM16** dentro do pipeline; na volta converte novamente para μ-law. A taxa de telefonia é validada como 8000 Hz na configuração.

O transporte efetivo é `FastAPIWebsocketTransport` do Pipecat com serializador validado. O arquivo legado `transports/twilio_transport.py` não é o transporte desta rota. Na versão instalada, o transporte de saída agrupa quatro unidades de 10 ms: **40 ms por bloco**, equivalentes a 640 bytes PCM16 ou 320 bytes μ-law nessa taxa mono. Existe pacing para transmitir no ritmo do áudio, em vez de despejar a fala inteira de uma vez.

Clipes pré-gravados usam unidades de **20 ms** na preparação; o transporte pode reagrupar na saída. A gravação WAV de **16 kHz** não aumenta a largura de banda original da ligação de 8 kHz. Referências: [seleção do transporte](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:733), [mídia e validação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/media_session.py:76), [saída Pipecat instalada](/mnt/nvme1tb/repos/voice-agent-v5/.venv/lib/python3.13/site-packages/pipecat/transports/websocket/fastapi.py:463).

### “Gerado”, “enviado” e “ouvido” são estados distintos

O primeiro PCM mostra que o TTS produziu amostras de áudio, que ainda podem ser silêncio; o processador de recorte pode reter os primeiros blocos inteiros. A primeira escrita de mídia mostra que o processo o entregou ao socket. Twilio ainda pode ter buffers, e a rede telefônica acrescenta outro percurso até o aparelho.

Com telemetria opcional, o runtime coloca marcas depois de blocos de áudio e correlaciona ACKs do provedor. Os envios de mídia, marcas e `clear` são ordenados por lock, com até **32 marcas pendentes**. Após `clear`, recibos ficam ambíguos quanto à reprodução. As marcas automáticas ainda não carregam `response_id`, e a evidência mantém `remote_playback_measured=false`. Fontes: [transporte instrumentado](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/latency_twilio_transport.py:38), [serializador de marcas](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/latency_twilio_serializer.py:161).

Um ACK de marca sem `clear` é evidência de protocolo do provedor. Não mede diretamente o que uma pessoa ouviu no alto-falante do celular.

## 11. Interrupções, retomadas, silêncio e teclado

### Interromper o agente

Quando o início lógico de fala é aceito, o agregador emite eventos de usuário falando e interrupção. Pipecat cancela processamento interruptível, TTS encerra o contexto de síntese correspondente e o transporte envia `clear` para limpar áudio pendente no provedor.

Isso não é instantâneo do ponto de vista humano: áudio já reproduzido não pode ser recolhido, e a detecção depende de VAD/STT/estratégia de início. Também não significa desfazer uma ferramenta que já começou. Algumas leituras, como fatos do cliente e tarefas pendentes, estão registradas para sobreviver à interrupção; o ciclo de ferramentas possui política própria. Fonte: [registro das ferramentas no LLM](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:562).

### Retomar o raciocínio não é retomar o áudio exato

O [coordenador de continuação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/call_continuation.py:1067) acompanha revisões do contexto, gerações e causas como fala, resultado de ferramenta e código DTMF. Evita pedir outra resposta enquanto há geração ou fala local ativa e deduplica causas já tratadas.

Ele não possui um cursor confiável da última palavra ouvida pela pessoa. Portanto, “continuar” significa decidir uma nova geração coerente com o estado disponível, não reproduzir necessariamente a partir do milissegundo interrompido.

### Inatividade

O timer de inatividade só fica elegível quando o bot já falou e seus indicadores não registram voz do usuário, fala local do bot, resposta aguardada, ferramenta, espera explícita ou encerramento. O indicador de resposta aguardada não é uma consulta direta ao estado da geração LLM; ele é atualizado pelos frames recebidos. Com os valores atuais, após **8 s elegíveis** vem um aviso. Depois de terminar o áudio desse aviso, outra janela de **8 s** pode terminar em despedida e `EndFrame` após **3 s**.

`USER_IDLE_MAX_WARNINGS=2` funciona como limiar do contador: na configuração atual, a primeira expiração avisa e a segunda encerra. Não significa necessariamente duas falas de aviso antes da despedida. O campo legado `USER_IDLE_TIMEOUT_SECONDS=15` continua carregado, mas não governa essa decisão. Fonte: [IdleHandler](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/idle_handler.py:183).

### Pedido explícito de espera

`wait_for_user` aceita de **1 a 120 s**, arma uma espera e devolve o controle imediatamente. Durante a espera, suspende a cobrança normal por inatividade. Fala/atividade adequada do usuário retoma a conversa; repetir a mesma invocação não estende arbitrariamente o prazo. Fonte: [controle de interação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/call_interaction.py:84).

### Teclado telefônico

O coletor DTMF fica antes do STT. `#` conclui a entrada; `*` limpa; há limite de **32 dígitos**. Um intervalo maior que **5 s** invalida uma sequência parcial até reset. Somente um código concluído e válido é transformado em entrada para o contexto e causa de continuação. Cada tecla isolada não vira uma resposta do LLM. Fontes: [DTMF](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/dtmf.py:29), [integração com continuação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/call_continuation.py:742).

### Resposta vazia e falhas STT

Se o LLM termina sem texto e sem ferramenta, e a chamada continua elegível para falar, o [recuperador](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/llm_empty_response.py:43) pode produzir uma frase fixa pedindo reformulação. Interrupção, nova fala, `skip_tts`, ferramenta pendente e encerramento impedem essa recuperação. Não repete automaticamente uma ferramenta nem inicia outro pedido LLM para adivinhar o resultado.

O adaptador STT tem conexão com até **duas tentativas**, timeout de **5 s** e recuo de **250 ms** para falhas transitórias. O fechamento aguarda ACK por até **2 s**. Falhar não autoriza fabricar uma transcrição. Fonte: [conexão Cartesia STT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/cartesia_stt.py:59).

## 12. Encerramento, gravação e persistência

Ao desconectar ou encerrar, o runtime desativa controles de inatividade/espera/DTMF, cancela tarefas de prefetch e pipeline, finaliza gravação e pós-chamada, fecha a sessão de ferramentas e libera o estado da chamada. O serializador Pipecat pode solicitar ao Twilio o término da ligação ao receber `EndFrame`/`CancelFrame`; cancelar o pipeline tem consequências reais sobre a chamada. Fontes: [cleanup do bot](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:1288), [liberação na aplicação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:924).

### Três memórias diferentes

| Memória | Onde fica | Vida útil/finalidade |
|---|---|---|
| Conversa e controle em andamento | Objetos em memória | Coordenar a chamada atual; perdida com o processo |
| Logs e WAV | Arquivos locais | Diagnóstico e evidência do processamento |
| Fatos/histórico/resumo CRM | Banco, quando autorizado/configurado | Persistência de negócio entre chamadas |

Ter WAV e logs não significa que um resumo foi salvo no CRM. Não expor ferramentas de escrita ao LLM também não significa que o runtime deixou de guardar arquivos locais.

### Gravação

O [serviço de gravação](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/recording.py:175) salva o buffer ao final, fora do event loop quando necessário. A configuração atual inclui usuário e bot, em WAV de 16 kHz. Se a opção pedir somente o interlocutor e a trilha separada não estiver disponível, o código não deve substituir silenciosamente por áudio misturado.

O áudio registrado representa a captura local. Não é gravação independente do que saiu do telefone remoto. A gravação histórica analisada tem cerca de 30,49 s; esse dado descreve o arquivo, não a qualidade de audição do usuário.

### Pós-chamada

Com escopo adequado, o pós-chamada considera duração mínima de **5 s**, extrai transcript do contexto, pode pedir um resumo ao LLM e persiste resumo e transcript em fases separadas. O bot impõe prazo de **10 s** ao processamento de pós-chamada e conserva estados parciais/incertos.

Na configuração salva falta escopo CRM, então esse fluxo é pulado antes da geração/salvamento do resumo. O transcript derivado do contexto não é uma transcrição auditada independente do áudio. Fonte: [pós-chamada](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/post_call.py:277).

## 13. Onde observar o funcionamento

### A superfície HTTP e WebSocket

| Endpoint | Papel | Como interpretar |
|---|---|---|
| `GET /` e `GET /healthz` | Identificação e liveness | Confirmam que a aplicação responde; não executam inferência nem chamada de teste |
| `GET /readyz` | Verificação de configuração | Confere presença de parâmetros de LLM/voz/banco; não testa conectividade nem resolve escopo CRM |
| `GET /info` | Modelos, flags, contadores e readiness manual | `manual_twilio_ready` significa que as condições locais verificadas passaram, não que a chamada foi certificada |
| `GET /sessions` | Sessões atualmente em memória | Protegido por bearer; não é histórico permanente |
| `GET /metrics` | Contadores de chamadas e drain em formato Prometheus | Não contém sozinho o breakdown detalhado de cada resposta |
| `POST /control/drain` e `/control/resume` | Alterar admissão | Protegidos por bearer; não são comandos para desligar todas as sessões |
| `POST /incoming-call` e `POST /` | Webhook de entrada Twilio | Retornam instruções de chamada após os gates aplicáveis |
| `POST /outbound-call` | Webhook Twilio da chamada de saída | Responde ao provedor; é diferente da API que solicita discagem |
| `POST /api/outbound-call` | Solicitar discagem via serviço do runtime | Bearer + gate legado; restringe execução dentro de suíte |
| `POST /call-status`, `/amd-callback`, `/recording-status` | Callbacks de estado, secretária eletrônica e gravação | Informam eventos do provedor, com responsabilidades diferentes da mídia |
| WebSocket `/media-stream` | Áudio e eventos da ligação | Caminho configurável por TWILIO_WS_PATH, autorizado pelo token da sessão |
| `GET/POST /whatsapp/call/webhook` | Verificação e eventos Meta Calling | Existência da rota não completa a implementação WebRTC |

Fontes: [health/readiness](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:442), [info/sessões/métricas](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:495), [controle](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:604), [API de discagem](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:1133). São endpoints do runtime raiz; não são o catálogo da API do control plane.

### Arquivos e eventos

| Evidência | Local ou mecanismo | Responde a qual pergunta? | Limite |
|---|---|---|---|
| `/info` e evento `latency_config` | Processo vivo e JSONL da chamada | Quais opções aquela execução realmente usou? | Configuração não prova qualidade |
| Log geral | `logs/voice_agent.log` | Que erro, inicialização ou decisão interna ocorreu? | Não é anonimização completa |
| Eventos por chamada | `logs/calls/` | Qual foi a sequência de turnos, transcrições e milestones? | Texto gerado não equivale a texto ouvido |
| Métricas Pipecat | `logs/pipecat_latency.jsonl` | Em qual etapa local houve espera? | Não mede automaticamente alto-falante remoto |
| WAV | `data/recordings/` | Como o áudio capturado localmente se comportou? | Pode diferir do áudio remoto |
| Captura diagnóstica PCM | Diretório opt-in | O que entrou no STT e saiu no transporte? | Material de diagnóstico separado; não fica ligado por padrão |

`LOG_JSON_FILE` vazio **ativa o caminho padrão**, não desativa o log. Os valores especiais `off`, `false`, `0` e `none` desativam esse arquivo. Há rotação padrão de 10 MiB e cinco backups. O nível salvo é DEBUG; o bridge Loguru tem filtragem própria. Fonte: [configuração de logs](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/logging_config.py:141).

Eventos por chamada podem incluir transcrições; sanitização de campos sensíveis não torna todo o conteúdo anônimo. Já o observador de métricas de latência registra timings sem conteúdo de transcript. Fontes: [eventos](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/observability/call_events.py:202), [observador de latência](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/observability/pipecat_latency.py:33).

### Como interpretar os tempos da última chamada analisada

Na chamada de **27/09**, os dois turnos de resposta observados tiveram aproximadamente:

| Etapa | Resposta 1 | Resposta 2 |
|---|---:|---:|
| Janela VAD | 300 ms | 300 ms |
| Espera de transcrição após marco VAD | 156 ms | 223 ms |
| Transcrição final → fim lógico do turno | 1.204 ms | 1.203 ms |
| Início LLM → primeiro conteúdo | 2.547 ms | 3.715 ms |
| Pedido TTS → primeiro PCM | 274 ms | 306 ms |
| Primeiro PCM → saída local | 1,6 ms | 1,4 ms |
| Total local até primeiro áudio no breakdown | **4,50 s** | **5,75 s** |

Os valores foram arredondados; pequenos intervalos de encaminhamento não aparecem em todas as linhas. Fonte histórica: [eventos da chamada](/mnt/nvme1tb/repos/voice-agent-v5/logs/calls/CA4701f4edcd8472492121a2792bdf9730.jsonl).

O primeiro áudio da saudação ficou cerca de **5,15 s** após o callback `in-progress`, mas apenas **3,33 ms** após seu enfileiramento local. Isso mostra como uma etapa pode ser rápida enquanto a experiência total continua lenta: o relógio precisa começar no evento relevante para a pessoa.

As duas maiores parcelas nas respostas foram a liberação do turno e o primeiro conteúdo do LLM. Reduzir buffer TTS de 100 para 50 ms não remove segundos gastos nessas etapas. Mesmo a segunda resposta, com aproximadamente 99,8% dos tokens de entrada reportados em cache, teve maior espera de primeiro conteúdo; duas amostras não permitem atribuir causalidade nem calcular um P95 confiável.

Ainda não há medição de chamada pós-alterações para afirmar ganho realizado. Os [resultados de validação local](/mnt/nvme1tb/repos/voice-agent-v5/docs/development/LATENCY_CHANGE_VALIDATION.md) registram 303 casos distintos aprovados com fronteiras de rede simuladas, além de limites de tipagem preexistentes. Isso sustenta comportamento do código, não uma redução já ouvida no celular.

## 14. Perfis, flags e recursos que existem sem estar ativos

### Os perfis têm eixos diferentes

| Seleção | Efeito | Estado/limite |
|---|---|---|
| Sem opções de latência | Usa `.env` | Snapshot: correlação, startup paralelo e playback telemetry desligados; buffer 100 ms |
| `--latency-profile baseline` | Desliga correlação/startup paralelo, buffer 100, VAD 300, liga telemetria | Baseline instrumentado para comparação; diferente de apenas omitir a opção |
| `--latency-profile optimized` | Liga correlação/startup paralelo/telemetria, buffer 50, VAD 300 | Não troca modelo, voz, ferramentas nem prompt |
| `--prompt PROMPT_LATENCY.md` | Troca o texto de instruções | Independente do perfil de latência |
| `--vad-stop-ms 250` ou `200` | Reduz silêncio VAD | Experimento explícito; aumenta sensibilidade a pausas |
| `--v1-stt-diagnostic` | Capturas PCM, guard de confirmações curtas e gravação do interlocutor | Muda também comportamento de início de turno; não é só logging |
| `--runtime-profile baseline` | Perfil estrutural normal | Outro eixo, separado de `--latency-profile` |
| `--runtime-profile mvp-core` | Preset versionado e catálogo específico | Atualmente bloqueado na construção do pipeline |
| Modo demo e suítes | Escopo/configuração/evidência de testes próprios | Não são sinônimos de produção; há restrições de combinação no launcher |

Fontes: [opções de latência](/mnt/nvme1tb/repos/voice-agent-v5/scripts/run_local.py:364), [perfis estruturais](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/runtime_profiles.py:10).

### O startup paralelo

`LATENCY_PARALLEL_STARTUP` começa o handshake TTS enquanto outras etapas, inclusive STT, estão inicializando. Não compartilha conexão entre chamadas nem faz prefetch de toda resposta. O objetivo é sobrepor esperas de rede que antes ficavam em sequência, conservando lifecycle e cleanup. Seu ganho depende de quanto os handshakes realmente se sobrepõem. Fonte: [VoiceStartupOverlap](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/voice_startup.py:28).

### MVP e módulos experimentais

O preset `mvp-core` enumera 12 ferramentas e configurações próprias, mas o pipeline levanta `ProfilePreparationError` com motivo de atribuição de ciclo/segmento STT indisponível. Portanto, preset existente e validação estrutural aprovada não significam chamada MVP executável. Fonte: [bloqueio explícito](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:447).

Arquivos de response units, playback ledger, runtime experiments e sessões MVP devem ser lidos como infraestrutura opcional/experimental dentro desse contexto. A cadeia baseline não se transforma automaticamente nesse desenho por esses arquivos estarem presentes.

### WhatsApp: mensagens e chamada de voz são integrações diferentes

O backend salvo de mensagens é Evolution, mas as ferramentas de envio são candidates e não estão expostas atualmente. WhatsApp Calling está desabilitado. Existem rotas Meta, validação de webhook e estruturas WebRTC, porém o transporte não completa o contrato esperado por `bot.py`: expõe métodos diferentes de entrada/saída, a função de envio de áudio contém implementação pendente e o pump não está conectado ao fluxo principal. A geração de voice message também possui stub.

Assim, não há base para apresentar esse caminho como uma alternativa de chamada pronta. Fontes: [transporte WhatsApp](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/whatsapp_webrtc.py:186), [envio pendente](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/whatsapp_webrtc.py:259), [voice message](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/whatsapp_voice.py:31).

### Parâmetros declarados sem efeito no caminho principal

`ENABLE_SILENCE_FILL` e `SILENCE_FILL_AUDIO_CLIP` têm suporte declarativo/helper, mas não agendam preenchimento no pipeline atual. `USER_IDLE_TIMEOUT_SECONDS` é legado. Campos como `VOICEMAIL_MESSAGE_FILE`, `WHATSAPP_MEDIA_ROOT`, `WHATSAPP_BUSINESS_ACCOUNT_ID`, `WEBRTC_STUN_SERVER` e `WEBRTC_AUDIO_CODEC` não devem ser interpretados como controles plenamente conectados ao caminho analisado. A referência de parâmetros identifica essas diferenças individualmente.

## 15. Quatro situações concretas para consolidar o fluxo

### A pessoa faz uma pergunta simples

“Que horas são?” chega como áudio Twilio, vira PCM, passa pelo STT, recebe fronteira de turno e entra no contexto. O LLM pode pedir `get_current_time`; o servidor valida e executa localmente; a continuação transforma o resultado em frase; TTS produz som; o transporte envia. Mesmo com ferramenta quase instantânea, continuam existindo STT, decisão de turno, uma ou mais etapas LLM, síntese e transmissão.

### A pessoa pergunta sobre um cadastro

“Qual foi minha última chamada?” pode levar a `get_last_call`. O schema está exposto, mas falta escopo CRM no snapshot. A execução não deve inventar uma organização nem consultar livremente o banco. O agente precisa comunicar a indisponibilidade. Melhorar o prompt ou diminuir VAD não resolve essa ausência de configuração.

### A pessoa interrompe uma resposta

O agente começa a falar; a pessoa diz “não, eu quis dizer amanhã”. O reconhecimento aceito inicia um turno, dispara interrupção, cancela partes interruptíveis e limpa áudio pendente. O novo texto muda o contexto. A próxima geração deve considerar a correção; não existe garantia de retomar exatamente da última palavra ouvida. Se uma ação externa já havia começado, o corte de áudio não a desfaz.

### A pessoa pede tempo para procurar um número

O modelo pode chamar `wait_for_user`. O runtime suspende o timer normal de cobrança, continua recebendo eventos e volta ao diálogo quando a pessoa fala ou fornece entrada válida. Se ela usar DTMF, os dígitos só se consolidam conforme as regras do coletor. Espera explícita, silêncio acústico e inatividade de conversa são estados diferentes.

## 16. Mapa de leitura do código e conclusões de entendimento

Para acompanhar o percurso sem se perder entre módulos opcionais, esta é a ordem de leitura mais útil:

| Ordem | Arquivo | Pergunta que responde |
|---:|---|---|
| 1 | [scripts/run_local.py](/mnt/nvme1tb/repos/voice-agent-v5/scripts/run_local.py) | Como o processo recebe suas opções? |
| 2 | [app.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:635) | Como o webhook vira uma sessão WebSocket autorizada? |
| 3 | [bot.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/bot.py:726) | Quais processadores estão realmente conectados? |
| 4 | [config.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:103) e [referência completa](/mnt/nvme1tb/repos/voice-agent-v5/docs/reports/runtime-parametros-2026-09-28.md) | Quais valores mudam o comportamento? |
| 5 | [cartesia_stt.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/cartesia_stt.py) e [latency_turn_stop.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/latency_turn_stop.py) | Quando o texto pertence a um turno seguro para liberar? |
| 6 | [call_continuation.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/processors/call_continuation.py) | Quando uma nova geração é permitida? |
| 7 | [policy.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py), [server.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py) e [_execution.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/_execution.py) | O que o modelo pode pedir e como isso é executado? |
| 8 | [transporte validado](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/validated_twilio_serializer.py) e [telemetria de saída](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/transports/latency_twilio_serializer.py) | Qual áudio foi enviado e que recibos existem? |
| 9 | [observabilidade](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/observability/pipecat_latency.py) e [pós-chamada](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/post_call.py) | Como reconstruir a execução e o que persiste? |

As distinções que mais ajudam a interpretar o runtime são:

- **Áudio parou ≠ pessoa terminou ≠ transcrição completa.** Cada condição tem evidência e relógio próprios.
- **Ferramenta exposta ≠ integração operacional.** Policy, escopo e disponibilidade são camadas separadas.
- **Prompt ≠ mecanismo de autorização.** Instruções orientam o modelo; código impõe os limites implementados.
- **Primeiro texto ≠ primeiro áudio ≠ primeira palavra ouvida.** O ponto de medição define o significado da latência.
- **Interrupção ≠ rollback.** Parar a fala não desfaz efeitos externos já iniciados.
- **Configuração salva ≠ processo ativo.** Para uma chamada real, prefira seu evento `latency_config` e o `/info` daquele processo.
- **Código de otimização ≠ ganho medido.** As mudanças recentes precisam estar ativadas e ser comparadas em chamadas equivalentes.
- **Runtime manual ≠ produto completo.** Control plane e Hermes constituem outro caminho de integração.

Há alta confiança no mapa do pipeline, no catálogo e nos valores locais aqui descritos, pois foram conferidos no working tree e na instalação atual. Permanecem sem validação nesta análise: disponibilidade atual de provedores/banco, efeito acústico das otimizações, distribuição de latência sob repetição/carga, execução distribuída e caminhos externos opcionais. O [guia de chamadas manuais](/mnt/nvme1tb/repos/voice-agent-v5/docs/guides/LATENCY_MANUAL_TEST_GUIDE.md) descreve os testes de escuta das mudanças; o [guia de verificação do projeto](/mnt/nvme1tb/repos/voice-agent-v5/docs/development/PROJECT_VERIFICATION.md) delimita o alcance das validações locais.
