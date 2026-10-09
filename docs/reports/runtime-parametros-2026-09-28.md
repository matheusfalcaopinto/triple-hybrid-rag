# Referência de parâmetros do runtime — 28/09/2026

Complemento do [relatório principal](/mnt/nvme1tb/repos/voice-agent-v5/docs/reports/runtime-atual-2026-09-28.md).

**Escopo:** todos os 109 campos de `Settings`, seguidos pelos controles de ambiente externos à classe e constantes operacionais relevantes. Leitura de `.env` pelo loader de `run_local`, sem iniciar serviços. "Configuração salva" não é estado de um processo vivo: não havia listener local em 5050/4040 no momento da inspeção. Credenciais, contatos e identificadores foram omitidos; "configurado" não comprova validade.

O perfil `--latency-profile optimized` sobrepõe três flags de latência para true, VAD para 300 e buffer TTS para 50. `--prompt PROMPT_LATENCY.md` é separado. `--manual-twilio` torna o gate legado true no processo. O padrão do código é mostrado para explicar o que acontece sem configuração; não deve ser confundido com o valor selecionado em `.env`.

## 1. Campos de Settings

| Variável e fonte | Padrão do código | Configuração salva | Significado, consumidor e limites |
|---|---|---|---|
| [LLM_API_KEY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:103) | vazio | configurado; valor omitido | Autenticação do cliente LLM. Presença não comprova saldo, acesso ao modelo ou sucesso de inferência. |
| [LLM_MODEL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:107) | gpt-5-nano | gpt-6-luna | Modelo selecionado para conversar e selecionar ferramentas. Não há substituição automática pelo perfil de latência. |
| [LLM_BASE_URL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:110) | https://api.openai.com/v1 | https://api.openai.com/v1 | Endpoint compatível com OpenAI; também participa da escolha da tradução dos parâmetros de raciocínio. |
| [LLM_MAX_OUTPUT_TOKENS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:114) | 150 | 4096 | Teto de saída por conclusão, não tamanho fixo da resposta nem limite do prompt. Hoje a tradução usa max_completion_tokens=4096. |
| [LLM_THINKING_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:118) | false | false | Neste modelo/endpoint, false vira reasoning_effort=none; true é rejeitado pelo adaptador local. Outros modelos têm tradução específica ou aviso de controle não aplicado. |
| [CARTESIA_API_KEY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:135) | vazio | configurado; valor omitido | Credencial compartilhada pelos adaptadores Cartesia de reconhecimento e síntese. |
| [CARTESIA_VOICE_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:136) | vazio | configurado; valor omitido | Identidade da voz de síntese; o perfil optimized preserva a seleção. |
| [CARTESIA_TTS_MODEL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:137) | sonic-2 | sonic-3 | Modelo da síntese Cartesia, independente do STT e do modelo de conversação. |
| [CARTESIA_STT_MODEL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:138) | ink-whisper | ink-whisper | Modelo de reconhecimento streaming Cartesia. O caminho normal usa ink-whisper. |
| [CARTESIA_STT_LANGUAGE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:139) | pt | pt | Idioma enviado ao reconhecimento. pt limita o idioma esperado; não garante acerto de nomes/dígitos. |
| [STT_DIAGNOSTIC_CAPTURE_DIR](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:140) | vazio | vazio | Diretório não vazio ativa captura separada de PCM de entrada/saída para diagnóstico. |
| [STT_AMBIGUOUS_ACK_GUARD](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:141) | false | false | Ativa proteção mais restritiva contra reconhecimentos curtos ambíguos: comandos de parada + mínimo de três palavras finais, além da janela de backchannels. |
| [CARTESIA_STT_TTFS_P99_LATENCY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:142) | 1.5 | 1.5 | Orçamento de espera por texto usado pelo detector de fim. Com VAD 0,3 s, o timeout nativo é aproximadamente 1,2 s. Não é uma medição automática do P99. |
| [LATENCY_CORRELATED_TURNS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:145) | false | false | Opt-in para CorrelatedTurnStopStrategy: exige conclusão Smart Turn, texto e ACK do mesmo ciclo. Caso ambíguo preserva fallback. |
| [LATENCY_PARALLEL_STARTUP](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:146) | false | false | Opt-in para antecipar apenas o handshake TTS durante startup STT; só TTS Cartesia. |
| [LATENCY_PLAYBACK_TELEMETRY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:147) | false | false | Opt-in para transporte baseline com marks/clear. ACK não comprova audição no celular. |
| [CARTESIA_TTS_SAMPLE_RATE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:148) | 8000 | 8000 | Taxa solicitada ao TTS Cartesia; a saída Twilio permanece 8 kHz. Não representa bits/amostra. |
| [CARTESIA_TEXT_AGGREGATION_MODE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:152) | token | token | token encaminha deltas de texto; sentence acumula frase. No modo sentence, bot.py força buffer do provedor a 0. |
| [CARTESIA_MAX_BUFFER_DELAY_MS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:155) | 100 | 100 | Buffer máximo solicitado ao Cartesia em modo token. optimized usa 50 ms; não é toda a latência TTS. |
| [TTS_PROVIDER](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:160) | cartesia | cartesia | Escolhe Cartesia ou ai-local. Trocar TTS não troca STT. |
| [TTS_TRIM_LEADING_SILENCE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:161) | true | true | Remove somente prefixo PCM silencioso de cada fala TTS; não comprime pausas internas. Limiar/preroll são constantes de código. |
| [LOCAL_TTS_BASE_URL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:162) | http://127.0.0.1:8000/v1 | http://127.0.0.1:8000/v1 | Endpoint do gateway ai-local, lido apenas quando TTS_PROVIDER=ai-local. |
| [LOCAL_TTS_MODEL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:163) | vazio | vazio | Modelo exigido pelo caminho TTS local; vazio não prepara o backend. |
| [LOCAL_TTS_API_KEY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:164) | vazio | vazio | Autenticação opcional do gateway local. |
| [LOCAL_TTS_VOICE_MODE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:165) | auto | auto | Seleção do modo de voz pelo adaptador local e validação de requisitos. |
| [LOCAL_TTS_LANGUAGE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:166) | pt | pt | Idioma da síntese local; ramo inativo no snapshot. |
| [LOCAL_TTS_REFERENCE_AUDIO](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:167) | vazio | vazio | Áudio de referência para modelos locais que exigem clonagem/condicionamento. |
| [LOCAL_TTS_REFERENCE_TEXT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:168) | vazio | vazio | Texto correspondente ao áudio de referência; requisitos variam por modo/modelo. |
| [LOCAL_TTS_INSTRUCT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:169) | vazio | vazio | Instrução expressiva aceita somente conforme contrato do TTS local. |
| [LOCAL_TTS_TIMEOUT_SECONDS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:170) | 120.0 | 120.0 | Timeout do pedido local; validação permite >0 até 600 s. Não altera timeouts do Cartesia. |
| [VAD_SILERO_THRESHOLD](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:177) | 0.4 | 0.4 | Limiar de confiança do Silero; maior tende a tornar detecção de voz mais seletiva. A escala não é volume. |
| [VAD_SILERO_MIN_SILENCE_MS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:178) | 300 | 300 | Janela de silêncio para VAD stopped; menor encurta detecção, mas aumenta risco de tratar pausa como fim de fala. |
| [VAD_SILERO_MIN_VOLUME](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:179) | 0.005 | 0.005 | Piso de volume do VAD, separado da confiança do modelo e do recorte de silêncio TTS. |
| [USER_IDLE_TIMEOUT_SECONDS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:186) | 15.0 | 15.0 | Compatibilidade: é carregado/passado/logado, mas não decide o prazo atual de inatividade. |
| [USER_IDLE_WARNING_SECONDS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:187) | 8.0 | 8.0 | Janela base do IdleHandler quando seus indicadores permitem: sem voz/fala local, resposta aguardada, ferramenta ou espera ativa. Não consulta diretamente a geração LLM. |
| [USER_IDLE_MAX_WARNINGS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:188) | 2 | 2 | Limiar do contador de inatividade: com 2, primeira expiração avisa e segunda encerra. Não implica dois avisos nem prazo absoluto desde atender. |
| [TWILIO_WS_PATH](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:193) | /media-stream | /media-stream | Rota WebSocket registrada ao importar app.py; alterar exige novo processo. |
| [TWILIO_MEDIA_SAMPLE_RATE_HZ](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:194) | 8000 | 8000 | Contrato Twilio: 8000 Hz obrigatório, validado com mínimo e máximo iguais. |
| [TWILIO_ACCOUNT_SID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:198) | vazio | configurado; valor omitido | Identifica a conta Twilio; não é usado como identidade de uma chamada. |
| [TWILIO_AUTH_TOKEN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:199) | vazio | configurado; valor omitido | Autentica API e valida assinaturas dos callbacks Twilio. |
| [TWILIO_PHONE_NUMBER](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:200) | vazio | configurado; valor omitido | Número remetente configurado. O launcher pode sobrepor somente credenciais via --twilio-env. |
| [VOICEMAIL_DETECTION_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:205) | false | false | Configuração AMD usada pelo serviço outbound do runtime. O make_call.py manual não envia opções AMD. |
| [VOICEMAIL_DETECTION_TIMEOUT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:206) | 5 | 5 | Timeout AMD enviado quando esse recurso é solicitado pelo serviço outbound. |
| [VOICEMAIL_SPEECH_THRESHOLD](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:207) | 2500 | 2500 | Limiar de fala AMD em milissegundos; ramo condicional do outbound service. |
| [VOICEMAIL_MESSAGE_FILE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:209) | VOICEMAIL_PROMPT.md | VOICEMAIL_PROMPT.md | Reservado/sem consumidor operacional: não configura automaticamente recado de caixa postal. |
| [GREETING_AUDIO_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:214) | true | true | Pré-carrega e toca saudação gravada. Evita esperar LLM/TTS para esse conteúdo fixo. |
| [GREETING_AUDIO_CLIP](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:215) | greetings | greetings | Nome do asset raw µ-law procurado em audio_assets; greetings é a seleção atual. |
| [ENABLE_SILENCE_FILL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:220) | false | false | Declarado, mas não está ligado ao pipeline atual de bot.py. Não implica preenchimento de silêncio em produção. |
| [SILENCE_FILL_AUDIO_CLIP](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:221) | random_silence_filling | random_silence_filling | Serviço sabe localizar esse clip, mas o pipeline atual não o agenda por esse parâmetro. |
| [PIPECAT_ENABLE_METRICS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:226) | true | true | Habilita métricas Pipecat no PipelineTask. |
| [PIPECAT_ENABLE_USAGE_METRICS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:227) | true | true | Habilita métricas de uso dos serviços, incluindo tokens quando o provedor as fornece. |
| [ENABLE_LATENCY_VIZ](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:228) | true | true | Ativa relatório por resposta no console; --latency-viz/--no-latency-viz sobrepõe no launcher. |
| [LATENCY_METRICS_JSONL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:229) | logs/pipecat_latency.jsonl | logs/pipecat_latency.jsonl | Destino do observador de métricas Pipecat; separado de logs gerais e eventos por chamada. |
| [LOG_LEVEL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:233) | INFO | DEBUG | Nível do logging Python. A ponte Loguru usa INFO; DEBUG não implica captura uniforme de todas as origens. |
| [LOG_JSON_FILE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:234) | logs/voice_agent.log | vazio | No launcher, string vazia usa logs/voice_agent.log. Somente off/false/0/none desativam o arquivo. |
| [CALL_EVENTS_DIR](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:235) | logs/calls | logs/calls | Diretório dos arquivos JSONL por Call SID, com marcos e transcrições para diagnóstico. |
| [LOG_COLOR](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:236) | auto | auto | Preferência de cor do formatador de console; não altera payload de áudio. |
| [SUPABASE_URL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:241) | vazio | http://localhost:8000 | Endpoint do banco/REST usado pelos helpers de dados. Configurado não significa alcançável. |
| [SERVICE_ROLE_KEY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:242) | vazio | configurado; valor omitido | Credencial do serviço de dados; escopo privado de organização ainda é exigido pelos handlers CRM standalone. |
| [CRM_DEFAULT_ORG_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:243) | vazio | vazio | Parte da autoridade do CRM standalone. Ausente no snapshot: não há escopo CRM resolvido. |
| [ESTABLISHMENT_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:244) | vazio | vazio | Identifica contexto gerenciado. Se presente, bloqueia a resolução CRM standalone; não complementa CRM_DEFAULT_ORG_ID nem é inferido do chamador. |
| [CUSTOM_PROMPT_FILE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:249) | PROMPT.md | PROMPT_v4.md | Arquivo de instruções de sistema; atual v4. O compacto só é escolhido explicitamente com --prompt. |
| [VOICE_AGENT_RUNTIME_PROFILE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:251) | baseline | baseline | baseline ou mvp-core. É diferente do perfil de latência optimized, que continua sobre baseline. |
| [VOICE_AGENT_RUNTIME_PROFILE_FILE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:252) | não definido | não definido | Preset versionado do mvp-core. A validação estrutural não remove seu bloqueio atual na fábrica do bot. |
| [VOICE_AGENT_RUNTIME_EVIDENCE_DIR](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:253) | não definido | não definido | Diretório novo e privado de evidência do experimento versionado; não configura chamadas normais. |
| [EVOLUTION_API_URL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:268) | vazio | http://localhost:8086 | Endpoint da integração WhatsApp por Evolution (mensagens), não o fluxo Meta WebRTC de chamadas. |
| [EVOLUTION_API_KEY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:269) | vazio | configurado; valor omitido | Credencial da API Evolution. |
| [EVOLUTION_INSTANCE_NAME](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:270) | configurado; valor omitido | configurado; valor omitido | Instância Evolution selecionada; não é alterada ao enviar from_number arbitrário. |
| [EVOLUTION_INSTANCE_TOKEN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:271) | vazio | configurado; valor omitido | Token adicional da instância Evolution quando usado pelo cliente. |
| [EVOLUTION_WHATSAPP_FROM](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:272) | vazio | configurado; valor omitido | Identidade remetente Evolution configurada; valor omitido no relatório. |
| [WHATSAPP_BACKEND](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:277) | evolution | evolution | Seleciona backend das ferramentas WhatsApp: Evolution ou Twilio. Não ativa chamadas WhatsApp. |
| [WHATSAPP_MEDIA_BASE_URL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:278) | vazio | domínio ngrok salvo; valor omitido | URL pública usada para mídia de mensagens; o setup ngrok pode atualizá-la. |
| [WHATSAPP_MEDIA_ROOT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:280) | data/media/whatsapp | data/media/whatsapp | Campo reservado: o serviço atual de mídia não usa este caminho. |
| [COMMUNICATION_WEBHOOK_BASE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:281) | vazio | domínio ngrok salvo; valor omitido | Base dos callbacks de comunicação; presença não prova entrega ao destinatário. |
| [WHATSAPP_CALLING_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:291) | false | false | Habilita ramo Meta Calling; false no snapshot. O transporte atual contém lacunas de integração/saída. |
| [WHATSAPP_PHONE_NUMBER_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:292) | vazio | configurado; valor omitido | Identidade do número na API Meta Calling, distinta do número E.164 Twilio. |
| [WHATSAPP_BUSINESS_ACCOUNT_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:294) | vazio | vazio | Campo de compatibilidade reservado; não governa o caminho Meta Calling atual. |
| [META_ACCESS_TOKEN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:295) | vazio | configurado; valor omitido | Credencial de chamadas Meta. |
| [META_APP_SECRET](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:296) | vazio | configurado; valor omitido | Segredo para validar assinatura de eventos Meta. |
| [WHATSAPP_CALLING_WEBHOOK_VERIFY_TOKEN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:297) | vazio | configurado; valor omitido | Token do handshake de verificação do webhook Meta. |
| [WEBRTC_STUN_SERVER](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:302) | stun:stun.l.google.com:19302 | stun:stun.l.google.com:19302 | Reservado: transporte atual configura/negocia servidor independentemente deste campo. |
| [WEBRTC_AUDIO_CODEC](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:303) | opus | opus | Reservado: não troca efetivamente o codec negociado pelo transporte atual. |
| [GOOGLE_SERVICE_ACCOUNT_PATH](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:308) | configurado; valor omitido | configurado; valor omitido | Arquivo de credenciais de service account; presença da configuração não valida arquivo ou acesso à agenda. |
| [GOOGLE_CALENDAR_DEFAULT_ORG_ID](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:312) | vazio | configurado; valor omitido | Organização de configuração das integrações de agenda. Não substitui CRM_DEFAULT_ORG_ID. |
| [GOOGLE_CALENDAR_AUTH_MODE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:313) | service_account | service_account | Modo de autenticação da agenda, atualmente service_account; ferramentas de agenda são candidate por padrão. |
| [GOOGLE_CALENDAR_DELEGATION_EMAIL](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:314) | vazio | vazio | Usuário a representar quando existe delegação autorizada. |
| [GOOGLE_CALENDAR_ENABLE_MEET](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:315) | false | false | Opt-in para criação de links Meet conforme operação da agenda. |
| [GOOGLE_CALENDAR_ENABLE_ATTENDEE_INVITES](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:316) | false | false | Opt-in para convites/notificações aos participantes; comportamento depende da operação/autenticação. |
| [TIMEZONE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:324) | America/Sao_Paulo | America/Sao_Paulo | Fuso de calendário e contexto operacional. get_current_time usa datetime.now do processo, não aplica este campo explicitamente; timestamps UTC dos logs são separados. |
| [PREFETCH_TIMEOUT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:329) | 2.0 | 2.0 | Espera máxima do enriquecimento de contexto, em segundos. Sem escopo CRM, prefetch é pulado. |
| [SMTP_TIMEOUT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:330) | 15.0 | 15.0 | Timeout do cliente SMTP; o orçamento externo da ferramenta pode expirar antes. |
| [EVOLUTION_TIMEOUT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:331) | 30.0 | 30.0 | Timeout HTTP do cliente Evolution; não substitui o timeout do executor da ferramenta. |
| [EAGER_TOOL_LOADING](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:336) | true | true | Carrega definições no startup do app; handlers executáveis são reconstruídos com autoridade de cada chamada. |
| [PARALLEL_CONTEXT_PREFETCH](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:337) | true | true | Sobrepõe prefetch à preparação/conversa; as quatro consultas internas continuam sequenciais. Atualiza a mensagem de sistema e depende de escopo CRM. |
| [APP_ENV](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:342) | production | production | Ambiente usado por políticas. O texto production não certifica deploy ou prontidão. |
| [APP_PUBLIC_DOMAIN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:343) | não definido | domínio ngrok salvo; valor omitido | Domínio público usado para URLs e assinatura. Salvo com hostname ngrok, sem túnel escutando na inspeção. |
| [APP_SCHEME_OVERRIDE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:344) | não definido | não definido | Override de esquema usado na construção da URL canônica/WS; manter coerente com HTTPS público. |
| [SERVICE_API_BEARER_TOKEN](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:345) | vazio | vazio | Protege controles internos/API. Vazio faz endpoints protegidos falharem fechados, não libera acesso. |
| [LEGACY_TWILIO_RUNTIME_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:346) | false | false | Gate do runtime compatível; false salvo. --manual-twilio o torna true apenas no processo. |
| [TWILIO_VALIDATE_SIGNATURE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:347) | true | true | Validação HMAC dos callbacks. Flag de desativação não é um bypass livre em produção. |
| [TWILIO_SIGNATURE_BYPASS](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:348) | false | false | Bypass condicionado pela política de segurança; false salvo. |
| [RECORDING_ENABLED](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:353) | false | true | Ativa buffer e persistência da gravação local; independente de gravação no provedor. |
| [RECORDING_PATH](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:354) | data/recordings | data/recordings | Destino local dos arquivos de gravação. |
| [RECORDING_FORMAT](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:355) | wav | wav | Hoje altera somente a extensão do arquivo: o encoder continua gravando WAV PCM16. O valor wav do snapshot é coerente com o conteúdo. |
| [RECORDING_SAMPLE_RATE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:356) | 16000 | 16000 | Taxa do arquivo gravado. Reamostrar telefonia 8 kHz para 16 kHz não recupera detalhes perdidos. |
| [RECORDING_INCLUDE_BOT_AUDIO](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:357) | true | true | Seleciona a trilha persistida: true grava caller+bot; false solicita somente caller. Não impede capturar o bot no buffer durante a chamada. |
| [AUTO_SAVE_CALL_SUMMARY](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:362) | true | true | Solicita pós-chamada automático, mas execução ainda exige escopo, política e sessão válidos. |
| [MIN_CALL_DURATION_TO_SAVE](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:363) | 5.0 | 5.0 | Duração mínima para persistência pós-chamada. Não é timeout que derruba a chamada. |
| [USE_AI_SUMMARY_GENERATION](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:364) | true | true | Tenta resumo gerado por LLM no pós-chamada; não pertence ao caminho crítico da resposta falada. |

## 2. Controles fora de Settings

O fato de uma variável não estar na classe não significa que nenhum componente a leia. Os principais controles adicionais encontrados no caminho analisado são:

| Controle | Padrão/seleção do snapshot | Efeito e consumidor |
|---|---|---|
| `PORT` / `--port` | 5050 | Porta do Uvicorn; CLI prevalece, faixa válida 1–65535. |
| `--host` | 0.0.0.0 | Interface de escuta; não há leitura de `HOST` nessa opção do launcher. |
| `--reload` | Desligado por omissão | Recarrega o processo em desenvolvimento; não é atualização instantânea do objeto Settings. Há restrições para demo/MVP. |
| `LOG_FORMAT` | Padrão text; salvo json | Formato do console. Separado da escolha do arquivo JSON. |
| `LOG_JSON_MAX_BYTES` | 10.485.760 bytes por padrão | Rotação do arquivo geral; aproximadamente 10 MiB. |
| `LOG_JSON_BACKUP_COUNT` | 5 por padrão | Quantidade de backups da rotação. |
| `VOICE_AGENT_TOOL_ENV` | Não definido | Override do ambiente de policy; depois vêm APP_ENV, ENVIRONMENT e production. Contexto explícito tem prioridade. |
| `VOICE_AGENT_TOOL_TIERS` | Não definido | Lista de tiers permitidos. Sem override: production permite production; staging inclui candidate; dev/test/local incluem também mock. |
| `VOICE_AGENT_TOOL_ALLOWLIST` | Não definido | Lista por nome. Combinada por união com allowlists explícitas, tenant e agente; pode autorizar candidate. |
| `VOICE_AGENT_TOOL_DENYLIST` | Não definido | Lista de exclusão; prevalece sobre allowlist. |
| `VOICE_AGENT_TOOL_ALLOWLIST_TENANT_<ID>` e `...DENYLIST_TENANT_<ID>` | Nenhuma no snapshot | Recorte por tenant do contexto. Sufixo normalizado para maiúsculas e underscores. Não cria autoridade CRM. |
| `VOICE_AGENT_TOOL_ALLOWLIST_AGENT_<ID>` e `...DENYLIST_AGENT_<ID>` | Nenhuma no snapshot | Recorte por agente, com mesma normalização e união. |
| `VOICE_AGENT_TOOL_RATE_LIMIT_PER_MINUTE` | 60 por padrão | Janela de 60 s por tenant/agente/ferramenta, mantida em memória no processo. |
| `VOICE_AGENT_TOOL_TIMEOUT_SECONDS` | 12 s por padrão | Prazo externo da execução. Utilitários e end_call ficam limitados a 2 s. |
| `SUPABASE_USE_STUB` | Não definido; padrão false | Seleciona implementação de dados de teste; não prova acesso ao banco real. |
| `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL` | Configurados; valores omitidos | Cliente de e-mail lê diretamente do ambiente. Remetente pode usar SMTP_USER como fallback. Ferramentas candidate, não expostas no snapshot. |
| `SMTP_PORT` | 587 | Porta SMTP do cliente. SMTP_TIMEOUT também é lido diretamente pelo módulo, apesar de constar em Settings. |
| `GOOGLE_CALENDAR_CREDENTIALS_PATH`, `GOOGLE_CALENDAR_TOKEN_PATH` | Configurados; caminhos omitidos | Arquivos do caminho OAuth. O modo salvo é service_account; existência das variáveis não valida OAuth. |
| `VOICE_AGENT_SETTINGS_ENV_FILE` | Loader normal remove override | Controla fonte dotenv do Settings. O loader demo usa marcador interno para impedir leitura implícita do .env raiz. |
| `VOICE_AGENT_DEMO_ENV_FILE` | Não selecionado neste levantamento | Identifica o arquivo de demo isolado preparado pelo launcher. |
| `VOICE_AGENT_SUITE_RUN` | Não definido | Associa a execução a uma suíte persistida, com escopo e evidência próprios. Não equivale a habilitar o CRM real. |

Fontes: [launcher](/mnt/nvme1tb/repos/voice-agent-v5/scripts/run_local.py:79), [logging](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/logging_config.py:31), [policy](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py:194), [timeout de ferramentas](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:2416), [SMTP](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/email.py:23), [OAuth de calendário](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/google_calendar.py:163), [loader demo](/mnt/nvme1tb/repos/voice-agent-v5/scripts/manual_call_config.py:92).

As bibliotecas também podem ler variáveis próprias, como controles de organização/proxy do cliente HTTP. Esta seção é um mapa dos controles operacionais do código examinado, não um inventário de todas as variáveis internas de todas as dependências instaladas.

## 3. Constantes relevantes que não são knobs do .env

Esses valores explicam comportamentos observáveis. Não basta inventar uma variável de ambiente com nome parecido para alterá-los.

| Componente | Valor no caminho atual | Significado |
|---|---|---|
| VAD — início | 0,2 s | Tempo de atividade para início acústico, separado de início lógico por transcrição. |
| Smart Turn | Janela de 8 s; entrada 16 kHz; limiar 0,5 | Análise local de completude. O áudio é reamostrado para o modelo. |
| Smart Turn — silêncio | 3 s | Limite do analisador instalado, distinto do stop VAD de 0,3 s. |
| Estratégia de turno nativa | P99 configurado menos stop VAD | Com 1,5 s e 0,3 s, janela de inatividade textual de cerca de 1,2 s; caminho depende dos eventos já observados. |
| Proteção diagnóstica de início | Três palavras finais ou comando de parada | Regra mais restritiva que a estratégia normal; pode afetar respostas curtas. |
| Backchannel com guard | Janela adicional de 2 s | Acrescenta proteção após áudio do bot; não é uma janela universal de rejeição de qualquer fala. |
| STT connect | Duas tentativas; 5 s; recuo 250 ms | Retry limitado a classes transitórias. |
| STT close | Até 2 s | Espera por fechamento/ACK do protocolo. |
| Remoção de silêncio TTS | Limiar PCM16 8; preroll 20 ms | Remove prefixo silencioso, conservando margem da primeira sílaba. |
| Saída de áudio Pipecat | Quatro blocos de 10 ms | 40 ms por envio no padrão instalado; 640 bytes PCM16/320 μ-law a 8 kHz mono. |
| Clipe pré-gravado | 20 ms por unidade preparada | 160 bytes μ-law a 8 kHz; transporte pode reagrupar. |
| Playback telemetry | Até 32 marcas pendentes | Limita rastreamento; clear torna recibos ambíguos. |
| Token de stream | TTL 300 s; uso único | Vincula WebSocket a uma chamada autorizada. Não é timeout da ligação. |
| DTMF | 32 dígitos; gap máximo 5 s; # conclui; * limpa | Sequência incompleta/expirada não é uma entrada válida para o LLM. |
| Espera explícita | 1–120 s | Faixa aceita por wait_for_user; não bloqueia uma thread pelo período. |
| Despedida por idle | 3 s até EndFrame | Etapa após a decisão de encerrar; não é o prazo total de inatividade. |
| Ferramentas comuns | 32 admissões; 8 threads | Backpressure do executor síncrono e dos trabalhos acompanhados. |
| Controles locais | Uma admissão/thread separada | Fila própria de controle. |
| Escritas | Uma pendente; até 256 registros por sessão | Deduplicação e bloqueio conservador de efeitos incertos. |
| Prefetch renderizado | Cinco fatos, três tarefas, 200 caracteres do resumo | Mantém o enriquecimento textual limitado. |
| Pós-chamada | Prazo externo 10 s | Pode terminar parcialmente; distinto do timeout de uma ferramenta e de duração mínima da chamada. |

Fontes e explicações estão nas seções 7–12 do [relatório principal](/mnt/nvme1tb/repos/voice-agent-v5/docs/reports/runtime-atual-2026-09-28.md). Constantes de Pipecat referem-se à versão instalada **1.7.0**; atualizar a dependência exige conferir novamente esses contratos.

## 4. Precedência: qual valor realmente ganha?

Há duas etapas que precisam ser lidas juntas.

1. **Preparação do launcher:** o loader normal lê o .env com `override=True`. Portanto, exportar uma variável no shell não garante que ela prevaleça sobre o arquivo quando se usa esse launcher. Opções explícitas de CLI e sobreposições previstas são aplicadas depois. Demo possui regras próprias de isolamento e valores fixados.
2. **Construção de Settings:** argumentos explícitos de construção → ambiente do processo → dotenv → secrets em arquivo → default do campo. Cada fonte normaliza aliases antes de ser combinada.

O objeto global `SETTINGS` é criado quando o módulo é importado. Alterar o arquivo depois não muda aquele objeto. Algumas ferramentas leem o ambiente diretamente, enquanto outros consumidores usam Settings; isso reforça a importância de preparar o ambiente antes de importar a aplicação.

Fonte: [prioridade de fontes](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:59), [loader normal](/mnt/nvme1tb/repos/voice-agent-v5/scripts/manual_call_config.py:77).

### Aliases de compatibilidade

| Nome canônico | Aliases aceitos |
|---|---|
| `LLM_API_KEY` | `OPENAI_API_KEY` |
| `LLM_BASE_URL` | `OPENAI_BASE_URL` |
| `LLM_MODEL` | `OPENAI_MODEL` |
| `LLM_MAX_OUTPUT_TOKENS` | `OPENAI_MAX_OUTPUT_TOKENS` |
| `LLM_THINKING_ENABLED` | `LLM_DEEPSEEK_THINKING_ENABLED`, `DEEPSEEK_THINKING_ENABLED` |
| `CARTESIA_TTS_SAMPLE_RATE` | `CARTESIA_SAMPLE_RATE` |
| `TWILIO_MEDIA_SAMPLE_RATE_HZ` | `TWILIO_SAMPLE_RATE_HZ`, `TWILIO_SAMPLE_RATE` |

Na mesma fonte, o nome canônico ganha, inclusive quando seu valor é explicitamente vazio. Um alias com nome de provedor antigo não troca automaticamente o provedor/modelo selecionado. Fonte: [config_env.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config_env.py:10).

### Sobreposições de comparação de latência

| Campo | .env deste snapshot | CLI baseline | CLI optimized |
|---|---:|---:|---:|
| `LATENCY_CORRELATED_TURNS` | false | false | true |
| `LATENCY_PARALLEL_STARTUP` | false | false | true |
| `LATENCY_PLAYBACK_TELEMETRY` | false | true | true |
| `VAD_SILERO_MIN_SILENCE_MS` | 300 | 300 | 300 |
| `CARTESIA_MAX_BUFFER_DELAY_MS` | 100 | 100 | 50 |
| Modelo, voz e catálogo | Seleção salva | Preservados | Preservados |
| Prompt | PROMPT_v4.md | Preservado | Preservado |

Flags individuais de CLI são aplicadas depois do perfil de latência: `--correlated-turns`/`--no-correlated-turns`, `--parallel-startup`/`--no-parallel-startup`, `--vad-stop-ms` e `--tts-buffer-ms`. O prompt compacto continua sendo uma seleção separada. Fonte: [aplicação de opções](/mnt/nvme1tb/repos/voice-agent-v5/scripts/run_local.py:364).

## 5. Como usar esta referência sem confundir efeito com presença

- Para saber **o que uma chamada usou**, procure o evento `latency_config` daquela chamada e o `/info` do processo correspondente.
- Para saber **por que um valor está diferente do .env**, percorra loader, perfil e flags individuais antes de inspecionar o default do código.
- Para saber **se um recurso está pronto**, confira seleção, ligação ao pipeline, autoridade/credenciais e evidência de execução. Uma célula “configurado” resolve apenas a presença do valor.
- Para estimar **latência**, identifique o trecho afetado. VAD muda uma janela de detecção; buffer TTS muda uma espera da síntese; nenhum dos dois reduz diretamente o tempo do LLM.
- Para avaliar **qualidade**, observe o tradeoff correspondente: fala cortada, pausa interpretada como término, confirmações curtas ignoradas, primeira sílaba aparada ou síntese fragmentada.

Os caminhos de código estão ligados a linhas desta revisão do working tree. Alterações posteriores podem deslocá-las; a data do documento é parte da sua interpretação.
