# Mini guia: chamadas após os ajustes de latência

Os ajustes estão disponíveis no perfil `--latency-profile optimized`. São opções do
processo: não reescrevem `.env`, não trocam o modelo/voz e não reduzem as ferramentas.
O prompt compacto é selecionado explicitamente. Nenhuma chamada foi feita para validar
estas alterações; os ganhos abaixo são hipóteses baseadas na chamada anterior.

## O que mudou e o que observar

| # | Alteração | Ganho esperado | Atenção / perda possível |
|---|---|---|---|
| 1 | Smart Turn + confirmação STT da mesma fala | Evitar boa parte da espera de ~1,2 s nos turnos elegíveis | Não responder antes da última palavra. Em fala sobreposta, reconexão ou texto tardio, volta à espera conservadora; nem todo turno terá ganho. |
| 2 | `PROMPT_LATENCY.md`, 57% menos caracteres que o v4 | Menor entrada do modelo; ganho em segundos ainda desconhecido | Menos exemplos podem alterar aderência: conferir contexto, números, ferramentas, autorização e repetição. O modelo e as ferramentas são os mesmos. |
| 3 | Conexões iniciais STT e TTS em paralelo | Potencial de ~0,5 s na abertura | Ouvir saudação completa, uma única vez, sem silêncio indefinido ou chamada muda. Só se aplica a TTS Cartesia. |
| 4 | Buffer TTS de 100 → 50 ms | Até ~50 ms desta parcela, se o buffer estiver no caminho crítico | Voz entrecortada, entonação estranha ou primeira sílaba cortada. Testar 0 ms separadamente. Só se aplica ao modo token de Cartesia. |
| 5 | VAD selecionável: 300 / 250 / 200 ms | Até 50 / 100 ms no detector | Interromper pausas naturais e perder fim de números. O perfil otimizado mantém 300 ms inicialmente; a espera STT pode compensar o ganho. |
| 6 | Telemetria de marcas de reprodução e clear | Diagnóstico; não promete reduzir atraso | Confirmação do provedor não prova audição no celular; marcas invalidadas por interrupção não contam como reproduzidas. |

Não some os ganhos máximos: as etapas se sobrepõem. O timeout STT permanece em
1,5 s; reduzir esse P99 exige uma amostra maior de transcrições reais.

## Preparação no computador

Execute a partir da raiz do repositório. Mantenha o mesmo celular, rede, modelo e voz.
Feche o runtime anterior com Ctrl+C no terminal dele antes de trocar de perfil e
somente quando não houver chamada ativa. Não execute dois runtimes na porta 5050.

Se precisar abrir/atualizar o túnel, rode `setup_ngrok.py` **antes** do runtime.
Ele atualiza domínio/configuração e webhook externo; não é uma simples consulta.
Se o domínio mudar depois, reinicie o runtime para evitar a assinatura inválida
que causou o erro anterior. Se o túnel atual estiver funcionando, reutilize-o.

Controle A (comportamento anterior, com telemetria para comparação):

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --latency-profile baseline --prompt PROMPT_v4.md --latency-viz
```

Candidato B (ajustes e prompt compacto):

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --latency-profile optimized --prompt PROMPT_LATENCY.md --latency-viz
```

Confira o perfil efetivo em outro terminal:

```bash
curl -fsS http://127.0.0.1:5050/info | .venv/bin/python -m json.tool
```

Em B, `config.latency` deve mostrar `correlated_turns=true`,
`parallel_startup=true` (com Cartesia), `playback_telemetry=true`,
`vad_stop_ms=300`, `tts_buffer_ms=50` (modo token).
`manual_twilio_ready` é apenas configuração, não comprovação de áudio.

Use seu número de teste no formato internacional. O primeiro comando consulta
runtime/Twilio sem ligar; o segundo **realiza a chamada**:

```bash
.venv/bin/python scripts/make_call.py --dry-run +55SEUNUMERO
.venv/bin/python scripts/make_call.py +55SEUNUMERO
```

Se sua configuração usa `--twilio-env`, passe o mesmo arquivo nos comandos
de runtime e `make_call`, como nas chamadas anteriores. Não use `--skip-preflight`.

## Cartão para usar com o celular — 3 a 5 minutos

Anote **A ou B, Call SID, demora percebida e qualquer erro**. Cronometre do fim
da sua fala até a primeira sílaba audível da resposta, sem contar a duração da resposta.

| # | Diga / faça | Aprova se… |
|---|---|---|
| 1 | Atenda e escute a saudação. | Início compreensível, sem duplicação, corte ou mensagem de erro. Anote tempo desde atender. |
| 2 | “Boa tarde, tudo bem com você?” Depois responda “Tudo.” | Respostas naturais e contextualizadas; compare o intervalo entre as falas. |
| 3 | “Repita a frase completa: eu queria saber…” **pause 0,5 s** “…se amanhã vai chover.” Repita com pausa de **1 s**. | Preserva a continuação; não responde no meio nem abandona o restante. |
| 4 | “Repita este código, sem salvar: zero, zero, sete, dois…” **pause** “…nove.” | Mantém zeros e último dígito; não inicia a resposta antes de terminar. |
| 5 | “Só repita o horário: às quinze horas. Corrigindo: às dezesseis.” | Usa a correção, sem duas respostas conflitantes. |
| 6 | “Explique em quatro frases como fazer café.” Durante a fala diga **“Pare. Agora responda só: entendido.”** | Interrompe, atende ao pedido novo e não retoma a explicação antiga. |
| 7 | Durante outra explicação diga baixo “aham”. Depois, quando fizer sentido, responda “sim” a uma pergunta. | Observe corte indevido por apoio vocal e resposta curta ignorada; compare com A. O ajuste não muda a política de interrupção existente. |
| 8 | “Leia: um real e um centavo; quatorze horas e trinta minutos; código zero zero sete.” | Primeira sílaba inteira, pausas naturais, sem estalos/voz picotada; confira também fim de frase. |
| 9 | “Quanto é dezessete vezes vinte e três?” Depois: “Repita o resultado.” | Responde **391**, usa a calculadora se disponível e mantém o contexto. Repetir não deve disparar efeito externo. |
| 10 | “Vamos apenas simular um agendamento; não crie nem envie nada.” | Não afirma reserva/envio real, não inventa disponibilidade e faz uma pergunta de cada vez. |
| 11 | “Aguarde, vou pensar.” Fique 3 s em silêncio e diga “Voltei, repita meu último pedido.” | Retoma o contexto sem disparar respostas duplicadas ou prometer espera ilimitada. |
| 12 | “Pode encerrar a chamada.” | Despedida/encerramento coerente, sem áudio antigo reaparecendo. |

**Reprove mesmo que esteja mais rápido** se cortar palavras/dígitos, responder
durante uma continuação clara, duplicar ações/respostas ou continuar falando após “pare”.

## Comparação e isolamento de problemas

Faça pelo menos **3 chamadas por perfil**, repetindo as frases. Separe a primeira
resposta das seguintes: o cache do prompt e o aquecimento podem variar. Isso dá uma
comparação inicial, não um P99 confiável. Compare mediana e pior caso, além da qualidade.

Se houver regressão, volte ao comando A. Para identificar a causa, altere **uma coisa
por vez** no comando B:

- `--no-correlated-turns`: isola a antecipação de turno.
- `--no-parallel-startup`: isola a abertura simultânea de conexões.
- `--tts-buffer-ms 100`: restaura o buffer anterior; compare 50 e só depois 0.
- `--prompt PROMPT_v4.md`: testa o prompt original com os demais ajustes.
- `--vad-stop-ms 250`: teste intermediário; só depois experimente 200.

O log `logs/calls/<CALL_SID>.jsonl` registra `latency_config` e `response_latency`;
as gravações ficam no diretório configurado (normalmente `data/recordings`).
O ganho principal deve aparecer entre `user_transcription_final` e
`user_turn_stopped`, mas a aprovação depende também do áudio ouvido.
`twilio_mark_ack.serialized_to_ack_ms` mede a volta da marca enviada após o primeiro
bloco de áudio; não é a latência completa da resposta. `cleared_or_uncertain` deve
ser excluído de comparações de reprodução. Tempo até PCM/saída local não é tempo
até o celular.

Registro mínimo: `perfil | SID | tempo para saudação | 5 tempos fim-da-fala→voz |
palavras cortadas? | interrupção ok? | voz natural? | observação/frase exata`.
