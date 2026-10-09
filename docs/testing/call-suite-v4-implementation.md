# Execução da suíte v4 no pipeline Pipecat

Implementação de G01–G09 solicitada em 23/09/2026. Requisitos e estímulos:
[suíte v4](manual-call-suite-v4.md). Manifesto versionado:
[agent-validation-suite-v4.yaml](agent-validation-suite-v4.yaml).

Existem três marcos distintos: implementação local, gates autônomos aprovados e
22 casos telefônicos aprovados. O comando `report` preserva essa distinção. Uma
rodada só fica `READY_FOR_CALLS` com A4.0–A4.7 aprovados, perfil atual e artefatos
presentes. A aprovação autônoma não aprova nenhum caso V1/V2/V3.

## Perfil e preparação

Os comandos são executados a partir da raiz do repositório usando `.venv/bin/python`.
O launcher aceita `--suite-run`; não usar `--demo-env` nem `--check-config` da demo.
`PROMPT_v4.md` é carregado integralmente; o cadastro sintético é anexado como dados,
sem instruções sobre falhas futuras ou respostas esperadas.

O modelo esperado fica fixado na criação da rodada. A preparação atual de
28/09/2026 usa GPT-6 Luna, sem substituir o modelo ou endpoint por DeepSeek.
Consultar o [pacote validado](manual-calls-2026-09-28/README.md), o
[roteiro do operador](manual-calls-2026-09-28/OPERADOR.md) e o
[cartão do celular](manual-calls-2026-09-28/CELULAR.md).

Usar o mesmo overlay não secreto em todos os comandos. O loader da suíte é
separado do loader da demo; carrega as credenciais existentes sem copiá-las para
esse arquivo e aplica as seleções do perfil. `--expected-llm-model` pode fixar
explicitamente o modelo; quando omitido pela CLI, ela captura uma vez o modelo
efetivo na preparação. Preflight e ensaio verificam essa expectativa persistida.

```bash
SUITE_ENV=data/call-validation/preparo-manual-20260928/suite.env
# Exemplo para uma NOVA rodada; não repetir prepare no diretório já preparado.
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" prepare \
  --run-dir data/call-validation/rodada-v4 --phone "$PARTICIPANT_PHONE" \
  --expected-llm-model gpt-6-luna
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" preflight \
  --run-dir data/call-validation/rodada-v4
# Execução futura autorizada: envia requisições reais aos provedores.
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" rehearse \
  --run-dir data/call-validation/rodada-v4 --providers
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" report \
  --run-dir data/call-validation/rodada-v4
```

Antes de criar outra rodada, ajustar os caminhos de gravação/log no seu próprio
overlay para o novo diretório. `LEGACY_TWILIO_RUNTIME_ENABLED=true` pertence ao
overlay desta suíte; não requer alteração no `.env` principal. Assinaturas,
gravacão, domínio e voz precisam estar definidos antes da captura do perfil.

`PARTICIPANT_PHONE` deve ser o telefone consentido para a rodada, em E.164. Um
telefone sintético pode ser usado no ensaio sem telefonia, mas não serve para
vincular posteriormente a chamada de uma pessoa. O diretório precisa ser novo.
O SQLite privado contém a identidade necessária à vinculação; os artefatos
destinados à revisão ocultam o telefone e credenciais.

Sem `--providers`, o ensaio mantém a camada de provedores como `NOT_RUN`.
O orçamento é de 60 solicitações LLM e dez minutos, persistido antes de cada
tentativa. Não há repetição da mesma rodada para procurar aprovação. Falhas e
casos que não foram alcançados permanecem visíveis. Alterar fontes ou perfil
depois da captura invalida a prontidão; uma correção deve ter evidência nova,
sem apagar o resultado anterior.

## Chamadas coordenadas

Após os oito gates, preparar o cartão gerado na rodada e iniciar:

```bash
.venv/bin/python scripts/run_local.py --suite-env "$SUITE_ENV" --suite-run data/call-validation/rodada-v4
.venv/bin/python scripts/make_call.py "$PARTICIPANT_PHONE" \
  --suite-env "$SUITE_ENV" --suite-run data/call-validation/rodada-v4 --suite-call V1
```

Depois de confirmar o término da V1 e coletar os resultados, o mesmo comando com
`--suite-call V2` prepara a segunda tentativa. Para V3, reservar antes de o
participante ligar:

```bash
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" reserve \
  --run-dir data/call-validation/rodada-v4 --call V3 \
  --direction inbound --phone "$PARTICIPANT_PHONE"
```

A reserva dura 120 segundos e já consome uma tentativa, mesmo se expirar ou se a
resposta à discagem for incerta. Não rediscá-la automaticamente. Callback assinado,
identidade e direção precisam corresponder para vincular a chamada. A rota HTTP
genérica de discagem recusa chamadas em modo suíte; usar o launcher com reserva.

Selecionar cada caso assim que começar, com o SID vinculado:

```bash
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" arm \
  --run-dir data/call-validation/rodada-v4 \
  --call-sid "$CALL_SID" --case-id V2.S
```

Nos quatro casos com falha ou barreira, acrescentar o par correspondente:

| Caso | `--tool` | `--stage` | Liberação |
| --- | --- | --- | --- |
| V2.2 | `get_customer_facts` | `delay_until_input_context_updated` | Nova entrada incorporada ao contexto |
| V2.3 | `get_pending_tasks` | `fail_before_effect` | Uma falha, antes do efeito |
| V2.4 | `create_task` | `commit_then_exception` | Uma escrita, seguida de exceção |
| V2.5 | `get_pending_tasks` | `delay_until_disconnect` | Desconexão da chamada vinculada |

Armações expiram em até 60 segundos; somente uma invocação LLM correspondente as
consome. Prefetch, readback e pós-chamada não consomem falhas. As barreiras esperam
até oito segundos, sempre menos que o prazo efetivo da ferramenta. Sem a condição
esperada, o resultado é `INCONCLUSIVE`.

Consultar e gerar os artefatos sem discar:

```bash
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" status \
  --run-dir data/call-validation/rodada-v4 --provider-status
.venv/bin/python scripts/call_validation_suite.py --env-file "$SUITE_ENV" report \
  --run-dir data/call-validation/rodada-v4
```

`--provider-status` consulta apenas chamadas sem confirmação terminal registrada.
Término local e término confirmado pelo provedor são evidências diferentes.

## Contratos de execução

- `CallTestScope` é privado e imutável. Exclui o escopo CRM e vincula rodada,
  cadeia, contato, chamada e autoridade da sessão. O dispatcher síncrono o recusa.
- Ensaio composto, ensaio com provedores e chamadas humanas usam cadeias
  diferentes no mesmo SQLite. A recuperação autônoma compartilha somente a
  cadeia dos provedores. Os fatos e tarefas do preparo não contaminam V1/V2/V3.
- O dispatcher assíncrono mantém validação, autorização, prazo, replay,
  fingerprint e barreira de mutações. Só o destino de dados muda. Uma ferramenta
  sem capacidade controlada não acessa o CRM operacional.
- `response_mode=normal|silent_on_success` integra o fingerprint de
  `add_customer_fact`; sai dos argumentos de negócio. Apenas sucesso final
  inequívoco suprime a continuação motivada pelo retorno. Entrada nova, erro,
  incerteza e lote misto continuam produzindo a resposta apropriada.
- Resultados permanecem no papel `tool`, inclusive o marcador pendente. Leituras
  `get_customer_facts` e `get_pending_tasks` sobrevivem à interrupção; as demais
  ferramentas preservam sua política. Cancelamento assíncrono interno do Pipecat
  fica desabilitado; os prazos pertencem ao dispatcher.
- O coordenador acompanha início e término da geração na saída do LLM, antes
  do TTS. Uma geração que só solicita ferramenta pode não produzir áudio; o
  encerramento retido pelo TTS não pode prender sua continuação. A mesma
  notificação recebida depois pelo agregador não inicia nem encerra outra
  geração. O ensaio offline reproduz essa retenção de frames do Cartesia.
- `wait_for_user` aceita inteiro de 1 a 120. Arma um prazo monotônico e retorna
  imediatamente. Voz, tecla válida ou expiração retomam a interação. Replay e
  confirmação falada não renovam o prazo.
- O teclado entra pelo serializador validado antes do STT. Aceita até 32 dígitos,
  `#` conclui, `*` limpa e cinco segundos entre teclas expiram o buffer. Preserva
  `raw`, `digits` e `terminator`. Não interrompe TTS por padrão; espera a geração
  e a fala anteriores terminarem.
- Idle continua com aviso aos oito segundos e despedida no segundo vencimento.
  `USER_IDLE_TIMEOUT_SECONDS=15` é legado sem efeito nesse processador; não foi
  convertido silenciosamente em um novo timeout.
- V2.4 deixa uma escrita real no SQLite e entrega o envelope canônico de
  incerteza. Leituras reconciliam o efeito; novas mutações continuam bloqueadas,
  inclusive no pós-chamada. V3 ganha contexto e autoridade novos, compartilhando
  apenas dados persistidos.
- Os tetos são 195/240/225 segundos para V1/V2/V3, 660 segundos acumulados e três
  tentativas. O watchdog local também encerra uma etapa normal após vinte
  segundos sem áudio útil, respeitando fala do participante e espera explícita.

## Evidência e fronteira

Cada rodada mantém manifesto, perfil com hashes das fontes, esquemas, políticas,
SQLite, recibos, relatórios e cartão. O ensaio acrescenta JUnit por camada,
transcrições, contexto efetivamente enviado ao LLM, texto TTS, WAV e latências.
Recibos identificam entrada, revisão do contexto, geração, ferramenta, modo,
efeito e decisão de continuação. Não confundir áudio sintético de ensaio com
percepção do participante no celular.

`participant-card.md` é emitido junto de `report.md` e `report.json`. Janelas de
silent B, correção e espera só recebem tempos quando o respectivo cenário com
provedores passou e registrou as medidas. Um recibo de falha não preenche uma
janela como aprovada. Artefato ausente, vazio ou com hash diferente do recibo
invalida a prontidão, assim como uma alteração nas fontes, testes ou perfil.

Os módulos de frontend, backend e OpenCall, extensões X1–X9, migrações de dados e
homologação operacional de ferramentas ficam fora desta implementação. A latência
medida termina na saída local do transporte; a percepção no celular é registrada
separadamente. O [cartão atual](manual-calls-2026-09-28/CELULAR.md) mantém os 22 estímulos
manuais; usar as janelas efetivamente comprovadas no relatório da rodada.

Após cada chamada encerrada, registrar avaliação humana com
`scripts/record_manual_call_case.py --suite-env "$SUITE_ENV" --run-dir ... --receipt ...`.
O recibo deve identificar um dos 22 casos, um vínculo manual fechado e a evidência
revisada. PASS exige observação humana e arquivos não vazios dentro da rodada;
o importador calcula os hashes. Não serve para aprovar gates nem substitui a
avaliação de áudio, contexto, efeito e término. Ver o roteiro do operador para o
formulário e os estados admitidos.
