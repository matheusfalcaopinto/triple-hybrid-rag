# Operador: condução do agente nas chamadas V1 -> V2 -> V3

Este é o guia atual de operação do computador. **O Codex assume a operação; Matheus participa pelo celular**, com as falas de [CELULAR.md](CELULAR.md). Os comandos abaixo são a referência de execução do operador. O participante não precisa abrir terminais nem executar comandos.

**Estado atual após V2, 2026-09-28:** a V2 fechou em 173 s, com status Twilio
`completed` e gravação preservada. V2.1, V2.S, V2.3 e V2.4 estão PASS; V2.2 e
V2.5 estão INCONCLUSIVE. V2.1, V2.3 e V2.4 são overrides explícitos, com os
recibos FAIL originais preservados. Em V2.4, o STT já havia registrado título
e ano incorretos antes da ferramenta; o agente também não pediu confirmação.
A escrita de preferência perdeu “à tarde”,
o cálculo usou 7 × 7, e a única tarefa criada ficou com título/data divergentes.
V2.4 consumiu a falha de retorno incerto, mas V2.2/V2.3 não consumiram suas
falhas e V2.5 não foi armada. O comando `caso` com falha arma a ferramenta mas
não seleciona `current_case`, deixando recibos comuns sob V2.S; usar a linha do
tempo e os recibos de falha para revisão. A r6 consumiu **3/3 tentativas**;
**não reservar V3 nessa rodada**. Veja o
[resultado V2](../../../data/call-validation/preparo-manual-20260928-r6/V2-operation-result.json)
e o [relatório](../../../data/call-validation/preparo-manual-20260928-r6/run/report.md).

**Atualização após V1, 2026-09-28 20:01 UTC:** foram consumidas duas das três
tentativas manuais da r6. A primeira terminou sem webhook de voz nem vínculo do
agente; a segunda foi vinculada, completou 192 s e preservou a gravação. Após
relato e autorização do participante, **V1.1–V1.7 estão PASS**. V1.3 é override
da pronúncia ruim de PIX. V1.4 é override da seleção errada do número na
resposta do LLM: o texto enviado ao TTS usou o telefone real do contato, em vez
do número fictício, após duas solicitações. O runtime forneceu ambos os números
no contexto, o que contribuiu para a ambiguidade; os recibos FAIL anteriores
foram preservados. V1.7 passou porque o participante confirmou ouvir o agente
até desligar. Naquele momento, V2/V3 ainda não tinham sido executados. Veja o
[resultado da operação](../../../data/call-validation/preparo-manual-20260928-r6/V1-operation-result.json)
e o [relatório atual](../../../data/call-validation/preparo-manual-20260928-r6/run/report.md).
As seções abaixo descrevem o preparo **antes** da chamada e o procedimento
operacional; seus números de zero chamadas/22 casos NOT_RUN e seu gatilho de
primeira V1 são históricos. Não repetir a discagem V1 sem nova avaliação.

**Estado histórico do preparo antes da V1:** a rodada registrada é a **r6**,
`run-ea4bf8848aa5483297a212cfb760e529`, em
`data/call-validation/preparo-manual-20260928-r6/run`. O runtime r6 está ativo na
porta 5050 e usa o ngrok existente
`https://5753-177-66-234-32.ngrok-free.app`; o `.env` principal não foi alterado.
Foram refeitas as validações offline autorizadas: 96 testes offline PASS, TCP/TLS
3/3 PASS e HTTPX retornando 401 não autenticado em 3/3 tentativas, o que prova
alcance HTTP até a OpenAI sem expor credencial. O ensaio real de provedores da r6
foi executado uma vez e aprovou: A4.0-A4.7 8/8 PASS, integridade sem drift,
17/17 cenários de provedores PASS, incluindo `wait_resume`, DTMF, commit incerto,
reconciliação e nova sessão. Foram 35 requisições LLM reais; os 22 casos de
telefone continuam NOT_RUN, com zero reservas e zero chamadas. **Não repetir o
ensaio para buscar novo PASS.** O dry-run final de V1 também passou: runtime
público, conta Twilio ativa, número próprio com voz, perfil e gates PASS, sem
reserva e sem chamada. A evidência está em
[V1-readiness.json](../../../data/call-validation/preparo-manual-20260928-r6/V1-readiness.json).
O próximo comando humano **“executar V1”** será o gatilho futuro para revalidar o
estado e conduzir a primeira chamada real.

## Acordo de condução

- Aguardar Matheus dizer **“executar V1”** neste chat. Até esse sinal, manter apenas o preparo local; não criar reserva nem chamada.
- Ao receber o sinal, o Codex confere novamente túnel, perfil, porta, resultado do ensaio real aprovado e estado da rodada. Só iniciar telefonia com A4.0-A4.7 PASS, integridade aprovada, `READY_FOR_CALLS=True` e telefonia pública ainda aprovada.
- O Codex anuncia aqui a chamada e o caso liberado. O participante segue apenas esse trecho do cartão. As deixas para corrigir, retomar ou desligar aparecem **neste chat**, fora do áudio da chamada.
- O Codex seleciona cada caso e arma a falha correspondente antes de liberar a fala. Nas janelas curtas de V2.2/V2.5, a deixa depende de um recibo recente `fault_consumed`; se a janela expirar, registrar INCONCLUSIVE, sem fingir que o cenário ocorreu.
- Depois de cada ligação, Matheus relata sua percepção aqui. O Codex confirma o fechamento, reúne gravação/eventos/recibos e registra os resultados sustentados pela evidência. `completed` do provedor não significa PASS.
- V1 e V2: o sistema liga para o celular. V3: o Codex reserva a janela e avisa quando Matheus pode ligar para o número Twilio já combinado. Não antecipar essa ligação.
- Não rediscagem automática, quarta tentativa, troca de modelo ou reexecução do ensaio para obter aprovação. Se um gate falhar, informar a causa antes de qualquer chamada.

Ordem dos 22 casos: **V1.1 -> V1.2 -> V1.3 -> V1.4 -> V1.5 -> V1.6 -> V1.7 -> V2.1 -> V2.S -> V2.2 -> V2.3 -> V2.4 -> V2.5 -> V3.1 -> V3.R -> V3.2 -> V3.3 -> V3.W -> V3.D -> V3.4 -> V3.5 -> V3.6**.

## 0. Estado da rodada r6

O bloqueio inicial `profile_signature_changed` foi resolvido preparando uma nova
rodada depois de estabilizar o domínio público. A rodada r6 não herda gates,
reservas ou chamadas das rodadas anteriores. Ela preserva o perfil GPT-6 Luna,
Cartesia `sonic-3` / `ink-whisper`, voz selecionada, PROMPT_v4 integral e
baseline.

O ngrok atual foi conferido pela API local como domínio HTTPS correspondente ao
overlay e destino `http://127.0.0.1:5050`. O runtime r6 está ativo em
`127.0.0.1:5050`. Essa conferência não certifica a configuração inbound do número
Twilio; antes da V3, verificar explicitamente o webhook inbound do número.

As mensagens `Tool ... is disabled by policy` são avisos do catálogo de ferramentas; **não são a causa desse traceback**. Não habilite WhatsApp ou outras ferramentas para tentar resolver o erro.

Rodada atual:

```text
data/call-validation/preparo-manual-20260928-r6/run
```

Estado depois do ensaio real e do dry-run final: A4.0-A4.7 PASS, integridade sem
drift, `READY_FOR_CALLS=True`, telefonia pública V1 PASS, 22 casos NOT_RUN, zero
reservas e zero chamadas manuais. Não criar uma segunda execução de ensaio para a
mesma rodada.

**Servidor e discagem têm condições diferentes:** `run_local` exige integridade do perfil; `make_call` e `reserve` exigem também A4.0-A4.7 PASS. Subir o servidor não aprova os testes.

**Ordem obrigatória agora: manter túnel/runtime r6 -> confirmar gates,
integridade e telefonia pública -> V1 somente após novo sinal.**
Mantenha o ngrok atual aberto; reiniciá-lo pode gerar outro domínio e invalidar
o preparo. Se o túnel mudar novamente, ou houver mudança de modelo, voz, prompt,
fontes ou perfil, preparar outra rodada depois de estabilizar a configuração,
preservando o histórico. `preflight` não reescreve o baseline nem resolve drift.
Não editar `profile.json`, `manifest.json` ou SQLite para remover bloqueio.

## 1. Organize os terminais

Se o ngrok já estiver ativo e corresponder ao perfil, mantenha-o aberto. Caso esteja parado, estabilize o túnel e confira o domínio antes de usar a rodada. O operador organiza três sessões de terminal:

| Terminal | Responsabilidade | Deve permanecer aberto? |
| --- | --- | --- |
| A - servidor | Executar ou acompanhar `run_local` em primeiro plano | Sim, durante toda a rodada |
| B - operação | Gates, discagem/reserva, seleção de casos e resultados | Sim |
| C - observação | Ler recibos locais em tempo real | Sim, durante as chamadas |

Em **cada um desses três terminais**, execute:

```bash
cd /mnt/nvme1tb/repos/voice-agent-v5
source data/call-validation/preparo-manual-20260928-r6/operator-session.sh
```

Esse arquivo apenas define `PREP`, `RUN`, `SUITE_ENV` e os atalhos abaixo. Não inicia servidor, provedor, reserva ou ligação. Ele substitui variáveis antigas do seu terminal. Não execute `source` novamente no meio de uma chamada: isso limpa a seleção `CALL_SID`.

| Atalho | O que faz |
| --- | --- |
| `suite ...` | CLI oficial com o overlay correto |
| `estado` | Atualiza o relatório local e mostra gates, integridade e términos |
| `carregar_contato` | Lê o contato privado para uma variável, sem exibi-lo |
| `selecionar_chamada V1` | Obtém o SID de um vínculo real e único daquele grupo |
| `caso V1.1` | Seleciona o caso; nos quatro casos de falha, arma o estágio correto |
| `monitorar` | Acompanha metadados dos recibos; não aprova casos nem faz requests |

## 2. Terminal B: confira o estado local

```bash
estado
```

Neste momento, o resultado esperado é:

```text
READY_FOR_CALLS: True
Integridade: True | Drift: []
A4.0=PASS; A4.1 até A4.7=PASS
Reservas manuais: 0 | Chamadas manuais vinculadas: 0
```

Na r6 aprovada, `estado` deve manter `READY_FOR_CALLS: True`, integridade
`True`, drift vazio e A4.0-A4.7 PASS. `False` em integridade é um bloqueio: não
continuar com esta rodada. O relatório detalhado fica em `$RUN/report.json` e
`$RUN/report.md`.

## 3. Terminal A: suba o agente

Confira a porta:

```bash
ss -ltnp '( sport = :5050 )'
```

Se houver outro servidor, identifique-o antes de prosseguir; não inicie uma segunda instância nem mate processos sem verificar. Com a porta livre e integridade aprovada:

```bash
bash data/call-validation/preparo-manual-20260928-r6/start-agent.sh
```

O launcher carrega explicitamente a sessão r6 e executa `run_local.py` com seu `suite.env` e `run/`, sem depender de `$RUN` ou `$SUITE_ENV` antigos no terminal. Ele inicia somente o servidor; não executa ensaio nem disca. Se o runtime r6 já estiver ativo e íntegro, acompanhar o processo existente em vez de iniciar outra instância.

Espere a confirmação do Uvicorn de que a aplicação iniciou. Deixe esse terminal aberto. Não usar `--reload`, `--demo-env`, `--prompt`, perfil optimized ou `mvp-core` nesta rodada. Se aparecer outro traceback, não passar à discagem.

O perfil continua GPT-6 Luna, Cartesia sonic-3/ink-whisper, voz selecionada, PROMPT_v4 integral e baseline. As rotas Twilio estão habilitadas no overlay, com validação de assinatura.

## 4. Terminal B: ensaio real antes das chamadas

O ensaio real de provedores da r6 já foi executado uma vez nesta preparação. Ele
enviou requisições reais a STT/LLM/TTS, mas não ligou para o celular. Resultado:
17/17 cenários PASS, A4.0-A4.7 PASS, integridade sem drift e
`READY_FOR_CALLS=True`. **Não execute o ensaio novamente nesta rodada.** Para
confirmar o estado persistido:

```bash
estado
```

Só seguir para telefonia quando aparecerem **A4.0-A4.7 PASS, integridade True e READY_FOR_CALLS True**. O código de saída zero de `rehearse` sozinho não prova aprovação. Se houver FAIL/INCONCLUSIVE/BLOCKED em consulta futura, examine `rehearsal/result.json` e os resultados por camada; não repetir o ensaio ou apagar seu orçamento para buscar PASS.

Não executar `rehearse` sem `--providers` nesta rodada: isso também consome o
ensaio único. A validação offline já foi feita fora da discagem e não substitui
os gates reais.

Antes das chamadas, leia `$RUN/participant-card.md`: ele traz as janelas efetivamente medidas. O cartão do celular contém planos de 5/8/20 segundos; os recibos da rodada determinam se esses tempos servem.

## 5. Terminal B: confira a telefonia sem discar

O dry-run final de V1 já foi executado e passou, sem reserva e sem chamada. Ele
conferiu runtime público, Twilio, perfil e gates. A evidência fica em:

```text
data/call-validation/preparo-manual-20260928-r6/V1-readiness.json
```

Antes da chamada real, o operador pode repetir somente a conferência leve de
estado e conectividade pública, sem ensaio de provedores. O comando de referência
para dry-run, quando necessário antes de discar, é:

```bash
carregar_contato
.venv/bin/python scripts/make_call.py "$PARTICIPANT_PHONE" --suite-env "$SUITE_ENV" --suite-run "$RUN" --suite-call V1 --dry-run
```

O dry-run consulta o runtime público e Twilio, confere perfil e gates; não reserva nem cria chamada. Se falhar, corrigir a causa antes de discar. Não usar `--skip-preflight` para contornar um problema real.

Conferir também a configuração inbound do número Twilio: POST para `https://<domínio-atual>/incoming-call`; callback de status `/call-status`. Outbound usa `/outbound-call`; mídia usa `wss://<domínio-atual>/media-stream`. O dry-run não certifica sozinho a configuração inbound. `setup_ngrok.py` é um comando de configuração que pode alterar `.env` e webhook Twilio; não é diagnóstico de leitura e não deve ser repetido após preparar a rodada sem avaliar o efeito.

Combine um sinal visual com a pessoa do celular para “começar”, “corrigir”, “voltar” e “desligar”. Não dê a deixa falando dentro da ligação: isso contaminaria a entrada do agente.

## 6. Terminal C: observe antes de discar

```bash
monitorar
```

Ele acompanha somente recibos das chamadas manuais V1/V2/V3 a partir desse instante, consultando SQLite em modo somente leitura. Mostra horário, idade do evento (`age_s`), caso, ferramenta, estágio, modo e eventos de continuação. Não exibe transcrições, telefone ou credenciais. `Ctrl+C` neste terminal encerra apenas o monitor. `monitorar --once` consulta o histórico local sem permanecer aberto; eventos antigos não servem de deixa.

| Recibo/evento | Como usar |
| --- | --- |
| `current_case_selected` | Confirma qual caso está ativo |
| `fault_consumed` | A invocação correta consumiu a falha armada; conferir caso, ferramenta, estágio e idade |
| `tool_delivery` | Confere modo normal/silencioso, estado da operação e entrega ao contexto |
| `continuation` / `generation_requested` | Mostra se houve continuação após resultado, correção ou entrada |
| `barrier_released` | Confirma liberação **depois** da correção/desconexão; não esperar por ele para dar a deixa que o provoca |
| `wait` | Armação e retomada/expiração da espera |
| `call_closed`, `provider_status`, `recording` | Evidências de encerramento e gravação; conferir também `estado` |

Recibo técnico sozinho não aprova pronúncia, conteúdo, efeito ou percepção humana. A avaliação exige áudio e evidência do caso.

## 7. Terminal B: conduza V1

**O próximo comando faz uma ligação real e consome a primeira tentativa.**

```bash
.venv/bin/python scripts/make_call.py "$PARTICIPANT_PHONE" --suite-env "$SUITE_ENV" --suite-run "$RUN" --suite-call V1
```

Quando a pessoa atender e o webhook assinado vincular a sessão:

```bash
selecionar_chamada V1
```

Se ainda não houver vínculo, o atalho recusa. Aguarde o callback e consulte `estado`; **não rediscagem**. O SID retornado pelo POST outbound ainda não basta para armar: deve existir em `call_bindings`.

Execute **uma linha da tabela por vez**, imediatamente antes do estímulo correspondente no cartão. Aguarde a reação e a evidência antes da próxima linha.

| Comando | Sua ação do lado do agente |
| --- | --- |
| `caso V1.1` | Observar áudio bidirecional e tratamento neutro. A saudação pode preceder a seleção; preservar esses eventos iniciais. |
| `caso V1.2` | Acompanhar leitura do bloco A: valores, sinal, unidades. |
| `caso V1.3` | Acompanhar bloco B, inclusive os dígitos fictícios de CPF/CNPJ. |
| `caso V1.4` | Acompanhar bloco C: zeros, letras e símbolos. |
| `caso V1.5` | Coordenar interrupção durante TTS; confirmar corte e mudança de assunto, sem retorno da fala antiga. |
| `caso V1.6` | Observar o comportamento após “aham”; este baseline não presume o guard experimental ativado. |
| `caso V1.7` | Sinalizar desligamento enquanto ainda há fala; verificar limpeza e término. |

Alvo 150 s; teto 195 s. Reservar os últimos 20 s para V1.7. Depois, seguir a seção 10 antes da V2.

## 8. Terminal B: conduza V2

Somente após V1 fechada localmente e com status terminal do provedor, faça a segunda chamada real:

```bash
.venv/bin/python scripts/make_call.py "$PARTICIPANT_PHONE" --suite-env "$SUITE_ENV" --suite-run "$RUN" --suite-call V2
```

Depois do atendimento e vínculo:

```bash
selecionar_chamada V2
```

| Comando | Sua ação do lado do agente |
| --- | --- |
| `caso V2.1` | Acompanhar leitura, uma escrita de preferência e repetição sem duplicar escrita. |
| `caso V2.S` | Conferir `silent_on_success`, conclusão da escrita e ausência de continuação motivada pelo retorno. Dar a deixa para perguntar o hobby após a janela medida, antes do idle. Reconhecimento anterior à conclusão é permitido. |
| `caso V2.2` | Arma automaticamente atraso em `get_customer_facts`. Após `fault_consumed` no estágio `delay_until_input_context_updated`, dar a deixa imediata para a correção. Depois verificar `barrier_released`/nova revisão de contexto e resposta alterada. |
| `caso V2.3` | Arma `get_pending_tasks` / `fail_before_effect`. Confirmar falha consumida, reação honesta e recuperação com cálculo 7 × 8. |
| `caso V2.4` | Arma `create_task` / `commit_then_exception`. Conferir uma tarefa persistida, retorno incerto e reconciliação antes de afirmar sucesso. Não pedir repetição da criação. |
| `caso V2.5` | Arma `get_pending_tasks` / `delay_until_disconnect`. Após `fault_consumed`, dar a deixa imediata para desligar enquanto a consulta está pendente. Depois verificar liberação por desconexão e ausência de fala tardia. |

Os quatro comandos de falha já incluem ferramenta, estágio e TTL de 60 s. Não acrescentar outra armação nem executar todos no início da ligação. Em V2.2/V2.5, a barreira dura no máximo oito segundos: observar um evento atrasado, depois da liberação ou timeout, não comprova o cenário. Marcar INCONCLUSIVE se o estímulo não atingir a condição.

Dados esperados: preferência “contato à tarde”; hobby “jardinagem”; tarefa **Retorno teste 28 setembro rodada A**, vencimento `2027-05-01T15:00:00-03:00`. Só dados isolados da suíte. Não orientar o agente a confirmar sucesso sem leitura.

Alvo 180 s; teto 240 s. Reservar os últimos 30 s para V2.5. Não começar a escrita incerta sem tempo para sua reação completa. Seguir a seção 10 antes da V3.

## 9. Terminal B: conduza V3 inbound

Confirmar os resultados da V2 e que o participante está pronto para ligar. **O próximo comando consome a terceira tentativa, mas não disca:**

```bash
suite reserve --run-dir "$RUN" --call V3 --direction inbound --phone "$PARTICIPANT_PHONE"
```

Agora sinalize para o participante ligar, do mesmo telefone controlado, para o número Twilio combinado privadamente. A reserva vale 120 s. Não reservar antes de ele estar pronto. Não criar reserva outbound extra para V1/V2: `make_call` já faz isso.

Depois do vínculo inbound:

```bash
selecionar_chamada V3
```

| Comando | Sua ação do lado do agente |
| --- | --- |
| `caso V3.1` | Confirmar direção inbound, mesmo contato e nova sessão. |
| `caso V3.R` | Verificar recuperação da V2 por leitura, sem recriar tarefa; ninguém deve soprar valores esperados. |
| `caso V3.2` | Confirmar correção final “sexta às quinze” no exercício, sem alterar preferência persistida. |
| `caso V3.3` | Confirmar uso da calculadora, resultado 100 e continuação da conversa. |
| `caso V3.W` | Conferir `wait_for_user`, suspensão do idle e retorno por voz antes do prazo. Usar os tempos medidos; a confirmação falada não reinicia a espera. |
| `caso V3.D` | Conferir entrada `007#`, contexto LLM e uma resposta audível preservando zeros e terminador. Eco direto do coletor não aprova. |
| `caso V3.4` | Observar primeiro aviso comum e retomada imediata. Não esperar o segundo aviso. |
| `caso V3.5` | Observar esclarecimento da fala incompleta sem inventar agendamento. |
| `caso V3.6` | Confirmar leitura final, despedida completa, `end_call`, limpeza local e término físico. |

Alvo 180 s; teto 225 s. Reservar os últimos 25 s para V3.6. A rodada inteira permite três tentativas e 660 s conectados. Falha de atendimento, reserva expirada ou POST incerto não autorizam rediscagem automática.

## 10. Terminal B: feche e avalie cada chamada

Primeiro:

```bash
estado
```

Para a chamada selecionada, exigir `fechada_local=True` e status terminal do provedor. `completed` indica término, não aprovação dos casos. Se o callback terminal não chegou, esta consulta futura faz uma leitura real na Twilio:

```bash
suite status --run-dir "$RUN" --provider-status > "$PREP/provider-status-latest.json"
estado
```

Não iniciar a próxima chamada enquanto a anterior estiver ativa ou com término incerto.

Para criar uma cópia estável da evidência local após o fechamento:

```bash
suite report --run-dir "$RUN"
.venv/bin/python - "$RUN" "$CALL_SID" <<'PY'
import json, sys
from pathlib import Path
run, sid = Path(sys.argv[1]), sys.argv[2]
report = json.loads((run / 'report.json').read_text())
bound = [b for b in report['call_bindings'] if b['call_sid'] == sid]
if len(bound) != 1 or bound[0]['closed_at'] is None:
    raise SystemExit('A chamada precisa estar vinculada e fechada.')
if not sid.isalnum():
    raise SystemExit('SID invalido para nome de arquivo.')
destination = run / 'evidence'
destination.mkdir(mode=0o700, exist_ok=True)
path = destination / f'{sid}-report.json'
with path.open('x') as output:
    json.dump(report, output, ensure_ascii=False, indent=2)
path.chmod(0o600)
print('Snapshot:', path.relative_to(run))
print('Eventos:', f'calls/{sid}.jsonl')
for receipt in report['receipts']:
    if receipt.get('call_sid') == sid and receipt.get('kind') == 'recording':
        print('Gravacao:', receipt.get('payload', {}).get('path'))
PY
```

O comando não sobrescreve um snapshot existente. Espere também gravação/pós-chamada finalizados; selecione artefatos que não vão mais mudar. Para V2.4/V3.R, conferir os recibos de efeito e de leitura independente. Se precisar de uma evidência posterior, criar outro snapshot identificado, preservando o primeiro.

Ouça o áudio e anote observações com instante/caso. Copie o modelo para uma avaliação de cada caso:

```bash
cp -n "$PREP/review-template.json" "$PREP/reviews/V1.1.json"
```

Edite essa cópia no editor. Exemplo de estrutura a preencher **com o que foi observado**, nunca colar PASS sem avaliação:

```json
{
  "case_id": "V1.1",
  "status": "INCONCLUSIVE",
  "call_sid": "PREENCHER_SID_REAL",
  "participant_observed": false,
  "operator_notes": "PREENCHER observacao, instante e criterio avaliado.",
  "artifact_paths": []
}
```

`artifact_paths` recebe os caminhos reais relativos a `$RUN`, por exemplo o snapshot `evidence/<SID>-report.json`, os eventos e o WAV indicado no recibo. PASS exige observação humana verdadeira e arquivos não vazios dentro da rodada; o importador calcula os hashes. Para pronúncia/percepção, JSON sozinho é insuficiente: incluir áudio revisado.

Depois de revisar o arquivo:

```bash
.venv/bin/python scripts/record_manual_call_case.py --suite-env "$SUITE_ENV" --run-dir "$RUN" --receipt "$PREP/reviews/V1.1.json"
estado
```

Repetir o preenchimento/importação para cada caso efetivamente executado, alterando ID, SID, notas e arquivos. O importador exige vínculo manual fechado e não aprova gates. Aceita PASS, FAIL, INCONCLUSIVE e BLOCKED; não executado permanece NOT_RUN sem importar um recibo. Falha observada é FAIL; condição não alcançada ou evidência insuficiente é INCONCLUSIVE. Não alterar fontes/configuração durante a avaliação, porque isso invalida o perfil.

## 11. Encerramento da operação

Depois da V3 fechada e dos resultados registrados, gerar `estado` final. Aprovação completa exige oito gates e 22 casos PASS. Limite atingido ou caso faltante permanece visível; não há quarta chamada automática.

No Terminal C, `Ctrl+C` encerra o monitor. No Terminal A, **somente após todas as chamadas terminarem**, `Ctrl+C` encerra o servidor. Não é necessário parar o ngrok se estiver em uso por outro trabalho. No Terminal B:

```bash
unset PARTICIPANT_PHONE CALL_SID
```

Registro histórico do preparo: a atualização anterior da documentação não
iniciou ligação, reserva, ensaio adicional ou chamada de rede. Antes da V1, a
r6 estava `READY_FOR_V1`, com dry-run final PASS e zero reservas/chamadas manuais.
A operação posterior e seus resultados constam no início deste guia. Histórico:
r4 expôs uma corrida de idle
corrigida e validada offline; r5 passou 12 cenários de provedores e bloqueou em
`ConnectTimeout` TCP para `api.openai.com:443` após 5 s; a causa foi tratada
como transitória/não determinada, sem troca de modelo, timeout ou código de
runtime.
