# Preparação das chamadas manuais - 28/09/2026

**Estado atual: READY_FOR_V1 na rodada r6.** A rodada atual é
`run-ea4bf8848aa5483297a212cfb760e529`, em
`data/call-validation/preparo-manual-20260928-r6/run`, usando o domínio público
`https://5753-177-66-234-32.ngrok-free.app`. O runtime r6 está ativo, o túnel
está ativo, o `.env` principal não foi alterado e não há reservas nem chamadas
manuais criadas.

O preparo atual passou em 96 testes offline, TCP/TLS 3/3, HTTPX 401 não
autenticado 3/3, ensaio real de provedores 17/17 PASS, A4.0-A4.7 8/8 PASS,
integridade sem drift e dry-run V1 PASS contra runtime público e Twilio. O
dry-run não criou reserva nem chamada. A evidência atual fica em
[V1-readiness.json](../../../data/call-validation/preparo-manual-20260928-r6/V1-readiness.json).

O Codex assume a operação após Matheus dizer **“executar V1”**. Matheus usa
[CELULAR.md](CELULAR.md) como roteiro humano; o operador usa
[OPERATOR.md](OPERATOR.md). O `participant-card.md` da rodada r6 contém tempos
medidos, mas o cartão humano canônico deste diretório continua sendo
`CELULAR.md`.

Esta é a suíte v4, com três chamadas V1 -> V2 -> V3 e 22 casos, no runtime
Pipecat de compatibilidade. Não constitui validação do produto Hermes/OpenCall.

- [Roteiro para usar no celular](CELULAR.md): todas as falas, ordem, teclado,
  pausas e formas de encerramento.
- [Roteiro do operador](OPERATOR.md): perfil, gates, comandos futuros, falhas
  controladas, coleta e avaliação.
- [Pacote privado da rodada r6](../../../data/call-validation/preparo-manual-20260928-r6/):
  overlay sem segredos, rodada preparada, formulários, ensaio real e evidência de
  prontidão.
- [Relatório atual da rodada r6](../../../data/call-validation/preparo-manual-20260928-r6/run/report.md).
- [Prontidão V1](../../../data/call-validation/preparo-manual-20260928-r6/V1-readiness.json).

## Perfil preservado

GPT-6 Luna, Cartesia `sonic-3` / `ink-whisper`, português, voz já escolhida,
`PROMPT_v4.md` integral e perfil `baseline`. O arquivo `suite.env` ativa as rotas
Twilio somente no processo da suíte e direciona gravações/eventos para a rodada
privada. O `.env` principal não foi alterado.

O modelo esperado agora é fixado ao preparar a rodada e conferido nos ensaios.
Foram removidos os overrides de DeepSeek que contradiziam a seleção atual.
O loader da suíte foi separado do loader da demo. Início do servidor e discagem
usam o mesmo overlay; combinações incompatíveis e fallback de prompt são
recusados. O diagnóstico de discagem verifica prontidão antes de retornar sucesso.

A ficha do bloco B foi corrigida para incluir os dígitos fictícios de CPF/CNPJ
que o cartão pede. Foi acrescentado um registrador de avaliação dos casos, com
vínculo a chamada manual encerrada e hashes da evidência. O encerramento normal
do runtime foi reproduzido no teste desse registrador.

## Evidência atual

| Verificação | Resultado |
| --- | --- |
| Testes offline autorizados da rodada r6 | 96 PASS |
| TCP/TLS para OpenAI | 3/3 PASS |
| HTTPX para OpenAI | 3/3 com 401 não autenticado, comprovando alcance HTTP sem expor credencial |
| Ensaio real de provedores | 17/17 PASS |
| Gates A4.0-A4.7 | 8/8 PASS |
| Integridade de artefatos | PASS; drift vazio |
| Dry-run V1 runtime público + Twilio + perfil/gates | PASS; sem reserva e sem chamada |
| Casos humanos de telefone | 22 NOT_RUN |
| Reservas/chamadas manuais | 0 / 0 |

O ensaio real usou 35 requisições LLM reais, reservou 40 de 60 no orçamento e
terminou em 186,158 s de um limite de 600 s. Ele cobriu `wait_resume`, DTMF,
commit incerto, reconciliação e nova sessão. Não repetir o ensaio para buscar
novo PASS.

Tempos medidos na rodada r6: V2.S 5,001 s; correção V2.2 em 1,0 s dentro do
limite de 8 s; V3.W com confirmação em 0,581 s, silêncio de 12,001 s e margem de
7,418 s. Use esses tempos como referência operacional junto com
[CELULAR.md](CELULAR.md).

## Evidência histórica

Os 261 + 14 testes do ensaio se sobrepõem à bateria de regressão; não somá-los
como cobertura adicional. O ensaio composto usa orçamento simulado e não é
inferência real. Foi executado em `offline-validation/`, protegido contra conexões
externas. A rodada `run/` destinada às chamadas mantém seu ensaio único disponível.

Evidência reproduzível: [JUnit](../../../.omx/logs/manual-calls-preparation-20260928/complete/junit.xml),
[saída do pytest](../../../.omx/logs/manual-calls-preparation-20260928/complete/pytest.log),
[fontes e versões](../../../.omx/logs/manual-calls-preparation-20260928/complete/manifest.json),
[Ruff](../../../.omx/logs/manual-calls-preparation-20260928/ruff.log),
[Mypy](../../../.omx/logs/manual-calls-preparation-20260928/mypy.log).
A checagem de tipos segue imports silenciosamente; não aprova a tipagem do
repositório inteiro. O escopo não inclui backend/frontend/infraestrutura.

Histórico recente: a r4 expôs uma corrida em que áudio de idle foi confundido com
a resposta ao próximo turno; a correção passou em 38 testes offline, Ruff, Mypy e
revisão independente. A r5 passou 12 cenários reais de provedores, mas bloqueou
em `ConnectTimeout` TCP para `api.openai.com:443` após 5 s no cenário de espera.
Zero reservas e zero chamadas foram criadas nessas rodadas.

## O que falta na sessão das chamadas

Os 22 casos humanos permanecem NOT_RUN. Nenhuma tentativa foi reservada e
nenhuma chamada foi feita. A próxima ação é aguardar Matheus dizer
**“executar V1”**. Nesse momento, o operador revalida estado, perfil, gates e
runtime público sem repetir o ensaio real; se tudo continuar aprovado, inicia a
primeira chamada real V1.

Antes da V3, ainda é preciso verificar explicitamente o webhook inbound do número
Twilio. O dry-run V1 certificou outbound/runtime público/Twilio para V1, mas não
certifica inbound. Uma mudança de código, perfil, voz, domínio ou configuração
exige nova preparação; não editar o snapshot para herdar aprovação.

| Chamada | O que você fará | Alvo / teto |
| --- | --- | --- |
| V1 | Atender, pedir leituras, interromper e desligar durante fala | 2min30s / 3min15s |
| V2 | Atender, testar preferências/tarefa e desligar durante consulta | 3min / 4min |
| V3 | Ligar, recuperar o estado, testar espera/teclado e pedir encerramento | 3min / 3min45s |

Limites: três tentativas; alvo total de 8min30s e teto de 11min conectados.
Reservar aproximadamente 15 minutos com o celular depois dos gates. Tempos
planejados não são resultados medidos. O [cartão](CELULAR.md) contém as falas completas.

## Arquivos e métodos ajustados

| Arquivos | Ajuste nesta preparação |
| --- | --- |
| `src/voice_agent/call_validation/runner.py` | Expectativa de modelo por rodada, integridade antes de ensaio com provedores e cobertura de perfil/fontes |
| `src/voice_agent/call_validation/rehearsal.py`, `rehearsal_pipeline.py` | Propagação do modelo/endpoint selecionados, sem override DeepSeek; preservação da proteção offline nos filhos |
| `src/voice_agent/call_validation/store.py` | Dígitos fictícios dos documentos na ficha de pronúncia |
| `scripts/manual_call_config.py` | Loader próprio da suíte, sem as restrições específicas da demo |
| `scripts/call_validation_suite.py` | Overlay da suíte e modelo esperado fixado na criação |
| `scripts/run_local.py`, `scripts/make_call.py` | Mesmo perfil explícito, recusa de combinações inválidas/fallback e prontidão antes do sucesso do dry-run |
| `scripts/record_manual_call_case.py` | Novo registro de avaliação humana com vínculo e hashes |
| `tests/test_call_validation_profile.py`, `test_call_validation_rehearsal.py`, `test_call_validation_cli.py`, `test_call_suite_store.py` | Regressões e adaptação dos métodos existentes |
| `tests/test_manual_suite_environment.py`, `test_manual_call_case_review.py` | Novos testes dos dois fluxos de preparação/avaliação |
| `docs/testing/call-suite-v4-implementation.md` e este diretório | Comandos atualizados, cartão, operação e resultado do preparo |

Simplificações: retirada do pin global de DeepSeek dos subprocessos e retirada
do reaproveitamento do loader da demo para a suíte. Nenhuma dependência nova,
commit ou alteração em backend/frontend/OpenCall foi necessária. O checkout já
continha mudanças e arquivos não rastreados; a evidência identifica o conteúdo
local, não uma versão publicada.
