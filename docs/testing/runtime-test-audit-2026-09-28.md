# Auditoria e revalidação dos testes do runtime — 28/09/2026

**Resultado:** a bateria offline selecionada passou **1.915 testes em 102 arquivos**, sem
falhas, erros ou skips, em 45,29 s. Foram acrescentados 22 casos de regressão. A auditoria
estática concentrou-se nas fixtures que falharam, na identidade da rodada, na integridade
dos artefatos e nos limites de aprovação dos harnesses v4/textual.

Essa evidência permite repetir os testes offline no runtime atual. Não renova aprovações
antigas de provedores ou chamadas e não declara `READY_FOR_CALLS`.

## Ambiente e escopo

- Python 3.13.5; Pipecat 1.7.0; pytest 9.1.1; OpenAI SDK 2.54.0;
  pydantic-settings 2.15.0. Nenhuma dependência foi instalada ou alterada.
- Runtime Pipecat da raiz: turnos, interrupção, STT/TTS, playback/marks, ferramentas,
  isolamento CRM, sessões, segurança, configurações, launchers, perfis de latência,
  contratos experimentais MVP e harnesses v4/textual.
- Backend/control plane, frontend, deploy/release, CI e integração do produto com o
  Hermes/OpenCall ficaram fora desta bateria. Ela não representa toda a suíte do produto.
- Execução com ambiente de credenciais removido, arquivo implícito de Settings desativado,
  Hugging Face offline e bloqueio de conexões Python externas. O teste de handshake STT
  utiliza um listener loopback criado pelo próprio processo; serviços locais preexistentes
  também são bloqueados pelo guard. Isso é uma proteção de processo, não um firewall do SO.

A seleção exata, hashes anteriores e HEAD estão em
[before.json](../../.omx/logs/runtime-tests-audit-20260928/before.json).
O manifesto da execução registra versões e hashes dos testes e fontes do runtime.
Os arquivos afetados já eram não rastreados neste checkout; um `git diff` vazio não
representa ausência de alterações. Não houve commit, reset ou limpeza do trabalho anterior.

## Falhas reproduzidas e correções

| Achado | Correção e evidência |
|---|---|
| 12 testes compostos construíam o SDK OpenAI sem credencial sintética, dependendo do ambiente do desenvolvedor | Fixtures agora fornecem chave inerte e URL `.invalid`; geração continua simulada. Pipeline, recuperação de resposta vazia e watchdog mantêm as mesmas asserções. |
| Um fake CRM não aceitava o argumento atual `continuation_coordinator` | Assinatura atualizada; asserções de escopo e vinculação dos handlers preservadas. |
| Dois testes de sessão demo usavam um payload antigo do parser de mídia | Dados sintéticos incluem o token no formato de `start.customParameters`; continuam verificando encerramento e isolamento de sessões. |
| O launcher deixava `VOICE_AGENT_SUITE_RUN` escapar entre testes | O módulo de testes CLI copia/restaura `os.environ` por teste. Asserções de segurança não foram relaxadas. |
| Fixture MVP dependia de account SID ambiente para construir o serializer | SID inerte explícito. A suíte verifica contratos e bloqueios do MVP, não sua prontidão para chamadas. |
| Opções novas do runtime não alteravam a identidade da rodada | Snapshot inclui 12 opções de STT, latência, áudio, saudação e perfil; o arquivo de preset inclui hash de conteúdo, com caminhos relativos resolvidos pela raiz do repositório. Mudanças invalidam a rodada preparada. |
| `profile.json` e `manifest.json` podiam ser alterados sem invalidar a rodada | Ambos são comparados, como JSON, com o baseline persistido. Ausência, truncamento, JSON inválido e substituição bloqueiam a validação. |
| Concluir o harness textual poderia ser interpretado como aprovação semântica | Testes reforçam os três indicadores de revisão semântica obrigatória no manifesto e na execução. |

Foram demonstradas **20 regressões antes das respectivas correções de produção**: 12 mudanças de
configuração, seis danos/substituições de artefatos e duas alterações de conteúdo do preset
(caminho absoluto e relativo com diretório de trabalho fora do repositório).
Os outros dois casos novos reforçam o bloqueio já existente para arquivos ausentes.

Arquivos alterados nesta tarefa:

- `src/voice_agent/call_validation/runner.py` — assinatura e integridade de evidência.
- `tests/test_call_validation_profile.py` — 22 casos novos.
- `tests/test_call_controls_composed.py`, `tests/test_call_suite_watchdog_composed.py`,
  `tests/test_empty_llm_pipeline.py` — credenciais sintéticas.
- `tests/test_crm_scope_call_sites.py`, `tests/test_demo_acceptance.py`,
  `tests/test_runtime_mvp_wiring.py` — fixtures alinhadas aos contratos atuais.
- `tests/test_call_validation_cli.py` — restauração do ambiente.
- `tests/test_call_text_suite.py` — limites explícitos de aprovação semântica.
- Este relatório e o diretório de evidências `.omx/logs/runtime-tests-audit-20260928/`.

Não houve refatoração ampla: foram reutilizados os snapshots, metadados e fixtures existentes.

## Execuções e evidências

| Verificação | Resultado |
|---|---|
| Baseline completo isolado | 1.869 PASS, 24 FAIL. Dessas falhas, uma veio do guard inicial que também bloqueava o handshake loopback; as outras 23 expuseram fixtures/isolamento desatualizados. |
| Regressões de perfil, antes da correção | 18 FAIL e 11 PASS; depois foi acrescentado e reproduzido mais um FAIL de conteúdo do preset. |
| Bateria final, após as correções | **1.915 PASS; 0 FAIL; 0 ERROR; 0 SKIP**. 260 warnings, não eliminados nesta auditoria. |
| Ruff nos dez arquivos Python de fonte/testes alterados e nos dois auxiliares de auditoria | PASS. |
| Mypy no `runner.py`, seguindo imports silenciosamente | PASS. Não é uma aprovação de tipagem do runtime inteiro. |
| Guard de sockets | Bloqueou destino externo e loopback não pertencente ao processo; permitiu listener de teste do próprio processo. |

Evidência primária:

- [JUnit final](../../.omx/logs/runtime-tests-audit-20260928/final/junit.xml)
- [Log final](../../.omx/logs/runtime-tests-audit-20260928/final/pytest.log)
- [Manifesto e hashes da execução](../../.omx/logs/runtime-tests-audit-20260928/final/manifest.json)
- [Baseline completo](../../.omx/logs/runtime-tests-audit-20260928/baseline-full.log)
- [Regressões anteriores à correção](../../.omx/logs/runtime-tests-audit-20260928/profile-regressions-before.log)
- [Regressão do conteúdo do preset](../../.omx/logs/runtime-tests-audit-20260928/profile-file-before.log)
- [Regressão de caminho relativo](../../.omx/logs/runtime-tests-audit-20260928/relative-preset-before.log)
- [Ruff](../../.omx/logs/runtime-tests-audit-20260928/lint.log)
- [Mypy](../../.omx/logs/runtime-tests-audit-20260928/typecheck-follow-imports.log)

O primeiro comando Mypy usou `--follow-imports=skip` e produziu dois retornos `Any`
porque descartava os tipos do store. A checagem final seguiu os imports e passou;
o diagnóstico inicial foi preservado, sem casts ou supressões adicionados ao código.

## Repetir a bateria offline

Na raiz do repositório, usar um diretório de saída novo:

```bash
.venv/bin/python .omx/logs/runtime-tests-audit-20260928/rerun.py \
  --output .omx/logs/runtime-tests-rerun-$(date +%Y%m%d-%H%M%S)
```

O auxiliar recusa reutilizar o diretório de saída, limpa credenciais herdadas, aplica o
guard e executa os mesmos 102 arquivos, salvando log, JUnit, versões, hashes e exit code.
É uma seleção congelada desta auditoria: testes novos adicionados depois precisam ser
incluídos numa seleção revisada. O auxiliar e suas evidências são locais, sob `.omx/`;
devem ser preservados junto deste relatório para repetir exatamente o procedimento.

## Limites para a próxima rodada com provedores ou telefone

1. Criar evidência nova para o código/configuração/modelo/prompt escolhidos. Os resultados
   anteriores permanecem históricos; alterações na assinatura agora invalidam a rodada.
2. O contrato formal v4 ainda exige `PROMPT_v4.md`, `deepseek-v4-flash`, STT `ink-whisper`
   e TTS Cartesia `sonic-3`. Ele não foi convertido silenciosamente ao perfil Luna/latência.
   Os guardas que impedem misturar opções de latência com suites continuam existentes.
3. `mvp-core` continua bloqueado no pipeline real por falta de atribuição de ciclo na origem
   do STT. Testes estruturais verdes não removem esse bloqueio.
4. T1–T9/G-SIM precisam de inferência nova e revisão semântica. Saída zero do harness significa
   captura concluída; não aprovação das respostas.
5. Gates que exigem provedores e os 22 casos por telefone não foram executados nesta auditoria.
   Não houve chamada, reserva, consulta autenticada, mudança de modelo/configuração ativa
   ou alteração de webhook.

## Revisão independente e riscos restantes

A revisão de código identificou a lacuna adicional de caminhos relativos; ela foi
reproduzida, corrigida e reavaliada sem achados no recheck delimitado. A bateria completa
foi repetida depois dessa correção, produzindo os 1.915 PASS acima.

A revisão independente de código distinguiu duas limitações de endurecimento de evidência:
`record_receipt()` confia no chamador local, e testes unitários de aceitação usam artefatos
sintéticos. Não foi demonstrado que o fluxo normal `rehearse` inventa esse PASS: ele executa
workers e avaliações específicas. Esses testes não provam resistência à falsificação por
quem já pode escrever no diretório/SQLite da rodada. Esse contrato não foi redesenhado.

**Revisão arquitetural independente indisponível:** o agente configurado não pôde executar
com o modelo disponível na conta. A evidência de testes e a revisão de código não substituem
essa segunda revisão; este relatório não é um parecer de aprovação para merge.
