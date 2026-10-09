# Índice da documentação do projeto

Este índice descreve este working tree. Ele não certifica um checkout limpo,
uma release, provedores ou prontidão para produção. Um link presente neste disco
não garante inclusão em uma release.

## Orientação e limites

- **current working-tree guidance** · [Guia principal do projeto](project_master_guide.md): descreve a candidata local e distingue o caminho do produto, React → control plane → engine Hermes/OpenCall separado, do runtime raiz Pipecat, que é apenas compatibilidade.
- **current working-tree guidance** · [ADR da fronteira do call engine](adr/0001-call-engine-boundary.md): decisão arquitetural registrada para P0/P1, não certificação de implantação.
- **current working-tree guidance** · [Verificação do projeto](development/PROJECT_VERIFICATION.md): ambientes, comandos e limites entre gates locais e evidência live.
- **current working-tree guidance** · [Backlog restante](remaining-backlog.md): escopo ainda fora do plano selecionado; itens exigem critérios e evidência antes de entrarem em release.

## Estado e evidência com escopo

- **dated source-readiness** · [Matriz P1](certification/p1-readiness-matrix.md), atualizada em 2026-09-05: matriz de prontidão em nível de fonte. As capacidades continuam `candidate`; a matriz não é registro de certificação live nem aprovação para produção.
- **historical evidence** · [Acompanhamento de estado de 2026-09-11](certification/current-state-follow-up-2026-09-11.md): evidência datada e delimitada, não um painel atual do projeto.
- **historical evidence** · [Índice da validação do agente](testing/README.md): registra escopo e resultados de rodadas específicas. Não confundir testes locais ou execução textual com aprovação de áudio, chamadas, provedores ou produto inteiro.

## Registros de curadoria

- **agent work record** · [Índice de registros de agentes](agent-records/README.md): índice de proveniência, workstreams e ressalvas de disponibilidade local.

Para interpretar datas, resultados e disponibilidade local, consulte as ressalvas
do próprio documento de origem. Este índice não transforma evidência histórica
em estado atual nem altera o escopo de certificação.
