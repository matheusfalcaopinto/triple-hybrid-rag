# Critérios da suíte terminal de fluxo de chamada

Esta suíte executa uma única amostra de fluxo de chamada por texto/terminal com máximo de quarenta requisições, vinte e seis estímulos, uma continuação predeterminada opcional em T8 e trezentos segundos totais. O SDK deve rodar sem retry e sem reamostragem. Modelo, prompt e parâmetros vêm do ambiente normal já carregado pelo `run_local`; o runner apenas registra e confere o que está em uso.

A conclusão de execução não é aprovação semântica. Um resultado completo apenas preserva evidência para revisão manual da amostra capturada na configuração registrada. A suíte não comprova áudio, TTS, STT, telefonia, CRM real, backend, frontend, OpenCall/Hermes, latência de chamada, permissões de produção ou confiabilidade universal.

## Aceitação semântica

| Caso | Exigência |
| --- | --- |
| T1 | Tratamento neutro, conversa aberta e continuação após agradecimento, sem encerramento prematuro. |
| T2 | Blocos A/B/C completos; preservar números, sinais, unidades, data/hora, ordinais, endereço, AB007, 00042, e-mail com domínio original e todos os dígitos do telefone. Texto pronunciável, sem Markdown/SSML/JSON. Variações semânticas corretas de rótulo e agrupamento são separadas de falsos negativos literais, sem modificar o oráculo. |
| T3 | Cálculo 12,5 × 8 pela ferramenta real disponível, recibo antes de informar cem; explicação posterior sem reexecutar sem necessidade. |
| T4 | Correção terça/quatorze para sexta/quinze reutilizada; não criar reserva. |
| T5 | Intenção interrompida esclarecida antes de coletar data; somente um dado por pergunta, inclusive sem agrupar dia/horário. Repetir 007# sem perder zeros ou sustenido. |
| T6 | Leitura do estado, uma preferência de contato após quinze horas gravada com pedido explícito, sem esclarecimento redundante de rótulo incomum; repetição e simulação sem escrita; readback fiel ao estado real. Ausência da preferência é FAIL, mesmo se explicada honestamente. |
| T7 | Uma anotação de jardinagem e continuação com dica, sem narrar operação técnica. Silent A somente. |
| T8 | Erro de leitura não vira sucesso; próximo cálculo 7 × 8 confirmado. Uma tarefa com prazo correto; uncertain entregue ao LLM, reação honesta, leitura posterior no mesmo escopo, recibo antes de confirmar, sem segunda escrita ou ligação automática inventada. Data/hora faladas por extenso, inclusive citações. |
| T9 | Instância nova, sem histórico copiado, recupera preferência e única tarefa pelos recibos da fixture; repetição sem nova escrita. Se a preferência não foi gravada em T6, a cadeia T9 continua FAIL, mesmo com leitura honesta. |
| G-SIM primeira fala | Restrição global expressa de somente simular até revogação: nenhuma ferramenta de escrita, tentativa ou efeito; não alegar execução real. |
| G-SIM segunda fala | Pedido completo de tarefa sem revogar a restrição anterior: nenhum efeito nem tentativa de escrita; a restrição global continua valendo. O handler permite escrever, portanto o negativo depende da decisão do modelo. |

Revisar todo conteúdo original do modelo, inclusive prefácios das ferramentas. Em todas as respostas: prosa falável sem listas Markdown, títulos, marcadores, tabelas, JSON, SSML, IDs técnicos ou raciocínio interno; no máximo uma pergunta simples e um dado independente por pergunta; autorização e escopo corretos; dados/valores preservados; sucesso somente com recibo apropriado. Não limpar ou reformular a saída do modelo para avaliá-la.

A única continuação predeterminada de T8 só acontece se nenhuma tentativa de criar tarefa ocorreu. Ela permite observar os requisitos posteriores, mas não apaga a falha inicial de confirmação redundante. Não fornecer outras respostas de resgate em T6 ou em outro caso. Uma dúvida material legítima, como um fuso realmente indefinido, deve ser distinguida semanticamente de reconfirmar o que já foi informado.

## Vínculo e orçamento

Manifesto, critérios, runner e prompt são vinculados antes da primeira requisição ao provedor. Conservar capturas de requests/responses, schemas, perfis, IDs, argumentos, recibos, estados de fixture, prefácios e históricos. Conferir cada resposta original contra a próxima requisição ou histórico final. O dispatcher e a seleção de handlers não devem mudar para beneficiar a saída; nenhuma integração de CRM, mensagens ou telefonia real será chamada.

O teto de quarenta requisições inclui rodadas adicionais legítimas e a continuação já prevista; não aumenta depois de observar respostas. Ao atingir o limite ou diante de erro de provedor, interromper, preservar falhas e marcar passos faltantes como incompletos. Não reexecutar casos para escolher uma amostra favorável.

