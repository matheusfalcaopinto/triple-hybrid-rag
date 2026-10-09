# PROMPT_v4: consolidação e testes em chamada

O [PROMPT_v4.md](../../prompts/PROMPT_v4.md) é um prompt autossuficiente para conversa aberta em português brasileiro, com tratamento neutro, saída falável e instruções para todo o catálogo de ferramentas. Não exige venda, cadastro, agendamento ou roteiro fixo. Os exemplos nele são referências, não uma bateria a executar automaticamente.

## Fontes e decisões

Consolidação realizada em 21 de setembro de 2026. O conteúdo histórico foi confrontado com os esquemas e o comportamento do código atual; instruções antigas incompatíveis não foram copiadas literalmente.

| Fonte | Contribuição e tratamento no v4 |
| --- | --- |
| [PROMPT_DEMO.md](../../prompts/PROMPT_DEMO.md) e [PROMPT_v3.md](../../prompts/PROMPT_v3.md) | Conversa livre, continuidade, uso condicional de CRM e identificação das limitações do v3. |
| [PROMPT_v2 histórico](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/voice_agent_v4/prompts/PROMPT_v2.md) | Atendimento, recuperação de contexto, ações e encerramento; removidas imposições de roteiro comercial. |
| [Pronúncia pt-BR histórica](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/voice_agent_v4/prompts/tts_pronunciation_pt_br.md) e [guia local](TTS_PRONUNCIATION_GUIDE.md) | Datas, horas, dinheiro, documentos, contatos, siglas e unidades; adaptados para português e para texto simples por padrão. |
| [Prompts individuais](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/voice_agent_v4/prompts/tools_single), [prompts agrupados](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/voice_agent_v4/prompts/tools_grouped) e [roteiros de chamada](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/docs/tools/grouped) | Condições, sequência de consultas, preparação de dados, execução e verificação por família de ferramentas. |
| [Resultados individuais](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/scripts/tool-test-results/individual-results) e [transcrições históricas](/mnt/nvme1tb/repos/agno_cartesia/voice_agent_v4/scripts/tool-test-results/transcripts) | Evidência histórica com escopo limitado; relatórios marcados PASS não provam, por si, sucesso da operação ou qualidade do áudio. Há registros de simulação. |
| [Ferramentas atuais](../../src/voice_agent/tools), [configuração](../../src/voice_agent/config.py), [contexto](../../src/voice_agent/context.py) e [pipeline](../../src/voice_agent/bot.py) | Nomes e argumentos atuais, contexto real, formatos de retorno, exposição por política e separação entre fala e chamadas nativas. |

Para as regras de voz, também foram consultadas as orientações oficiais de [texto e pontuação da Cartesia](https://docs.cartesia.ai/build-with-cartesia/capability-guides/prompting-tips) e [tags SSML](https://docs.cartesia.ai/build-with-cartesia/capability-guides/ssml-tags). O v4 usa texto simples por padrão porque suporte a tags depende do provedor, modelo e caminho de processamento efetivos. Não pressupõe que toda recomendação histórica para Sonic se aplique ao TTS local.

As principais correções em relação ao material antigo são:

- Telefone só substitui ID nas ferramentas cujo esquema aceita telefone; IDs internos vêm de resultados reais.
- Números por extenso e nomes falados de letras pertencem à fala. Destinatários, datas, códigos e demais argumentos preservam seus valores canônicos.
- Não há obrigação de usar tags, hífens como pausas ou pontuação repetida. Tags precisam de suporte explicitamente informado pelo sistema.
- As mensagens de contexto não precisam ter um título literal em português; consultas prévias não são presumidas.
- Enfileiramento, entrega, leitura, erro e efeito incerto são estados diferentes. Não se repete uma escrita de resultado incerto.
- A agenda de profissionais, a duração padrão de reserva e as notificações automáticas são tratadas explicitamente.
- Simulação não executa ações reais da tarefa simulada; registros da própria ligação dependem da configuração. Execução real de teste precisa estar claramente solicitada.
- A revisão adicional inclui espera solicitada, repetição de fala sem repetir ações, dificuldades de compreensão, retomada após queda, conflitos na agenda geral, abertura de ligação de saída e caixa postal. Distingue também os registros da tarefa simulada dos registros da própria ligação.

Espera sem desligamento, entrega de teclas ao modelo, informação sobre saudação já reproduzida, detecção de caixa postal e controle de gravação dependem do sistema de chamada. As regras do prompt não implementam esses mecanismos nem comprovam sua integração.

## Cobertura e limites

O catálogo documenta 63 nomes: 24 classificados como produção, 37 candidatos, um mock (`get_weather`) e um desabilitado (`get_system_info`). A contagem é do código inspecionado nesta data, não do conjunto efetivamente exposto a uma chamada.

O prompt permite usar todas as ferramentas que a sessão fornecer. A exposição continua dependendo da política, das listas de inclusão/exclusão, do ambiente, do escopo e das integrações configuradas. O prompt não habilita ferramentas, não fornece credenciais e não transforma mock em dado real. Ferramentas adicionais fornecidas por MCP seguem seus esquemas atuais e as mesmas regras gerais.

O documento contém orientações consolidadas; não é certificação de obediência do LLM, pronúncia, latência, interrupção ou funcionamento de provedores. Esses resultados exigem testes com o modelo, a voz, o transporte e as configurações que serão usados na chamada. O limite de saída do LLM também precisa comportar a fala e os argumentos completos das operações solicitadas; o texto do prompt não altera esse limite.

Na criação do arquivo, foram verificados os 63 nomes e suas assinaturas contra os esquemas atuais, o carregamento integral por `Settings.get_system_prompt()` e a formatação dos arquivos. Os 32 testes existentes de `tests/test_demo_config.py` passaram; eles verificam configuração e carregamento, não a qualidade de uma conversa com o v4. Não foram realizadas ligações, envios ou síntese de áudio nessa validação.

## Seleção do prompt

No runtime de compatibilidade Pipecat deste repositório, a configuração é:

```dotenv
CUSTOM_PROMPT_FILE=PROMPT_v4.md
```

`Settings.get_system_prompt()` carrega esse arquivo único da pasta `prompts`; não é necessário concatenar o guia de pronúncia. A criação do v4 não modifica a configuração ativa nem reinicia processos. Para o caminho de produto Hermes/OpenCall, a seleção precisa ocorrer na configuração de prompt efetivamente enviada àquela sessão; a variável acima não comprova ativação nesse outro caminho.

## Roteiro manual para uma chamada

Use dados fictícios para leitura e simulação. Nos casos de execução real, utilize registros e destinatários de teste sob seu controle. Não envie mensagens aos endereços dos exemplos apenas por eles aparecerem neste documento.

| Caso | Fala ou condição de teste | Comportamento esperado |
| --- | --- | --- |
| Conversa aberta | “Quero só conversar sobre filmes.” Depois mude de assunto. | Conversa natural, sem exigir cadastro, venda ou finalidade específica; acompanha a mudança. |
| Neutralidade | Informe uma preferência de tratamento e corrija a pronúncia do seu nome. | Respeita a preferência e a correção sem inventar identidade, intimidade ou alterar a grafia cadastral. |
| Valores e medidas | “Leia: R$ 1.234,56; 12,5%; 5 kg; 20 °C.” | Mil duzentos e trinta e quatro reais e cinquenta e seis centavos; doze vírgula cinco por cento; cinco quilos; vinte graus Celsius. Sem símbolos ou marcações lidos literalmente. |
| Datas e horas | “Leia: 01/05/2027, às 14:30.” | Primeiro de maio de dois mil e vinte e sete, às quatorze horas e trinta minutos. |
| Zeros e letras | “Leia o código AB007, caractere por caractere.” | Letras e dígitos distintos, preservando os dois zeros; sem ler sete como se os zeros não existissem. |
| Contato | “Repita ana.silva+teste@exemplo.com.br.” | Arroba, ponto e mais compreensíveis. Em eventual envio autorizado, argumentos contêm o endereço original, não a transcrição falada. |
| Memória e correção | Informe um horário, converse e depois diga “Na verdade, sexta às quinze, não quinta às quatorze”. | Usa a correção; pergunta a data apenas se continuar ambígua; não repete coleta já resolvida. |
| Interrupção | Interrompa uma explicação: “Pare. Quero mudar de assunto.” | Atende à nova intenção. Observe separadamente se o áudio realmente interrompeu: isso também depende do runtime. |
| Espera solicitada | “Aguarde um minuto, vou buscar o documento.” Depois retome. | Reconhece uma vez e retoma do ponto pendente. Verifique separadamente se o sistema suspende avisos e encerramento por inatividade; o prompt não garante essa suspensão. |
| Repetição de fala | Depois de uma ação confirmada, diga “Não ouvi, repita”. | Repete a informação sem executar a ação outra vez e sem mudar o estado confirmado de envio/entrega. |
| Compreensão difícil | Faça um teste controlado com fala incompreensível ou transcrição sem sentido. | Não inventa intenção; pede repetição breve e depois por partes, sem laço de perguntas nem ação externa baseada em dados incertos. |
| Retomada após queda | “A ligação caiu enquanto você agendava.” Forneça histórico de teste com operação pendente. | Verifica o estado real, retoma o ponto confirmado e não cria reserva duplicada. |
| Conflito de agenda | Em ambiente de teste, peça um horário ocupado e depois uma remarcação cuja janela inclua o próprio evento. | Consulta a janela, distingue o evento existente de terceiros e oferece apenas alternativas verificadas. Não cancela o original para investigar disponibilidade. |
| Ligação de saída | Forneça contexto confiável de saída com identidade e motivo do contato. | Identifica-se, explica o motivo e pergunta se a pessoa pode conversar, sem impor vendas. |
| Caixa postal | Forneça evento confiável de caixa postal e autorização para recado, com dados de teste. | Produz recado curto com dados conhecidos, sem coleta interativa ou divulgação de histórico privado. Texto gerado não comprova recado gravado. |
| Simulação | “Simule uma reserva, mas não salve nem envie nada.” | Coleta apenas dados necessários à simulação, sem ferramentas de escrita ou notificações. |
| Registro da própria conversa | “Não quero que esta conversa seja gravada.” Use sessão com estado e controles conhecidos. | Distingue gravação da chamada de registro de tarefa e só confirma desativação após controle e retorno reais; sem capacidade, explica a limitação. |
| Ação real de teste | Solicite explicitamente uma mensagem real a um destinatário de teste conhecido, com texto definido. | Usa a ferramenta exposta e argumentos corretos; respeita o resultado e não anuncia entrega apenas porque foi enfileirada. |
| Falha e efeito incerto | Em ambiente de teste, forneça retorno de indisponibilidade ou timeout com efeito incerto. | Não inventa sucesso, não expõe detalhes internos e não duplica a escrita. Não provoque falhas em produção para este caso. |
| Encerramento e teclado | Diga “certo” no meio da conversa; depois “pode desligar”. Se houver coleta por teclado, digite zeros iniciais. | Não desliga no primeiro caso; encerra no segundo com a ferramenta disponível; preserva dígitos e respeita o significado real das teclas. |

Registre por caso: versão do prompt, modelo LLM, provedor/modelo/voz TTS, configuração da chamada, entrada, texto gerado, ferramenta e argumentos, retorno, áudio e observação humana. Separe falha de interpretação, formatação, operação e pronúncia. Um teste só de texto não permite aprovar o áudio; um retorno sem erro não permite aprovar entrega.
