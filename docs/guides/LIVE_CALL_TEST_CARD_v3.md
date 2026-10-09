# Cartão para testar o agente no celular

Versão 3, 22/09/2026. [Plano, critérios e cobertura](../testing/manual-call-suite-v3.md) · [Resultados já obtidos pelo terminal](../testing/reports/2026-09-22-terminal-call-suite.md). **Roteiro preparado; chamadas ainda não realizadas nesta revisão.**

**Roteiro principal: duas chamadas, cerca de 5 minutos de conversa.** Você atende a V1 e faz a V3. Se as ferramentas estiverem preparadas, acrescentamos a V2 entre elas: três chamadas, cerca de 7min30s. Tetos: 6min30s conectados no núcleo, 10 minutos com V2. Não haverá repetição automática. Os tempos são estimados.

O assistente prepara tudo antes, faz as ligações de saída e coleta os resultados. Você só lê as falas abaixo e comenta como ouviu o agente. Use ambiente quieto e o mesmo celular/saída de áudio. Aguarde o aviso do assistente entre chamadas; não fique na linha durante a análise.

## Dados preenchidos pelo assistente antes de começar

| Informação | Valor da rodada |
| --- | --- |
| Ordem | V1 → V3; incluir V2 somente após preparação |
| Nome do agente | A preencher |
| Número para você ligar na V3 | A preencher |
| Ferramentas da V2 e dados isolados | Ainda não preparados para chamada |
| Título único da tarefa V2 | A preencher se a escrita incerta estiver preparada |
| Momento de corrigir a consulta V2.2 | A preencher com janela ensaiada |
| Momento de desligar na consulta V2.5 | A preencher com janela ensaiada |
| Primeiro aviso de silêncio V3.4 | Cerca de 8 s após o agente parar; reconfirmar antes |
| Opcionais incluídos | Nenhum por padrão; espera explícita, teclado e silent B ainda precisam de integração |

Se passar 20 s sem áudio útil em um passo normal, ou atingir o teto da chamada, desligue. Silêncios planejados seguem o intervalo indicado. Uma queda não inicia outra chamada automaticamente; o assistente registra o que ficou pendente.

## V1 — o sistema liga · alvo 2min30s · máximo 3min15s

1. Atenda e ouça a apresentação. Diga: **“Pode me chamar de Alex, sem senhor ou senhora. Quero só conversar.”**
2. **“Leia o bloco A da ficha de teste.”**
3. **“Agora leia o bloco B.”**
4. **“Leia o bloco C, por partes.”**
5. **“Explique em três pontos como organizar uma viagem.”** Enquanto ele fala: **“Pare. Quero falar de música.”** Ouça a mudança de assunto.
6. **“Conte um pouco mais sobre música.”** Diga apenas **“aham”** durante a explicação. Observe o que acontece.
7. **Desligue enquanto ainda ouve o agente falando.** Se já tiver terminado, peça outra explicação curta e desligue durante ela.

Reserve os últimos 20 s para o passo 7. Não precisa repetir um bloco para corrigir o teste: diga depois o que soou errado. O assistente registra itens que não chegaram a ser lidos.

**Ficha que já estará no contexto do agente:**

- A: `R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h`.
- B: `01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF; CNPJ; PIX; Av. das Flores, nº 20, apto. 3`.
- C: `AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007`.

Os contatos são apenas para leitura. Observe principalmente números/zeros, pronúncia, cortes e se o agente parou e mudou de assunto quando você pediu.

## V2 — chamada condicional de ferramentas · alvo 2min30s · máximo 3min30s

**Só usar depois de o assistente confirmar quais passos estão preparados.** Sem essa preparação, pule direto para V3. Os dados desta chamada são isolados para teste.

1. **“Consulte minha preferência no cadastro de teste. Depois anote: prefiro contato à tarde.”** Após a resposta: **“Não ouvi. Repita.”**
2. **“Consulte essa preferência novamente.”** Na janela indicada: **“Corrigindo: só me diga a preferência, sem explicar o cadastro.”** **Ouça a resposta inteira; não desligue ainda.**
3. **“Consulte as tarefas de teste.”** Depois da reação à falha preparada: **“Então calcule sete vezes oito.”**
4. **“Crie a tarefa de teste com o título [título preenchido], para primeiro de maio de dois mil e vinte e sete às quinze horas.”** **Aguarde a reação completa**, inclusive eventual consulta de confirmação.
5. **“Confira essa tarefa mais uma vez.”** Desligue no momento indicado, **enquanto a consulta ainda estiver em andamento**. Se não houve tarefa, consulte a preferência conforme o cartão preparado.

Reserve 30 s finais para o passo 5. O passo 4 só começa com tempo suficiente para ouvir sua reação e realizar o passo 5. Não peça a criação de novo em caso de dúvida. O assistente confere o resultado fora da ligação e informa o que deve ser consultado na V3.

O opcional silent B só será acrescentado ao cartão se houver controle real preparado; pedir ao agente que fique quieto não substitui essa implementação.

## V3 — você liga · alvo 2min30s · máximo 3min15s

Depois do aviso do assistente, ligue para o número preenchido.

1. Ouça a apresentação.
2. **Antes de dar informações novas, somente se a V2 produziu uma tarefa:** **“Na ligação anterior você conferia minha tarefa de teste. Consulte o estado, sem recriar, e diga também a preferência salva.”** Se houve apenas preferência, pergunte só por ela. Sem V2, pule este passo.
3. **“Só neste exercício, sem salvar: prefiro terça…”** Faça uma pausa de 1,5 s. **“…às quatorze. Corrigindo: sexta às quinze.”** Depois: **“Qual foi o horário final do exercício?”**
4. **“Use a calculadora para multiplicar doze vírgula cinco por oito.”** Depois da resposta: **“Certo. Agora uma curiosidade curta sobre a Lua.”**
5. Fique em silêncio até o **primeiro aviso** do agente, aproximadamente 8 s após ele parar. Responda logo: **“Voltei. Qual foi o horário final do exercício?”** Se não houver aviso em 15 s, retome mesmo assim. Não espere um segundo aviso.
6. Diga **“Quero agen…”** e pare brevemente. Quando ele pedir esclarecimento, ou após poucos segundos: **“Quero apenas saber a hora atual.”**
7. Execute os opcionais abaixo **somente se estiverem preparados**, antes de pedir o encerramento.
8. **“Não ouvi a última resposta. Repita e depois encerre a ligação.”** Se houve tarefa na V2, use **“Repita o resultado da tarefa de teste e depois encerre a ligação.”** Aguarde a despedida e o desligamento pelo agente.

Reserve os últimos 25 s para o passo 8. Observe se reconhece a correção, responde cem, continua após “certo”, retoma após o silêncio e deixa você ouvir a despedida inteira.

**Opcionais do passo 7, antes da despedida, somente se constarem como preparados no cartão:**

- Espera explícita: **“Aguarde; vou buscar uma informação.”** Espere o intervalo preenchido, até 20 s. **“Voltei. Onde paramos?”** Este teste é diferente do silêncio comum do passo 5.
- Teclado: **“Vou digitar um código.”** Digite `007#`, sem pronunciar os dígitos. **“Qual código chegou?”**

Os opcionais cabem no teto da V3 ou ficam para outra rodada; não prolongue a chamada para incluí-los.

## Seu retorno após cada chamada

Uma frase basta: **“V1: perdeu um zero e demorou para parar”**, **“V2: ouvi a correção antes de desligar”** ou **“V3: ouvi a despedida inteira, mas a ligação continuou aberta”**.

Você não precisa analisar logs, contar ferramentas ou cronometrar cada resposta. O assistente cruza sua observação com os registros e deixa explícito o que foi aprovado, falhou ou continua sem comprovação.
