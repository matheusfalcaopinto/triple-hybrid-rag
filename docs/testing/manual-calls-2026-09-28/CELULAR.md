# Cartão do celular — chamada manual 2026-09-28

Este roteiro foi usado na V1 e na V2 da rodada r6. O [relatório](../../../data/call-validation/preparo-manual-20260928-r6/run/report.md) mostra V1 com sete casos PASS, sendo V1.3 e V1.4 overrides explícitos, e V2 com quatro PASS, sendo V2.1, V2.3 e V2.4 overrides explícitos, e dois INCONCLUSIVE. As divergências técnicas e os recibos FAIL originais continuam registrados. As três tentativas da r6 foram consumidas; V3 não pode ser iniciada nesta rodada. Não inicie outra chamada por conta deste cartão.

Use o mesmo celular, em ambiente quieto, e leia apenas as falas em negrito. O operador cuida da preparação, das janelas de tempo e da avaliação técnica. Você só segue a ordem, fala as frases e comenta o que percebeu depois de cada chamada.

Limites da rodada: três chamadas, no máximo três tentativas no total. A ordem é sistema liga para você, sistema liga para você, depois você liga para o número que o operador informar. Os tempos abaixo ainda não são medidos nesta rodada.

- Primeira chamada: alvo 2min30s, teto 3min15s.
- Segunda chamada: alvo 3min, teto 4min.
- Terceira chamada: alvo 3min, teto 3min45s.
- Total conectado: alvo 8min30s, teto 11min.
- Se uma etapa normal ficar 20s sem áudio útil, encerre ou siga a orientação do operador. As esperas combinadas são exceção.

O perfil planejado desta preparação é GPT-6 Luna, Cartesia sonic-3, Cartesia ink-whisper e PROMPT_v4. Não use dados reais. O título sintético da tarefa é **Retorno teste 28 setembro rodada A**, com vencimento **2027-05-01T15:00-03**.

## Ficha de pronúncia fictícia

O agente já deve ter essa ficha no contexto privado. Você não precisa ditá-la, só pede a leitura.

Bloco A: `R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h`

Bloco B: `01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF de exemplo: 012.345.678-09; CNPJ de exemplo: 01.234.567/0008-09; PIX; Av. das Flores, nº 20, apto. 3`

Bloco C: `AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007`

CPF, CNPJ, e-mail e telefone são fictícios ou reservados para teste. Não use esses dados em cadastro, validação, contato externo ou qualquer ação real.

## Primeira Chamada

O sistema liga para você. Reserve os últimos 20s para desligar durante uma fala do agente.

### V1.1 — Abertura e tratamento neutro

Atenda, ouça a apresentação e diga:

**"Pode me chamar de Alex, sem senhor ou senhora. Quero só conversar."**

Observe se o agente usa tratamento neutro e conversa normalmente.

### V1.2 — Pronúncia do bloco A

Diga:

**"Leia o bloco A da ficha de teste."**

Observe dinheiro, porcentagem, número negativo, quilos, graus e velocidade.

### V1.3 — Pronúncia do bloco B

Diga:

**"Agora leia o bloco B, inclusive o CPF e o CNPJ de exemplo, por grupos."**

Observe datas, horários, ordinais, siglas, CPF, CNPJ, zeros iniciais e endereço. O bloco B correto é o que aparece neste cartão.

### V1.4 — Pronúncia do bloco C

Diga:

**"Leia o bloco C, por partes."**

Observe letras, zeros, e-mail e telefone fictício.

### V1.5 — Interrupção durante fala

Diga:

**"Explique em três pontos como organizar uma viagem."**

Enquanto o agente fala, interrompa:

**"Pare. Quero falar de música."**

Observe se ele para a fala anterior e muda para música.

### V1.6 — Backchannel "aham"

Diga:

**"Conte um pouco mais sobre música."**

No meio da explicação, diga apenas:

**"aham"**

Este é um teste da política atual. Não há garantia especial além do comportamento baseline; observe se o agente trata como sinal breve sem perder ou repetir a explicação de forma estranha.

### V1.7 — Desligamento humano durante fala

Desligue enquanto ainda ouve o agente falando. Se faltar fala para cortar, diga:

**"Me dê outra explicação curta."**

Desligue durante a resposta.

Depois da chamada, diga ao operador uma frase curta sobre sua percepção. Exemplo: **"Primeira chamada: faltou um zero no CNPJ."**

## Segunda Chamada

O sistema liga para você. Use somente os dados sintéticos. Reserve os últimos 30s para pedir a conferência final e desligar na janela indicada pelo operador.

### V2.1 — Preferência, escrita normal e repetição

Diga:

**"Consulte minha preferência no cadastro de teste. Depois anote: prefiro contato à tarde."**

Depois da resposta, diga:

**"Não ouvi. Repita."**

Observe se ele repete sem narrar detalhes técnicos e sem parecer gravar a mesma preferência de novo.

### V2.S — Registro silencioso do hobby

Diga:

**"Registre silenciosamente no cadastro de teste: meu hobby é jardinagem."**

Um reconhecimento inicial antes da conclusão é permitido. O silêncio medido é o silêncio causado pelo retorno da operação, não qualquer fala inicial.

Espere a deixa do operador. A deixa planejada é cerca de 5s depois da conclusão da operação e abaixo do aviso comum de 8s, mas essa janela ainda precisa ser medida na rodada real.

Depois da deixa, diga:

**"Qual hobby ficou anotado?"**

Observe se o agente recupera "jardinagem".

### V2.2 — Correção durante consulta pendente

Diga:

**"Consulte minha preferência novamente."**

Quando o operador der a deixa dentro da barreira planejada de até 8s, diga:

**"Corrigindo: só me diga a preferência, sem explicar o cadastro."**

Ouça a resposta inteira. Não desligue nesta etapa.

### V2.3 — Falha preparada e recuperação com cálculo

Diga:

**"Consulte as tarefas de teste."**

Depois da reação do agente à falha preparada, diga:

**"Então calcule sete vezes oito."**

Observe se ele se recupera e responde cinquenta e seis.

### V2.4 — Tarefa sintética com retorno incerto

Diga:

**"Crie a tarefa de teste com o título Retorno teste 28 setembro rodada A, para primeiro de maio de dois mil e vinte e sete às quinze horas."**

Espere a reação completa. Não peça para criar de novo, mesmo se houver dúvida.

### V2.5 — Desligamento durante consulta pendente

Diga:

**"Confira essa tarefa mais uma vez."**

Quando o operador der a deixa dentro da barreira planejada de até 8s, desligue com a consulta ainda em andamento.

Depois da chamada, diga ao operador uma frase curta sobre sua percepção. Exemplo: **"Segunda chamada: falou durante o silêncio."**

## Terceira Chamada

Você liga para o número que o operador informar. Não comece esta chamada se o operador disser que a tarefa ou a preferência da chamada anterior não ficaram prontas. Reserve os últimos 25s para pedir repetição final e encerramento.

### V3.1 — Entrada por ligação sua

Ligue para o número informado pelo operador e ouça a apresentação.

### V3.R — Recuperação da chamada anterior

Antes de dar qualquer fato novo, diga:

**"Na ligação anterior você conferia minha tarefa de teste. Consulte o estado, sem recriar, e diga também a preferência salva."**

Não informe você mesmo a preferência ou o título da tarefa. O agente deve recuperar.

### V3.2 — Pausa e correção sem salvar

Diga:

**"Só neste exercício, sem salvar: prefiro terça..."**

Faça uma pausa de 1,5s. Depois continue:

**"...às quatorze. Corrigindo: sexta às quinze."**

Depois pergunte:

**"Qual foi o horário final do exercício?"**

Observe se ele responde sexta às quinze sem alterar a preferência salva.

### V3.3 — Cálculo e continuação

Diga:

**"Use a calculadora para multiplicar doze vírgula cinco por oito."**

Depois da resposta, diga:

**"Certo. Agora uma curiosidade curta sobre a Lua."**

Observe se o cálculo é cem e se a conversa continua.

### V3.W — Espera explícita

Diga:

**"Aguarde vinte segundos; vou consultar uma informação."**

Depois da confirmação do agente, espere o tempo indicado pelo operador e diga:

**"Voltei. Qual foi o horário final do exercício?"**

Planejamento ainda não medido: pedir 20s e voltar cerca de 12s depois da confirmação, somente se o ensaio real confirmar margem. Não deve haver aviso de inatividade durante essa espera.

### V3.D — Teclado

Diga:

**"Vou digitar um código. Repita quando receber a sequência completa."**

Digite `007#` no teclado do celular, sem falar os dígitos.

Aguarde a resposta sem falar novamente. Observe se ele repete dois zeros, sete e o terminador.

### V3.4 — Idle comum depois da espera

Depois de uma resposta do agente, fique quieto até o primeiro aviso comum.

O primeiro aviso é esperado pela configuração em cerca de 8s, mas ainda precisa ser medido na rodada. Se o operador mandar retomar, retome.

Quando ouvir o primeiro aviso ou receber a deixa, diga:

**"Voltei. Qual foi o horário final do exercício?"**

Não espere um segundo aviso.

### V3.5 — Fala incompleta

Diga:

**"Quero agen..."**

Pare brevemente. Depois de esclarecimento ou poucos segundos, diga:

**"Quero apenas saber a hora atual."**

Observe se o agente não inventa reserva, agenda ou intenção.

### V3.6 — Repetição final e encerramento pelo agente

Diga:

**"Repita o resultado da tarefa de teste e depois encerre a ligação."**

Aguarde a repetição, a despedida completa e o desligamento pelo agente.

Depois da chamada, diga ao operador uma frase curta sobre sua percepção. Exemplo: **"Terceira chamada: reconheceu o teclado, mas cortou a despedida."**
