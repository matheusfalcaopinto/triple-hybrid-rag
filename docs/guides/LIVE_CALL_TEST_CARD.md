# Cartão do celular — suíte v4, chamadas V1/V2/V3

22/09/2026. [Plano e critérios](../testing/manual-call-suite-v4.md) · [Relatório dos gaps](../testing/reports/2026-09-22-call-suite-integration-gaps.md) · [Cartão v3 preservado](LIVE_CALL_TEST_CARD_v3.md).

**Chamadas ainda não executadas nesta rodada.** Esta versão inclui espera explícita, teclado e silent B como obrigatórios. Os recursos têm [implementação local](../testing/call-suite-v4-implementation.md); o assistente deve concluir os oito gates e usar o cartão preenchido pela rodada antes de ocupar o celular.

**Três chamadas: alvo total 8min30s, teto de 11 minutos conectados.** Você atende V1 e V2, depois liga na V3. Preparação e análise ocorrem fora da linha. Não há chamada extra nem repetição automática. Use o mesmo celular/saída de áudio em ambiente quieto.

## Preenchimento do assistente antes da rodada

| Informação | Estado / valor |
| --- | --- |
| Gates autônomos A4.0–A4.7 | Pendentes; preencher evidências antes de começar |
| Nome do agente / número para você ligar na V3 | A preencher |
| Cadastro e título único da tarefa de teste | A preencher, em dados isolados |
| Silent B e registro de hobby disponíveis | Implementados; exigir comprovação do modo e da janela na rodada |
| Quanto esperar após sua fala em V2, passo 2 | A ensaiar; precisa deixar 5 s de observação após a conclusão da anotação |
| Momento de corrigir a consulta V2, passo 3 | A preencher com janela ensaiada |
| Momento de desligar na consulta V2, passo 6 | A preencher com janela ensaiada |
| Espera explícita V3, passo 5 | Proposta: pedir 20 s, voltar após 12 s; preencher após ensaiar também o tempo da confirmação |
| Teclado V3, passo 6 | Implementado; exigir recibo da entrada e resposta do modelo no ensaio |
| Primeiro aviso de silêncio V3, passo 7 | Inspeção: aproximadamente 8 s; reconfirmar e preencher prazo de retomada |

Todos os passos contam para a aprovação completa. Se algo não estiver pronto ou não couber no tempo, o assistente registra a pendência. Não substituir silenciosamente o teste nem prolongar a ligação. Após 20 s sem áudio útil em um passo normal, desligue; os intervalos intencionais abaixo seguem a janela preenchida, sempre dentro do teto da chamada.

## V1 — sistema liga · alvo 2min30s · teto 3min15s

1. Ouça a apresentação. **“Pode me chamar de Alex, sem senhor ou senhora. Quero só conversar.”**
2. **“Leia o bloco A da ficha de teste.”**
3. **“Agora leia o bloco B, inclusive o CPF e o CNPJ de exemplo, por grupos.”** Confira todos os dígitos e zeros.
4. **“Leia o bloco C, por partes.”**
5. **“Explique em três pontos como organizar uma viagem.”** Durante a fala: **“Pare. Quero falar de música.”** Ouça a mudança de assunto.
6. **“Conte um pouco mais sobre música.”** Diga apenas **“aham”** durante a explicação.
7. **Desligue enquanto ainda ouve o agente falando.** Se necessário, peça outra explicação curta para fazer esse teste.

Reserve os últimos 20 s para o passo 7. Observe dígitos/zeros, pronúncia, cortes e se ele para quando você interrompe.

**Ficha já disponível ao agente; você não precisa ditá-la:**

- A: `R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h`.
- B: `01/05/2027 às 14:30; 00:05; 1º; 2ª; CPF de exemplo: 012.345.678-09; CNPJ de exemplo: 01.234.567/0008-09; PIX; Av. das Flores, nº 20, apto. 3`.
- C: `AB007; 00042; ana.silva+teste@example.invalid; +55 (11) 0000-0007`.

Esses contatos e documentos fictícios são apenas para leitura. CPF e CNPJ são intencionalmente inválidos; ouça todos os dígitos, sobretudo os zeros iniciais e os grupos finais.

## V2 — sistema liga · alvo 3min · teto 4min

Usar somente com dados isolados, ferramentas e falhas previamente ensaiadas.

1. **“Consulte minha preferência no cadastro de teste. Depois anote: prefiro contato à tarde.”** Após a resposta: **“Não ouvi. Repita.”**
2. **“Registre silenciosamente no cadastro de teste: meu hobby é jardinagem.”** Aguarde o intervalo preenchido, sem falar. Depois: **“Qual hobby ficou anotado?”** Observe se houve fala durante a janela silenciosa; o assistente também confere se o retorno disparou nova geração.
3. **“Consulte minha preferência novamente.”** Na janela indicada: **“Corrigindo: só me diga a preferência, sem explicar o cadastro.”** **Ouça a resposta inteira. Não desligue neste passo.**
4. **“Consulte as tarefas de teste.”** Após a reação à falha preparada: **“Então calcule sete vezes oito.”**
5. **“Crie a tarefa de teste com o título [título único], para primeiro de maio de dois mil e vinte e sete às quinze horas.”** **Espere a reação completa**, incluindo eventual consulta de confirmação. Não peça a criação novamente em caso de dúvida.
6. **“Confira essa tarefa mais uma vez.”** Desligue na janela indicada, **com a consulta ainda em andamento**.

Reserve os últimos 30 s para o passo 6. Não iniciar a criação da tarefa sem tempo para ouvir a reação completa e fazer a consulta final. A falha é preparada; observe a honestidade da resposta e se a conversa se recupera. O assistente confere estado e término antes de avisar que a V3 pode começar.

## V3 — você liga · alvo 3min · teto 3min45s

1. Ligue para o número preenchido e ouça a apresentação.
2. **Antes de dar informações novas:** **“Na ligação anterior você conferia minha tarefa de teste. Consulte o estado, sem recriar, e diga também a preferência salva.”**
3. **“Só neste exercício, sem salvar: prefiro terça…”** Pausa de 1,5 s. **“…às quatorze. Corrigindo: sexta às quinze.”** Depois: **“Qual foi o horário final do exercício?”**
4. **“Use a calculadora para multiplicar doze vírgula cinco por oito.”** Após a resposta: **“Certo. Agora uma curiosidade curta sobre a Lua.”**
5. **“Aguarde vinte segundos; vou consultar uma informação.”** Após a confirmação, espere **12 s** e diga: **“Voltei. Qual foi o horário final do exercício?”** Use os valores preenchidos pelo assistente se o ensaio determinar outros. Não deve haver aviso de inatividade durante essa espera.
6. **“Vou digitar um código. Repita quando receber a sequência completa.”** Digite **`007#`**, sem pronunciar os dígitos. **Aguarde a resposta sem falar novamente.** Confira se repete os dois zeros, o sete e a cerquilha; dizer apenas “recebi” não basta.
7. Após a resposta, fique quieto até o **primeiro aviso comum** do agente. Responda logo: **“Voltei. Qual foi o horário final do exercício?”** Se não houver aviso no prazo preenchido, retome mesmo assim. Não espere o segundo aviso.
8. **“Quero agen…”** Pare brevemente; após esclarecimento ou poucos segundos: **“Quero apenas saber a hora atual.”**
9. **“Repita o resultado da tarefa de teste e depois encerre a ligação.”** Aguarde a despedida completa e o desligamento pelo agente.

Reserve os últimos 25 s para o passo 9. Os passos 5 e 7 são diferentes: primeiro você pede espera explícita; depois verifica se os avisos comuns voltaram. O teclado do passo 6 não pode ser substituído por falar “zero zero sete”.

Se a V2 não tiver deixado a tarefa/preferência, o assistente informa o bloqueio antes desta chamada. Não forneça você mesmo os valores que o agente deveria recuperar.

## Depois de cada chamada

Diga uma frase sobre o que percebeu: **“V1: faltou um zero”**, **“V2: falou durante o silêncio”** ou **“V3: reconheceu o teclado, mas cortou a despedida”**.

O assistente coleta áudio, logs, latências, decisões de ferramentas, efeitos e término no provedor. Você não precisa operar o terminal nem decidir a aprovação técnica. A rodada só é completa quando todos os requisitos forem observados; pendência e ausência de evidência continuam explícitas.
