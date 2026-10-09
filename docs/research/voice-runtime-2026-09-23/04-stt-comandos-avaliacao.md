# STT, comandos curtos e avaliação do runtime de voz

Data de verificação: 23/09/2026. Pipecat instalado: 1.7.0, conferido por `importlib.metadata`. Escopo: pesquisa documental, inspeção do código e leitura dos resultados existentes. Não houve nova chamada, upload de áudio, inferência de provedor ou alteração do runtime nesta pesquisa. Recomendações abaixo são propostas de experimento; resultados de outros idiomas e modelos não estabelecem eficácia no PT-BR telefônico deste projeto.

## 1. O que a evidência local permite afirmar

O [relatório da tentativa 8](../../../data/call-validation/rodada-v1-diagnostica-20260923/attempt-8.md) registra três falhas separáveis: a apresentação chegou fragmentada; o comando de parada foi transcrito como `Fim.`; e o início do pedido do bloco A chegou como `Leia o bloco lá`. O pedido de viagem chegou completo nessa tentativa. Dois backchannels chegaram como `Uh-huh.` e não iniciaram novas respostas LLM. O segundo ocorreu 1,49 s após o fim **local** da fala, dentro da proteção temporal vigente. Assim, os registros mais recentes não demonstram que ambos causaram interrupção; também não provam exatamente o que tocou no celular.

O [experimento offline existente](../../../data/call-validation/rodada-v1-diagnostica-20260923/offline-stt-comparison/comparison-summary.md) usa 14 recortes da entrada do chamador, alinhados por horário e sem sobreposição entre comandos adjacentes. Cartesia batch teve a melhor leitura qualitativa geral; Whisper local foi o único que acertou `Pare` isolado; Nemotron produziu quatro transcrições vazias. Médias HTTP registradas: Cartesia 412 ms, Whisper 871 ms, Nemotron 637 ms. Isso comprova inferência e identifica casos para investigação, mas não demonstra superioridade estatística, qualidade de streaming nem tempo de interrupção. Há uma só chamada, poucas ocorrências por classe, avaliação qualitativa e ausência de uma referência humana literal e temporal formalizada no resumo.

Existe uma discrepância de anotação: a comparação nomeia três recortes como `backchannel` (22, 24 e 26), enquanto a tentativa 8 registra dois `Uh-huh` e o usuário confirmou duas vocalizações. Os nomes dos recortes não constituem verdade humana. É necessário revisar os offsets e ouvir esses intervalos antes de contar eventos; 14 recortes tampouco equivalem a 14 oportunidades humanas independentes.

O código já aplica mecanismos que precisam entrar no baseline: `MinWordsUserTurnStartStrategy(min_words=3, use_interim=False)`, exceção textual para `pare/parar/espere/espera`, proteção contextual contra backchannels e contra `obrigado/obrigada`. A exceção não funciona quando o STT escreve `Fim.`. Três palavras não equivalem a uma intenção de interromper: `não`, `espere`, `bloco C` podem ser relevantes, enquanto `aham, sim, entendi` pode ser acompanhamento. Referências locais: [bot.py](../../../src/voice_agent/bot.py), [call_turn_start.py](../../../src/voice_agent/processors/call_turn_start.py), [call_continuation.py](../../../src/voice_agent/processors/call_continuation.py).

## 2. Contrato real da Cartesia e limites dos controles

| Superfície documentada em 23/09/2026 | Contrato relevante | Consequência para o plano |
| --- | --- | --- |
| Manual `/stt/websocket` | Recebe áudio contínuo e comandos textuais `finalize` e `close`; emite deltas de transcrição | A aplicação continua responsável pelo fechamento do turno |
| Auto `/stt/turns/websocket` | Emite ciclo de turno e transcrição cumulativa; catálogo comparativo diz `ink-2` | Não reutilizar o acumulador manual; requer outra autoridade de turnos |
| Batch `/stt` | Recebe arquivo completo; catálogo diz `ink-whisper` | Útil para comparar acústica de recortes iguais, não para medir streaming |

Fonte primária: [Compare STT Endpoints](https://docs.cartesia.ai/use-the-api/stt/compare-endpoints). O fluxo manual devolve `flush_done` como confirmação de `finalize`; `done` confirma `close`. Esses ACKs não são decisão semântica independente sobre a frase. A documentação permite transcrições antes de `finalize`. Fonte: [API manual](https://docs.cartesia.ai/api-reference/stt/websocket).

O guia manual orienta preservar todos os deltas com `is_final=true` exatamente como recebidos, sem `strip()` nem separadores inventados; fechar e drenar até `done`; informar idioma; evitar `finalize` no meio da fala; enviar em tempo real, em pequenos pedaços, com exemplo de aproximadamente 100 ms. Ausência de pacotes não significa silêncio: o servidor espera mais áudio. Portanto uma política que corta áudio fora do VAD pode alterar endpointing. Fonte: [Troubleshooting manual](https://docs.cartesia.ai/use-the-api/stt/troubleshooting/manual). São verificações de contrato, não uma afirmação de que todas estão quebradas no projeto.

Para PCM cru, taxa e codificação devem corresponder aos bytes. A documentação aceita PCM linear e G.711 µ-law/A-law; indica µ-law 8 kHz para Twilio. Nosso adaptador recebe PCM linear mono 8 kHz após decodificação. Reamostrar para 16/48 kHz para um modelo que exige essa taxa não recupera frequências perdidas na telefonia; evita-se repetir conversões. Fonte de formato: [Audio Input](https://docs.cartesia.ai/build-with-cartesia/stt/audio-input). A integridade precisa ser verificada no ponto exato enviado ao STT, não apenas na gravação mista.

### Catálogo e parâmetros: correção importante para a proposta

O catálogo atual contém modelos posteriores ao Ink-Whisper, mas a tabela oficial lista `ink-2` estável, de 22/05/2026, somente em inglês; `ink-preview`, de 04/09/2026, lista inglês, francês, hindi, japonês e espanhol. **Português não está listado nesses dois.** O snapshot `ink-whisper-2025-06-04` permanece documentado com `pt`. Isso não permite recomendar Ink 2 como substituição pronta em PT-BR, nem comprova acesso efetivo da conta. Fontes: [Ink 2 e idiomas](https://docs.cartesia.ai/build-with-cartesia/stt/latest), [Ink-Whisper e idiomas](https://docs.cartesia.ai/build-with-cartesia/stt/older-models). A documentação batch consultada usa `Cartesia-Version: 2026-08-14` como versão atual; isso não demonstra a versão negociada pelo processo local.

Existe `keyterm` para favorecer vocabulário: até 100 termos e 1.200 caracteres por conexão, definidos na abertura. Fonte: [Keyterm Prompting](https://docs.cartesia.ai/use-the-api/stt/keyterms). Entretanto, o adaptador **instalado** de Pipecat, `.venv/lib/python3.13/site-packages/pipecat/services/cartesia/stt.py:85-97,403-410`, só encaminha keyterms para modelos `ink-2`; nos demais ignora com warning. A documentação não é prova de que basta acrescentar esse parâmetro ao Ink-Whisper atual. Não há nessa integração controles expostos equivalentes a `temperature`, `beam_size`, `no_speech_threshold`, `logprob_threshold` ou gramática de decodificação Whisper. Não os incluir como correções disponíveis da Cartesia.

A API Auto documenta `turn.start`, `turn.update`, `turn.eager_end`, `turn.resume` e `turn.end`. Os limiares e timeout pertencem a essa superfície; sua semântica não deve ser transplantada ao manual. O padrão de especular após `eager_end`, cancelar após `resume` e só reproduzir após `end` é uma referência arquitetural útil, mas não uma capacidade PT-BR validada aqui. Fonte: [Turn Detection](https://docs.cartesia.ai/use-the-api/stt/turns). O [SDK oficial v3.2.0, 28/05/2026](https://github.com/cartesia-ai/cartesia-python/releases/tag/v3.2.0) registra os clientes Auto/Manual para Ink 2.

## 3. Mecanismos plausíveis e como distinguir as causas

### Vocalizações curtas e “obrigado”

Whisper é um decodificador sequência-a-sequência: sua saída é uma hipótese de texto, não uma medição direta de intenção. O model card reconhece texto não pronunciado e repetição; sugere influência dos priors linguísticos aprendidos. Isso torna plausível uma frase frequente surgir em áudio pobre, silêncio ou vocalização ambígua, mas não prova que a Cartesia usa exatamente o mesmo comportamento nem que todo `obrigado` é alucinação. Fonte: [model card oficial Whisper](https://raw.githubusercontent.com/openai/whisper/main/model-card.md).

Estudos originais encontraram associação entre pausas não vocais e alucinações em Whisper, e mostraram sons não verbais capazes de produzir expressões recorrentes. São evidência do tipo de falha, não da taxa deste runtime. Fontes: [Koenecke et al., 2024](https://arxiv.org/abs/2402.08021), [Barański et al., 2025](https://arxiv.org/abs/2501.11378). Um filtro de expressões frequentes pode reduzir inserções em certos corpora, mas aqui suprimir todos os `obrigado` apagaria encerramentos legítimos; precisa de decisão contextual e testes negativos.

Vocalizações como `mhm` têm valor conversacional e são difíceis de transcrever; sua grafia pode variar sem que a função mude. Estudos com anotação de sons não lexicais e de respostas curtas apoiam tratar acompanhamento, hesitação e resposta afirmativa como classes distintas e considerar o turno anterior. Não demonstram um classificador pronto para o nosso áudio. Fontes: [Mihajlik et al., Interspeech 2024](https://www.isca-archive.org/interspeech_2024/mihajlik24_interspeech.html), [Takatsu et al., Interspeech 2019](https://www.isca-archive.org/interspeech_2019/takatsu19_interspeech.pdf).

Experimento discriminante: escutar e anotar exatamente a entrada do STT; comparar áudio intacto e recortado, saída batch e streaming, com/sem silêncio adjacente. Se o áudio contém `aham` e ambos os modos geram `obrigado`, aumenta a evidência de erro acústico/decodificação. Se o batch recupera e o streaming perde, investigar fronteiras, estado de sessão e `finalize` antes de culpar apenas o modelo. Se nem um humano entende, a aplicação deve admitir incerteza.

### Fim da frase e fragmentação

Separar quatro hipóteses: (1) os bytes finais não chegaram ao STT; (2) chegaram, mas `finalize` dividiu uma frase; (3) o STT omitiu conteúdo; (4) o runtime recebeu mais de um delta, mas liberou o LLM cedo ou perdeu a associação. Somente (3) é resolvido diretamente pela acurácia acústica. Registrar o offset do último sample enviado em cada `finalize`, todos os deltas, ACK, época do turno e o contexto efetivamente liberado discrimina esses casos.

O wrapper [cartesia_stt.py](../../../src/voice_agent/services/cartesia_stt.py) já acompanha ACKs em fila, mantém leitura durante fechamento e expõe `wait_for_flush`. Qualquer uso desse sinal para reduzir espera deve manter a decisão de completude separada: `flush_done` de uma pausa antiga não autoriza responder enquanto a pessoa retomou a fala. Usar uma época local para fala/turno, invalidar decisões antigas ao retomar e serializar os `finalize` com seus offsets; a API não documenta um nonce personalizado por flush a ser devolvido. Validar ordenação, reconexão, ACK atrasado e timeout antes de usar como gate.

Pesquisa de endpointing mostra que emissão de tokens e decisão de término pesam na latência percebida, além da velocidade de cálculo; uma arquitetura conjunta pode melhorar o compromisso entre acurácia e tempo. Os resultados publicados em outros conjuntos não são orçamento garantido para V1. Fontes: [Shangguan et al., 2021](https://arxiv.org/abs/2104.02207), [Bijwadia et al., 2022](https://arxiv.org/abs/2211.00786).

### Comandos curtos e gramática de domínio

Para A/B/C, a proposta é um resolvedor de intenção **na aplicação** com estados e saída `A`, `B`, `C`, `outro` ou `incerto`. Preservar a transcrição bruta; registrar separadamente a interpretação. O contexto pode favorecer o conjunto de blocos quando se pergunta qual bloco, mas não pode transformar toda fala em uma letra. Confirmar apenas o caso ambíguo; aceitar `C de casa` como forma explícita; oferecer DTMF como via alternativa na suíte. Trocas automáticas B↔C baseadas no último erro criariam viés sem evidência acústica.

Para `Pare`, um detector acústico específico pode encontrar o comando mesmo quando o STT geral escreve outra palavra. Keyword spotting é uma tarefa especializada, cujo desafio inclui rejeitar silêncio, ruído e fala parecida; o dataset clássico Speech Commands é inglês e não valida `pare` em PT-BR. Fonte: [Warden, 2018](https://arxiv.org/abs/1804.03209). CTC com subpalavras/fonemas é uma alternativa estudada para palavras personalizadas, não uma recomendação de dependência pronta: [Wang et al., 2017](https://arxiv.org/abs/1709.03665).

Uma segunda transcrição curta sob demanda é experimento mais barato antes de treinar um detector, mas os 871 ms médios do Whisper local medidos após recorte não atendem automaticamente a um objetivo de parada rápida. Medir tempo desde início/fim acústico do comando até interrupção efetiva. Negativos obrigatórios: `parece`, `compare`, `não pare`, citação de “pare”, áudio do próprio agente ecoando, tosse e `aham`. Decidir o que `não, pare` significa por contexto e pontuação acústica, não por substring.

### Pré-processamento

Preservar o áudio cru e avaliar cada transformação isoladamente. Ganho moderado, remoção de DC, redução de ruído e supressão de eco podem ajudar quando existe o defeito correspondente; um denoiser pode apagar consoantes fracas e vocalizações nasais. Pesquisa sobre speech enhancement identifica artefatos do processamento como causa de degradação de ASR: [Ochiai et al., 2024](https://arxiv.org/abs/2404.14860). A aplicação no PT-BR 8 kHz é uma hipótese a medir, especialmente em `B/C`, `aham` e `Pare`. Melhor sonoridade subjetiva não implica melhor reconhecimento.

Não cortar agressivamente a entrada pelo VAD, pois isso elimina contexto e silêncio temporal útil. Buffer anterior protege início da palavra; margem posterior protege cauda, mas aumenta espera. Ajustar cada um conforme diferenças humanas versus eventos VAD. O Whisper aberto tem `no_speech_threshold`, `condition_on_previous_text` e opção para silêncio associado a possível alucinação; são controles de implementações locais que expõem esse código, não de Ink-Whisper hospedado: [upstream transcribe.py](https://github.com/openai/whisper/blob/main/whisper/transcribe.py).

## 4. Proposta de decisão conservadora para o runtime

Uma política candidata deve gerar eventos explícitos `acompanhamento`, `interromper`, `novo_pedido`, `encerrar`, `incerto`. A classificação usa texto, duração, estado da resposta, sobreposição temporal, pergunta anterior e evidência acústica disponível. Confiança do VAD não é confiança da palavra; `is_final` não significa reconhecimento correto; a API manual observada não fornece uma probabilidade calibrada da intenção.

Quando há apenas evidência de acompanhamento, manter a resposta ativa e registrar a ocorrência. Quando há pedido inequívoco, interromper e substituir o turno. Quando a evidência é ambígua e há fala em curso, adiar a decisão por uma janela limitada, incluindo a continuação — `aham, mas mude de assunto` não pode ser reduzido a `aham`. Após uma interrupção já confirmada, uma correção de classificação exige o mecanismo de retomada da resposta com estado próprio; não basta adicionar `continue` ao prompt. Uma pequena histerese pode evitar alternância rápida de estados, mas não deve esconder um novo `Pare` legítimo.

Essa política deve começar em modo observação: registra a decisão candidata e compara com a decisão real sem cancelar áudio. É indispensável incluir `obrigado`, `obrigado, pode continuar`, `obrigado, pode desligar`, `aham?`, `não`, `sim` respondendo a uma pergunta e fala longa começando por um backchannel. O custo de apagar uma nova intenção é diferente do custo de produzir uma confirmação extra; o objetivo precisa expressar ambos.

## 5. Corpus e protocolo que tornam a comparação confiável

### Referência humana e proveniência

Cada item precisa de `call_id`, `speaker_id` pseudônimo, condição do aparelho/rede, hashes do áudio, sample rate/encoding, offsets originais, versão de captura e configuração efetiva. Anotar início/fim de fala, texto literal, vocalização não lexical, intenção e resultado esperado. Manter `incerto/inaudível` em vez de inventar palavras. Registrar separadamente “texto que o usuário lembra” e “texto audível na captura”. Dois avaliadores nos incidentes e no holdout, com resolução de divergência, ajudam a não usar o próprio STT como verdade.

Preservar chamada contínua, contexto anterior, ambos os canais separados, eventos de transporte e recortes com margens. Criar positivos e negativos reais: comandos isolados e compostos, trocas de assunto, duas vocalizações seguidas, pausas no meio de uma frase, silêncio, respiração, ruído, ecos e agradecimento legítimo. Variar locutores, intensidade e posição da palavra em relação à fala do bot. Áudio sintético serve para testes de contrato e injeção de falhas; não substitui fala espontânea humana.

Dividir por chamada e, para generalização, também por locutor: desenvolvimento, calibração de limiares e holdout congelado. Nenhum recorte ou variante aumentada da mesma origem pode atravessar as divisões. Se o corpus permanecer com um único locutor, declarar que a conclusão é personalizada; não generalizar. O procedimento de Speech Commands mantém partições de avaliação separadas e oferece métricas de streaming; usamos o princípio, não seu vocabulário ou números como meta PT-BR.

### Três níveis de execução

1. **Contrato determinístico:** áudio/eventos gravados ou sintéticos, sem chamada externa. Cobrir fragmentos, deltas, ACK atrasado, retomada, cancelamento e reconexão. Provar que áudio e texto não somem nem duplicam.
2. **Replay streaming:** mesmos bytes, packetização, silêncio e ritmo de tempo real da chamada. Executar baseline e uma variante de cada vez, respeitando o limite temporal do provedor. Começar pela decisão em modo observação; medir sem artefatos de envio de um WAV inteiro de uma vez.
3. **Chamada humana:** testar interação causal e reprodução no celular. Replay não reproduz a adaptação do usuário quando o bot interrompe ou responde cedo. Os cenários V1 precisam de anotações temporais e julgamento auditivo; aprovação técnica local não substitui essa etapa.

### Métricas por função

| Camada | Medida e denominador |
| --- | --- |
| Texto | WER/CER com normalização PT-BR publicada; reportar inserções, substituições e omissões separadas; manter versão literal para números/vocalizações |
| Áudio sem fala | Transcrições falsas por minuto/hora e número de palavras inseridas; WER é indefinido quando a referência tem zero palavras |
| Comandos | Matriz por `Pare`, A/B/C, novo assunto e encerramento; recall, precisão e falsos disparos em fala não relacionada |
| Backchannel | Interrupções falsas por ocorrência e por hora de bot falando; intenções reais perdidas pelo filtro |
| Fronteira | Conteúdo inicial/final omitido, turno prematuro, atraso após fim humano e quantidade de finalizações por frase |
| Retomada | Resposta preservada, trechos repetidos/omitidos, troca indevida de tema, necessidade de pedir “continue” |
| Tempo | p50/p95 e contagens: fim acústico→transcrição utilizável; fim acústico→turno liberado; comando→clear; turno→primeiro áudio local; quando medível,→reprodução remota |
| Operação | Timeout, reconexão, erro de API, vazio inesperado, ACK sem correspondência; CPU/GPU e fila sob concorrência prevista |

WER sozinho pode esconder falhas conversacionais e não distingue bem saídas alucinatórias de outros erros: [Frieske e Shi, 2024](https://arxiv.org/abs/2401.01572). Não somar percentis de estágios como se fossem o p95 total; medir cada resposta de ponta a ponta. Comparar diferenças pareadas nos mesmos casos, com reamostragem por chamada para respeitar correlação. Reportar falhas/timeouts no denominador e distinguir a latência dos sucessos da taxa de sucesso.

### Volume e incerteza

Os 14 recortes são um conjunto de regressão inicial, não um teste de aprovação. Mesmo zero falhas em 14 tentativas Bernoulli independentes daria limite superior unilateral de 95% de aproximadamente **19,3%** para a taxa de falha: `1 - 0.05^(1/n)`. A aproximação “regra de três” dá `3/n`; exige independência e não corrige seleção favorável dos casos. Referência original: [Hanley e Lippman-Hand, 1983](https://pubmed.ncbi.nlm.nih.gov/6827763/).

Como referência de planejamento, zero falhas em cerca de 300 oportunidades independentes permitiria um limite superior próximo de 1%. Repetir o mesmo `aham` gravado 300 vezes não cria 300 exemplos independentes de generalização. Para ruído contínuo, a unidade relevante pode ser hora: sob um modelo Poisson, zero falsos disparos em 30 h limita aproximadamente a 0,1/h com 95% de confiança. Essas são contas para dimensionar evidência, não metas de produto já acordadas. Para p95 estável, poucos turnos são insuficientes; publicar tamanho da amostra e intervalo, sem apresentar um extremo entre 14 itens como percentil confiável.

## 6. Experimentos e gates para o plano geral

| Experimento | Variável isolada | Gate antes de avançar |
| --- | --- | --- |
| E0 — congelar baseline | Manifesto/configuração, capturas, anotações e replay | Reproduzir os incidentes conhecidos ou explicar por que não são reproduzíveis |
| E1 — contrato manual | Deltas, `finalize`, `flush_done`, drain/época | Zero perda/duplicação nos testes determinísticos; ACK antigo não libera turno novo |
| E2 — fechamento | Política semântica e espera de confirmação | Cauda de frase preservada; comparar latência p50/p95 sem aumentar respostas prematuras |
| E3 — classificação curta | Contexto + evidência acústica versus regra de palavras | Reduzir falsas interrupções preservando comandos/agradecimentos reais no holdout |
| E4 — comandos | Gramática de intenção com abstenção; KWS ou segunda análise somente se necessário | Matriz completa de falsos positivos/negativos e atraso; não aprovar apenas por acertar `Pare` isolado |
| E5 — áudio | Um filtro ou parâmetro por vez | Ganho no STT e na intenção, sem degradação de voz fraca, B/C, nasalizações ou frases limpas |
| E6 — integração | Política vencedora + retomada + reprodução | V1 humana com casos positivos/negativos, ausência de repetição/omissão e rastreamento de áudio |

A otimização de ACK e turno deve respeitar a autoridade única definida na pesquisa de turnos. O runtime instalado já tem comportamento semântico implícito no Pipecat; primeiro torná-lo explícito e mensurável. Um eventual endpoint Auto substituiria a autoridade correspondente, depois de suporte PT-BR, contrato e acesso serem comprovados. Não empilhar decisões independentes de Smart Turn, silêncio fixo e Auto sem um contrato de precedência.

O plano inicial deve priorizar E0–E3. KWS, denoising e novos provedores ficam condicionados a falhas residuais identificadas, porque cada componente novo introduz latência, parâmetros e possíveis falsos negativos. A decisão final é uma comparação entre qualidade conversacional e tempo de resposta sob as mesmas condições, não a menor média HTTP de um reconhecedor.
