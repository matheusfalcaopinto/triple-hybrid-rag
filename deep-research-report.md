# Técnicas de IA para aplicações multimodais com RAG e Agentic RAG

## Resumo executivo

Este relatório sintetiza o estado da arte de RAG multimodal e Agentic RAG com foco em robustez, qualidade, custo e operacionalização, priorizando papers e documentações oficiais publicados entre 2022 e junho de 2026. A conclusão principal é que projetos de RAG de alto desempenho deixaram de ser “busca vetorial + prompt” e passaram a ser sistemas compostos, com parsing multimodal, recuperação híbrida, reranking, controle explícito de contexto, mecanismos de autocorreção, observabilidade e, cada vez mais, agentes com ferramentas e memória. Em documentos ricos em layout, tabelas, gráficos e imagens, abordagens de recuperação diretamente no espaço visual da página — como ColPali — já são competitivas e, em vários cenários, superiores a pipelines OCR-first tradicionais, especialmente quando há perda de estrutura visual no parsing textual. citeturn14search3turn19search4turn9search0turn38search1

O padrão técnico mais robusto, hoje, é um pipeline em camadas: ingestão multimodal com parsing orientado a layout; normalização e detecção de idioma; chunking semântico ou hierárquico; indexação híbrida sparse+dense; reranking com cross-encoder ou late interaction; empacotamento cuidadoso do contexto; geração ancorada com citações; e uma malha de avaliação contínua cobrindo recuperação, fidelidade, latência, custo, robustez a ruído e taxa de abstenção. Trabalhos como Self-RAG, CRAG, RAPTOR e Contextual Retrieval mostram que recuperação adaptativa, avaliação da qualidade dos documentos recuperados, sumarização hierárquica e contextualização de chunks reduzem falhas de recuperação e melhoram factualidade e coerência em tarefas complexas. citeturn38search0turn38search1turn8search0turn9search0

Para corpora multilíngues e multimodais, o melhor desenho raramente é “traduzir tudo para inglês” antes de indexar. Em vez disso, embeddings multilíngues fortes, como multilingual E5, BGE-M3 e jina-embeddings-v3, tendem a preservar melhor nuances semânticas e reduzir drift introduzido por tradução; tradução automática continua útil como fallback, expansão de consulta ou camada paralela para idiomas com baixa cobertura. Para vídeo e áudio, a prática que mais se sustenta em produção continua sendo indexação dual: transcrição/ASR e legendas para recall textual, combinadas a embeddings multimodais ou audio-text/video-text para cobrir sinais não verbais e cenários de busca cruzada entre modalidades. citeturn11search3turn14search0turn11search6turn15search0turn15search2

No plano de infraestrutura, não existe um único “melhor” banco vetorial. FAISS continua excelente como biblioteca de base e benchmark; Milvus e Weaviate avançaram muito em multi-vector e compressão; OpenSearch tornou-se especialmente forte quando o requisito é unificar texto completo, filtros, neural sparse, RRF e operação em ecossistemas de busca; Pinecone simplifica bastante o caminho gerenciado e integrou melhor sparse, dense, full-text e reranking. A escolha correta depende mais de perfil de consulta, SLO, multi-tenant, filtros e governança do que apenas de QPS bruto. citeturn16search12turn20search14turn19search3turn16search2turn18search9

Para orquestração agentic, a tendência mais sólida não é maximizar autonomia, mas explicitar controle. Frameworks e padrões modernos enfatizam workflows stateful, limites de custo e iterações, seleção disciplinada de ferramentas, memória curta bem delimitada, logs estruturados e defesas contra prompt injection e ferramentas inseguras. Em 2026, isso aparece tanto nas recomendações da Anthropic para agentes efetivos e MCP quanto em frameworks como LangGraph, LlamaIndex Workflows, Haystack e no reposicionamento do ecossistema Microsoft, com AutoGen em maintenance mode e o novo Microsoft Agent Framework como sucessor. citeturn9search5turn9search8turn26search12turn26search3turn26search21turn26search2turn26search8

Em produção, os ganhos mais consistentes costumam vir menos de trocar o LLM gerador e mais de melhorar recuperação, contexto e serving: batching contínuo, prefix/prompt caching, compressão vetorial, air-gapped embedding serving quando necessário, trilhas de observabilidade e suites de avaliação automatizada. vLLM, TensorRT-LLM, Hugging Face TEI e runtimes quantizados como llama.cpp são hoje componentes-chave para equilibrar throughput, latência, custo e soberania de dados. citeturn31search0turn31search1turn31search17turn32search1turn32search8turn31search3

## Estado da arte e princípios de projeto

RAG moderno deve ser entendido como um sistema de recuperação condicionada, não como um simples truque de prompt. Em avaliações amplas, BEIR consolidou-se como benchmark de generalização zero-shot e mostrou que BM25 segue sendo um baseline robusto, enquanto re-ranking e late interaction tendem a dominar em qualidade, porém com custo computacional mais alto. MTEB mostrou que não há um método universalmente dominante para embeddings em todas as tarefas, e MMTEB ampliou essa conclusão para cenários multilingues em larga escala, cobrindo mais de 500 tarefas e 250+ idiomas. citeturn23search0turn22search3turn33search1turn33search8

Para aplicações RAG, isso implica um princípio central: separar metas de recall, precision e grounded generation. Dense retrieval melhora cobertura semântica; sparse retrieval ainda captura melhor termos raros, números, códigos e entidades literais; rerankers aumentam precisão sem exigir indexação extremamente cara; e o gerador deve operar com orçamento de contexto, política de citação e mecanismos de fallback. O benchmark RGB formalizou parte dessa intuição ao avaliar robustez a ruído, rejeição de negativas, integração de informação e robustez contrafactual, expondo gargalos que não aparecem em métricas tradicionais de QA. citeturn22search10turn23search0

A fronteira recente caminha para recuperação adaptativa. Self-RAG introduz a ideia de o próprio modelo decidir quando recuperar e quando refletir sobre o que recuperou; CRAG adiciona um avaliador leve da qualidade dos documentos recuperados e aciona buscas suplementares quando a recuperação falha; RAPTOR organiza a base em árvore de resumos hierárquicos para melhorar perguntas que exigem síntese global; e a proposta de Contextual Retrieval da Anthropic combina contextual embeddings, contextual BM25 e reranking, reportando grande redução de falhas de recuperação. citeturn38search0turn38search1turn8search0turn9search0

Outro princípio que mudou entre 2024 e 2026 é o de “engenharia de contexto”. Em vez de só escolher um prompt, sistemas robustos administram qual contexto entra, em que ordem entra, como é comprimido, quando é descartado e como é auditado. A Anthropic formalizou isso em textos sobre context engineering para agentes; na prática, o tema converge com packing de chunks, deduplicação, reorder para long context, memória de curto prazo e limites explícitos de tool use. citeturn9search1turn9search5

```mermaid
flowchart LR
    A[Fontes multimodais<br/>PDF, DOCX, HTML, imagem, áudio, vídeo] --> B[Parsing e extração<br/>texto, layout, tabelas, metadados]
    B --> C[Normalização<br/>limpeza, idioma, tradução opcional]
    C --> D[Representações paralelas<br/>chunks textuais + páginas/imagens + ASR]
    D --> E[Indexação híbrida<br/>dense + sparse + multi-vector + metadados]
    Q[Consulta do usuário] --> R[Rewrite e decomposição]
    R --> S[Recuperação multiestágio]
    E --> S
    S --> T[Reranking e filtragem]
    T --> U[Empacotamento de contexto<br/>orçamento, diversidade, citações]
    U --> V[LLM / VLM gerador]
    V --> W[Resposta ancorada<br/>com citações/abstenção]
    W --> X[Avaliação online<br/>feedback, drift, tracing]
```

O diagrama acima representa o padrão que mais frequentemente entrega qualidade consistente em multimodal RAG: múltiplas representações por documento, recuperação em várias camadas e observabilidade pós-resposta. Ele é coerente com os avanços em Contextual Retrieval, RAPTOR, Self-RAG, ColPali e com as arquiteturas stateful promovidas por LangGraph, LlamaIndex Workflows e Haystack. citeturn9search0turn8search0turn38search0turn14search3turn26search12turn26search3turn26search21

## Ingestão e preparação multimodal

Em aplicações multimodais, a decisão de maior impacto costuma vir antes do embedding: como interpretar o documento bruto. Para PDFs nativos, extração de texto e layout estruturado costuma ser suficiente; para scans ruins, manuscritos, formulários e documentos com tabelas complexas, é necessário combinar OCR, análise de layout, normalização de imagem e preservação de metadados espaciais. Serviços gerenciados como Azure Document Intelligence, Google Document AI e AWS Textract declaradamente oferecem extração de texto, layout, tabelas e, em graus diferentes, manuscrito; já famílias de modelos como LayoutLMv3, Donut e Nougat representam a direção acadêmica e open-source: layout-aware encoding, OCR-free document understanding e parsing especializado para artigos acadêmicos. citeturn4search0turn4search1turn4search2turn4search5turn4search17turn4search9turn36search12turn36search0

A principal mudança prática entre 2024 e 2026 foi a maturação de pipelines “visual-first” para documentos ricos. Em vez de reduzir um PDF a texto linearizado, sistemas como ColPali tratam a página renderizada como objeto de recuperação e produzem embeddings multi-vector diretamente da imagem da página. Isso simplifica vários casos difíceis — tabelas, gráficos, fórmulas, anotações, disposição espacial — e reduz a dependência de OCR perfeito. Em paralelo, MIRACL-VISION mostra que a avaliação multilíngue de recuperação visual ainda está atrás da recuperação textual, então o melhor desenho hoje é híbrido: texto estruturado + representação visual da página, não exclusão mútua. citeturn14search3turn19search4turn34search6

Na preparação, três operações continuam decisivas. A primeira é o saneamento visual: remoção de ruído, correção de rotação, binarização/adaptive threshold quando apropriado, recorte de margens e normalização de resolução, principalmente para scans. A segunda é a normalização linguística: detecção de idioma com modelos leves e, só quando necessário, tradução ou expansão de consulta. A terceira é a preservação de estrutura: guardar page_id, bbox, ordem de leitura, bloco, tabela, figura e relação entre chunks. Quando isso é perdido cedo, o restante do pipeline compensa mal. Em cenários multilíngues, fastText e a família NLLB/FLORES continuam úteis como infraestrutura de language ID e tradução, mas não substituem embeddings multilíngues fortes. citeturn5search0turn5search2turn5search5turn5search7

A seguir, uma síntese das opções de ingestão/OCR mais relevantes para RAG multimodal. “Custo” é qualitativo: **baixo** = CPU ou pipeline simples; **médio** = 1 GPU/API gerenciada leve; **alto** = parsing visual/LLM/VLM e múltiplas passagens.

| Opção | Melhor uso | Pontos fortes | Limitações | Custo típico | Maturidade estimada | Notas de implementação |
|---|---|---|---|---|---|---|
| Azure Document Intelligence | formulários, PDFs corporativos, manuscrito, layout | extrai texto, estrutura, tabelas e manuscrito; reduz trabalho de engenharia documental | lock-in e custo recorrente; flexibilidade menor que pipeline próprio | Médio | Alta | Excelente para PoC e corpora empresariais heterogêneos |
| Google Document AI | OCR corporativo e layout complexo | OCR com layout e avaliação de qualidade; ampla cobertura de idiomas | custo recorrente; integração e governança dependem do ecossistema cloud | Médio | Alta | Bom quando busca, storage e ML já vivem em GCP |
| AWS Textract | formulários, tabelas, documentos escaneados | foco forte em texto, handwriting, forms e tables | menos flexível para tarefas visuais além de OCR/IDP clássico | Médio | Alta | Natural em stacks AWS com S3/Lambda/EventBridge |
| Layout-aware encoder | documentos em que posição importa | preserva sinais espaciais e relacionais entre texto e layout | exige pipeline próprio, treinamento/adaptação e OCR/parsing coerente | Médio–Alto | Alta na pesquisa, média em produto | Ideal para KIE, contratos, faturas, compliance |
| Donut | documentos com estrutura complexa e OCR-free parsing | evita OCR tradicional e modela parsing fim a fim | custo maior e generalização depende do domínio | Alto | Média | Útil quando OCR clássico destrói a estrutura do documento |
| Nougat | papers e PDFs científicos | especializado em documentos acadêmicos e fórmulas | domínio estreito; não é parser universal enterprise | Médio–Alto | Média | Valioso para bases científicas e patentes |
| ColPali class | PDFs ricos visualmente, search por página | preserva tabelas, gráficos e layout sem linearização agressiva | storage e busca multi-vector mais caros; avaliação multilíngue visual ainda evolui | Alto | Média–Alta | Melhor como índice paralelo ao textual, não substituto único |

Base técnica e documental da tabela: Azure, Google e AWS documentam OCR com layout/tabelas/manuscrito; LayoutLMv3, Donut e Nougat representam as linhas acadêmicas de compreensão documental; ColPali e integrações em Weaviate/Milvus mostram a virada visual-first para RAG documental. citeturn4search0turn4search1turn4search2turn4search5turn4search17turn4search9turn36search12turn36search0turn14search3turn19search4turn20search4

Em chunking, a recomendação prática é abandonar um único método universal. **Overlap fixo** ainda é útil como baseline; **semantic chunking** reduz cortes no meio de ideias; **sentence-window retrieval** melhora precisão local sem perder vizinhança; **chunking recursivo** funciona bem como default genérico; **chunking hierárquico** e **RAPTOR** são melhores quando a consulta pede síntese de documento inteiro ou raciocínio multi-hop; e **chunking adaptativo** deve usar informação de layout, delimitação semântica e densidade informacional, não apenas contagem de tokens. LlamaIndex, LangChain e Haystack já expõem primitivas formais para splitters semânticos, recursivos e sentence windows. citeturn10search2turn10search5turn10search10turn10search14turn8search2turn8search10turn10search3turn10search15turn8search0

## Recuperação eficiente

A recuperação de alta qualidade em 2026 é quase sempre multiestágio. O primeiro estágio maximiza recall com dense, sparse ou híbrido; o segundo melhora precisão com reranking; o terceiro controla diversidade, redundância, orçamento de tokens e ordem do contexto. Em corpora relativamente pequenos — a Anthropic cita a faixa de até cerca de 200 mil tokens como caso onde às vezes se pode incluir toda a base no prompt — RAG pode ser desnecessário. Acima disso, a recuperação continua valendo, mas precisa ser desenhada com disciplina. citeturn9search0

Em embeddings textuais, três famílias se destacam. OpenAI `text-embedding-3-small` e `text-embedding-3-large` oferecem bom desempenho geral, suporte multilíngue melhorado e um parâmetro de encurtamento dimensional, além de saídas L2-normalizadas; multilingual E5 permanece uma referência open-source muito forte em retrieval multilíngue; BGE-M3 unifica dense, sparse e multi-vector no mesmo modelo, com suporte a mais de 100 idiomas e janelas longas; e jina-embeddings-v3 empurra o eixo de long context e task-specific adapters via LoRA. A implicação prática é clara: em vez de um “embedding único”, o sistema ideal escolhe embedding conforme papel operacional — recall denso, sparse neural, multi-vector ou compressão. citeturn13search0turn12search0turn11search3turn14search0turn14search11turn11search6turn11search21

No multimodal, não há um vencedor universal. Para imagem-texto geral, SigLIP e SigLIP 2 são referências fortes; ImageBind é importante por unificar seis modalidades em um espaço comum; CLAP faz o mesmo para áudio-texto; e ColPali tornou-se particularmente importante em recuperação de documentos visuais. Para vídeo, a prática mais robusta ainda é combinar keyframes, ASR/legendas e embeddings multimodais; LanguageBind é um exemplo de pretraining language-centric que estende vídeo-linguagem para múltiplas modalidades. citeturn15search1turn15search5turn15search0turn15search2turn15search3turn14search3

A tabela seguinte resume modelos e famílias de embeddings relevantes para RAG multimodal.

| Modelo ou família | Modalidade principal | Vantagem principal | Limitação principal | Custo típico | Maturidade estimada | Melhor encaixe |
|---|---|---|---|---|---|---|
| OpenAI `text-embedding-3-large` | texto/código | alta qualidade geral, bom multilinguismo, encurtamento por `dimensions` | fechado/API; não cobre imagem/áudio | Médio | Alta | RAG corporativo generalista |
| multilingual E5 | texto multilíngue | forte baseline open-source em retrieval multilíngue | não unifica sparse e multi-vector | Baixo–Médio | Alta | corpora multilíngues e on-prem |
| BGE-M3 | texto multilíngue | dense + sparse + multi-vector no mesmo backbone; 8k tokens | tuning operacional mais complexo | Médio | Alta | híbrido de alta densidade e long-doc retrieval |
| jina-embeddings-v3 | texto multilíngue | ótimo long-context; adapters LoRA por tarefa | modelo relativamente pesado | Médio–Alto | Média–Alta | bases longas e retrieval especializado |
| SigLIP 2 | imagem-texto | encoder visual-linguístico multilíngue moderno | menos específico para PDFs do que ColPali | Médio–Alto | Alta | busca multimodal geral |
| ImageBind | imagem, texto, áudio, depth, thermal, IMU | espaço único entre seis modalidades | nem todo caso de produção precisa essa universalidade | Alto | Média–Alta | busca cross-modal e cenários experimentais |
| CLAP | áudio-texto | retrieval e classificação audio-texto | cobertura de fala/estilo depende do domínio | Médio | Média–Alta | busca em áudio e sound events |
| ColPali | páginas de documentos | preserva layout visual e supera pipelines OCR em muitos PDFs ricos | custo de multi-vector e armazenamento | Alto | Média–Alta | PDFs, relatórios, papers, formulários visuais |

Fontes-base da tabela: OpenAI embeddings v3 e FAQ; multilingual E5; BGE-M3; jina-embeddings-v3; SigLIP/SigLIP 2; ImageBind; CLAP; ColPali. citeturn13search0turn12search0turn11search3turn14search0turn11search6turn15search1turn15search5turn15search0turn15search2turn14search3

Em indexação, FAISS segue como bloco fundamental: busca, clustering, compressão e transformação vetorial, com suporte forte a GPU e técnicas como IVF, PQ e HNSW. Milvus e Weaviate encapsulam várias dessas estratégias com operação distribuída, filtros e, agora, suporte mais explícito a multi-vector; OpenSearch adiciona a vantagem de conviver nativamente com BM25, full-text e search pipelines; Pinecone vem empurrando um desenho mais unificado para dense, sparse, full-text e rerank em modo gerenciado. A escolha técnica correta depende do tipo de representação: embeddings únicos, sparse+dense, ou multi-vector tardio ao estilo ColBERT/ColPali. citeturn16search12turn16search0turn17search11turn20search14turn19search3turn18search9

| Sistema | Natureza | Pontos fortes | Pontos fracos | Recursos relevantes para RAG | Melhor uso |
|---|---|---|---|---|---|
| FAISS | biblioteca | excelente para benchmark, pesquisa e embeddings densos em larga escala; forte em compressão | não resolve sozinho multi-tenant, auth, observabilidade e full-text | IVF, PQ, HNSW, GPU | motores customizados e protótipos controlados |
| Milvus | DB vetorial open-source | muitos índices, multi-vector hybrid search, compressão HNSW_PQ/HNSW_SQ/IVF_PQ | maior complexidade operacional que SaaS puro | dense+sparse, multi-vector, filtros, Lite local | produção open-source e alta escala |
| Weaviate | DB vetorial open-source/clou d | hybrid search BM25+vector, named vectors, multi-vector e bom DX | tuning e schema podem ficar sofisticados | hybrid, named vectors, compressão, ColBERT/ColPali | RAG com múltiplas representações por objeto |
| OpenSearch | engine de busca + vetor | full-text, filtros, neural sparse, hybrid query, RRF | operação é mais “search engineering” que “vector-native” | BM25, sparse neural, dense, RRF, pipelines | RAG empresarial com busca híbrida forte |
| Pinecone | DB vetorial gerenciado | simplicidade operacional, serverless, dense+sparse+full-text+rera nk | menor controle fino do stack interno | dense/sparse/full-text, rerank, serverless scaling | equipes que priorizam time-to-production |

Base documental da tabela: FAISS; índices e busca híbrida de Milvus; hybrid, named vectors e multi-vector de Weaviate; hybrid search, neural sparse e RRF em OpenSearch; indexação serverless e campos dense/sparse/full-text no Pinecone. citeturn16search12turn16search8turn17search11turn20search14turn20search1turn19search3turn19search18turn19search22turn16search2turn16search6turn16search14turn18search9turn18search1

A recomendação prática com melhor relação custo-benefício hoje é: **dense + sparse no primeiro estágio, reranker no segundo, MMR/diversificação no terceiro**. BGE-M3 é tecnicamente atraente porque produz sinais dense, sparse e multi-vector no mesmo backbone; OpenSearch, Weaviate e Milvus já acomodam bem essa lógica; e Contextual Retrieval reforça que contextualizar o chunk antes da indexação pode mexer tanto com dense quanto com BM25. citeturn14search0turn16search2turn19search3turn20search1turn9search0

## Geração aterrada, fusão multimodal e Agentic RAG

Depois da recuperação, o segundo maior erro em RAG é desperdiçar contexto. Contexto demais aumenta custo e ruído; contexto de menos prejudica grounding. O melhor padrão atual é montar o contexto por orçamento e função: evidência primária primeiro, diversidade temática em seguida, janelas de vizinhança para preservar localidade, e compressão semântica quando o orçamento aperta. Em bases muito longas, sumarização hierárquica e retrieval por diferentes níveis de abstração, como em RAPTOR, tendem a superar uma pilha plana de chunks locais. citeturn8search0turn8search8turn8search2turn10search14

Mitigação de alucinação deixou de ser apenas “diga para o modelo responder só com a base”. Os métodos mais sólidos combinam ao menos cinco controles: recuperação adaptativa; avaliação ou filtragem da qualidade da evidência; política de citação; detecção de “unanswerable”; e possibilidade de abstenção ou reconsulta. Self-RAG e CRAG endereçam diretamente os dois primeiros; ReAct e Toolformer justificam o uso de busca e ferramentas quando o raciocínio interno é insuficiente; e a própria Anthropic enfatiza agentes aumentados por retrieval, tools e memory como bloco arquitetural central. citeturn38search0turn38search1turn39search0turn39search1turn9search5

Em fusão multimodal, a escolha arquitetural depende da tarefa. **Early fusion** é mais natural quando as modalidades entram juntas desde a codificação; **late fusion** é operacionalmente mais simples e costuma ser melhor quando texto, imagem, áudio e vídeo precisam de pipelines independentes; **cross-attention** é a ponte mais clássica entre encoder visual e LM textual, como em Flamingo; **adapters/Q-Former** são o caminho de menor custo para acoplar backbones congelados, como em BLIP-2; e **LoRA/QLoRA** continuam sendo as estratégias mais práticas de adaptação eficiente quando algum ajuste fino é necessário, inclusive em encoders e módulos multimodais. citeturn35search1turn36search0turn37search0turn37search1

O padrão mais robusto para sistemas multimodais reais costuma ser **late fusion com roteamento dinâmico**. Em PDFs ricos, por exemplo, faça retrieval textual e retrieval visual em paralelo, una os candidatos, reranque com sinal textual e/ou visual e só então monte o prompt do gerador. Para áudio e vídeo, faça algo equivalente: ASR/captions como backbone de recall, embeddings multimodais como resgate de semântica não textual, e VLM/LLM como sintetizador final. Isso minimiza dependência de um único encoder universal e facilita observabilidade por modalidade. citeturn14search3turn15search0turn15search2turn15search3

Para agentic RAG, a melhor prática em 2026 é workflow explícito, não autonomia irrestrita. LangGraph se posiciona como infraestrutura low-level para workflows stateful e duradouros; LlamaIndex Workflows estrutura a lógica de aplicação como fluxo orientado a eventos e steps; Haystack enfatiza pipelines modulares com controle explícito sobre retrieval, routing, memory e generation; Anthropic trata ferramentas, MCP e context engineering como peças centrais; e a própria OpenAI, em sua plataforma de agentes, organiza a proposta em “criar, ground e otimizar” agentes. O dado importante e realmente novo é a mudança no ecossistema Microsoft: AutoGen foi para maintenance mode, e o Microsoft Agent Framework passou a ser o sucessor unificando ideias de AutoGen e Semantic Kernel. citeturn26search12turn26search20turn26search3turn26search17turn26search21turn9search8turn9search5turn28search4turn26search2turn26search8

| Framework ou padrão | Característica principal | Vantagem | Limitação | Maturidade estimada | Melhor uso |
|---|---|---|---|---|---|
| LangGraph | grafo stateful low-level | alto controle, bom para agentes long-running e multiagente | curva de projeto maior | Alta | agentes de produção com estado explícito |
| LlamaIndex Workflows | fluxo orientado a eventos/steps | integra bem ingestão, retrieval e workflows documentais | ecossistema mais opinionado em torno do stack LlamaIndex | Alta | document agents e RAG customizável |
| Haystack | pipelines modulares e agentes | arquitetura transparente e forte em produção Python | menos “agent-native” que grafos especializados | Alta | RAG modular com forte controle de componentes |
| Anthropic MCP + Managed Agents | protocolo e ferramentas para integrar contexto externo | padroniza conexão com ferramentas e fontes | ainda depende de desenho rigoroso de segurança e contexto | Alta | agentes tool-using com ecossistema heterogêneo |
| OpenAI platform for agents | builder/SDK + grounding + evals | caminho integrado e rápido para agentes produtivos | aderência a ecossistema e APIs específicas | Alta | times que querem reduzir integração manual |
| AutoGen | framework multiagente clássico | legado forte em pesquisa multiagente | maintenance mode | Média | legado e referenciação de padrões |
| Microsoft Agent Framework | sucessor de AutoGen/Semantic Kernel | une padrões single/multi-agent com estado, filtros e telemetria | ecossistema ainda consolidando adoção | Média–Alta | empresas padronizadas em Microsoft |

Base documental da tabela: LangGraph, LlamaIndex Workflows, Haystack, Anthropic MCP e textos de agentes, OpenAI API platform em pt-BR, AutoGen e Microsoft Agent Framework. citeturn26search12turn26search3turn26search21turn9search8turn9search5turn28search4turn26search2turn26search8

Um esqueleto de implementação que costuma funcionar bem em produção é o seguinte:

```python
def answer(query, user_ctx):
    q1 = rewrite_and_decompose(query, user_ctx)
    c_dense = dense_retriever.search(q1, top_k=80)
    c_sparse = sparse_retriever.search(q1, top_k=80)
    c_visual = page_retriever.search(q1, top_k=20)   # opcional, PDFs ricos
    candidates = reciprocal_rank_fusion(c_dense, c_sparse, c_visual)
    candidates = reranker.rank(query=q1, docs=candidates)[:12]
    context = pack_context(
        docs=candidates,
        token_budget=12000,
        diversify=True,
        include_citations=True,
    )
    if not answerability_classifier(query, context):
        return abstain("Base insuficiente para responder com segurança.")
    return grounded_generator.generate(query, context=context)
```

Esse padrão reflete o que a literatura e a prática mais recente sugerem: recuperação multiestágio, fusão de sinais heterogêneos, reranking supervisionado, orçamento explícito de contexto e política de abstenção. citeturn16search6turn21search15turn14search3turn38search0turn38search1

## Grafos de conhecimento, avaliação e benchmarks

Knowledge graphs voltaram ao centro do debate porque RAG vetorial puro é frágil para relações explícitas, restrições, temporalidade e multi-hop reasoning. Microsoft GraphRAG organiza o pipeline como extração de entidades/relacionamentos, construção de comunidades e resumos hierárquicos; Neo4j consolidou um pacote oficial de GraphRAG em Python; e a linha KG²RAG mostra academicamente como usar grafos para expandir e reorganizar chunks recuperados, aumentando diversidade e coerência do contexto final. citeturn25search0turn25search4turn25search1turn25search6

A integração mais útil, na prática, não é “substituir vetor por grafo”, mas combinar os dois. Vetores recuperam semântica difusa e linguagem natural; grafos oferecem restrições, traversal, vizinhança factual, agregação e explicabilidade estrutural. Em domínios regulatórios, jurídicos, biomédicos, supply chain e dados mestres, GraphRAG tende a justificar o custo adicional; em FAQs, help centers e suporte de produto, o ganho nem sempre paga a complexidade. citeturn25search4turn25search7turn25search6

Avaliação séria de RAG precisa ser fatiada por camada. Para retrieval, BEIR continua essencial para robustez zero-shot; MIRACL é crítico em multilíngue; MTEB e MMTEB medem a qualidade dos embeddings em mistura de tarefas; e BEIR, MMTEB e MIRACL juntos dão um retrato muito melhor do que apenas “accuracy final”. Para geração, RGB é importante porque mede robustez a ruído, rejeição e contrafactuais, enquanto RAGAs e ARES se consolidaram como frameworks de avaliação automatizada de relevância de contexto, fidelidade e relevância de resposta. citeturn23search0turn34search0turn22search3turn33search1turn22search10turn22search8turn22search1

Em multimodal, os benchmarks corretos dependem do tipo de conhecimento. **DocVQA** e os desafios DocVQA avaliam entendimento de documentos; **ChartQA** cobre gráficos e raciocínio visual-lógico; **OCRBench v2** é hoje uma referência muito mais ampla para OCR, localização de texto, manuscrito e raciocínio sobre texto visual; **MMMU** mede entendimento multimodal “acadêmico” e raciocínio disciplinar; e **M-BEIR** é particularmente importante para retrieval multimodal instruído. Para recuperação visual multilíngue, MIRACL-VISION é um benchmark muito promissor, mas também sinaliza que o gap entre retrieval textual e retrieval visual multilíngue ainda está longe de resolvido. citeturn24search10turn24search3turn24search1turn24search13turn24search0turn23search10turn23search15turn34search6

Uma suite de métricas realmente útil em produção deveria incluir, ao mínimo: **Recall@k / nDCG@10 / MRR** para retrieval; **faithfulness**, **answer relevance** e **citation correctness** para geração; **negative rejection** e **abstention F1**; **latência p50/p95/p99**; **custo por consulta**; **drift** de distribuição de idioma, entidade e tipo documental; e **robustez** a ruído, documentos conflitantes, chunks irrelevantes e ataques de prompt injection. Em outras palavras: benchmark offline + shadow eval + online eval + tracing. citeturn23search0turn22search10turn22search1turn22search8turn29search2turn30search5

## Produção, deployment, ferramentas e roadmap

No runtime, serving importa tanto quanto o modelo. vLLM tornou-se particularmente importante porque combina PagedAttention, batching contínuo, chunked prefill e prefix caching; TensorRT-LLM é o caminho mais forte para inferência de LLMs em NVIDIA com otimizações agressivas; Hugging Face TEI fornece serving eficiente de embeddings e rerankers, inclusive com opção air-gapped; e llama.cpp continua estratégico para edge e on-prem com GGUF e quantização. A consequência prática é que engenharia de serving agora faz parte do desenho do próprio RAG, não é uma etapa posterior de DevOps. citeturn31search0turn31search1turn31search17turn32search0turn32search1turn32search8turn31search3

Em segurança e conformidade, três camadas são indispensáveis. A primeira é regulatória: no Brasil, a LGPD segue sendo a âncora legal e a ANPD é a autoridade responsável pela proteção de dados pessoais. A segunda é de governança de risco: o NIST AI RMF e seu perfil para GenAI oferecem um arcabouço claro de Govern, Map, Measure e Manage. A terceira é específica de LLM applications: a OWASP consolidou riscos como prompt injection, insecure output handling, poisoning, model DoS, supply-chain e excessive agency. Para Agentic RAG, isso significa sandboxing de ferramentas, allow-lists, separação entre instruções de sistema e conteúdo recuperado, red teaming com documentos maliciosos, criptografia, masking de PII e trilha auditável ponta a ponta. citeturn29search4turn29search12turn29search0turn30search0turn30search1turn30search2turn30search5turn29search2turn29search10

Ferramentas e bibliotecas formam hoje um stack relativamente estável. LlamaIndex segue forte em documentação, retrieval customizável e workflows documentais; Haystack em pipelines transparentes e produção Python; LangGraph no eixo stateful/agentic; Milvus, Weaviate, OpenSearch e Pinecone como principais escolhas de infraestrutura vetorial/híbrida; Hugging Face como camada chave de modelos e serving aberto; Anthropic e OpenAI como plataformas particularmente completas para tool use, grounding, agents e evals. Há também documentação oficial em português em parte desse ecossistema, especialmente para OpenAI, GraphRAG explicativos e temas regulatórios brasileiros, o que ajuda equipes locais na governança e adoção. citeturn10search4turn26search21turn26search12turn20search10turn19search11turn16search2turn18search1turn32search1turn9search8turn28search4turn25search12turn12search1turn29search0

A tabela de rerankers abaixo resume as opções mais úteis hoje:

| Reranker | Tipo | Vantagem principal | Limitação principal | Custo típico | Melhor uso |
|---|---|---|---|---|---|
| Cross-Encoder class via SentenceTransformers | cross-encoder | baseline sólido e open-source | janela curta e latência maior que bi-encoder | Médio | top-20 a top-200 candidatos |
| BGE-reranker-v2-m3 | cross-encoder multilíngue | forte em cenários multilíngues e fácil de integrar com BGE stack | custo cresce com lote e comprimento | Médio | retrievers BGE/M3 e corpora multilíngues |
| Jina Reranker v2 multilingual | cross-encoder multilíngue | foco em precisão cross-language | modelo relativamente pesado | Médio–Alto | enterprise search multilíngue |
| Cohere Rerank | API reranker | ótima precisão com integração simples; lida bem com docs longos | fechado e dependente de API | Médio | produção gerenciada |
| Pinecone rerank-v0 | API reranker | integrado ao fluxo Pinecone e otimizado para RAG | fechado e ecossistema específico | Médio | stacks Pinecone end-to-end |
| ColBERTv2 / PLAID class | late interaction | qualidade muito alta mantendo escalabilidade melhor que cross-encoder puro | storage e serving mais complexos | Alto | search de alta exigência e multi-vector |

Base documental da tabela: SentenceTransformers retrieve-rerank e Cross-Encoders; BGE reranker docs; Jina reranker v2; Cohere Rerank; Pinecone rerank; ColBERTv2 e PLAID. citeturn21search15turn21search3turn21search0turn21search4turn21search1turn21search5turn21search2turn21search6turn21search14turn18search2turn18search12turn14search2turn14search15

Finalmente, um roadmap de implementação minimamente realista para um projeto “sem restrições explícitas de orçamento e latência”, mas com ambição acadêmica e produtiva, seria este:

| Fase | Objetivo | Entregáveis | Riscos principais | Critérios mensuráveis |
|---|---|---|---|---|
| Base documental | escolher parsing, esquema de metadados, gold set | parser textual + layout; 200–500 queries gold | parser destruir layout ou metadados | cobertura documental >95%; erro manual aceitável |
| Retrieval baseline | construir sparse+dense + filtros | BM25/híbrido + embedding baseline | avaliar só no end-to-end e esconder gargalos | Recall@20, nDCG@10 e latência baseline |
| Multiestágio | adicionar reranking e packing | retrieve-rerank + política de abstenção | melhoria aparente com custo explosivo | ganho consistente em faithfulness e citation accuracy |
| Multimodal real | indexar páginas/imagens, ASR, tabelas | índice visual paralelo e benchmarks DocVQA/ChartQA | storage/custo multi-vector | melhora mensurável em PDFs ricos e consultas visuais |
| Agentic seguro | tool use, decomposição e memória curta | roteamento de ferramentas, limites, guardrails | prompt injection e tool misuse | taxa de sucesso de tarefas multi-step; zero incidentes críticos |
| Observabilidade e hardening | tracing, drift, segurança, LGPD | dashboards, red team, controles de PII | regressões silenciosas | p95 estável, custo/consulta controlado, drift detectado |

```mermaid
flowchart LR
    T0[Entrada do ativo] --> T1[Render e parsing]
    T1 --> T2[Pré-processamento visual e textual]
    T2 --> T3[Detecção de idioma e tradução opcional]
    T3 --> T4[Chunking e metadados estruturais]
    T4 --> T5[Embeddings textuais e/ou visuais]
    T5 --> T6[Indexação híbrida]
    T6 --> T7[Consulta e rewrite]
    T7 --> T8[Retrieval multiestágio]
    T8 --> T9[Reranking]
    T9 --> T10[Empacotamento de contexto]
    T10 --> T11[Geração com grounding]
    T11 --> T12[Avaliação, tracing e feedback]
```

## Questões em aberto e limitações

Há três incertezas importantes que continuam abertas. A primeira é a lacuna entre retrieval textual e retrieval visual multilíngue: MIRACL-VISION sugere que ainda existe espaço grande para modelos visuais multilíngues alcançarem a robustez de pipelines textuais. A segunda é a transferência de benchmarks para produção: BEIR, MMTEB, OCRBench v2 e MMMU são essenciais, mas nenhum substitui suites internas com documentos, ruídos e políticas reais do domínio. A terceira é a paisagem de agentes, que continua mudando rapidamente; em 2026, por exemplo, a transição de AutoGen para Microsoft Agent Framework já alterou o mapa de maturidade do ecossistema. citeturn34search6turn23search0turn33search1turn24search1turn24search0turn26search2turn26search8

Também vale explicitar o que **não** está resolvido por este relatório. Eu priorizei fontes primárias, papers e documentação oficial; por isso, alguns OCR engines open-source amplamente usados no mercado não aparecem aqui com o mesmo nível de detalhe comparativo que serviços gerenciados, modelos acadêmicos de parsing documental e stacks vetoriais. Além disso, alegações de desempenho de fornecedores foram tratadas como claims documentados, não como benchmarks independentes reproduzidos neste texto. Ainda assim, o conjunto de evidências reunido é suficiente para uma decisão técnica robusta sobre arquitetura, ordem de prioridades e roadmap de P&D/engenharia. citeturn4search0turn4search1turn4search2turn16search12turn19search3turn18search1