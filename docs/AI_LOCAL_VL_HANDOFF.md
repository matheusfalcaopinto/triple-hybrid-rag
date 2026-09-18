# Prompt para o agente do ai-local

Corrija o suporte visual dos modelos Nemotron no projeto `/mnt/nvme1tb/repos/ai-local`, preservando o trabalho existente. O consumidor sera o Triple-Hybrid RAG, em `/mnt/nvme1tb/repos/triple-hybrid-rag`. Trabalhe no ai-local; as adaptacoes do RAG estao sendo feitas separadamente.

## Objetivo e uso previsto

O RAG tera um fluxo local simples: o usuario envia arquivos pelo dashboard; o backend extrai texto, aplica OCR quando necessario e indexa texto e imagens. Um agente pesquisa esse corpus por MCP somente leitura e usa seu proprio LLM para responder com as evidencias.

O RAG usara exclusivamente `http://127.0.0.1:8000` e estes modelos:

- Embeddings: `nvidia/llama-nemotron-embed-vl-1b-v2`.
- Reranking: `nvidia/llama-nemotron-rerank-vl-1b-v2`.
- OCR: `lightonai/LightOnOCR-2-1B`.

O embedding deve indexar passagens de texto e o conteudo visual de imagens/paginas. Consultas textuais devem encontrar ambos no espaco de recuperacao do modelo. O reranker deve receber a consulta textual e candidatos de texto, imagem ou texto com imagem. O OCR fornece texto adicional de paginas escaneadas; nao substitui o processamento dos pixels pelos modelos VL.

O ai-local nao precisa implementar ingestao, PostgreSQL, MCP, geracao de respostas, grafos ou agentes. Esses componentes pertencem ao consumidor.

## Problemas reproduzidos em 15/09/2026

As verificacoes abaixo foram feitas no servidor em execucao, usando arquivos pequenos e sinteticos, sem reiniciar nem reconfigurar o ai-local:

1. `POST /v1/embeddings` com texto e o modelo exigido retornou HTTP 200, identificou o modelo correto e produziu vetores finitos, nao nulos e normalizados de **2048 dimensoes**. Foram exercitados `retrieval.passage` e `retrieval.query`.
2. `POST /v1/rerank` com texto retornou HTTP 200 e identificou o Nemotron correto. O candidato relevante ficou acima do irrelevante. Os scores observados foram negativos; preserve scores validos, sem pressupor intervalo de 0 a 1.
3. `POST /v1/ocr` com LightOnOCR retornou HTTP 200 e reconheceu a referencia, o item e a quantidade de uma nota sintetica.
4. **Embedding de imagem e reranking de imagem retornaram HTTP 400**, inclusive usando JSON com data URLs validas. Ambos retornaram `error.type=unsupported_modality` e a mensagem `This retrieval backend does not support the supplied modality.` O parametro indicado foi `input` para embeddings e `documents` para reranking.
5. `/v1/models` anuncia `embed_nemotron` e `rerank_nemotron` com `input_modalities=["text"]`. A dimensao do embedding aparece como `null`, apesar dos 2048 valores observados na inferencia.

Pontos encontrados na inspecao, que devem ser reconfirmados antes de editar:

- `server/retrieval_models.py` nao registra esses dois IDs Nemotron VL com o contrato multimodal necessario; `server/retrieval_inputs.py` rejeita a modalidade.
- `server/main.py`, nos handlers JSON, precisa preservar as entradas estruturadas ate o backend. Habilitar apenas a validacao ou o catalogo nao basta.
- `server/backends/transformers.py`, em `_embed_nemotron_sync`, chama `encode_queries(inputs)` ou `encode_documents(texts=inputs)`, sem encaminhar imagens.
- No mesmo arquivo, o caminho de reranking Nemotron monta registros com `doc_image` vazio, sem encaminhar a imagem do candidato.
- Os handlers multipart rejeitam `file`/`image` em embeddings e `files` no reranker. **Nao e necessario ampliar multipart para imagens nesta entrega:** o RAG passara a usar o contrato JSON existente.

## Contrato que o RAG pretende consumir

Mantenha os endpoints existentes. Os exemplos abaixo sao o contrato de integracao desejado; as partes visuais ainda precisam ser implementadas e comprovadas. `<BASE64_PNG>` deve ser substituido por uma imagem sintetica real.

Texto para indexacao, em `POST /v1/embeddings`:

```json
{
  "model": "nvidia/llama-nemotron-embed-vl-1b-v2",
  "input": ["Primeira passagem.", "Segunda passagem."],
  "task": "retrieval.passage",
  "encoding_format": "float"
}
```

Consulta textual no mesmo endpoint:

```json
{
  "model": "nvidia/llama-nemotron-embed-vl-1b-v2",
  "input": "Um triangulo vermelho sobre fundo branco",
  "task": "retrieval.query",
  "encoding_format": "float"
}
```

Imagem para indexacao, tambem em `POST /v1/embeddings`:

```json
{
  "model": "nvidia/llama-nemotron-embed-vl-1b-v2",
  "input": [{"image": "data:image/png;base64,<BASE64_PNG>"}],
  "task": "retrieval.passage",
  "encoding_format": "float"
}
```

Suporte tambem a `{"text":"contexto opcional","image":"data:image/png;base64,..."}` quando compativel com a API nativa do modelo. Nao descarte silenciosamente um dos campos. Nao e requisito aceitar consultas visuais, audio ou video.

Reranking de candidatos mistos em `POST /v1/rerank`:

```json
{
  "model": "nvidia/llama-nemotron-rerank-vl-1b-v2",
  "query": "Um triangulo vermelho sobre fundo branco",
  "documents": [
    "Descricao de uma paisagem com montanhas.",
    {"image": "data:image/png;base64,<BASE64_PNG>"},
    {"text": "Contexto opcional", "image": "data:image/png;base64,<BASE64_PNG>"}
  ],
  "top_n": 3,
  "return_documents": false
}
```

OCR em `POST /v1/ocr`, preservando o funcionamento atual:

```json
{
  "model": "lightonai/LightOnOCR-2-1B",
  "image": "data:image/png;base64,<BASE64_PNG>",
  "max_new_tokens": 512,
  "include_boxes": true,
  "include_confidence": true
}
```

Preserve os envelopes de resposta existentes: embeddings com `model`, `data[].index`, `data[].embedding` e `usage`; reranking com `model`, `results[].index`, `results[].relevance_score` e `usage`; OCR com `model`, `text` e `pages`. Preserve indices relativos a entrada, mesmo quando os resultados forem ordenados.

O RAG preservara tenant, colecao, documento, chunk, ocorrencia e localizacao em seu banco. Nao transfira essa responsabilidade ao ai-local nem invente esses identificadores na resposta do modelo.

## Implementacao e limites

- Consulte a implementacao/API nativa e a documentacao oficial dos modelos para encaminhar pixels corretamente. Reutilize os backends, o carregamento e a fila de inferencia existentes.
- Nao substitua modelos por variantes somente texto, Qwen, Jina, Ollama, servicos externos ou mocks. Nao use OCR ou legenda sintetizada como substituto de embedding/reranking visual.
- Nao resolva o HTTP 400 apenas anunciando suporte no catalogo ou aceitando campos que o backend ignora.
- Confirme a dimensao de texto e imagem e o espaco de comparacao suportado. Nao trunque automaticamente para 1024: o RAG cuidara da persistencia de 2048 sem reutilizar indices antigos incompativeis.
- Informe a revisao efetivamente carregada dos modelos, preferencialmente o commit imutavel dos pesos, para o RAG identificar embeddings compativeis. Nao invente uma revisao a partir do nome do modelo. Se adicionar metadados ao catalogo, preserve compatibilidade com clientes existentes.
- Documente formatos visuais aceitos, limite de bytes, pixels/resolucao, batch e timeout. O RAG pode normalizar formatos para PNG/JPEG antes de enviar. Preserve os limites atuais de 32 entradas e 10 MiB de media onde aplicaveis; justifique qualquer alteracao.
- Entrada invalida, modalidade nao suportada, indisponibilidade e falha de inferencia precisam produzir erros explicitos, sem vetores/score fabricados ou sucesso parcial silencioso.
- Preserve cancelamento e exclusao mutua de GPU ate a inferencia realmente terminar. Nao deixe trabalho de inferencia solto apos desconexao ou timeout.
- Nao registre imagens, prompts, documentos, texto OCR ou credenciais em logs/telemetria. Evidencia tecnica pode registrar modelos, dimensoes, hashes, contagens, scores, tempos e verificacoes booleanas.
- Preserve todas as alteracoes locais existentes e outros slots. Nao reinicie nem reconfigure o servidor para contornar o problema sem antes apresentar a causa concreta e o impacto da acao. Nao baixe outros modelos nem amplie dependencias sem necessidade demonstrada.

## Validacao obrigatoria

Use a API real em `http://127.0.0.1:8000` e dados sinteticos pequenos. Mocks sao uteis para regressoes, mas nao encerram a entrega.

1. Prove embeddings reais de texto, consulta textual e imagem usando o Nemotron exigido. Verifique modelo, cardinalidade, dimensao, valores finitos e norma nao nula.
2. Use pelo menos duas imagens sem texto, por exemplo um triangulo vermelho e um circulo azul. Prove que os vetores dependem dos pixels e que consultas textuais distinguem as imagens pertinentes. Vetores diferentes, sozinhos, nao comprovam recuperacao relevante.
3. Prove reranking real dessas imagens e de uma lista mista, com correspondencia correta entre indices e entradas. Troque imagens e consultas para demonstrar que o resultado depende do conteudo visual, nao de nomes de arquivo, captions ou OCR.
4. Repita a regressao textual e o OCR LightOn real. Nao invente bounding boxes ou confianca se o modelo nao os fornecer.
5. Teste imagem invalida, excesso de limite, modelo errado, batch/misto, erro de backend e cancelamento. Confirme ausencia de fallback silencioso.
6. Atualize `/v1/models` apenas de acordo com as capacidades verificadas. Health, readiness, catalogo ou HTTP 200 isolado nao sao prova suficiente.

## Evidencia ja disponivel e devolutiva

Para reproduzir a inspecao local, consulte:

- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/inference-probe-r1/results.json`
- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/inference-probe-r1/image-rejection-details.json`
- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/root-baseline-r1/ai-local-openapi.json`
- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/root-baseline-r1/ai-local-models.json`
- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/synthetic-corpus-r1/visual-a.png` e `visual-b.png` (imagens sem texto).
- `/mnt/nvme1tb/.thr-minimal-delivery-20260915/synthetic-corpus-r1/ocr-note.png`.

Esses artefatos representam o estado observado naquele momento; reconfirme o runtime atual.

Ao terminar, entregue arquivos alterados, contratos/request examples confirmados, modelos e revisoes carregados, dimensoes verificadas, limites, comandos reproduziveis, evidencia da inferencia visual real e bloqueios restantes. Destaque qualquer ajuste que o consumidor Triple-Hybrid RAG precise fazer. Nao declare concluido enquanto os dois Nemotron ainda rejeitarem ou ignorarem imagens.
