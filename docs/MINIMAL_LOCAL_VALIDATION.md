# Evidências da entrega mínima local

Data da execução: 2026-09-15. Escopo: upload pelo dashboard e retrieval somente
leitura via MCP, usando PostgreSQL/pgvector e os três modelos do ai-local.
O catálogo de 166 recursos permanece como backlog; esta validação não o promove.

**Resultado: entrega mínima aprovada no ambiente local de homologação.**
Não há bloqueio aberto para o fluxo descrito neste documento.

## Ambiente e reprodução

O [guia de uso](MINIMAL_LOCAL.md) e o
[perfil mínimo](../examples/minimal-ai-local.toml) descrevem a configuração.
Os artefatos desta execução ficam em
`/mnt/nvme1tb/.thr-minimal-delivery-20260915/`.

Foi usado PostgreSQL 16.11 com pgvector 0.8.1 em
`127.0.0.1:55439/thr_completion`. O banco do usuário em `54332` não foi alterado.
O ai-local em `127.0.0.1:8000` não foi reiniciado nem reconfigurado nesta entrega.
O backend de homologação serve o frontend compilado, API e `/mcp/` em
`http://127.0.0.1:18010`.

O wheel foi instalado fora do checkout em um ambiente Python 3.12.11 com as
dependências básicas e o extra `mcp`. As versões resolvidas estão em
`package-r3/requirements-validated.txt`. Esse ambiente não depende dos extras de
ML/OCR do RAG. O frontend compilado e a migração V017 estão presentes no pacote.
Os registros de importação comprovam que biblioteca e backend vêm de
`site-packages`, não do checkout.

Pacote final: `package-r5/triple_hybrid_rag-1.0.0-py3-none-any.whl`, SHA-256
`62bceea10fd09fafc556eb2eddec4a4adc5fced028cf3777098057a05b7d963e`.
O manifesto compara 333 entradas de código/assets/schema do pacote com o
checkout, sem divergência. Também foram comparados 121 arquivos de frontend
entre a compilação anterior, o pacote final e as fontes, também sem divergência.
O HEAD é `42311ba3c9a9ab166ae12f0e9953d915043d1d75`; o pacote inclui as alterações
não commitadas, identificadas pelos hashes do manifesto. Nenhum commit foi criado.

## Modelos e busca visual

`inference-probe-r2/results.json` registra oito chamadas reais bem-sucedidas:
embeddings de texto, imagem e consulta; reranking de texto, imagens e entrada
mista; OCR. Cada chamada registra o modelo solicitado e o retornado.

| Função | Modelo utilizado | Evidência |
| --- | --- | --- |
| Embeddings | `nvidia/llama-nemotron-embed-vl-1b-v2` | Vetores distintos de texto e pixels, com 2048 dimensões nativas |
| Reranking | `nvidia/llama-nemotron-rerank-vl-1b-v2` | Scores reais, inclusive negativos, e ordenação visual/textual |
| OCR | `lightonai/LightOnOCR-2-1B` | Texto sintético reconhecido, incluindo a referência 472 |

Revisão dos embeddings:
`582e3bf72aee355e3c59ed89de53543c5b0657ee`.
Revisão do reranker observada na homologação:
`edc083f4b3a433d65287cbca916759c9f88fa887`.

A consulta textual pelo círculo azul recuperou a imagem sem palavras OCR em
primeiro lugar, pelo canal semântico, com reranking real. O cliente MCP recebeu
`ImageContent` PNG de 2560 bytes, SHA-256
`09cd5c1be01cf5b952e78243e2a44165ff9ea60da75c3773517672279a4d42d1`.
As referências incluem tenant, coleção, documento, chunk, evidência e ocorrência.

## Arquivos e proveniência

Foram enviados 17 arquivos pelo navegador real. Todos terminaram com job
`completed` na instalação do pacote, sem erros JavaScript. São 13 extensões,
com casos adicionais de PDF e imagem:

| Formato/caso | Arquivos sintéticos |
| --- | --- |
| TXT / Markdown | `notes.txt`, `manual.md` |
| PDF nativo, escaneado e misto | `text.pdf`, `scanned.pdf`, `mixed.pdf` |
| DOCX | `orchard.docx` |
| CSV / XLSX | `inventory.csv`, `measurements.xlsx` com duas planilhas |
| PNG | `visual-a.png`, `visual-b.png`, `ocr-note.png` |
| JPEG e demais imagens | `visual-a.jpg`, `.jpeg`, `.webp`, `.tiff`, `.tif`, `.bmp` |

Os originais são preservados com seus hashes. Texto, pixels e OCR têm ocorrências
com localização de página, seção ou planilha. Arquivos de conteúdo idêntico
compartilham o documento canônico e mantêm fontes separadas. O conjunto de 17
arquivos corresponde a 15 documentos canônicos; tentativas inválidas e falhas
anteriores permanecem registradas e não contam como ingestões válidas.

Foi reproduzida e corrigida uma colisão no reupload do PDF misto: diferentes
versões do renderizador produziam bytes diferentes sob o mesmo ID de imagem.
A identidade visual agora considera o hash completo dos bytes. IDs de texto
mantêm o contrato anterior, e imagens antigas continuam preservadas sob seus
IDs originais. Não houve limpeza de dados ou reingestão automática.

O navegador também recarregou a página durante o job do PDF escaneado e retomou
o acompanhamento. Os arquivos de evidência incluem os resultados dos uploads
e capturas de File Ingestion e Database Browser.

## Isolamento, erros e durabilidade

Foram usadas duas contas reais sem privilégios administrativos, cada uma com
membership em seu próprio tenant. O tenant B não vê documentos ou jobs de A;
headers que tentam selecionar o tenant alheio recebem HTTP 403. MCP sem sessão
recebe HTTP 401; uma leitura de imagem de outro tenant não retorna conteúdo.
Consultas SQL com a credencial real de runtime e sem contexto de tenant não
enxergam conteúdo.

Foram comprovados erro de imagem inválida, rejeição HTTP 413 de upload de
26 MiB, orientação de conversão de DOC/XLS, erro explícito quando o endpoint de
inferência está indisponível, revisão de modelo incompatível e corpus sem
vetores compatíveis. Os testes de indisponibilidade alteraram apenas a
configuração do backend de teste. Nenhum deles retornou resultado por fallback.

A V017 foi aplicada explicitamente apenas no banco de homologação. A comparação
de 45 tabelas preservou os hashes históricos; a reaplicação não repetiu a
migração. O runtime não tem privilégios superuser/bypass de RLS. Vetores de
2048 dimensões ficam em artefatos próprios, sem truncar ou substituir o índice
legado de 1024 dimensões.

Após reiniciar o backend, os hashes completos de oito tabelas de documentos,
fontes, coleções, parents, chunks, ocorrências, embeddings e jobs permaneceram
iguais. As 83 cópias de originais e o perfil TOML também permaneceram iguais.
Os traces anteriores foram preservados; as duas novas consultas acrescentaram
seus próprios traces. O cliente MCP reutilizou a sessão anterior, recuperou os
mesmos IDs e os mesmos hashes de texto/imagem, e manteve a imagem correta em
primeiro lugar. As duas renderizações do PDF também foram lidas via MCP após o
reinício, com seus hashes anteriores.

A imagem inválida passou a aparecer como `failed` tanto no job quanto no
documento. Uma prova transacional com a credencial real de runtime confirmou
que falhas posteriores não rebaixam um documento já `completed`.

## Verificações automatizadas e limites

- Python: 588 testes passaram e 2 foram pulados, em 55 arquivos relacionados.
- Ruff, formatação e mypy passaram nas 16 fontes selecionadas.
- Frontend: 267 testes passaram em 30 arquivos; lint e build passaram.
- Cliente MCP real: inicialização, 12 ferramentas somente leitura, busca,
  leitura de evidência, leitura múltipla, imagem e rejeições de escopo passaram.
- Os traces das consultas e da etapa de reranking foram lidos no PostgreSQL.

Os dois testes pulados são um teste do SDK OTel opcional ausente e um teste de
tabelas PostgreSQL que exige opt-in. CSV/XLSX foram homologados pelo navegador
real e auditados diretamente no banco nesta entrega.

Logs ficam em `root-integration-m6-r1/`, resultados de navegador/MCP em
`root-live-r1/`, e provas de instalação nos diretórios `package-r*/`.
Tentativas que falharam durante o desenvolvimento foram preservadas; elas não
são usadas como evidência de aceitação.

| Prova final | Arquivo em `/mnt/nvme1tb/.thr-minimal-delivery-20260915/` |
| --- | --- |
| Modelos reais | `inference-probe-r2/results.json` |
| Todos os uploads | `root-live-r1/browser-upload-results-installed-r5.json` |
| Erros e isolamento no navegador | `root-live-r1/browser-final-negatives.json` |
| Corpus, originais, vetores e proveniência | `minimal-corpus-audit-final-r2/minimal-corpus-audit-final-r2-result.json` |
| MCP antes/depois | `root-live-r1/mcp-final-before.json`, `root-live-r1/mcp-final-after.json` |
| Reinício e comparação de dados | `root-live-r1/durability-proof-final.json` |
| Imagens antigas e novas após reinício | `root-live-r1/legacy-images-durability.json` |
| Traces e índice incompatível | `root-live-r1/trace-and-index-final.json` |
| Endpoint indisponível / revisão incompatível | `root-live-r1/mcp-probe-unavailable.json`, `root-live-r1/mcp-probe-revision.json` |
| Proteção do documento já concluído | `root-live-r1/failed-document-status-pg-proof.json` |
| Migração e RLS | `root-v017-validation-r1/results.json` |
| Testes e análise estática | `root-integration-m6-r1/final-checks-r5.txt` |
| Pacote, dependências e correspondência das fontes | `package-r5/source-wheel-manifest.json`, `package-r5/dependencies-check.txt` |
| Estado visível após reinício | `root-live-r1/database-final-after-restart.png` |

## Principais pontos alterados

- `core/local_vrag_embedder.py`, `core/local_vrag_reranker.py` e `core/local_vrag_ocr.py`:
  contratos reais dos três modelos, dimensões, pixels e falhas explícitas.
- `ingestion/`, `core/chunker.py`, `types.py` e `provenance.py`: extração,
  persistência de pixels, identidade visual, localização e status durável.
- `retrieval/service.py`, `mcp_adapter.py` e `mcp_server.py`: consulta canônica,
  reranking visual, leitura autorizada e `ImageContent` com origem verificável.
- `database/migrations/V017__embedding_artifact_vectors.sql`: artefatos vetoriais
  compatíveis com as 2048 dimensões reais, preservando o armazenamento legado.
- `dashboard/backend/main.py`, `dashboard_server.py` e
  `dashboard/frontend/src/components/FileUpload.tsx`: configuração por tenant,
  upload, acompanhamento de jobs e execução do pacote fora do checkout.

Os caminhos Python acima são relativos a `src/triple_hybrid_rag/`, salvo os
prefixados por `dashboard/` ou `database/`. Os adapters e serviços canônicos
existentes foram reaproveitados. O perfil mínimo desliga etapas avançadas para
evitar dependências adicionais no fluxo básico.

## Limites restantes

Esta entrega usa busca vetorial exata pgvector, sem ANN de 2048 dimensões.
DOC/XLS exigem conversão; XLSX usa resultados de fórmulas previamente calculados.
Os limites de tamanho, páginas, resolução e imagem MCP estão no perfil e no
guia. OCR rejeitado por qualidade gera aviso e preserva os pixels. Não há
garantia de extração perfeita para qualquer documento; as provas usam dados
sintéticos pequenos. Recursos avançados desabilitados seguem no backlog.
