# Uso local: arquivos pelo dashboard, consulta por MCP

Este recorte usa PostgreSQL/pgvector, o dashboard/backend e o ai-local em
`http://127.0.0.1:8000`. O agente conectado ao MCP produz a resposta com seu
próprio LLM. O restante do catálogo continua como backlog.

## Configurar e iniciar

Use [o perfil mínimo](../examples/minimal-ai-local.toml). Ele seleciona:

| Função | Modelo |
| --- | --- |
| Embeddings de texto e pixels | `nvidia/llama-nemotron-embed-vl-1b-v2` |
| Reranking de texto e pixels | `nvidia/llama-nemotron-rerank-vl-1b-v2` |
| OCR | `lightonai/LightOnOCR-2-1B` |

Os embeddings têm **2048 dimensões**. O perfil fixa a revisão
`582e3bf72aee355e3c59ed89de53543c5b0657ee`; a resposta e a revisão carregada são
verificadas durante a inferência. Mudanças incompatíveis exigem revisão da
configuração e reindexação explícita. Não há troca automática de modelo.

Em um arquivo de ambiente privado, fora do Git, configure os valores do seu
ambiente. Use caminhos absolutos e carregue o mesmo arquivo após cada reinício:

```dotenv
RAG_CONFIG_TOML_PATH=/caminho/privado/minimal-ai-local.toml
DATABASE_URL=postgresql://usuario_runtime:SENHA@127.0.0.1:54332/SEU_BANCO
AUTH_DATABASE_URL=postgresql://usuario_identidade:SENHA@127.0.0.1:54332/SEU_BANCO
THR_DASHBOARD_DOCUMENT_STORAGE_DIR=/caminho/persistente/documentos
```

`DATABASE_URL` deve usar uma credencial sem superuser/bypass de RLS. Essa conexão
atende conteúdo, login, sessões e leitura de memberships. `AUTH_DATABASE_URL`
usa o papel separado de administração de identidade para alterações de usuários
e memberships; não é a conexão de login. Não use a credencial de migração como
runtime. Variáveis exportadas têm precedência sobre o TOML; remova overrides
antigos dos modelos, dimensões e flags ao selecionar este perfil.

Aplique explicitamente as migrações até **V018**, usando a credencial de
migração apenas nesses comandos. O startup não executa migrações:

```bash
DATABASE_URL="$THR_MIGRATION_DATABASE_URL" uv run thr db-migrate --status --json
DATABASE_URL="$THR_MIGRATION_DATABASE_URL" uv run thr db-migrate --apply --target 18 --json
```

Use a conta existente. Em banco novo, `uv run thr admin-bootstrap --email
"$THR_ADMIN_EMAIL" --tenant "$THR_TENANT_ID"` solicita a senha sem exibi-la e
inicializa o primeiro usuário. Esse comando não modifica usuários existentes.

Instale as dependências básicas e o extra `mcp`, gere o frontend e inicie a
aplicação. A inferência roda no ai-local; este perfil não requer os extras de ML
ou OCR local do RAG. Use Python 3.12 para reproduzir o ambiente homologado:

```bash
uv sync --python 3.12 --extra mcp
npm --prefix dashboard/frontend ci
npm --prefix dashboard/frontend run build
uv run thr-dashboard --serve --host 127.0.0.1 --port 8009
```

`--serve` atende UI, API e MCP no mesmo processo. Não inicia Docker nem instala
dependências. O wheel inclui os assets compilados; ao usá-lo fora do checkout,
execute `thr-dashboard --serve` no ambiente em que o pacote foi instalado.
Copie o perfil TOML para um caminho persistente também nessa instalação.

Abra `http://127.0.0.1:8009`, faça login, selecione o tenant e use **File Ingestion**.
Acompanhe o job nessa página e localize o documento em **Database Browser**.
Erros e avisos de OCR ficam associados ao job. O original permanece no diretório
persistente; os trechos, ocorrências, artefatos visuais e vetores ficam no banco.

## Lotes, progresso e recuperação

File Ingestion aceita seleção múltipla e diretórios. Os limites iniciais são
100 arquivos e 250 MiB por lote, 25 MiB por arquivo e dois uploads simultâneos.
O servidor limita o multipart a 26 MiB e mantém uma ingestão ativa por vez.
Arquivos inválidos são identificados individualmente; ultrapassar o limite do
lote não descarta silenciosamente entradas. Nomes iguais em subpastas diferentes
mantêm suas associações de origem. O seletor de diretórios depende do suporte a
`webkitdirectory` do navegador; a interface informa quando o navegador entrega
a pasta sem enumerar seu conteúdo.

Recebimento do arquivo e conclusão do processamento são estados distintos.
O job só apresenta sucesso terminal depois de `completed` e do resultado
persistido. Falha na extração pode deixar o conteúdo disponível, com o job
falho e o erro da etapa preservado. Contadores representam operações executadas;
percentuais aparecem apenas quando o total é conhecido.

Após recarregar a página, jobs aceitos continuam no servidor. Para itens ainda
não enviados, selecione os arquivos novamente para reconciliar o manifesto.
O botão Retry retoma itens falhos. Trocar de tenant interrompe o acompanhamento
e os uploads do navegador; jobs já aceitos continuam no tenant original.

A recuperação usa leases e a configuração congelada no aceite do job. Jobs
antigos sem snapshot recebem um snapshot auditado antes da primeira retomada.
Sem `THR_DASHBOARD_INGESTION_RECOVERY_TENANTS`, o worker descobre todos os tenants
ativos; uma lista explícita continua restringindo a recuperação aos IDs nela
informados. Não configure uma lista de tenants de homologação no launcher usado
para os documentos do usuário.

## Extração e publicação do grafo

O perfil mínimo deixa a extração e o grafo desligados até a configuração pelo
owner do tenant. Configure um perfil LLM dedicado com provider
`openai_compatible`, URL `http://127.0.0.1:8000/v1` e modelo
`chat_gguf_qwen3` (Qwen3-8B GGUF). Para o contrato do ai-local, esse perfil usa
`send_metadata: false` e `reasoning_format: "qwen3"`; registre também a revisão
verificada do modelo. Vincule-o em `rag_entity_extraction_profile_id`.
Esse vínculo não ativa geração de respostas, HyDE ou planejamento.

Salve o perfil e os parâmetros de extração antes de executar sua readiness.
A readiness de extração faz inferência e valida tanto entidades/relações quanto
uma resposta vazia válida. Mudanças no perfil, modelo, extrator ou parâmetros
invalidam a prova anterior. Somente depois habilite
`rag_entity_extraction_enabled`. Timeouts e JSON inválido são erros explícitos.

Para este fluxo, selecione `rag_graph_backend=postgres` e, no tenant desejado,
`rag_graph_promotion_policy=manual_single_source_v1`. O padrão permanece
`corroborated_v1`. A extração persiste entidades, menções por ocorrência,
relações candidatas e evidências; não publica relações automaticamente.

Na Review Queue, confira a fonte e aprove a candidata; em seguida use Publish.
A decisão registra ator, política e fingerprint das evidências revisadas.
Uma aprovação antiga não autoriza evidências modificadas, e uma candidata
rejeitada não é promovida por outra candidata do mesmo fato. Conflitos preservam
as alternativas. Graph Visualization e os detalhes de entidades permitem
seguir as relações e suas ocorrências de origem.

`rag_graph_enabled`, `rag_graph_weight`, `rag_graph_top_k`,
`rag_runtime_max_graph_depth` e `rag_runtime_provider_timeout_ms` controlam a
recuperação. Extração e recuperação são independentes. O owner pode alterar as
opções permitidas do seu tenant; credenciais e limites globais continuam
restritos à instalação. Salvar e resetar configurações gera auditoria.

Use Extract entities no documento selecionado para processar texto já
armazenado. Esse reparo reaproveita as ocorrências e não recalcula embeddings.
Não há reingestão ou processamento geral de grafo no startup.

## Imagens e scores

O original, o artefato de inferência e a prévia MCP são representações distintas.
A inferência aceita até 20 milhões de pixels na entrada, maior dimensão de
1536 pixels e representação normalizada de até 6 MiB; PDFs têm limite inicial
de 100 páginas. A prévia MCP respeita 512 KiB e a resposta completa, incluindo
base64, respeita 1.000.000 bytes. A resposta informa hashes e transformação;
produzir a prévia não substitui os bytes associados ao embedding.

Query Interface e RAG Studio exibem Final, RRF, Lexical, Semantic, Graph e
Rerank. Zero e scores negativos são valores válidos; ausência permanece nula.
Esses valores não são probabilidades. Os metadados `channel_status` distinguem
canal ativo, desabilitado, vazio e com falha.

## Conectar um agente

Transporte: **Streamable HTTP**, URL `http://127.0.0.1:8009/mcp/`.
Use a barra final para evitar um redirecionamento que pode remover o header
`Cookie` em alguns clientes. Envie `Cookie: thr_session_id=<sessão>` e
`X-Tenant-ID: <tenant autorizado>`. O header seleciona o tenant; a autorização é
validada no servidor em cada requisição.

Exemplo com o SDK Python MCP e login real; a senha não é gravada:

```python
import asyncio
import getpass
import json

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

async def main():
    base = "http://127.0.0.1:8009"
    tenant = input("Tenant: ")
    email = input("Email: ")
    password = getpass.getpass("Senha: ")
    query = input("Consulta: ")
    async with httpx.AsyncClient(base_url=base) as http:
        login = await http.post("/api/auth/login", json={"email": email, "password": password})
        login.raise_for_status()
        session_id = login.json()["session_id"]
    headers = {"Cookie": f"thr_session_id={session_id}", "X-Tenant-ID": tenant}
    async with streamablehttp_client(
        f"{base}/mcp/", headers=headers, timeout=120, sse_read_timeout=150
    ) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("thr_query", {
                "tenant_id": tenant, "collection": "general", "query": query, "top_k": 5
            })
            if result.isError:
                raise RuntimeError(result.content)
            payload = json.loads(result.content[0].text)
            for hit in payload["search_results"]:
                print(hit)
                # Preserve this whole reference; a parent may contain several occurrences.
                ref = {key: hit[key] for key in (
                    "chunk_id", "evidence_chunk_id", "document_id", "occurrence_id"
                ) if hit.get(key)}
                ref.update(tenant_id=tenant, collection="general")
                chunk = await session.call_tool("thr_get_chunk", ref)
                print(chunk)
                # For a visual result: await session.call_tool("thr_get_chunk_image", ref)
                # Image responses contain MCP ImageContent plus source metadata.

asyncio.run(main())
```

`thr_query`, `thr_get_chunk`, `thr_multi_get` e `thr_get_chunk_image` são somente
leitura. Em `thr_multi_get`, envie `tenant_id` no nível da chamada, e somente
identificadores/coleção em cada item de `chunk_refs`. Preserve `evidence_chunk_id`,
`occurrence_id`, documento e coleção ao ler uma evidência. Leituras ambíguas não
inventam uma origem única. As ferramentas antigas permanecem compatíveis; o
grafo retorna `graph_disabled` neste perfil. O MCP não oferece upload ou administração.

## Formatos e limites

TXT/MD preservam texto; DOCX preserva seções e tabelas; CSV e XLSX preservam
tabelas e identificação da planilha. PDF preserva página e texto extraível;
páginas escaneadas recebem OCR, e imagens/desenhos relevantes são renderizados.
PNG, JPG/JPEG, WebP, TIFF/TIF e BMP passam por decodificação real. WebP, TIFF e
BMP são normalizados para PNG para inferência e acesso via MCP, mantendo o
original. DOC/XLS antigos precisam ser convertidos para DOCX/XLSX.

O perfil limita o original a 25 MiB, o documento a 100 páginas/planilhas/frames,
a imagem decodificada a 20 megapixels, o maior lado normalizado a 1536 pixels e
cada artefato visual a 512 KiB. Conteúdo acima dos limites recebe erro explícito.
O upload HTTP também tem teto de 25 MiB, incluindo o envelope multipart;
deixe margem para esse envelope ao enviar arquivos próximos do limite.
OCR sem texto conserva a imagem. OCR rejeitado por qualidade não é indexado como
texto: o job registra um aviso, e os pixels continuam recuperáveis. Falhas do
serviço/modelo interrompem a ingestão. Fórmulas XLSX usam valores previamente
calculados presentes no arquivo; esta entrega não executa um motor de planilhas.

Vetores são armazenados em `rag_embedding_artifacts`, com busca exata pgvector
e identidade por tenant/conteúdo/provider/modelo/revisão/dimensão/modalidade.
Não há índice ANN de 2048 dimensões neste recorte. O índice legado permanece
preservado; ausência de artefatos compatíveis exige reindexação explícita.

A homologação usa `127.0.0.1:55439/thr_completion`, separado do banco do usuário
em `54332`. Consulte [as evidências da entrega](MINIMAL_LOCAL_VALIDATION.md).
