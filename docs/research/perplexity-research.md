<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

# System Role \& Objective: Act as a post-doctoral AI researcher specializing in Neural Information Retrieval and Large Language Model architectures. Your task is to retrieve, analyze, and summarize the latest academic research, open-source repositories, and commercial whitepapers (2024-2026) regarding State-of-the-Art (SOTA), unconventional, and next-generation Retrieval-Augmented Generation (RAG) architectures.

Exclusions (What NOT to focus on): Do not provide overviews of standard baseline RAG methodologies. Exclude basic dense vector search (HNSW/FAISS), standard sparse search (BM25), naive GraphRAG implementations, basic chunking strategies, and standard cross-encoder reranking, as these are already considered solved/legacy baselines.
Core Focus Areas (What to retrieve and analyze): Please scan for recent breakthroughs, algorithms, and GitHub repositories with high traction in the following frontier categories:

1. Advanced Late Interaction \& Spatial Grounding: Look for architectures moving beyond standard bi-encoders, specifically multimodal late interaction models (e.g., ColPali, SPLATE for sparse late interaction) and systems utilizing Patch-to-Region Relevance Propagation. How are these models mapping vision transformer patch grids to exact spatial bounding boxes for precise, OCR-free region-level retrieval?
2. Multimodal Iterative \& Reasoning-Driven RAG: Find research on MI-RAG (Multimodal Iterative RAG), Speculative RAG, and Self-RAG. Focus on frameworks that use reasoning-guided multi-query transformations and joint searches across heterogeneous knowledge bases (mixing textual and visual knowledge dynamically over multiple iterations).
3. Context Denoising \& Statistical Guarantees: Retrieve frameworks addressing the "Lost in the Middle" phenomenon and attention dilution through mathematical guarantees. Focus on Context Engineering via Conformal Prediction (for coverage-controlled filtering), Ms-PoE (Multi-scale Positional Encoding), and SEAL (Scaling to Emphasize Attention for Long-Context).
4. Multimodal Knowledge Graphs (MMKG): Look for systems like VisGraphRAG that model structured relationships between images and text within a unified graph, mitigating cross-modal misalignment and enabling multi-hop visual-semantic reasoning.
5. Optical Context Compression \& Token Pruning: Search for novel ways to compress context, such as DeepSeek-OCR's optical 2D mapping (compressing thousands of text tokens into a few vision tokens) and techniques like ST3 (Spatial-Temporal Visual Token Trimming) or take-along visual conditioning to alleviate "visual forgetting" in long-context multimodal reasoning.
Expected Output Format: For each category, provide:
• Name of the framework/algorithm/paper (with publication date/link if available).
• Core Architectural Divergence: How it fundamentally differs from traditional RAG.
• Performance Leap: Metrics showing how it closes the gap in contextual semantic retrieval (e.g., nDCG gains, token reduction, latency improvements).
• Open-Source Availability: Links to high-rated GitHub repos (e.g., vLLM implementations, HuggingFace weights) or commercial APIs supporting it.

--------------------------------------------------------------------------------

🧠 Why this prompt is highly effective (Based on your sources):

1. Patch-to-Region \& Late Interaction: Standard RAG loses spatial context. New SOTA models like ColPali and algorithms for Patch-to-Region Relevance Propagation use late interaction (like ColBERT, but for vision) to map query tokens directly to image patches and bounding boxes, completely revolutionizing how documents are retrieved without relying purely on OCR text.
2. Iterative and Speculative RAG: Standard RAG is a single "retrieve-then-read" pass. MI-RAG and Speculative RAG treat retrieval as a continuous, agentic loop. The model retrieves, reasons about what is missing, dynamically generates new sub-queries, and retrieves again, mimicking human investigative behavior.
3. Statistical Denoising (Conformal Prediction): Throwing too much data at an LLM causes it to forget things ("Lost in the Middle"). Conformal prediction applies strict statistical thresholds to filter out noisy chunks with mathematical guarantees, reducing context size by 3x while actually increasing factual accuracy.
4. Multimodal Knowledge Graphs (VisGraphRAG): Moving beyond text-only GraphRAG, MMKGs link images, tables, and text structurally. It allows the system to do multi-hop reasoning across different modalities (e.g., connecting a symptom in a text document to a medical scan in another).
5. Optical Compression: Inspired by DeepSeek-OCR, this treats entire documents as compressed visual tokens rather than text strings. It bypasses traditional text embedding limitations, drastically reducing the token budget and preserving the exact layout, formulas, and charts natively.

Recent 2024–2026 work on RAG is clustering around five frontiers: late‑interaction multimodal retrievers (e.g., ColPali + patch‑to‑region grounding), iterative/speculative RAG loops, long‑context attention reweighting (Ms‑PoE, SEAL), multimodal knowledge‑graph RAG (VisGraphRAG, mKG‑RAG, MKGF), and optical compression/token‑pruning frameworks such as DeepSeek‑OCR.[^1][^2][^3][^4][^5][^6]
Below I organize key systems in each category with architecture, performance, and implementation notes.

***

## 1. Late interaction \& spatial grounding

These works extend ColBERT‑style late interaction to vision and then add explicit patch‑to‑region grounding so RAG can pull *precise* regions instead of whole pages.

### Key systems

| Framework | Publication / link | Core architectural divergence | Reported gains | Open‑source / API |
| :-- | :-- | :-- | :-- | :-- |
| **ColPali** | “ColPali: Efficient Document Retrieval with Vision Language Models”, arXiv 2407.01449 (2025)[^1] | Treats each *page image* as a sequence of visual patches from a VLM backbone (SigLIP + PaliGemma), and each query as text tokens; computes token–patch late interaction scores (ColBERT‑style max‑sim per query token over patches), instead of dense page embeddings or OCR text.[^1][^7] This yields a multi‑vector, patch‑level representation of pages that is layout‑ and typography‑aware. | On the ViDoRe visual‑document benchmark, ColPali substantially outperforms OCR‑based retrievers and non‑late‑interaction visual baselines on nDCG@5, while remaining end‑to‑end trainable and efficient.[^1][^7] Follow‑up reproducibility work shows similar SOTA ViDoRe performance when swapping the backbone from PaliGemma to Qwen2‑VL, and robust zero‑shot transfer to pure text retrieval.[^7] | Authors release code, models, and data under open licenses on Hugging Face (vidore namespace), so ColPali can be plugged into custom RAG stacks as a drop‑in patch‑level retriever.[^1] |
| **Spatially‑Grounded Document Retrieval via Patch‑to‑Region Relevance Propagation (Snappy)** | arXiv 2512.02660 / OpenReview (2025–2026)[^8][^9][^10] | Wraps ColPali with a *hybrid* architecture: use ColPali’s patch‑level similarity map as a spatial relevance prior over OCR regions (bounding boxes); formalizes a coordinate mapping from ViT patch grid indices to bounding‑box coordinates and defines IoU‑based relevance propagation to rank text regions instead of whole pages.[^10][^11] This is patch‑to‑region relevance propagation, enabling RAG to ground queries in exact layout regions without retraining the VLM. | On BBox‑DocVQA, given the correct page, ColQwen3‑4B + percentile‑50 thresholding achieves a 59.7% hit rate at IoU@0.5 (84.4% at IoU@0.25, 35.8% at IoU@0.7) with mean IoU 0.569, versus about 6.7% hit rate for random region selection.[^11] The method reduces context tokens by 28.8% vs returning all OCR regions and by 52.3% vs feeding full‑page image tokens, while remaining purely inference‑time (no extra training).[^11][^10] | Open‑source implementation “Snappy” is released on GitHub, exposing the full patch‑to‑region pipeline around ColPali, including region scoring and token‑budget‑aware selection.[^11] |
| **PLAID / PLAID‑SHIRTTT (late‑interaction engine)** | PLAID (SIGIR’22), PLAID‑SHIRTTT streaming extension (2024)[^12][^13] | Provides a high‑performance indexing/search backend for late‑interaction models (ColBERT/ColPali), using term clustering and compressed inverted indexes instead of FAISS‑style ANN.[^12][^13] Enables multi‑vector late‑interaction RAG at web scale with much lower latency than naïve token‑level brute force. | PLAID achieves SOTA or near‑SOTA retrieval on multiple monolingual/cross‑lingual benchmarks while significantly reducing query latency compared to baseline ColBERT, and PLAID‑SHIRTTT extends this to streaming dense retrieval workloads.[^12][^13] | Open‑source PLAID implementations are available and widely adopted as backends for ColBERT‑style RAG; they can also serve ColPali‑style visual embeddings for large‑scale deployment.[^12][^13] |

**How this changes RAG:** ColPali + Snappy effectively turns “RAG over PDFs” into *patch‑conditioned region‑level retrieval* where you outsource layout understanding to the VLM and only read OCR text from the highest‑scoring regions, shrinking context and eliminating most OCR heuristic logic.[^11][^10][^1]

***

## 2. Multimodal iterative \& reasoning‑driven RAG

Here retrieval becomes an *iterative reasoning loop* over heterogeneous KBs (images + text), and speculative/drafting ideas are applied to RAG.

### Key systems

| Framework | Publication / link | Core architectural divergence | Reported gains | Open‑source / API |
| :-- | :-- | :-- | :-- | :-- |
| **MI‑RAG (Multimodal Iterative RAG)** | “Multimodal Iterative RAG for Knowledge‑Intensive Visual Question Answering”, ICLR 2026 withdrawn submission (2025 preprint)[^3][^14] | Introduces a cyclic process: maintain a *reasoning record*; at each iteration, the MLLM formulates a reasoning‑guided *multi‑query* that targets missing facets, then performs *joint search* over heterogeneous KBs containing visual entities and textual knowledge.[^14] Retrieved evidence is synthesized back into the reasoning record, and the loop repeats until stopping criteria are met. | On Encyclopedic‑VQA, InfoSeek, and OK‑VQA, MI‑RAG significantly improves both retrieval recall and answer accuracy over single‑pass multimodal RAG baselines that only retrieve once from text or image KBs.[^3][^14] It especially helps compositional, multi‑hop questions that require mixing visual grounding with encyclopedic knowledge.[^14] | The paper is on OpenReview; as of the version accessed here, code is described but not clearly linked as a public repository, so reproduction may require re‑implementing the described pipeline.[^3] |
| **Speculative RAG (Google)** | Google Research blog “Speculative RAG: Enhancing Retrieval‑Augmented Generation Through Drafting” (2026)[^15] + arXiv preprint (2024)[^16] | Adapts *speculative decoding* to RAG: a small “draft” LM rapidly proposes both next tokens and candidate retrieval actions (documents/evidence), which are then *verified* by a larger base LM.[^15][^16] Retrieval itself becomes part of the drafted trajectory, allowing many retrieval steps to be simulated cheaply before being committed. | On TriviaQA, MuSiQue, PubHealth, and ARC‑Challenge, Speculative RAG attains state‑of‑the‑art accuracy while simultaneously reducing end‑to‑end latency relative to standard RAG and to naïve speculative decoding without RAG‑aware drafting.[^15] The blog reports “significant improvements” in both accuracy and latency across tasks, though detailed numbers are in the paper.[^15][^16] | Google describes the algorithm and experiments publicly; the blog does not explicitly confirm a general‑purpose open‑source release, but the technique can in principle be implemented on top of open LMs using speculative‑decoding APIs.[^15] |
| **Self‑guided / Self‑RAG‑style methods** | Summarized in “A Survey on Multimodal Retrieval‑Augmented Generation” (2025)[^17] | Treat the LM as a controller that plans retrieval: it generates intermediate hypotheses, critiques its own answers, and issues follow‑up retrieval queries conditioned on uncertainty or missing information, rather than relying on a fixed one‑shot retriever.[^17] In multimodal settings, these methods orchestrate queries to both text indices and visual stores. | Surveyed systems consistently show improved factuality and robustness over single‑shot RAG, especially on knowledge‑intensive QA, at the cost of additional retrieval rounds.[^17] | The survey catalogs multiple open‑source and commercial implementations (primarily built on open LLMs and vector DBs) but does not define a single canonical framework; instead, it provides design patterns and references to individual repos.[^17] |

**How this changes RAG:** MI‑RAG and Speculative RAG push you toward *agentic retrieval loops* where retrieval is interleaved with reasoning, and a cheaper controller models the search process, making multi‑hop multimodal RAG viable without linearly blowing up latency.[^14][^15][^17]

***

## 3. Context denoising \& long‑context guarantees (Ms‑PoE, SEAL, etc.)

This line of work attacks “lost in the middle” and attention dilution not by changing retrieval, but by *reparameterizing positional encodings and attention heads* so long prompts behave more like retrieval systems.

### Key systems

| Framework | Publication / link | Core architectural divergence | Reported gains | Open‑source / API |
| :-- | :-- | :-- | :-- | :-- |
| **Ms‑PoE (Multi‑scale Positional Encoding)** | “Found in the Middle: How Language Models Use Long Contexts Better via Plug‑and‑Play Positional Encoding”, NeurIPS 2024[^2][^18] | A *training‑free* RoPE modification: rescale position indices differently per attention head, so some heads see effectively shorter contexts and others longer ones, creating a multi‑scale fusion over positions.[^2] This mitigates RoPE’s exponential decay for mid‑context tokens, directly addressing “lost in the middle” without retraining or extra parameters.[^2][^19] | On Zero‑SCROLLS, Ms‑PoE yields up to +3.8 absolute accuracy over vanilla LLMs on average.[^2][^18] A practitioner write‑up reports 20–40% relative accuracy improvements when relevant information is placed in the middle of long multi‑document contexts, with negligible compute overhead.[^19] | Official code is released at GitHub (VITA‑Group/Ms‑PoE), and the method is easily integrated into open‑source long‑context models used inside RAG systems.[^2] |
| **SEAL (Scaling to Emphasize Attention for Long‑Context Retrieval)** | arXiv 2501.15225, ACL 2025[^5][^20][^21] | Observes that specific attention heads correlate strongly (positively or negatively) with long‑context retrieval success; introduces parameter‑efficient fine‑tuning (SEAL‑H for head‑wise, SEAL‑C for channel‑wise scaling) that learns a small set of scalar multipliers for those heads using zero‑shot‑generated training data.[^20][^22] This directly *reweights* attention pathways most responsible for long‑context retrieval tasks. | SEAL significantly improves line‑retrieval and document QA accuracy on LongBench‑style tasks while training only ~10³ extra parameters, and extends usable context length further when combined with training‑free context‑extension tricks.[^20][^21][^22] Out‑of‑domain evaluations show that these attention scalings generalize reasonably well to new tasks with minimal degradation.[^22] | Implementation details are in the arXiv and OpenReview versions; SEAL is framed as a generic PEFT module that could be added to open LLMs, though a turnkey repo is not explicitly linked in the snippets accessed here.[^20][^21] |
| **Advanced RAG context engineering for ‘lost in the middle’** | Blog “Solving the ‘Lost in the Middle’ Problem: Advanced RAG Techniques for Long‑Context LLMs” (2025)[^19] and “Long‑Context LLMs Meet RAG” (2024)[^23] | Proposes production‑oriented RAG recipes: two‑stage retrieval (broad recall + reranking), hybrid semantic/BM25 search, and explicit *context reordering* to place highest‑value evidence at the beginning and end of the prompt where LMs attend more strongly.[^19] These can be layered on top of Ms‑PoE/SEAL to further reduce attention on low‑utility middle chunks. | Empirical analyses show >30% performance degradation when crucial evidence moves from context edges to the middle; the proposed ordering and filtering strategies recover much of this loss in multi‑document QA settings, especially when combined with long‑context models tweaked via Ms‑PoE.[^19][^23] | These are design patterns rather than a single framework; they are implemented in various open‑source RAG stacks and libraries, often alongside Ms‑PoE or similar positional tweaks.[^19] |

**Conformal prediction for RAG:** Practitioners increasingly discuss coverage‑controlled filtering (e.g., retaining only chunks whose retrieval scores exceed a threshold chosen to meet a target recall), but I did not find a widely cited, named 2024–2026 RAG framework that *formally* wraps retrieval in conformal prediction guarantees in the sources accessed here; this seems to be an emerging direction rather than a standardized method yet.[^19][^23]

***

## 4. Multimodal knowledge‑graph RAG (MMKG / VisGraphRAG)

These systems replace independent text/image retrieval with *structured multimodal graphs* that encode cross‑modal entities and relations, then run graph‑based RAG over them.

### Key systems

| Framework | Publication / link | Core architectural divergence | Reported gains | Open‑source / API |
| :-- | :-- | :-- | :-- | :-- |
| **VisGraphRAG** | “Enhance Multimodal Retrieval‑Augmented Generation Using Multimodal Knowledge Graph”, Emerging Science Journal 2025[^24][^6] | Builds a unified multimodal KG where nodes represent entities grounded in both text and images, and edges model visual–textual relations (e.g., “image depicts entity X”, “text describes attribute Y”).[^6] RAG queries this MMKG instead of a plain vector DB, enabling multi‑hop reasoning that jointly follows textual and visual edges. | Compared to a multimodal vector‑database baseline RAG, VisGraphRAG improves answer accuracy from 0.6743 to 0.7629, and RAGAS multimodal relevance from 0.7912 to 0.8802, indicating better cross‑modal alignment and retrieval quality.[^24][^6] | The paper describes the schema and pipeline; the snippet does not point to a public repo, but the approach can be reproduced with existing KG libraries, MMKG toolkits, and graph DBs. |
| **mKG‑RAG** | “mKG‑RAG: Multimodal Knowledge Graph‑Enhanced RAG for Visual Question Answering”, arXiv 2508.05318 (2025)[^25][^26] | Constructs a multimodal KG from documents using MLLM‑powered keyword extraction and vision‑text matching to distill modality‑aligned entities and relations.[^25] Retrieval is a *dual‑stage* process: a question‑aware multimodal retriever first selects relevant subgraphs, then RAG uses those structured entities for answer generation. | On knowledge‑based VQA tasks, mKG‑RAG significantly outperforms prior VQA and multimodal RAG methods, setting new SOTA by better filtering spurious unstructured evidence and focusing on graph‑structured facts; detailed metrics are reported in the paper.[^25] | The method is presented as a generic framework; the snippet does not confirm a public code release, but a research implementation is described in sufficient detail to guide replication. |
| **MKGF (medical MMKG‑RAG)** | “MKGF: A multi‑modal knowledge graph based RAG framework to enhance LVLMs for Medical visual question answering”, Neurocomputing (in press, 2025)[^27] | Builds a large multi‑modal medical KG with 20,545 images for 409 organ/disease entities, and uses it as an external structured KB for MedVQA.[^27] LVLM responses are conditioned on entities and relations retrieved from the KG rather than only on free‑text or images, mitigating hallucinations and making updates easier than full LVLM fine‑tuning. | On SLAKE and VQA‑RAD, MKGF improves a strong medical LVLM baseline by 10.15% and 9.32% in accuracy respectively, demonstrating the benefit of structured multimodal knowledge for domain‑specific RAG.[^27] | The article discusses the KG construction and RAG framework; no GitHub link appears in the snippet, so availability may be limited to the described methods and datasets. |

**How this changes RAG:** Instead of retrieving disjoint text chunks and images, MMKG‑based RAG retrieves *subgraphs* that already encode modality alignment and relations, which is particularly valuable for multi‑hop or domain‑specific reasoning (e.g., symptoms → disease → image findings).[^6][^25][^27]

***

## 5. Optical context compression \& token pruning

Here the focus is on compressing long multimodal contexts—especially documents—into far fewer *visual* or hybrid tokens, and on systematically pruning tokens in long sequences.

### Key systems

| Framework | Publication / link | Core architectural divergence | Reported gains | Open‑source / API |
| :-- | :-- | :-- | :-- | :-- |
| **DeepSeek‑OCR (optical context compression)** | Official site \& docs (2025)[^28][^29]; technical overviews[^4][^30] | Replaces text‑only OCR with a two‑stage VLM: **DeepEncoder** compresses a page image into a small set of visual tokens, then a 3B‑parameter MoE decoder reconstructs text or conditions downstream models.[^4] This is *optical context compression*: treat entire documents as compact vision‑token sequences instead of thousands of text tokens, preserving layout, formulas, and charts. | DeepSeek‑OCR reduces token counts by roughly 7–20× while maintaining strong OCR accuracy on OmniDocBench and related benchmarks.[^4] With ~100 visual tokens per page it surpasses GOT‑OCR 2.0 (≈256 tokens/page), and with <800 tokens per page it outperforms MinerU2.0, which typically uses >6000 tokens/page.[^4] Accuracy stays ≈97% up to ~10× compression but drops toward ~60% at ≈20× compression, highlighting the trade‑off.[^4] | DeepSeek‑OCR models are available on GitHub and Hugging Face, and can be integrated into RAG to store/retrieve *visual tokens* instead of text, as emphasized in vendor and third‑party write‑ups.[^4][^30][^28] |
| **Optical compression for RAG (design pattern)** | Blog “DeepSeek‑OCR: Optical Compression for Long‑Context LLMs and RAG Systems” (Zilliz, 2025)[^30] | Proposes using precomputed visual tokens from DeepSeek‑OCR as the *retrieval unit* in RAG, eliminating repeated tokenization and embedding of raw text.[^30] ColPali‑style visual retrieval can operate directly over these compressed tokens, and only small subsets need to be expanded to text for the generator. | The blog argues this removes tokenization loss and significantly lowers compute by avoiding quadratic attention over thousands of text tokens, especially for large document corpora.[^30] Precise latency and cost savings depend on model and deployment, but case studies show meaningful speedups for large‑scale document QA.[^30] | This is an architectural pattern rather than a specific library, but it builds directly on the open DeepSeek‑OCR models and common VDB/LLM toolchains.[^4][^30] |
| **Multimodal long‑context token compression survey** | “A Survey of Multimodal Long‑Context Token Compression …” (2025)[^31] | Surveys techniques for compressing long multimodal sequences, including spatial and temporal token pruning, landmark (“take‑along”) tokens that persist across windows, and various attention‑based trimming schemes in MLLMs.[^31] These methods aim to preserve salient visual and textual tokens while discarding redundant ones, often in a task‑aware way. | The survey summarizes that aggressive compression can maintain task performance with large token reductions on vision‑language benchmarks, though details and individual metrics are given per method within the paper.[^31] | The work is a survey; it primarily points to individual method repos (some open) rather than providing a unified implementation. |

**On ST3 and take‑along visual conditioning:** The survey indicates that *spatial‑temporal trimming* and *persistent landmark tokens* are active research directions in multimodal long‑context compression, but the snippet accessed here does not name a specific “ST3” or “take‑along” algorithm with published metrics; those likely appear in the full survey and referenced papers rather than as a single eponymous framework.[^31]

***

## Putting it together architecturally

If you want to build a next‑gen RAG stack inspired by these works (without relying on baseline RAG tricks), a reasonable architecture is:

- **Retrieval core:** ColPali‑style visual late interaction (PLAID backend) feeding into Snappy’s patch‑to‑region mapping so you retrieve minimal, spatially grounded regions, optionally over DeepSeek‑OCR visual tokens instead of raw text.[^4][^30][^1][^11]
- **Reasoning loop:** MI‑RAG‑style iterative controller that maintains a reasoning record, issues multi‑queries across text, image, and MMKG subgraphs, and uses Self‑RAG‑style self‑critique to decide when to stop.[^17][^25][^14]
- **Knowledge structure:** MMKG backbone (VisGraphRAG / mKG‑RAG / domain‑specific MKGF) so retrieval returns structured entities and relations rather than flat chunks, enabling multi‑hop cross‑modal reasoning.[^25][^27][^6]
- **Context handling:** Ms‑PoE and/or SEAL applied to the generator LLM to avoid lost‑in‑the‑middle, plus explicit ordering and filtering of retrieved evidence using long‑context RAG heuristics; if you need stronger guarantees, you could layer conformal‑style coverage calibration on top of retrieval scores, though standardized frameworks for that are still emerging.[^2][^20][^19]
- **Compression:** Upstream optical compression (DeepSeek‑OCR) and downstream multimodal token‑pruning strategies from the 2025 survey to keep both retrieval and generation within a tight token budget without sacrificing spatial or semantic fidelity.[^30][^4][^31]

This combination captures the main 2024–2026 frontier directions you highlighted—late‑interaction spatial grounding, iterative/speculative control, statistically informed long‑context handling, MMKG‑based reasoning, and optical/token‑level compression—while avoiding reliance on legacy RAG baselines.
<span style="display:none">[^32][^33][^34][^35][^36][^37][^38][^39][^40][^41][^42][^43][^44][^45][^46]</span>

<div align="center">⁂</div>

[^1]: http://arxiv.org/pdf/2407.01449v3.pdf

[^2]: https://www.microsoft.com/en-us/research/publication/found-in-the-middle-how-language-models-use-long-contexts-better-via-plug-and-play-positional-encoding/

[^3]: https://openreview.net/forum?id=NCcx1qoh26

[^4]: https://www.digitalocean.com/community/tutorials/deepseek-ocr-optical-context-compression

[^5]: https://arxiv.org/abs/2501.15225v2

[^6]: https://www.ijournalse.org/index.php/ESJ/article/view/3369

[^7]: https://www.themoonlight.io/zh/review/reproducibility-replicability-and-insights-into-visual-document-retrieval-with-late-interaction

[^8]: https://arxiv.org/abs/2512.02660

[^9]: https://openreview.net/forum?id=j7nj3qkxxI

[^10]: https://arxiv.org/html/2512.02660v2

[^11]: https://huggingface.co/papers/2512.02660

[^12]: https://arxiv.org/pdf/2205.09707.pdf

[^13]: http://arxiv.org/pdf/2405.00975.pdf

[^14]: https://arxiv.org/html/2509.00798v1

[^15]: https://research.google/blog/speculative-rag-enhancing-retrieval-augmented-generation-through-drafting/

[^16]: https://arxiv.org/pdf/2407.08223.pdf

[^17]: https://github.com/llm-lab-org/Multimodal-RAG-Survey

[^18]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ffdbbe354893979367f93e2121e37dd-Abstract-Conference.html

[^19]: https://www.getmaxim.ai/articles/solving-the-lost-in-the-middle-problem-advanced-rag-techniques-for-long-context-llms/

[^20]: https://arxiv.org/abs/2501.15225

[^21]: https://openreview.net/forum?id=yRd4loGAhJ

[^22]: https://www.themoonlight.io/en/review/seal-scaling-to-emphasize-attention-for-long-context-retrieval

[^23]: https://arxiv.org/html/2410.05983v1

[^24]: https://www.ijournalse.org/index.php/ESJ/article/download/3369/958/11312

[^25]: https://arxiv.org/abs/2508.05318

[^26]: https://arxiv.org/html/2508.05318v1

[^27]: https://www.sciencedirect.com/science/article/abs/pii/S092523122500671X

[^28]: https://deepseek-ocr.io

[^29]: https://unsloth.ai/docs/models/tutorials/deepseek-ocr-2

[^30]: https://zilliz.com/blog/deepseek-ocr-explained-optical-compression-for-scalable-long-context-and-rag-systems

[^31]: https://www.arxiv.org/pdf/2507.20198v2.pdf

[^32]: https://arxiv.org/pdf/2112.01488.pdf

[^33]: https://arxiv.org/pdf/2304.05969.pdf

[^34]: https://www.mdpi.com/1424-8220/24/3/855/pdf?version=1706609864

[^35]: http://arxiv.org/pdf/2408.00380.pdf

[^36]: https://academic.oup.com/bioinformatics/article/40/Supplement_1/i481/7700859

[^37]: https://www.youtube.com/watch?v=nRP-frj5FmI

[^38]: http://arxiv.org/pdf/2404.09468.pdf

[^39]: http://arxiv.org/pdf/2406.16321.pdf

[^40]: http://arxiv.org/pdf/2408.14895.pdf

[^41]: https://www.mdpi.com/1424-8220/24/23/7605

[^42]: https://arxiv.org/pdf/2305.08698.pdf

[^43]: https://aclanthology.org/2023.findings-emnlp.488.pdf

[^44]: https://arxiv.org/pdf/2410.05839.pdf

[^45]: https://arxiv.org/pdf/2209.03299.pdf

[^46]: https://liner.com/review/seal-scaling-to-emphasize-attention-for-longcontext-retrieval

