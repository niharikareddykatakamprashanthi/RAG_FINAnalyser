# RAG FINAnalyser

> A comprehensive benchmarking suite of **6 distinct RAG architectures** for financial document analysis — built on Apple's FY2024 10-K SEC filing.

---

## Overview

This project explores and compares different Retrieval-Augmented Generation (RAG) strategies applied to a real-world financial document. Each implementation is self-contained in its own notebook, progressing from the simplest keyword-based retrieval to complex agentic and knowledge-graph systems.

**Document:** Apple Inc. — Form 10-K FY2024 (121 pages)
**LLM:** `gpt-4o-mini` across all implementations
**Evaluation:** [RAGAS](https://github.com/explodinggradients/ragas) metrics + BERTScore

---

## Project Structure

```
RAG_FINAnalyser/
│
├── Data/
│   └── apple_10k_2024.pdf          # Source: Apple 10-K FY2024
│
├── Traditional_RAG/
│   └── Traditional_RAG.ipynb       # Semantic search with HyDE
│
├── Hybrid_RAG/
│   ├── Hybrid_RAG.ipynb            # Dense (Pinecone) + Sparse (BM25)
│   └── bm25_values.json            # Persisted BM25 encoder
│
├── Multimodel_RAG/
│   └── Multimodel_RAG.ipynb        # FAISS (MMR) + BM25 Ensemble
│
├── Agentic_RAG/
│   └── Agentic_RAG.ipynb           # Agent-based autonomous retrieval
│
├── GraphDB_RAG/
│   └── GraphDB.ipynb               # Neo4j knowledge graph + Cypher queries
│
├── Vectorless_RAG/
│   └── Vectorless_RAG.ipynb        # Pure BM25 — no embeddings
│
├── requirements.txt
├── pyproject.toml
└── main.py
```

---

## RAG Implementations

### 1. Traditional RAG
**Notebook:** [Traditional_RAG/Traditional_RAG.ipynb](Traditional_RAG/Traditional_RAG.ipynb)

The baseline implementation. Uses semantic similarity search augmented with **HyDE (Hypothetical Document Embeddings)** — generating a hypothetical answer first to improve retrieval relevance.

| Component | Detail |
|---|---|
| Embeddings | OpenAI Embeddings |
| Vector Store | ChromaDB (ephemeral) |
| Retrieval | Similarity search, k=5 |
| Enhancement | HyDE chain |
| Chunking | 2000 tokens, 400 overlap |

---

### 2. Hybrid RAG
**Notebook:** [Hybrid_RAG/Hybrid_RAG.ipynb](Hybrid_RAG/Hybrid_RAG.ipynb)

Combines **dense vector search** (semantic) with **sparse BM25** (keyword) retrieval via Pinecone's hybrid search. Captures both semantic intent and exact term matches — especially effective for financial terminology.

| Component | Detail |
|---|---|
| Dense Embeddings | HuggingFace `all-MiniLM-L6-v2` (384-dim) |
| Sparse Encoder | BM25Encoder (pinecone-text) |
| Vector Store | Pinecone Serverless (AWS us-east-1, dotproduct metric) |
| Retriever | PineconeHybridSearchRetriever |
| Enhancement | HyDE chain |

---

### 3. Multimodel RAG
**Notebook:** [Multimodel_RAG/Multimodel_RAG.ipynb](Multimodel_RAG/Multimodel_RAG.ipynb)

An **EnsembleRetriever** combining FAISS with **MMR (Maximal Marginal Relevance)** for diversity and BM25 for keyword recall. Weighted fusion ensures both semantic richness and lexical coverage.

| Component | Detail |
|---|---|
| Dense Embeddings | OpenAI Embeddings → FAISS |
| Sparse Retriever | BM25Retriever (k=4) |
| Ensemble Weights | BM25: 40% / FAISS: 60% |
| FAISS Strategy | MMR — k=6, fetch_k=30, lambda=0.7 |
| Enhancement | HyDE chain |

---

### 4. Agentic RAG
**Notebook:** [Agentic_RAG/Agentic_RAG.ipynb](Agentic_RAG/Agentic_RAG.ipynb)

An **agent-based** system using the `phidata` framework. The agent autonomously decides when and how to query the knowledge base, enabling multi-turn conversational interactions without a fixed retrieval pipeline.

| Component | Detail |
|---|---|
| Framework | phidata / agno |
| Vector Store | ChromaDB (named collection) |
| Interaction | Multi-turn interactive loop |
| Deduplication | Content-based chunk deduplication |
| Visibility | Tool invocations shown in debug mode |

---

### 5. GraphDB RAG
**Notebook:** [GraphDB_RAG/GraphDB.ipynb](GraphDB_RAG/GraphDB.ipynb)

The most structurally sophisticated implementation. Uses `LLMGraphTransformer` to convert document chunks into a **Neo4j knowledge graph**, then generates **Cypher queries** from natural language. Falls back to vector search when Cypher returns empty results.

| Component | Detail |
|---|---|
| Graph Database | Neo4j |
| Graph Builder | LLMGraphTransformer (LangChain Experimental) |
| Query Language | Cypher (auto-generated from NL) |
| Fallback | Neo4jVector similarity search |
| PDF Extraction | pdfplumber (text + tables) |

**Graph Schema (custom):**
- **Nodes:** `Company`, `Product`, `Region`, `Person`, `Metric`, `FinancialItem`, `RiskFactor`, `FiscalPeriod`, `Document`
- **Relationships:** `HAS_REVENUE`, `SELLS`, `OPERATES_IN`, `LED_BY`, `FACES_RISK`, `PART_OF`, `REPORTED_IN`, `MENTIONS`

---

### 6. Vectorless RAG
**Notebook:** [Vectorless_RAG/Vectorless_RAG.ipynb](Vectorless_RAG/Vectorless_RAG.ipynb)

A **zero-embedding** approach using only **Okapi BM25** keyword scoring. One document per page, in-memory index. Demonstrates that production-quality answers are achievable without any embedding model — at a fraction of the cost and latency.

| Component | Detail |
|---|---|
| Library | `rank_bm25` (BM25Okapi) |
| Indexing | Page-level (121 pages) |
| Tokenization | `\b[a-z0-9]+\b` regex |
| Vector Store | None |
| Citations | Automatic page references in answers |

---

## Performance Comparison

Evaluated on 10 financial questions from Apple's 10-K using [RAGAS](https://github.com/explodinggradients/ragas) and BERTScore.

| Architecture | Faithfulness | Answer Relevancy | Context Recall | Context Precision | BERTScore F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| Traditional RAG | 0.80 | 0.59 | 0.60 | 0.60 | 0.84–0.94 |
| Hybrid RAG | 0.70 | 0.59 | **0.80** | 0.67 | 0.84–0.99 |
| Multimodel RAG | **0.80** | 0.59 | 0.73 | 0.64 | 0.84–0.99 |
| Agentic RAG | — | — | — | — | — |
| GraphDB RAG | — | — | — | — | — |
| Vectorless RAG | 0.73 | 0.59 | 0.40 | 0.37 | 0.84–0.95 |

> Agentic and GraphDB implementations are optimized for interactive/structured use cases and were not evaluated with RAGAS in this study.

**Key Insight:** Hybrid RAG achieves the highest context recall (0.80), making it best suited for comprehensive financial data extraction. Vectorless RAG is the lightest option with surprisingly competitive faithfulness for keyword-heavy queries.

---

## Tech Stack

| Category | Libraries |
|---|---|
| LLM & Embeddings | `langchain-openai`, `langchain-huggingface`, `sentence-transformers` |
| Vector Stores | `chromadb`, `pinecone`, `faiss-cpu` |
| Knowledge Graph | `neo4j`, `langchain-neo4j`, `langchain-experimental` |
| Agentic Framework | `phidata`, `agno` |
| BM25 / Keyword | `rank-bm25`, `pinecone-text` |
| PDF Processing | `pypdf`, `pdfplumber` |
| RAG Framework | `langchain==0.3.25`, `langchain-core`, `langchain-community` |
| Evaluation | `ragas==0.1.10`, `bert-score`, `datasets` |
| Utilities | `python-dotenv`, `pandas`, `numpy`, `tqdm`, `matplotlib` |

---

## Setup

### Prerequisites
- Python 3.11+
- API keys: OpenAI, Pinecone, Neo4j (for respective notebooks)

### Installation

```bash
git clone https://github.com/<your-username>/RAG_FINAnalyser.git
cd RAG_FINAnalyser

# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

### Running a Notebook

```bash
jupyter notebook Traditional_RAG/Traditional_RAG.ipynb
```

Each notebook is fully self-contained — run cells top to bottom.

---

## Sample Questions Answered

All implementations were tested against questions drawn from Apple's 10-K FY2024:

- What was Apple's total net revenue in FY2024?
- How much did Apple spend on R&D in 2024?
- What is the breakdown of revenue by product segment?
- What are the key risk factors Apple disclosed?
- Who are the executive officers listed in the 10-K?
- What is Apple's total liabilities as of September 2024?

---

## Architecture Decision Guide

| Use Case | Recommended Architecture |
|---|---|
| Quick prototype, low cost | Vectorless RAG |
| General Q&A over documents | Traditional RAG |
| Mixed terminology (financial/legal) | Hybrid RAG |
| Diverse, non-redundant retrieval | Multimodel RAG |
| Conversational / multi-turn chat | Agentic RAG |
| Complex relational queries | GraphDB RAG |

---

## License

This project is for educational purposes. Apple's 10-K is a publicly available SEC filing.
