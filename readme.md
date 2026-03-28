# RAG System & Ragas Evaluation

This project implements a Retrieval-Augmented Generation (RAG) system utilizing **LangGraph**, **ChromaDB**, and **Ollama**. It focuses on answering complex queries about AI Agents and Prompt Engineering. The repository includes an automated evaluation pipeline powered by the **Ragas** framework to benchmark the system's performance using an "LLM-as-a-judge" methodology.

## 🚀 Architecture Overview

### Components Used:
- **Framework Structure:** LangGraph (`StateGraph`) ensures structured, sequential passing of data (via a `TypedDict` state) through retrieval and generation nodes.
- **Document Loading & Chunking:** `UnstructuredURLLoader` scraping highly detailed technical blogs (Lilian Weng's posts on LLM Agents and Prompt Engineering). Text is split via `RecursiveCharacterTextSplitter`.
- **Embeddings:** Vector embeddings are handled locally by `Nomic-Embed-Text-v1.5` (multimodal) via Ollama, optimizing for high-quality mathematical context comparisons.
- **Vector Store:** `Chroma` database retrieves the top 5 chunks (`k=5`) using cosine similarity.
- **Generator / Judge Model:** Powered by Moonshot AI's massive `Kimi-k2.5:cloud` accessed seamlessly via Ollama. It acts both as the generating LLM and the Ragas evaluator.

## 📊 Latest Evaluation Results

The pipeline uses **Ragas v0.2+** to calculate four critical metrics. Based on the latest run querying *"What are agents?"*, the system achieved the following scores:

| Metric | Score | Analysis |
| :--- | :---: | :--- |
| **Faithfulness** | `1.0000` | **Perfect.** The LLM achieved 100% factual consistency. It did not hallucinate any information; everything in its generated answer was strictly backed by the retrieved context. |
| **Context Precision** | `1.0000` | **Perfect.** The retriever was highly accurate. It successfully recognized the most relevant chunks of text from the database and placed them at the very top of the retrieved list. |
| **Answer Relevancy** | `0.7612` | **Good.** The generated answer was highly relevant to the user's prompt. A score of ~76% indicates it answered the core question well, though it may have included slight tangents or lacked a tiny bit of directness compared to a flawless human answer. |
| **Context Recall** | `0.2500` | **Needs Tuning.** While the retrieved chunks were highly relevant (Precision 1.0), the retriever did not fetch *all* the necessary information to fully reconstruct the comprehensive ground truth. Because the ground truth detailed specific features like "memory, planning, and reflection," the `k=5` chunk limit likely left some of those specific concepts behind in the database. |

### 🛠️ Optimization Next Steps
To improve the **Context Recall** score from `0.25` to `0.80+`, consider:
1. Increasing the retrieval `k` value in ChromaDB from `5` to `8` or `10`.
2. Adjusting the `RecursiveCharacterTextSplitter` chunk size to ensure related concepts (like memory and planning) aren't split across too many different chunks.

## ⚙️ Usage Setup
Ensure the required packages are installed (`langchain`, `langgraph`, `ragas`, `langchain-ollama`, etc.) and ensure the models are running locally or via the cloud connection:
```bash
ollama run kimi-k2.5:cloud
ollama pull DC1LEX/nomic-embed-text-v1.5-multimodal:latest
```

Run the pipeline:
```bash
python rag.py
```
*Note: A detailed evaluation report is automatically saved to `ragas_evaluation_results.csv` after execution.*