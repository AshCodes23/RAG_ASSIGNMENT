

## 🚀 RAG Q&A System using FAISS

---

## 📌 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system that answers user queries based strictly on a provided document.

The system processes a `.txt` file, converts it into embeddings, stores them in a FAISS vector database, retrieves relevant chunks using similarity search, and generates grounded answers using an LLM.

---

## ⚙️ Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-link>
cd project-folder
```

---

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

---

### 3. Install Required Libraries

```bash
pip install sentence-transformers faiss-cpu numpy ctransformers
```

---

### 4. Add Document

Place your file here:

```
data/document.txt
```

---

### 5. Add Local LLM

Place model here:

```
models/mistral.gguf
```

---

### 6. Run the Program

```bash
python rag_pipeline.py
```

---

## 📚 Required Libraries

* sentence-transformers
* faiss-cpu
* numpy
* ctransformers

---

## 🏗️ Architecture Breakdown

The system follows this pipeline:

**1. Chunking**
The input text file is divided into chunks of 3–5 lines, preserving semantic meaning and adding metadata (chunk ID and line range).

**2. Embedding**
Each chunk is converted into a dense vector using the `all-MiniLM-L6-v2` model.

**3. FAISS Storage**
The embeddings are stored in a FAISS index for efficient similarity search.

**4. Retrieval**
User queries are embedded and compared using cosine similarity to retrieve the Top-K relevant chunks.

**5. Generation**
The retrieved context is passed to an LLM (Mistral) to generate a grounded answer.

---

## 🧠 Discussion Questions

---

### 1. Why are text embeddings necessary for an effective retrieval system?

Text embeddings convert natural language into numerical vectors that capture semantic meaning. This allows the system to perform similarity search based on meaning rather than exact keyword matching, enabling more accurate and flexible retrieval.

---

### 2. Why use a RAG approach instead of simply pasting the entire document into the LLM's prompt?

LLMs have context length limits and may not handle large documents efficiently. RAG retrieves only the most relevant parts of the document, reducing computation and improving accuracy while preventing irrelevant information from influencing the answer.

---

### 3. How does the size of your text chunks impact the quality and accuracy of the retrieval phase?

Smaller chunks improve precision but may lose context, while larger chunks preserve context but may reduce retrieval accuracy. A balanced size (3–5 lines) ensures meaningful context while maintaining retrieval efficiency.

---

### 4. What are the inherent limitations of this specific, foundational RAG setup?

* No reranking of retrieved results
* Limited context window of LLM
* CPU-based inference is slow
* No handling of ambiguous queries
* Basic similarity search without hybrid retrieval

---

## 📸 Sample Output

Example:

**Question:**
what happened to the server?

**Answer:**
The server experienced downtime due to excessive memory usage caused by an unoptimized background process.

---

## 🎯 Key Features

✔ Semantic search using embeddings
✔ Efficient retrieval with FAISS
✔ Context-grounded answer generation
✔ Fallback mechanism for missing answers
✔ CLI-based interaction
