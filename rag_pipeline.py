from sentence_transformers import SentenceTransformer
from ctransformers import AutoModelForCausalLM
import faiss
import numpy as np

# Load TXT Document 
file_path = "data/document.txt"

with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Chunking (3–5 lines + metadata) 
def chunk_text(lines, chunk_size=4):
    chunks = []
    metadata = []

    for i in range(0, len(lines), chunk_size):
        chunk = "".join(lines[i:i+chunk_size])
        chunks.append(chunk)
        metadata.append({
            "chunk_id": len(chunks)-1,
            "line_range": f"{i}-{i+chunk_size-1}"
        })

    return chunks, metadata

chunks, metadata = chunk_text(lines)

#  Embedding 
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embed_model.encode(chunks)

#  FAISS 
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(chunk_embeddings))

# Mapping 
chunk_mapping = {i: chunks[i] for i in range(len(chunks))}

#  Load LLM 
llm = AutoModelForCausalLM.from_pretrained(
    "models",
    model_file="mistral.gguf",
    model_type="mistral"
)

#  Query Rewriting 
def rewrite_query(query):
    prompt = f"""
Rewrite this into a SHORT search query (max 10 words).
Do NOT explain. Only return the query.

Query:
{query}

Rewritten:
"""
    rewritten = llm(prompt, max_new_tokens=20)
    return rewritten.strip().split("\n")[0]

#  Validation 
def validate_answer(context, answer):
    prompt = f"""
Check if answer is supported by context.

Context:
{context}

Answer:
{answer}

Reply ONLY:
SUPPORTED or NOT_SUPPORTED
"""
    verdict = llm(prompt, max_new_tokens=10).upper()
    return verdict.startswith("SUPPORTED")

# CLI Loop 
while True:
    user_query = input("\nAsk a question (type 'exit' to quit): ")
    if user_query.lower() == "exit":
        break

    # Rewrite
    rewritten = rewrite_query(user_query)
    print("Rewritten Query:", rewritten)

    # Embed query
    query_embedding = embed_model.encode([rewritten])

    # Retrieve top 3
    k = 3
    _, indices = index.search(query_embedding, k)

    retrieved_chunks = []
    for i in indices[0]:
        if i == -1:
            continue
        retrieved_chunks.append(chunk_mapping[int(i)])
    if len(retrieved_chunks) == 0:
        print("\nFINAL ANSWER:\nI could not find this in the provided document.")
        continue

    context = "\n".join(retrieved_chunks)

    print("\n--- Retrieved Context ---\n", context)

    #  Generate Answer 
    prompt = f"""
Answer ONLY using this context.

Context:
{context}

Question:
{user_query}

If not found, say:
"I could not find this in the provided document."

Answer:
"""

    answer = llm(prompt, max_new_tokens=120)

    #Validate
    if not validate_answer(context, answer):
        final_answer = "I could not find this in the provided document."
    else:
        final_answer = answer

    print("\nFINAL ANSWER:\n", final_answer)