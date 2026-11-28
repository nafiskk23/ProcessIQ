"""
rag.py — the "words" brain: answers questions from your SOPs and manuals.

RAG = Retrieval-Augmented Generation, in 4 steps:
  1. LOAD    every document in docs/ (PDFs are read page by page, so we know page numbers)
  2. SPLIT   pages into small chunks and turn each chunk into an EMBEDDING
             (a list of numbers that captures its meaning) using nomic-embed-text
  3. STORE   the embeddings in ChromaDB (a vector database) on disk, so we only do this once
  4. ASK:    embed the question, find the most similar chunks, and give ONLY those
             chunks to LLaMA 3.2 with strict instructions to answer from them and cite them.
Everything runs on your computer through Ollama. Nothing goes to the cloud.
"""
import json
import urllib.request
from dataclasses import dataclass, field

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from . import config

COLLECTION = "processiq_docs"

# The instructions the model gets with every question. This is where we force
# "answer from the documents only" and "say I don't know" behavior.
QA_PROMPT = """You are ProcessIQ, an assistant for manufacturing maintenance technicians.
Answer the QUESTION using ONLY the numbered SOURCES below.
Rules:
- Cite the sources you use like [1] or [2] right after the fact they support.
- If the sources do not contain the answer, reply exactly:
  "I don't know - this isn't covered in the loaded documents."
- Never invent part numbers, values, times, or steps.
- Keep safety steps (lockout/tagout, do-not-restart warnings) when they apply.
- Be concise. Use numbered steps for procedures.

SOURCES:
{sources}

QUESTION: {question}

ANSWER:"""


# ---------- Model connections ----------

def get_llm():
    return Ollama(model=config.LLM_MODEL, base_url=config.OLLAMA_HOST,
                  request_timeout=config.LLM_TIMEOUT_S, temperature=0.1,
                  context_window=8192)


def get_embed_model():
    return OllamaEmbedding(model_name=config.EMBED_MODEL, base_url=config.OLLAMA_HOST)


def ollama_status() -> dict:
    """Ask Ollama which models are installed. Returns {'running': bool, 'models': [...]}."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_HOST}/api/tags", timeout=3) as r:
            models = [m["name"] for m in json.load(r).get("models", [])]
        return {"running": True, "models": models}
    except Exception:
        return {"running": False, "models": []}


# ---------- Steps 1-3: build or load the index ----------

def _collection(reset=False):
    client = chromadb.PersistentClient(
        path=str(config.INDEX_DIR),
        settings=chromadb.config.Settings(anonymized_telemetry=False))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass   # nothing to delete the first time
    return client.get_or_create_collection(COLLECTION)


def build_index(embed_model=None):
    """Read docs/, chunk, embed, and save to ChromaDB. Run again after adding documents."""
    embed_model = embed_model or get_embed_model()
    documents = SimpleDirectoryReader(str(config.DOCS_DIR), recursive=True).load_data()
    if not documents:
        raise ValueError(f"No documents found in {config.DOCS_DIR}")
    vector_store = ChromaVectorStore(chroma_collection=_collection(reset=True))
    storage = StorageContext.from_defaults(vector_store=vector_store)
    splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage,
                                            transformations=[splitter],
                                            embed_model=embed_model)
    return index, len(documents)


def load_index(embed_model=None):
    """Load the saved index, or build it if it doesn't exist yet."""
    embed_model = embed_model or get_embed_model()
    collection = _collection()
    if collection.count() == 0:
        return build_index(embed_model)[0]
    return VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=collection),
                                              embed_model=embed_model)


# ---------- Step 4: ask ----------

@dataclass
class Source:
    number: int
    file: str
    page: str
    score: float
    text: str


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)


def ask(question: str, index=None, llm=None, top_k=None) -> Answer:
    index = index or load_index()
    llm = llm or get_llm()

    # Find the chunks whose meaning is closest to the question.
    nodes = index.as_retriever(similarity_top_k=top_k or config.TOP_K).retrieve(question)

    sources = []
    for i, n in enumerate(nodes, 1):
        meta = n.node.metadata
        sources.append(Source(number=i,
                              file=meta.get("file_name", "unknown"),
                              page=str(meta.get("page_label", "?")),
                              score=round(float(n.score or 0), 3),
                              text=n.node.get_content().strip()))

    if not sources:
        return Answer("I don't know - this isn't covered in the loaded documents.", [])

    source_block = "\n\n".join(f"[{s.number}] ({s.file}, page {s.page})\n{s.text}"
                               for s in sources)
    reply = llm.complete(QA_PROMPT.format(sources=source_block, question=question))
    return Answer(str(reply).strip(), sources)
