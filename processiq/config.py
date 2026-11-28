"""
config.py — every setting ProcessIQ uses, in one place.

Change things here (model names, folders, plant limits) instead of
hunting through the code.
"""
import os
from pathlib import Path

# The project root folder (the folder that contains app.py).
# __file__ is this file's path; .parent twice goes up from processiq/ to ProcessIQ/.
ROOT = Path(__file__).resolve().parent.parent

# ---------- Folders ----------
DOCS_DIR = ROOT / "docs"          # put SOPs and manuals (PDF, TXT, DOCX, MD) here
DATA_DIR = ROOT / "data"          # machine list, electricity prices, sensor data
INDEX_DIR = ROOT / "storage"      # ChromaDB saves the document index here

# ---------- Local AI (Ollama) ----------
# os.getenv reads an environment variable if it exists, otherwise uses the default.
# Docker sets OLLAMA_HOST so the app can reach the Ollama container.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("PROCESSIQ_LLM", "llama3.2")          # try "llama3.2:1b" on a slow PC
EMBED_MODEL = os.getenv("PROCESSIQ_EMBED", "nomic-embed-text")
LLM_TIMEOUT_S = 300.0     # CPU-only PCs can be slow; give the model time to answer

# ---------- Retrieval (RAG) ----------
CHUNK_SIZE = 512          # how many tokens of a document go in each searchable chunk
CHUNK_OVERLAP = 64        # overlap so a sentence cut between chunks isn't lost
TOP_K = 4                 # how many chunks we hand the model per question

# ---------- Plant settings for the scheduler ----------
PRODUCTION_TARGET = 900   # units needed per day
POWER_CAP_KW = 120        # max total power the plant can draw at once (demand limit)

# ---------- SPC ----------
SPC_BASELINE_POINTS = 120  # first N readings (2 hours of 1-minute data) set "normal"
