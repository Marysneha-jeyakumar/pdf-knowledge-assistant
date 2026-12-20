
import os
from pathlib import Path

from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]


# Load environment variables
load_dotenv(BASE_DIR / ".env")


# ==================================
# DIRECTORY CONFIGURATION
# ==================================

PDF_DIR = BASE_DIR / "data" / "pdfs"

CHROMA_DIR = BASE_DIR / "data" / "chroma"


# ==================================
# ANTHROPIC CONFIGURATION
# ==================================

ANTHROPIC_API_KEY = os.getenv(
    "ANTHROPIC_API_KEY"
)

ANTHROPIC_MODEL = os.getenv(
    "ANTHROPIC_MODEL",
    "claude-sonnet-4-6"
)


# ==================================
# EMBEDDING CONFIGURATION
# ==================================

EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==================================
# CHROMADB CONFIGURATION
# ==================================

CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "pdf_knowledge_base"
)

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "mock"
).lower()

CHECKPOINT_DIR = BASE_DIR / "data" / "checkpoints"

CHECKPOINT_DB = (
    CHECKPOINT_DIR / "conversations.sqlite"
)