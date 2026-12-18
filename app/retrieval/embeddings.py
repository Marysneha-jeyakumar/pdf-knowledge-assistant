from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embeddings