from functools import lru_cache

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"


class MiniLMEmbeddings(Embeddings):
    """The all-MiniLM-L6-v2 model on ONNX, which does not need PyTorch."""

    def __init__(self):
        self._model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: list) -> list:
        return [vector.tolist() for vector in self._model(texts)]

    def embed_query(self, text: str) -> list:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the embedding model on first use and reuse it afterwards."""
    return MiniLMEmbeddings()


def build_vector_store(
    transcript: str, collection_name: str = COLLECTION_NAME
) -> Chroma:
    """Index a transcript, replacing anything already in the collection.

    Args:
        transcript: The full transcript text.
        collection_name: Give each meeting its own name, so that questions
            about one meeting are never answered from another.
    """
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    vector_store = load_vector_store(collection_name)
    vector_store.reset_collection()
    vector_store.add_documents(docs)

    return vector_store


def load_vector_store(collection_name: str = COLLECTION_NAME) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def is_indexed(vector_store: Chroma) -> bool:
    return bool(vector_store.get(limit=1)["ids"])


def delete_vector_store(collection_name: str) -> None:
    load_vector_store(collection_name).delete_collection()


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
