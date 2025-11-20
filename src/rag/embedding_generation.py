from numpy import ndarray
from sentence_transformers import SentenceTransformer

_llm_embedding_model = "all-MiniLM-L6-v2"

class EmbeddingGenerator:
  def __init__(self, llm_embedding_model: str = _llm_embedding_model):
    self._model = SentenceTransformer(llm_embedding_model)

  def generate_embedding(self, text: str) -> ndarray:
    return self._model.encode(text)
