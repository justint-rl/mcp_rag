'''
RAG - generate vector embeddings
Store in duckDB
Crate a function that MCP can use for search
https://www.kaggle.com/datasets/wardabilal/spotify-global-music-dataset-20092025
'''

import csv
import duckdb
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from numpy import ndarray
import numpy as np

from src.rag.embedding_generation import EmbeddingGenerator


class RagSpotify:
  def __init__(self, db_path: str = None):
    self._file_path = Path(__file__).parent / "documents" / "spotify_data_clean.csv"
    self._db_path = db_path or str(Path(__file__).parent / "db" / "spotify_vectors.db")
    self._db_conn: Optional[duckdb.DuckDBPyConnection] = None
    self._embedding_generator = EmbeddingGenerator()

  def generate_and_store_embeddings(self):
    """
    Load CSV file into memory
    Generate embeddings for text and persist in DuckDB
    """
    print("\nLoading CSV file...")
    data = self._load_csv()
    self._print_sample(data, sample_size=5)

    print("\nGenerating embeddings...")
    data_with_embeddings = self._generate_embeddings(data)
    print(f"Generated {len(data_with_embeddings)} embeddings")

    self._store_in_duckdb(data_with_embeddings)
    print(f"\nStored embeddings in {self._db_path}")

  def _load_csv(self, has_header: bool = True) -> List[List[str]]:
    with open(self._file_path) as csv_file:
      csv_reader = csv.reader(csv_file, delimiter=",")
      csv_rows = []
      for row in csv_reader:
        if has_header:
          has_header = False
          continue
        csv_rows.append(row)
    return csv_rows

  def _print_sample(self, data: List[Any], sample_size: int) -> None:
    sample_data = data[0:sample_size]
    for song_row in sample_data:
      print(song_row)

  def _generate_embeddings(self, data: List[List[str]]) -> List[Tuple[int, List[str], ndarray]]:
    data_with_embeddings = []
    total_rows = len(data)
    for idx, row in enumerate(data):
      percent_complete = idx / total_rows * 100
      if round(percent_complete) % 10 == 0:
        print(f"Generated embeddings completed: {percent_complete}%")
      text = ",".join(row)
      embedding = self._embedding_generator.generate_embedding(text)
      data_with_embeddings.append((idx, row, embedding))
    return data_with_embeddings

  def _store_in_duckdb(self, data_with_embeddings: List[Tuple[int, List[str], ndarray]]) -> None:
    conn = self._get_connection()

    conn.execute("""
      CREATE TABLE IF NOT EXISTS spotify_embeddings (
        id INTEGER PRIMARY KEY,
        data VARCHAR,
        embedding BLOB
      )
    """)

    conn.execute("DELETE FROM spotify_embeddings")

    for row_id, row_data, embedding in data_with_embeddings:
      data_str = ",".join(row_data)
      embedding_bytes = embedding.astype(np.float32).tobytes()

      conn.execute("""
        INSERT INTO spotify_embeddings (id, data, embedding)
        VALUES (?, ?, ?)
      """, (row_id, data_str, embedding_bytes))

    conn.commit()

  def _get_connection(self) -> duckdb.DuckDBPyConnection:
    if self._db_conn is None:
      self._db_conn = duckdb.connect(self._db_path)
    return self._db_conn

  def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    query_embedding = self._embedding_generator.generate_embedding(query)

    conn = self._get_connection()

    results = conn.execute("""
      SELECT id, data, embedding
      FROM spotify_embeddings
    """).fetchall()

    similarities = []
    for row_id, data, stored_embedding in results:
      stored_vec = np.frombuffer(stored_embedding, dtype=np.float32)
      similarity = self._cosine_similarity(query_embedding, stored_vec)
      similarities.append((row_id, data, similarity))

    similarities.sort(key=lambda x: x[2], reverse=True)

    return [
      {
        "id": row_id,
        "data": data,
        "similarity": float(similarity)
      }
      for row_id, data, similarity in similarities[:top_k]
    ]

  def _cosine_similarity(self, vec1: ndarray, vec2: ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

  def close(self):
    if self._db_conn:
      self._db_conn.close()
      self._db_conn = None


if __name__ == "__main__":
  rag_spotify = RagSpotify()

  # print("=== Generating and storing embeddings ===")
  # rag_spotify.generate_and_store_embeddings()

  print("\n=== Testing search ===")
  query = "f1 racing music"
  results = rag_spotify.search(query, top_k=3)

  print(f"\nSearch results for '{query}':")
  for i, result in enumerate(results, 1):
    print(f"\n{i}. Similarity: {result['similarity']:.4f}")
    print(f"   Data: {result['data'][:100]}...")

  rag_spotify.close()
