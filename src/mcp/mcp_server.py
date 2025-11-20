from fastmcp import FastMCP
from typing import Any, Dict, List

from src.rag.rag_generation import RagSpotify

mcp = FastMCP("My MCP Server")

@mcp.tool
def greet(name: str) -> str:
  return f"Hello, {name}!"

@mcp.tool
def list_dictionary() -> List[str]:
  return ["Hello", "World", "Goodbye", "Night"]

@mcp.tool
def search_music(music_search_text: str) -> List[Dict[str, Any]]:
  rag_spotify = RagSpotify()
  return rag_spotify.search(music_search_text)

if __name__ == "__main__":
  mcp.run()
