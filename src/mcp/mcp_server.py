from fastmcp import FastMCP

from typing import List

mcp = FastMCP("My MCP Server")

@mcp.tool
def greet(name: str) -> str:
  return f"Hello, {name}!"

@mcp.tool
def search_dictionary(name: str) -> List[str]:
  return ["Hello", "World", "Goodbye", "Night"]

if __name__ == "__main__":
  mcp.run()
