import asyncio
import os
import shutil
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

# =========================== Environment setup ===============================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = os.getenv("AVIATION_STACK_API_KEY") or os.getenv("AVIATIONSTACK_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

UVX_COMMAND = shutil.which("uvx") or "uvx"

# The OpenWeather forecast tool does not request metric units, so its
# temperatures are Kelvin. The model is told so it does not report "290 degrees".
FORECAST_UNITS_NOTE = (
    "NOTE: temperatures in this forecast are in Kelvin; subtract 273.15 to get degrees Celsius."
)


def _require_env(name: str, value: str | None) -> str:
    """Validate required environment variables."""
    if not value:
        raise RuntimeError(f"{name} is missing. Add {name}=your_key to the project .env file.")
    return value


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    """Pass only the system variables a subprocess needs, plus its own API key.

    The servers started through uvx are third-party packages, so they must not
    see unrelated secrets such as OPENAI_API_KEY or DATABASE_URL.
    """
    allowed_keys = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC",
        "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
        "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "UV_CACHE_DIR",
    }
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed_keys}
    for key, value in updates.items():
        if value:
            env[key] = value
    return env


def _redact(text: str) -> str:
    """Remove API keys from text before it is printed or logged."""
    for secret in (TAVILY_API_KEY, AVIATION_STACK_API_KEY, OPENWEATHER_API_KEY, OPENAI_API_KEY):
        if secret:
            text = text.replace(secret, "***")
    return text


def _describe(exc: BaseException) -> str:
    """Readable error text; unwraps the ExceptionGroup that anyio task groups raise."""
    inner = getattr(exc, "exceptions", None)
    if inner:
        return "; ".join(_describe(item) for item in inner)
    return f"{type(exc).__name__}: {exc}"


# ================================== LLM ======================================

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=_require_env("OPENAI_API_KEY", OPENAI_API_KEY),
    timeout=60,
    max_retries=2,
)


# ================================ MCP client =================================

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"Authorization": f"Bearer {TAVILY_API_KEY or ''}"},
        },
        "aviationstack": {
            "transport": "stdio",
            "command": UVX_COMMAND,
            "args": ["aviationstack-mcp"],
            "env": _subprocess_env(AVIATION_STACK_API_KEY=AVIATION_STACK_API_KEY),
        },
        "weather": {
            "transport": "stdio",
            "command": UVX_COMMAND,
            "args": ["--with", "mcp<2", "openweather-mcp==0.1.0"],
            "env": _subprocess_env(OPENWEATHER_API_KEY=OPENWEATHER_API_KEY),
        },
    }
)


# ============================ MCP tool discovery =============================

_tool_cache: dict[tuple[str, str], Any] = {}


async def _get_server_tool(server_name: str, tool_name: str):
    """Load one tool from one MCP server, caching it after the first lookup.

    Listing tools starts the server (a new process for stdio servers), so doing
    it on every call is slow. A cached tool still opens its own session per call,
    so it is safe to reuse across event loops and threads.
    """
    cached = _tool_cache.get((server_name, tool_name))
    if cached is not None:
        return cached

    if server_name == "tavily":
        _require_env("TAVILY_API_KEY", TAVILY_API_KEY)
    elif server_name == "aviationstack":
        _require_env("AVIATION_STACK_API_KEY", AVIATION_STACK_API_KEY)
    elif server_name == "weather":
        _require_env("OPENWEATHER_API_KEY", OPENWEATHER_API_KEY)

    if server_name in ("aviationstack", "weather") and shutil.which("uvx") is None:
        raise RuntimeError("uvx was not found. Install uv and run `uvx --version`.")

    # Discover tools from only the requested server.
    tools = await client.get_tools(server_name=server_name)
    for item in tools:
        _tool_cache[(server_name, item.name)] = item

    tool = _tool_cache.get((server_name, tool_name))
    if tool is None:
        available = ", ".join(sorted(item.name for item in tools)) or "none"
        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found on server '{server_name}'. "
            f"Available tools: {available}"
        )
    return tool


# ============================ MCP connection test ============================

async def get_all_tools() -> None:
    """Test every MCP server independently; one failure does not stop the others."""
    for server_name in ("tavily", "aviationstack", "weather"):
        try:
            tools = await client.get_tools(server_name=server_name)
            names = ", ".join(tool.name for tool in tools) or "no tools"
            print(f"{server_name}: OK -> {names}")
            for tool in tools:
                print(f"  {tool.name}: {tool.args}")
        except Exception as exc:
            print(f"{server_name}: FAILED -> {_redact(_describe(exc))}")


# ================================= Tavily MCP ================================

async def tavily_mcp_search(query: str):
    """Search the web using the Tavily MCP server."""
    search_tool = await _get_server_tool("tavily", "tavily_search")
    return await search_tool.ainvoke({"query": query})


# =============================== AviationStack MCP ===========================

async def aviation_mcp_call(tool_name: str, tool_args: dict[str, Any] | None = None):
    """Run a tool from the AviationStack MCP server.

    list_airports and list_airlines accept limit, offset and search, for example
    aviation_mcp_call("list_airports", {"search": "Lisbon", "limit": 5}).
    Without arguments they return only the first 10 entries.
    """
    aviation_tool = await _get_server_tool("aviationstack", tool_name)
    return await aviation_tool.ainvoke(tool_args or {})


# ================================ OpenWeather MCP ============================

async def weather_mcp_search(city: str):
    """Current weather for a city (metric units)."""
    weather_tool = await _get_server_tool("weather", "get_current_weather")
    return await weather_tool.ainvoke({"city": city})


async def forecast_mcp_search(city: str):
    """Five-day forecast for a city. Temperatures are Kelvin, and the result says so."""
    forecast_tool = await _get_server_tool("weather", "get_weather_forecast")
    result = await forecast_tool.ainvoke({"city": city})
    return f"{FORECAST_UNITS_NOTE}\n{result}"


# ============================== Destination extractor ========================

def extract_destination(query: str) -> str:
    """Extract the destination using the LLM."""
    prompt = (
        "Extract only the destination city or country from the travel request.\n\n"
        f"Travel request:\n{query}\n\n"
        "Return only the destination name. Do not add any explanation."
    )
    destination = str(llm.invoke(prompt).content).strip()
    if not destination:
        raise ValueError("The destination could not be extracted.")
    return destination


# ============================== Test MCP servers =============================

if __name__ == "__main__":
    asyncio.run(get_all_tools())