# TravelPathfinder — Multi-Agent AI Travel Planner

TravelPathfinder is an agentic AI travel planning system built with LangGraph, OpenAI and the Model Context Protocol (MCP). It coordinates specialized agents to generate personalized, budget-aware travel itineraries using external information and human feedback.

## Key Features

- **Multi-agent orchestration:** Supervisor-based coordination of specialized travel agents.
- **Dynamic routing:** Executes only the specialist agents selected for a request.
- **Input guardrails:** Screens requests for travel relevance and inappropriate content.
- **Structured outputs:** Pydantic schemas for guardrail decisions, routing and constraint extraction in a single LLM call.
- **MCP integration:** Tavily, AviationStack and OpenWeather server configurations.
- **Parallel execution:** Concurrent flight, hotel and weather research agents.
- **Asynchronous tool calling:** Independent MCP operations using `asyncio.gather()`.
- **Human-in-the-Loop (HITL):** Itinerary approval or revision before finalization.
- **Persistent state:** PostgreSQL checkpointing and connection pooling.
- **Performance optimization:** Aviation data caching, context truncation and reuse of extracted constraints.

## Architecture

```mermaid
flowchart TD
    A[User Request] --> B[Supervisor Agent]
    B --> C{Guardrail Decision}
    C -->|Blocked| D[Guardrail Response]
    D --> Z[END]
    C -->|Allowed| E[Dynamic Agent Selection]
    E -->|If selected| F[Flight Agent]
    E -->|If selected| G[Hotel Agent]
    E -->|If selected| H[Weather Agent]
    F <--> F1[AviationStack MCP]
    G <--> G1[Tavily MCP]
    H <--> H1[OpenWeather MCP]
    F --> I{Budget Required?}
    G --> I
    H --> I
    E -->|No research agents| I
    I -->|Yes| J[Budget Agent]
    I -->|No| K[Itinerary Agent]
    J --> K
    K --> L[Human Review - Interrupt]
    L -->|Approval or feedback| M[Final Agent]
    M --> Z
    P[(PostgreSQL Checkpointer)] -.-> B
    P -.-> L
    P -.-> M
```

Selected research agents execute concurrently before the workflow proceeds to budget analysis or itinerary generation.

## Agent Responsibilities

| Agent | Responsibility |
|---|---|
| Supervisor | Validates requests, extracts constraints and selects agents |
| Flight | Generates flight guidance using airport and airline reference data |
| Hotel | Retrieves accommodation information through Tavily |
| Weather | Retrieves current weather and forecasts |
| Budget | Estimates expenses and evaluates budget feasibility |
| Itinerary | Combines available results into a draft travel plan |
| Human Approval | Pauses execution for approval or revision feedback |
| Final | Produces the final plan based on the draft and human feedback |

## MCP Integration

The project uses LangChain's `MultiServerMCPClient` to discover and asynchronously invoke tools from multiple servers.

| MCP Server | Transport | Purpose |
|---|---|---|
| Tavily | Streamable HTTP | Web search and hotel recommendations |
| AviationStack | stdio | Airport and airline reference information |
| OpenWeather | stdio | Current weather and forecasts |

Tavily is remotely hosted. AviationStack and OpenWeather are configured to run as local subprocesses through `uvx`. The MCP client discovers tools from the requested server and invokes them using `ainvoke()`.

## Technical Implementation

### Dynamic Routing and Structured Outputs

The supervisor performs guardrail validation, agent selection and travel constraint extraction in a single structured LLM call. Pydantic models define the response schema, including destination, origin, duration, budget, travel style and special preferences. LangGraph conditional edges determine the execution path.

### Parallel and Asynchronous Execution

Concurrency is implemented at two levels:

- **Graph level:** Selected flight, hotel and weather agents execute in parallel using LangGraph fan-out and fan-in routing.
- **Tool level:** Independent MCP operations execute concurrently using `asyncio.gather()`.

```python
async def _fetch_weather(city: str):
    return await asyncio.gather(
        weather_mcp_search(city),
        forecast_mcp_search(city),
    )
```

The flight agent similarly retrieves airport and airline reference data concurrently. This design reduces unnecessary sequential waiting during independent I/O operations.

### Human-in-the-Loop

LangGraph's `interrupt()` pauses the workflow after draft itinerary generation. The user can approve the draft or provide revision feedback. Execution resumes using the same thread ID and a `Command`:

```python
Command(resume={"approved": approved, "feedback": feedback})
```

The final agent incorporates the user's decision and feedback.

### PostgreSQL Checkpointing

`PostgresSaver` persists graph state, allowing interrupted workflows to resume using their thread IDs. A Psycopg connection pool manages database connections.

### Performance and Cost Optimization

| Technique | Implementation |
|---|---|
| Dynamic routing | Avoids unnecessary specialist execution |
| Combined supervisor call | Guardrail, routing and constraint extraction in one call |
| Parallel research | Concurrent flight, hotel and weather agents |
| Async MCP calls | Concurrent independent tool operations |
| Aviation cache | Six-hour in-memory cache of airport and airline reference data |
| Thread-safe cache | `threading.Lock()` protects shared cache access |
| Context truncation | Limits individual downstream result sections to 6,000 characters |
| Constraint reuse | Reuses destination extracted by the supervisor |
| Direct retrieval | Hotel agent does not require an additional LLM call |
| LLM call tracking | Custom state reducer aggregates successful logical LLM calls |

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM | OpenAI GPT-5.4-mini |
| Orchestration | LangGraph |
| LLM framework | LangChain |
| Tool integration | MCP, langchain-mcp-adapters |
| External services | Tavily, AviationStack, OpenWeather |
| Structured outputs | Pydantic |
| Persistence | PostgreSQL, PostgresSaver |
| Database connectivity | Psycopg, ConnectionPool |
| Concurrency | asyncio, threading |
| Package management | uv, uvx |
| Environment management | python-dotenv |

## Installation and Setup

### Prerequisites

- Python 3.10 or later, subject to dependency requirements
- uv and uvx
- PostgreSQL database
- API credentials for the configured services

### Install Dependencies

If the repository includes a configured `pyproject.toml`, run:

```bash
uv sync
```

Alternatively, install the core backend dependencies:

```bash
uv add langgraph langchain-core langchain-openai langchain-mcp-adapters langgraph-checkpoint-postgres "psycopg[binary,pool]" pydantic python-dotenv certifi
```

Verify that `uvx` is available:

```bash
uvx --version
```

### Environment Variables

Configure the following variables in a `.env` file accessible to both backend modules. The MCP client explicitly looks for `.env` in its own directory.

```dotenv
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATION_STACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=your_postgresql_connection_url
OPENAI_MODEL=gpt-5.4-mini
APP_NAME=TravelPathfinder
DB_POOL_SIZE=10
```

Keep `.env` and credentials out of version control.

### Test MCP Connections

From the directory containing `Mcp_client.py`, run:

```bash
uv run python Mcp_client.py
```

This discovers tools and displays their input schemas. Follow successful discovery with actual tool invocation tests to verify credentials and compatibility.

## Backend Usage

The backend exposes `run_travel_agent()` and `resume_travel_agent()` for integration with an application or API layer. Import these functions from your backend module before running the following examples.

### Start a Travel Request

```python
result = run_travel_agent(
    user_input="Plan a 5-day trip to Goa from Kolkata within INR 35,000. Include flights, hotels and weather."
)
print(result["answer"])
print(result["thread_id"])
print(result["requires_approval"])
```

### Approve the Itinerary

If the result requires approval:

```python
final_result = resume_travel_agent(
    thread_id=result["thread_id"],
    approved=True,
)
print(final_result["answer"])
```

### Request a Revision

Alternatively, resume the paused workflow with feedback:

```python
final_result = resume_travel_agent(
    thread_id=result["thread_id"],
    approved=False,
    feedback="Reduce accommodation expenses and include more beaches.",
)
print(final_result["answer"])
```

The backend returns structured dictionaries containing the answer, thread ID, approval status, selected agents, travel constraints, specialist results and LLM call count.

## Example Requests

- Plan a 7-day trip to Switzerland within INR 1,50,000.
- Suggest affordable hotels and a 3-day itinerary for Jaipur.
- Plan a family trip to Goa, including flights, accommodation, weather and estimated expenses.

## Generated Output

The final response is prompted to include a trip summary, flight guidance, hotel suggestions, weather information, day-by-day itinerary, estimated budget and travel recommendations.

## Current Limitations

- Flight guidance uses airport and airline reference data, not verified live ticket availability or exact airfare.
- Hotel search does not guarantee live room availability or booking prices.
- Weather results depend on external API availability and forecast coverage.
- Budget estimates are LLM-generated and may differ from actual expenses.
- The current HITL workflow supports one approval or revision stage before finalization.
- The supervisor uses a fail-open fallback when its structured LLM call fails.
- MCP package compatibility and tool schemas must be verified in the runtime environment.
- The application provides travel planning guidance rather than direct flight or hotel booking.

## Future Improvements

- Integrate route-specific flight availability and live pricing.
- Add iterative itinerary revision and approval cycles.
- Improve guardrail failure handling and external tool error recovery.
- Introduce automated itinerary quality and factual accuracy evaluation.
- Add latency, token usage and API cost monitoring.
- Improve MCP session reuse and automated integration testing.

## Project Objective

TravelPathfinder demonstrates the practical application of agentic AI through multi-agent orchestration, dynamic routing, structured outputs, MCP integration, concurrent execution, persistent state management and human-in-the-loop workflows.
