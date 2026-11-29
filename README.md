# DEV

**DEV** is a personal AI assistant built around a hybrid AI architecture: OpenAI models for complex reasoning, coding assistance and research, and local models through Ollama for suitable tasks.

> **Status:** Early development — Stage 2 (chat orchestration foundation). The internal orchestration service is implemented; the public chat API, persistence and memory layers remain planned.

## Principles

- Hybrid by design: cloud and local models use a common provider interface.
- User-controlled memory: DEV owns its memory; only selected, approved context is shared.
- Permission-first execution: models may propose actions, but DEV enforces permissions.
- Privacy-aware routing: sensitive content is not sent to a cloud provider without an appropriate policy.
- Small, verifiable steps: each subsystem is tested before expansion.

## Current implementation

The repository currently provides:

- A FastAPI backend with a process liveness endpoint at `GET /health`.
- OpenAI Responses API and local Ollama provider adapters.
- Deterministic provider routing with explicit privacy constraints and bounded fallback rules.
- An internal chat orchestrator that connects routing to providers, validates provider identity/model configuration, protects `LOCAL_ONLY` requests, and normalizes responses.
- Pytest coverage for health checks, provider adapters, routing policy/schemas and orchestration.

The chat orchestrator is currently a service layer. It is **not yet exposed as a public chat API route**. Conversation persistence, user memory, permissioned tools and voice interfaces are also not implemented.

## Technology

| Area | Initial choice |
|---|---|
| Backend | Python, FastAPI |
| Cloud AI | OpenAI Responses API |
| Local AI | Ollama |
| Configuration | Pydantic Settings |
| Initial persistence | SQLite (planned for memory stage) |
| API communication | REST; WebSocket streaming later |
| Tests | Pytest |

## Requirements

- Python 3.11 or newer
- Git
- Internet access for dependencies and OpenAI API use
- Ollama is optional for the initial setup; required for local-model integration

## Local setup

From the repository root:

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` in the repository root. Never commit `.env` or put API keys in source code, README files, screenshots or frontend code.

### 4. Start the backend

```bash
python -m uvicorn backend.app.main:app --reload
```

- Health check: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

The health endpoint currently verifies that the API process is running. It does not yet check OpenAI or Ollama connectivity.

### 5. Run tests

```bash
python -m pytest
```

## Repository structure

```text
Dev/
├── backend/
│   └── app/
│       ├── orchestrator/  # Internal chat orchestration service
│       ├── providers/     # OpenAI and Ollama adapters
│       ├── router/        # Schemas, enums and deterministic policy
│       ├── config.py
│       └── main.py        # FastAPI health endpoint
├── docs/
│   └── architecture.md
├── tests/
│   ├── test_health.py
│   ├── test_orchestrator.py
│   ├── test_providers.py
│   ├── test_router_policy.py
│   └── test_router_schemas.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Security

- Keep credentials in local environment variables or a secrets manager.
- Use least-privilege permissions for future tools and integrations.
- Require confirmation for consequential actions such as modifying files, sending messages, installing software or running privileged commands.
- Keep an audit trail for tool actions.
- Do not expose the development server directly to the public internet.
- Treat `LOCAL_ONLY` as a hard boundary: it must never fall back to a cloud provider.

## Roadmap

- [x] Establish the Python backend and health endpoint
- [x] Implement OpenAI and Ollama provider adapters
- [x] Add deterministic, privacy-aware model routing
- [x] Implement the internal chat orchestration service
- [x] Add provider, routing and orchestrator regression tests
- [ ] Expose a validated chat request/response API
- [ ] Add runtime provider health checks and explicit availability reporting
- [ ] Add conversation/session persistence
- [ ] Design the memory hub and selected-context bridge
- [ ] Add permissioned tools with confirmation gates
- [ ] Add voice and additional interfaces in later stages

## License

No license has been selected. Until one is added, this repository does not grant general permission to reuse, modify or redistribute its contents.
