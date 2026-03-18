# AGT Application Layer (app/) Documentation

## 1. Overview

The `app/` module serves as the **application interface layer** of the AGT (Agentic Gene Tool) system. It is responsible for exposing structured runtime capabilities (from `AGT.branches.*`) through standardized APIs, enabling external systems and users to interact with the gene data reasoning pipeline.

This layer is designed with the following principles:

* **Separation of concerns**: strict isolation between API, service, and runtime layers
* **Reproducibility**: deterministic configuration and runtime initialization
* **Extensibility**: pluggable runtime, LLM, and tool components
* **Traceability**: full support for trace, debug, and evidence validation

---

## 2. Module Structure

```
app/
├── api/                  # FastAPI route definitions
│   ├── __init__.py
│   └── gene_routes.py
│
├── services/             # Service orchestration layer
│   ├── __init__.py
│   └── gene_query_service.py
│
├── schemas/              # Request / response schemas (Pydantic)
│   ├── __init__.py
│   └── gene_api_schema.py
│
├── bootstrap.py          # Application initialization logic
├── main.py               # FastAPI entrypoint
├── settings.py           # Environment and configuration management
└── README.md
```

---

## 3. Layered Architecture

### 3.1 API Layer (`api/`)

Defines HTTP endpoints using FastAPI.

Responsibilities:

* Input validation (via Pydantic schemas)
* Routing requests to service layer
* Returning standardized responses
* Supporting both synchronous and streaming (SSE) interfaces

Key endpoints:

* `POST /api/gene/query`
* `POST /api/gene/query/stream`

---

### 3.2 Service Layer (`services/`)

The service layer is the **core orchestration layer** bridging API and runtime.

Responsibilities:

* Construct runtime dependencies (LLM, API clients)
* Invoke runtime execution (`run_nl`, `stream_nl`)
* Perform post-processing (answer regeneration, validation)
* Ensure output consistency across layers

Key features:

* LLM-based answer regeneration
* SSE token streaming
* Final-stage citation validation
* Debug instrumentation for runtime outputs

---

### 3.3 Schema Layer (`schemas/`)

Defines strict data contracts for API interaction.

Includes:

* `GeneQueryRequest`
* `GeneQueryResponse`

Design goals:

* Strong typing
* Forward compatibility
* Decoupling from runtime internal state

---

### 3.4 Bootstrap Layer (`bootstrap.py`)

Responsible for system initialization.

Responsibilities:

* Load configuration from YAML
* Initialize logging
* Construct LLM client
* Construct gene API client
* Initialize runtime context
* Build `GeneDataLLMRuntime`

Key design decisions:

* RuntimeContext is **lightweight** and does not carry heavy dependencies
* Runtime owns LLM and tool clients
* Dynamic compatibility with PromptRunner constructors

---

### 3.5 Entry Point (`main.py`)

Defines the FastAPI application instance and registers routes.

Responsibilities:

* Initialize application metadata
* Mount API routers
* Provide health check endpoints

---

### 3.6 Settings (`settings.py`)

Centralized configuration management using Pydantic Settings.

Features:

* Environment variable support
* `.env` compatibility
* Strong typing for application-level configuration

---

## 4. Runtime Integration

The `app/` module integrates with:

```
AGT.branches.gene_data.runtime.gene_data_llm_runtime
```

Execution pipeline:

```
User Query
    ↓
API Layer
    ↓
Service Layer
    ↓
GeneDataLLMRuntime
    ↓
Nodes Pipeline
    ↓
Structured Output
    ↓
LLM Answer Regeneration
    ↓
Citation Validation
    ↓
Final Response
```

---

## 5. Streaming (SSE) Design

The system supports Server-Sent Events (SSE) for incremental output.

Event types:

* `start`
* `runtime_event`
* `runtime_final`
* `answer_start`
* `answer_token`
* `answer_done`
* `final`
* `error`
* `done`

Design goals:

* Low-latency user feedback
* Transparent runtime execution
* Separation between runtime events and LLM generation

---

## 6. Citation Validation Strategy

The system performs **two-stage validation**:

1. Runtime-level validation
2. Service-level final validation (based on final answer)

Advantages:

* Prevents hallucinated citations
* Ensures alignment between answer and evidence
* Provides traceable validation reports

---

## 7. Design Considerations

### 7.1 Decoupling

* Runtime does not depend on FastAPI
* Service layer does not depend on HTTP semantics

### 7.2 Extensibility

* New branches (e.g., disease_data) can reuse the same app structure
* Runtime replacement requires minimal API changes

### 7.3 Observability

* Debug logs at multiple stages
* Trace support for runtime execution
* Structured error propagation

### 7.4 Robustness

* Fallback mechanisms for PromptRunner
* Defensive initialization for clients
* Safe handling of malformed runtime outputs

---

## 8. Future Extensions

Potential enhancements:

* Multi-branch routing (gene + disease + variant)
* Authentication and access control
* Rate limiting and caching
* Distributed deployment support
* Integration with frontend dashboards

---

## 9. Summary

The `app/` module provides a **production-oriented interface layer** for AGT, transforming complex multi-stage gene data reasoning into accessible, traceable, and scalable APIs.

It bridges:

* Structured biomedical computation
* LLM-based reasoning
* Real-time user interaction

while maintaining strict engineering discipline and modular design.
