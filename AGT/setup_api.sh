cd /cluster/home/gw/Backend_project/AGT

mkdir -p app/api app/services app/schemas

cat > app/api/gene_routes.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/api/gene_routes.py

FastAPI routes for gene query API:
1. normal JSON query endpoint
2. SSE streaming endpoint
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.gene_api_schema import GeneQueryRequest, GeneQueryResponse
from app.services.gene_query_service import query_gene_once, query_gene_sse


router = APIRouter(prefix="/api/gene", tags=["gene"])


@router.get("/health")
def gene_health() -> dict:
    return {
        "status": "ok",
        "service": "gene_data_api",
        "streaming": True,
    }


@router.post("/query", response_model=GeneQueryResponse)
def query_gene(request: GeneQueryRequest) -> GeneQueryResponse:
    try:
        result = query_gene_once(
            query=request.query,
            return_trace=request.return_trace,
            natural_answer=request.natural_answer,
        )
        return GeneQueryResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/query/stream")
def query_gene_stream(request: GeneQueryRequest) -> StreamingResponse:
    try:
        return StreamingResponse(
            query_gene_sse(
                query=request.query,
                return_trace=request.return_trace,
                natural_answer=request.natural_answer,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
PY

cat > app/services/gene_query_service.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/services/gene_query_service.py

Service layer:
1. build runtime + llm dependencies
2. support sync query
3. support full SSE streaming:
   - runtime events
   - answer token streaming
   - final payload
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from functools import lru_cache
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

from AGT.shared.config_loader import ConfigLoader
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.prompt_runner import PromptRunner

from AGT.branches.gene_data.runtime.gene_data_llm_runtime import GeneDataLLMRuntime
from AGT.branches.gene_data.tools import GeneAPIClient


PROJECT_ROOT = "/cluster/home/gw/Backend_project/AGT"


def _build_real_prompt_runner(llm_client: Any) -> Any:
    sig = inspect.signature(PromptRunner.__init__)
    param_names = [p for p in sig.parameters.keys() if p != "self"]

    if "client" in param_names:
        return PromptRunner(client=llm_client)

    if "llm_client" in param_names:
        return PromptRunner(llm_client=llm_client)

    if "llm" in param_names:
        return PromptRunner(llm=llm_client)

    if len(param_names) == 1:
        return PromptRunner(llm_client)

    raise RuntimeError(
        f"Unable to construct PromptRunner. Detected __init__ params={param_names}"
    )


@lru_cache(maxsize=1)
def _get_runtime_and_prompt_runner() -> Tuple[GeneDataLLMRuntime, PromptRunner]:
    config_loader = ConfigLoader(project_root=PROJECT_ROOT)
    loaded_config: Dict[str, Any] = config_loader.load_all()

    gene_api_cfg = loaded_config.get("gene_api", {})
    if not isinstance(gene_api_cfg, dict) or not gene_api_cfg:
        raise RuntimeError("gene_api config is empty or invalid.")

    llm_cfg = loaded_config.get("llm", {})
    if not isinstance(llm_cfg, dict) or not llm_cfg:
        raise RuntimeError("llm config is empty or invalid.")

    api_client = GeneAPIClient(gene_api_cfg)
    llm_client = LLMClient.from_config(loaded_config)
    prompt_runner = _build_real_prompt_runner(llm_client)

    runtime_cfg = loaded_config.setdefault("runtime", {})
    runtime_cfg["parse_mode"] = "llm"
    runtime_cfg["strict_llm_parse"] = True
    runtime_cfg["return_renderable_output_by_default"] = True
    runtime_cfg["debug"] = True

    runtime = GeneDataLLMRuntime(
        config_loader=config_loader,
        config=loaded_config,
        llm_client=llm_client,
        prompt_runner=prompt_runner,
        api_client=api_client,
    )
    return runtime, prompt_runner


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _normalize_citations(citations: Any) -> List[Dict[str, Any]]:
    if not isinstance(citations, list):
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(citations, start=1):
        if isinstance(item, dict):
            out.append(
                {
                    "id": item.get("id") or item.get("citation_id") or f"C{i}",
                    "title": item.get("title"),
                    "text": item.get("text") or item.get("snippet") or item.get("summary"),
                    "source": item.get("source") or item.get("journal") or item.get("publisher"),
                    "year": item.get("year"),
                    "url": item.get("url"),
                }
            )
        else:
            out.append(
                {
                    "id": f"C{i}",
                    "title": None,
                    "text": str(item),
                    "source": None,
                    "year": None,
                    "url": None,
                }
            )
    return out


def _build_answer_prompts(final_payload: Dict[str, Any]) -> tuple[str, str]:
    query = final_payload.get("query", "")
    branch = final_payload.get("branch", "gene_data")
    intent = final_payload.get("intent", "gene_query")
    render_type = final_payload.get("render_type", "gene_result_panel")

    data = final_payload.get("data", {}) if isinstance(final_payload.get("data"), dict) else {}
    parsed_query = data.get("parsed_query")
    normalized_results = data.get("normalized_results")
    merged_view = data.get("merged_view")
    evidence_index = data.get("evidence_index")
    citation_validation = data.get("citation_validation")
    output_obj = data.get("output")
    citations = _normalize_citations(data.get("citations", []))

    system_prompt = """
你是一个严谨的基因信息问答助手。
你的任务是基于给定的结构化检索结果，为用户生成自然语言回答。

要求：
1. 只能依据提供的数据回答，不要编造。
2. 回答自然、清晰、简洁，优先直接回答用户问题。
3. 如果有证据支持，请在相关句子末尾使用方括号引用，如 [C1]、[C2]。
4. 只能使用提供的 citation id。
5. 若证据不足，必须明确说明。
6. 不要输出 JSON，不要展示推理过程，只输出最终回答文本。
7. 用户问题是中文时，请用中文回答。
""".strip()

    user_prompt_obj = {
        "task": "根据以下 gene_data runtime 结构化结果，生成最终自然语言回答。",
        "user_query": query,
        "branch": branch,
        "intent": intent,
        "render_type": render_type,
        "parsed_query": parsed_query,
        "normalized_results": normalized_results,
        "merged_view": merged_view,
        "evidence_index": evidence_index,
        "citation_validation": citation_validation,
        "output": output_obj,
        "citations": citations,
    }

    return system_prompt, _compact_json(user_prompt_obj)


def _generate_natural_answer(prompt_runner: PromptRunner, final_payload: Dict[str, Any]) -> str:
    system_prompt, user_prompt = _build_answer_prompts(final_payload)
    return prompt_runner.run_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    ).strip()


def _generate_natural_answer_stream(
    prompt_runner: PromptRunner,
    final_payload: Dict[str, Any],
) -> Iterable[str]:
    system_prompt, user_prompt = _build_answer_prompts(final_payload)

    if hasattr(prompt_runner, "run_stream"):
        yield from prompt_runner.run_stream(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return

    # fallback: no real stream support
    text = prompt_runner.run_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    ).strip()
    if text:
        yield text


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _sse_event(event: str, data: Any, event_id: Optional[str] = None) -> str:
    payload = data if isinstance(data, str) else _json_dumps(data)
    lines: List[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    for line in payload.splitlines():
        lines.append(f"data: {line}")
    lines.append("")
    lines.append("")
    return "\n".join(lines)


def query_gene_once(
    query: str,
    return_trace: bool = False,
    natural_answer: bool = True,
) -> Dict[str, Any]:
    runtime, prompt_runner = _get_runtime_and_prompt_runner()

    final_payload = runtime.run_nl(
        query=query,
        user_id="api-user",
        source="fastapi-gene-query",
        metadata={"lang": "zh", "mode": "api"},
        return_state=False,
        return_trace=return_trace,
        renderable_output=True,
    )

    if not isinstance(final_payload, dict):
        raise RuntimeError("Runtime result must be a dict for API response.")

    answer = final_payload.get("answer")
    if natural_answer:
        try:
            answer = _generate_natural_answer(prompt_runner, final_payload)
        except Exception:
            answer = final_payload.get("answer")

    return {
        "success": bool(final_payload.get("success", True)),
        "branch": str(final_payload.get("branch", "gene_data")),
        "query": str(final_payload.get("query", query)),
        "answer": answer,
        "data": final_payload.get("data", {}),
        "runtime_meta": final_payload.get("runtime_meta", {}),
        "errors": final_payload.get("errors", []),
        "trace": final_payload.get("trace"),
    }


def query_gene_sse(
    query: str,
    return_trace: bool = False,
    natural_answer: bool = True,
) -> Generator[str, None, None]:
    runtime, prompt_runner = _get_runtime_and_prompt_runner()

    stream_id = str(int(time.time() * 1000))
    final_payload: Optional[Dict[str, Any]] = None

    yield _sse_event(
        event="start",
        data={
            "success": True,
            "query": query,
            "branch": "gene_data",
            "mode": "sse",
        },
        event_id=f"{stream_id}-0",
    )

    try:
        idx = 1

        for event in runtime.stream_nl(
            query=query,
            user_id="api-user",
            source="fastapi-gene-query-sse",
            metadata={"lang": "zh", "mode": "api_sse"},
            return_trace=return_trace,
            renderable_output=True,
        ):
            event_type = event.get("type", "runtime")

            if event_type == "final":
                payload = event.get("payload")
                if isinstance(payload, dict):
                    final_payload = payload
                    yield _sse_event(
                        event="runtime_final",
                        data={
                            "success": bool(payload.get("success", True)),
                            "branch": payload.get("branch", "gene_data"),
                            "query": payload.get("query", query),
                        },
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
                continue

            if event_type == "error":
                err = event.get("error", {})
                yield _sse_event(
                    event="error",
                    data={
                        "stage": "runtime",
                        "type": err.get("type"),
                        "message": err.get("message"),
                        "raw": event,
                    },
                    event_id=f"{stream_id}-{idx}",
                )
                idx += 1
                return

            yield _sse_event(
                event="runtime_event",
                data=event,
                event_id=f"{stream_id}-{idx}",
            )
            idx += 1

        if final_payload is None:
            raise RuntimeError("No final payload returned from runtime stream.")

        answer_text = final_payload.get("answer")

        if natural_answer:
            yield _sse_event(
                event="answer_start",
                data={
                    "mode": "llm_stream",
                    "query": query,
                },
                event_id=f"{stream_id}-{idx}",
            )
            idx += 1

            answer_chunks: List[str] = []
            try:
                for chunk in _generate_natural_answer_stream(prompt_runner, final_payload):
                    if not isinstance(chunk, str):
                        chunk = str(chunk)
                    if not chunk:
                        continue
                    answer_chunks.append(chunk)
                    yield _sse_event(
                        event="answer_token",
                        data={"text": chunk},
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
            except Exception as exc:
                fallback_answer = final_payload.get("answer") or ""
                if fallback_answer:
                    yield _sse_event(
                        event="answer_token",
                        data={"text": fallback_answer},
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
                    answer_text = fallback_answer
                else:
                    yield _sse_event(
                        event="error",
                        data={
                            "stage": "answer_generation",
                            "type": exc.__class__.__name__,
                            "message": str(exc),
                        },
                        event_id=f"{stream_id}-{idx}",
                    )
                    idx += 1
                    return

            merged_answer = "".join(answer_chunks).strip()
            if merged_answer:
                answer_text = merged_answer

            yield _sse_event(
                event="answer_done",
                data={"answer": answer_text or ""},
                event_id=f"{stream_id}-{idx}",
            )
            idx += 1

        response_payload = {
            "success": bool(final_payload.get("success", True)),
            "branch": str(final_payload.get("branch", "gene_data")),
            "query": str(final_payload.get("query", query)),
            "answer": answer_text,
            "data": final_payload.get("data", {}),
            "runtime_meta": final_payload.get("runtime_meta", {}),
            "errors": final_payload.get("errors", []),
            "trace": final_payload.get("trace"),
        }

        yield _sse_event(
            event="final",
            data=response_payload,
            event_id=f"{stream_id}-{idx}",
        )
        idx += 1

        yield _sse_event(
            event="done",
            data={"success": True},
            event_id=f"{stream_id}-{idx}",
        )

    except Exception as exc:
        yield _sse_event(
            event="error",
            data={
                "stage": "service",
                "type": exc.__class__.__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            event_id=f"{stream_id}-fatal",
        )
        yield _sse_event(
            event="done",
            data={"success": False},
            event_id=f"{stream_id}-end",
        )
PY

cat > app/main.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/main.py

FastAPI entrypoint.

Run with:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from app.api.gene_routes import router as gene_router


app = FastAPI(
    title="AGT Gene Data API",
    version="0.2.0",
    description="Gene data API with JSON + SSE streaming support",
)

app.include_router(gene_router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "app": "AGT",
        "streaming": True,
    }
PY

cat > app/api/__init__.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
PY

cat > app/services/__init__.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
PY

cat > app/schemas/__init__.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
PY

cat > app/schemas/gene_api_schema.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/schemas/gene_api_schema.py
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GeneQueryRequest(BaseModel):
    query: str = Field(..., description="Natural-language gene query")
    return_trace: bool = Field(default=False)
    natural_answer: bool = Field(default=True)


class GeneQueryResponse(BaseModel):
    success: bool
    branch: str
    query: str
    answer: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    runtime_meta: Dict[str, Any] = Field(default_factory=dict)
    errors: List[Any] = Field(default_factory=list)
    trace: Optional[List[Any]] = None
PY