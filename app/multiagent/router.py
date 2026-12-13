import structlog
from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAIError

from app.graph.nodes import GraphError
from app.multiagent.privilege import PrivilegeViolation
from app.multiagent.runtime import AgentRuntime, build_response, get_agent_runtime, resume_run, start_run, thread_config
from app.multiagent.schemas import AgentEstimateRequest, AgentRunResponse, ReviewDecision

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/estimate/agents", tags=["multiagent"])


async def _graph(runtime: AgentRuntime):
    try:
        return await runtime.graph()
    except RuntimeError as exc:
        logger.error("multiagent_misconfigured", error=str(exc))
        raise HTTPException(status_code=500, detail="The multi-agent flow is misconfigured.") from exc


@router.post("", response_model=AgentRunResponse)
async def start_estimation(
    request: AgentEstimateRequest, runtime: AgentRuntime = Depends(get_agent_runtime)
) -> AgentRunResponse:
    """Run the agents. The response is either the final estimate or, when the
    estimate is not reliable enough, `awaiting_human_review`."""
    graph = await _graph(runtime)
    try:
        estimation_id = await start_run(graph, request.transcript)
    except (OpenAIError, GraphError, PrivilegeViolation) as exc:
        logger.error("multiagent_failed", error_type=type(exc).__name__, exc_info=True)
        raise HTTPException(status_code=502, detail="The agents could not produce an estimate.") from exc
    return build_response(estimation_id, await graph.aget_state(thread_config(estimation_id)))


@router.post("/{estimation_id}/resume", response_model=AgentRunResponse)
async def resume_estimation(
    estimation_id: str, decision: ReviewDecision, runtime: AgentRuntime = Depends(get_agent_runtime)
) -> AgentRunResponse:
    """Resume a paused run with the reviewer's decision (approve, adjust or reject)."""
    graph = await _graph(runtime)
    snapshot = await graph.aget_state(thread_config(estimation_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No execution found for that id.")
    if not snapshot.next:
        raise HTTPException(status_code=409, detail="That execution is not waiting for a review.")
    try:
        await resume_run(graph, estimation_id, decision)
    except (OpenAIError, GraphError, PrivilegeViolation) as exc:
        logger.error("multiagent_resume_failed", error_type=type(exc).__name__, exc_info=True)
        raise HTTPException(status_code=502, detail="The run could not be resumed.") from exc
    return build_response(estimation_id, await graph.aget_state(thread_config(estimation_id)))


@router.get("/{estimation_id}", response_model=AgentRunResponse)
async def read_estimation(
    estimation_id: str, runtime: AgentRuntime = Depends(get_agent_runtime)
) -> AgentRunResponse:
    """Current state of a run, including a pending review. Lets a client recover a paused run later."""
    graph = await _graph(runtime)
    snapshot = await graph.aget_state(thread_config(estimation_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No execution found for that id.")
    return build_response(estimation_id, snapshot)
