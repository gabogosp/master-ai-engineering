import structlog
from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAIError

from app.graph.nodes import GraphError
from app.graph.runtime import GraphRuntime, get_graph_runtime, run_estimation
from app.graph.schemas import GraphEstimateRequest, GraphEstimateResponse, GraphStateResponse

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["graph"])


@router.post("/estimate/graph", response_model=GraphEstimateResponse)
async def graph_estimate(
    request: GraphEstimateRequest, runtime: GraphRuntime = Depends(get_graph_runtime)
) -> GraphEstimateResponse:
    try:
        graph = await runtime.graph()
        estimation_id, result = await run_estimation(graph, request.transcript)
    except RuntimeError as exc:
        logger.error("graph_misconfigured", error=str(exc))
        raise HTTPException(status_code=500, detail="The estimation graph is misconfigured.") from exc
    except (OpenAIError, GraphError) as exc:
        logger.error("graph_failed", error_type=type(exc).__name__, exc_info=True)
        raise HTTPException(status_code=502, detail="The graph could not produce an estimate.") from exc

    return GraphEstimateResponse(
        estimation_id=estimation_id,
        status=result["status"],
        estimate=result["estimate"],
        validation=result["validation"],
        requirements=result.get("requirements", []),
        components=list(result.get("components", [])),
        errors=result.get("errors", []),
    )


@router.get("/estimate/graph/{estimation_id}", response_model=GraphStateResponse)
async def graph_state(
    estimation_id: str, runtime: GraphRuntime = Depends(get_graph_runtime)
) -> GraphStateResponse:
    """Read back the checkpointed state of a previous execution."""
    try:
        graph = await runtime.graph()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="The estimation graph is misconfigured.") from exc
    snapshot = await graph.aget_state({"configurable": {"thread_id": estimation_id}})
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No execution found for that id.")
    return GraphStateResponse(
        estimation_id=estimation_id, next_nodes=list(snapshot.next), values=dict(snapshot.values)
    )
