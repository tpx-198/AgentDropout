"""LangGraph execution. Only plain topology data enters graph state."""

import copy
from dataclasses import asdict
from time import perf_counter

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from ad_l.datasets import ANSWER_TYPES
from ad_l.models import TRANSIENT_MODEL_ERRORS, ModelAdapter, model_error_details, model_error_kind
from ad_l.roles import Agent, decision_messages, worker_messages
from ad_l.topology import topological_order


class TeamState(TypedDict, total=False):
    task: str
    answer_type: str
    dataset: str
    current: dict
    previous: dict
    round_outputs: list
    trace: list
    answer: str
    status: str
    model_calls: int
    real_api_calls: int
    usage: dict | None


def validate_execution(execution: dict, workers: int):
    rounds = execution.get("rounds")
    summary = execution.get("summary")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("At least one discussion round is required")
    if (not isinstance(summary, list) or len(set(summary)) != len(summary)
            or any(type(node) is not int or not 0 <= node < workers for node in summary)):
        raise ValueError("Invalid final aggregation sources")
    orders = []
    previous_active = set()
    for index, graph in enumerate(rounds):
        active = graph.get("active", list(range(workers)))
        if (not isinstance(active, list) or not active
                or any(type(node) is not int or not 0 <= node < workers for node in active)
                or len(set(active)) != len(active)):
            raise ValueError("Invalid active discussion agents")
        active = set(active)
        order = topological_order(workers, graph["spatial"])
        if any(source not in active or target not in active for source, target in graph["spatial"]):
            raise ValueError("Spatial edge connects to a pruned node")
        orders.append([node for node in order if node in active])
        temporal = graph["temporal"]
        if not isinstance(temporal, list) or (index == 0 and temporal):
            raise ValueError("The first round cannot have previous-round edges")
        seen = set()
        for edge in temporal:
            if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                    or any(type(node) is not int or not 0 <= node < workers for node in edge)
                    or tuple(edge) in seen):
                raise ValueError("Invalid or duplicate previous-round edge")
            if edge[0] not in previous_active or edge[1] not in active:
                raise ValueError("Previous-round edge connects to a pruned node")
            seen.add(tuple(edge))
        previous_active = active
    if not set(summary) <= previous_active:
        raise ValueError("Final aggregation uses a pruned node")
    return orders


def build_system(team: tuple[Agent, ...], execution: dict, adapters: dict[str, ModelAdapter], *,
                 allow_real_api=False, should_stop=None, retry_transient=False):
    if (len(team) < 2 or team[-1].role != "FinalRefer"
            or len({agent.node_id for agent in team}) != len(team)):
        raise ValueError("A team requires unique IDs and a final decision-maker")
    workers = team[:-1]
    execution = copy.deepcopy(execution)
    orders = validate_execution(execution, len(workers))
    required = {team[-1].node_id} | {workers[index].node_id for order in orders for index in order}
    if (not required <= set(adapters) <= {agent.node_id for agent in team}
            or any(not isinstance(adapter, ModelAdapter) for adapter in adapters.values())):
        raise ValueError("Provide a ModelAdapter for every active team member")
    adapters = {node: adapters[node] for node in required}
    if not allow_real_api and any(adapter.settings.backend != "mock" for adapter in adapters.values()):
        raise ValueError("Real model execution requires allow_real_api=True")

    def initialize(state):
        if not isinstance(state.get("task"), str) or not state["task"].strip():
            raise ValueError("task must be a nonempty string")
        if state.get("answer_type", "numeric") not in ANSWER_TYPES:
            raise ValueError("Unsupported answer_type")
        return {"current": {}, "previous": {}, "round_outputs": [], "trace": [],
                "answer": "", "status": "running", "model_calls": 0, "real_api_calls": 0, "usage": None}

    def visible(outputs, sources):
        return {workers[source].node_id: {"role": workers[source].label,
                                         "output": outputs[workers[source].node_id]}
                for source in sources}

    def call_node(round_index, worker_index=None):
        final = worker_index is None
        agent = team[-1] if final else workers[worker_index]
        adapter = adapters[agent.node_id]
        real = adapter.settings.backend != "mock"
        attempt_limit = 2 if real and retry_transient else 1

        def prepare(state):
            answer_type = state.get("answer_type", "numeric")
            dataset = state.get("dataset")
            if final:
                spatial = visible(state["previous"], execution["summary"])
                temporal = {}
                messages = decision_messages(state["task"], spatial, answer_type, dataset=dataset,
                                             instructions=agent.instructions)
            else:
                graph = execution["rounds"][round_index]
                spatial = visible(state["current"], [source for source, target in graph["spatial"] if target == worker_index])
                temporal = visible(state["previous"], [source for source, target in graph["temporal"] if target == worker_index])
                messages = worker_messages(state["task"], agent.role, spatial, temporal, answer_type,
                                           dataset=dataset, instructions=agent.instructions)
            return messages, spatial, temporal

        def complete(state, messages, spatial, temporal, started, attempt, attempt_errors, *,
                     response=None, error=None, cancelled=False):
            if error is None and (not isinstance(response, AIMessage) or not isinstance(response.content, str)):
                error = TypeError("Expected an AIMessage with textual content")
            entry = {"node_id": agent.node_id, "role": agent.label, "round": round_index + 1,
                     "stage": "final" if final else "discussion", "spatial": spatial, "temporal": temporal,
                     "messages": [{"role": message.type, "content": message.content} for message in messages],
                     "output": response.content if error is None else None,
                     "usage": response.usage_metadata if isinstance(response, AIMessage) else None,
                     "elapsed_seconds": perf_counter() - started, "settings": asdict(adapter.settings),
                     "real_api_attempted": real, "real_api_attempts": int(real) * attempt,
                     "retry_error_type": attempt_errors[0]["error_type"] if attempt > 1 else None,
                     "error_type": type(error).__name__ if error else None,
                     "error_kind": model_error_kind(error) if error else None}
            if attempt_errors:
                entry["attempt_errors"] = attempt_errors
            trace = [*state["trace"], entry]
            usage = None
            if all(call["usage"] is not None and not call["retry_error_type"] for call in trace):
                usage = {key: sum(call["usage"][key] for call in trace)
                         for key in ("input_tokens", "output_tokens", "total_tokens")}
            update = {"trace": trace, "model_calls": len(trace), "usage": usage,
                      "real_api_calls": sum(call["real_api_attempts"] for call in trace)}
            if error is not None:
                update["status"] = "cancelled" if cancelled else "failed"
            elif final:
                update.update(answer=response.content, status="success")
            else:
                update["current"] = {**state["current"], agent.node_id: response.content}
            return update

        def invoke(state):
            if should_stop is not None and should_stop():
                return {"status": "cancelled"}
            messages, spatial, temporal = prepare(state)
            started = perf_counter()
            attempt_errors = []
            for attempt in range(1, attempt_limit + 1):
                attempt_started = perf_counter()
                try:
                    response = adapter.invoke(messages)
                except Exception as error:
                    details = model_error_details(error, perf_counter() - attempt_started)
                    attempt_errors.append(details)
                    cancelled = should_stop is not None and should_stop()
                    if not cancelled and attempt < attempt_limit and details["error_kind"] in TRANSIENT_MODEL_ERRORS:
                        continue
                    return complete(state, messages, spatial, temporal, started, attempt, attempt_errors,
                                    error=error, cancelled=cancelled)
                return complete(state, messages, spatial, temporal, started, attempt, attempt_errors, response=response)

        async def ainvoke(state):
            if should_stop is not None and should_stop():
                return {"status": "cancelled"}
            messages, spatial, temporal = prepare(state)
            started = perf_counter()
            attempt_errors = []
            for attempt in range(1, attempt_limit + 1):
                attempt_started = perf_counter()
                try:
                    response = await adapter.ainvoke(messages)
                except Exception as error:
                    details = model_error_details(error, perf_counter() - attempt_started)
                    attempt_errors.append(details)
                    cancelled = should_stop is not None and should_stop()
                    if not cancelled and attempt < attempt_limit and details["error_kind"] in TRANSIENT_MODEL_ERRORS:
                        continue
                    return complete(state, messages, spatial, temporal, started, attempt, attempt_errors,
                                    error=error, cancelled=cancelled)
                return complete(state, messages, spatial, temporal, started, attempt, attempt_errors, response=response)

        return RunnableLambda(invoke, afunc=ainvoke)

    def commit(state):
        outputs = dict(state["current"])
        return {"previous": outputs, "current": {}, "round_outputs": [*state["round_outputs"], outputs]}

    builder = StateGraph(TeamState)
    builder.add_node("initialize", initialize)
    builder.add_edge(START, "initialize")
    previous = "initialize"
    for round_index, order in enumerate(orders):
        for worker_index in order:
            name = f"round_{round_index + 1}_{workers[worker_index].node_id}"
            builder.add_node(name, call_node(round_index, worker_index))
            builder.add_conditional_edges(previous, lambda state: state["status"] in {"failed", "cancelled"}, {True: END, False: name})
            previous = name
        name = f"commit_{round_index + 1}"
        builder.add_node(name, commit)
        builder.add_conditional_edges(previous, lambda state: state["status"] in {"failed", "cancelled"}, {True: END, False: name})
        previous = name
    builder.add_node("final", call_node(len(orders) - 1))
    builder.add_edge(previous, "final")
    builder.add_edge("final", END)
    return builder.compile().with_config({"recursion_limit": len(workers) * len(orders) + len(orders) + 5})
