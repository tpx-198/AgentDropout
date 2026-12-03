"""Select an executable topology using the task and observed training outcomes."""

import hashlib
import json
import math
import re
from dataclasses import asdict

import torch

ROUTES = ("policy", "compact", "chain", "star")
FEATURES = 6
ARITHMETIC = re.compile(r"(?=.*\d)\s*(?:what is\s+|calculate\s+|计算\s*)?[\d\s()+*/.%×÷−-]+\s*[?？=。]?\s*", re.I)
VERIFICATION = re.compile(r"\b(compare|verify|check|prove|validate|alternative|constrain\w*|debug)\b|比较|验证|证明|检查|约束", re.I)
TECHNICAL = re.compile(r"\b(code|patch|test|command|function|implementation|repository)\b|代码|补丁|命令|函数", re.I)


def task_features(task, answer_type):
    return [1.0, min(math.log1p(len(task)) / 9, 1.0), float(bool(ARITHMETIC.fullmatch(task))),
            float(bool(VERIFICATION.search(task))), float(bool(TECHNICAL.search(task))),
            float(answer_type in {"choice", "multi_choice"})]


def routing_profile(team, settings_by_node):
    profiles = []
    for agent in team:
        settings = settings_by_node.get(agent.node_id, {})
        if not settings or settings["backend"] == "mock":
            return None
        profiles.append((asdict(agent), *(settings.get(key) for key in ("backend", "model", "temperature", "max_tokens"))))
    return hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest()


def compatible_router(policy, team, settings):
    router = policy.task_router
    return router if router and router["profile"] == routing_profile(team, settings) else None


def execution_calls(execution, team):
    calls = dict.fromkeys((agent.node_id for agent in team), 0)
    for round_graph in execution["rounds"]:
        for worker in round_graph["active"]:
            calls[team[worker].node_id] += 1
    calls[team[-1].node_id] = 1
    return calls


def routing_candidate(fixed, route, task, team):
    """Derive a candidate by removing edges/nodes from the checkpoint's allowed DAG."""
    words = set(re.findall(r"[a-zA-Z]{4,}|[\u4e00-\u9fff]{2,}", task.lower()))

    scores = {}
    for index, agent in enumerate(team[:-1]):
        description = f"{agent.label} {agent.instructions or agent.role}"
        terms = set(re.findall(r"[a-zA-Z]{4,}|[\u4e00-\u9fff]{2,}", description.lower()))
        scores[index] = len(words & terms), -index

    rounds = []
    previous = []
    previous_anchor = None
    for index, round_graph in enumerate(fixed["rounds"]):
        active = round_graph["active"]
        eligible = fixed["summary"] if index == len(fixed["rounds"]) - 1 and fixed["summary"] else active
        anchor = max(eligible, key=scores.__getitem__)
        if route == "compact":
            active = [anchor]
            spatial = []
        elif route == "chain":
            incoming = {}
            outgoing = set()
            for source, target in round_graph["spatial"]:
                if source not in outgoing and target not in incoming:
                    outgoing.add(source)
                    incoming[target] = [source, target]
            spatial = list(incoming.values())
        else:
            spatial = [edge for edge in round_graph["spatial"] if edge[0] == anchor]
        temporal = []
        for target in active:
            sources = [source for source, destination in round_graph["temporal"]
                       if destination == target and source in previous]
            if sources:
                preferred = previous_anchor if route == "star" else target
                temporal.append([preferred if preferred in sources else max(sources, key=scores.__getitem__), target])
        rounds.append({"active": active, "spatial": spatial, "temporal": temporal})
        previous = active
        previous_anchor = anchor
    return {"rounds": rounds, "summary": [node for node in fixed["summary"] if node in previous]}


def fit_router(reports, profile):
    """Fit regularized per-route utility and cost models from successful train rollouts."""
    if profile is None:
        return None
    observations = {route: [] for route in ROUTES}
    for report in reports:
        for row in report["episodes"]:
            result = row["result"]
            if row["split"] == "train" and result["status"] == "success" and "routing" in row:
                observations[row["routing"]["route"]].append(row)
    models = {}
    for route, rows in observations.items():
        if not rows:
            continue
        features = torch.tensor([task_features(row["result"]["task"], row["answer_type"]) for row in rows], dtype=torch.float64)

        def regress(design, targets):
            penalty = torch.eye(FEATURES, dtype=design.dtype)
            penalty[0, 0] = 0.25
            return torch.linalg.solve(design.T @ design + penalty, design.T @ design.new_tensor(targets)).tolist()

        utility = regress(features, [float(row["correct"]) for row in rows])
        known = [i for i, row in enumerate(rows) if row["result"]["usage"] is not None]
        cost = regress(features[known], [math.log1p(rows[i]["result"]["usage"]["total_tokens"] / 1000) for i in known]) if known else None
        models[route] = {"utility": utility, "cost": cost, "samples": len(rows)}
    return {"version": 1, "profile": profile, "models": models} if models else None


def select_topology(policy, task, team, generator, *, answer_type="numeric", temperature=1.0, router=None):
    """Score candidates locally before executing any model request."""
    features = task_features(task, answer_type)
    prior = "compact" if features[2] else "star" if features[4] else "chain" if features[3] else "policy"
    models = router.get("models", {}) if router and router.get("version") == 1 else {}
    # An unobserved route has no learned estimate. Keep the task-based default when
    # there is insufficient evidence to compare alternatives.
    supported = {route: model for route, model in models.items() if route in ROUTES and model["samples"] >= 2}
    if len(supported) >= 2:
        def score(route):
            model = supported[route]
            utility = max(0.0, min(1.0, sum(weight * value for weight, value in zip(model["utility"], features))))
            cost = max(0.0, sum(weight * value for weight, value in zip(model["cost"], features))) if model["cost"] else 0.0
            return utility - 0.08 * cost, route == prior

        # Compare token penalties only when every candidate has measured training costs.
        if not all(model["cost"] for model in supported.values()):
            supported = {route: {**model, "cost": None} for route, model in supported.items()}
        route = max(supported, key=score)
        source = "learned"
    else:
        route, source = prior, "task_rules"
    sampled = policy.sample(generator, mode="sampled" if route == "policy" else "fixed", temperature=temperature)
    execution = sampled.execution if route == "policy" else routing_candidate(sampled.execution, route, task, team)
    return execution, {"route": route, "source": source}
