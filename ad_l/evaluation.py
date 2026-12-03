"""Frozen-topology evaluation, shared by the local experiment platform."""

from time import perf_counter
from unicodedata import normalize

import torch

from ad_l.models import TRANSIENT_MODEL_ERRORS
from ad_l.roles import PROMPTS
from ad_l.routing import select_topology
from ad_l.system import build_system
from ad_l.training import score_example


def _normalize_text(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def validate_test_prompt_overlap(examples, role_prompts=None):
    roles = [*PROMPTS["roles"].items(), ("FinalRefer", PROMPTS["decision"])]
    prompts = [(role, field, _normalize_text(prompt[field])) for role, prompt in roles
               for field in ("few_shot", "system")]
    prompts.extend((node, field, _normalize_text(value)) for node, custom in (role_prompts or {}).items()
                   for field, value in custom.items())
    overlaps = []
    for example in examples:
        # Compare the question stem even if a multiple-choice example omits its options.
        question = _normalize_text(example.question)
        if question:
            overlaps.extend(f"{role} ({field}): {example.sample_id}"
                            for role, field, prompt in prompts if question in prompt)
    if overlaps:
        raise ValueError("提示词包含测试题：" + "; ".join(overlaps))


def summarize_rows(rows, *, diagnostic=False, scored_rows=None):
    calls = [call for row in rows for call in row["result"]["trace"]]
    usage_complete = bool(calls) and all(call["usage"] is not None and not call.get("retry_error_type") for call in calls)
    known_usage = {name: sum(call["usage"][name] for call in calls if call["usage"] is not None)
                   for name in ("input_tokens", "output_tokens", "total_tokens")}
    scored_rows = rows if scored_rows is None else scored_rows
    correct = sum(row["correct"] for row in scored_rows)
    ratio = correct / len(scored_rows) if scored_rows else None
    return {"attempted": len(rows), "scored": len(scored_rows), "correct": correct,
            "accuracy": ratio if not diagnostic else None,
            "diagnostic_ratio": ratio if diagnostic else None,
            "metrics_kind": "mock_or_mixed_diagnostic" if diagnostic else "model_evaluation",
            "failures": sum(row["result"]["status"] == "failed" for row in rows),
            "model_calls": len(calls),
            "real_api_calls": sum(call.get("real_api_attempts", call["real_api_attempted"]) for call in calls),
            "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
            "usage": known_usage if usage_complete else None, "known_usage": known_usage,
            "usage_complete": usage_complete}


def summarize_evaluation(rows, diagnostics):
    by_group = {name: [] for name in diagnostics}
    for row in rows:
        by_group[row["group"]].append(row)
    successful = {name: {(row["dataset"], row["sample_id"]) for row in group
                         if row["result"]["status"] == "success"} for name, group in by_group.items()}
    shared = set.intersection(*successful.values())
    return {name: summarize_rows(group, diagnostic=diagnostics[name],
                                  scored_rows=[row for row in group if row["result"]["status"] == "success"
                                               and (row["dataset"], row["sample_id"]) in shared])
            for name, group in by_group.items()}


def uses_mock_models(policy, team, adapters):
    return any(count and adapters[node].settings.backend == "mock"
               for node, count in policy.calls_by_agent(team).items())


def evaluate_examples(policy, examples, team, adapters, *, seed=0, router=None,
                      temperature=1.0, allow_real_api=False, should_stop=None, progress=None, group="current",
                      retry_transient=False, continue_on_transient=False):
    policy.eval()
    generator = torch.Generator().manual_seed(seed)
    diagnostic = uses_mock_models(policy, team, adapters)
    rows = []
    status = "completed"
    for example in examples:
        if should_stop is not None and should_stop():
            status = "cancelled"
            break
        started = perf_counter()
        with torch.no_grad():
            execution, routing = select_topology(policy, example.task, team, generator,
                                                 answer_type=example.answer_type, temperature=temperature, router=router)
        graph = build_system(team, execution, adapters, allow_real_api=allow_real_api,
                             should_stop=should_stop, retry_transient=retry_transient)
        state = graph.invoke({"task": example.task, "answer_type": example.answer_type, "dataset": example.dataset})
        if state["status"] == "cancelled" and not state["trace"]:
            status = "cancelled"
            break
        if state["status"] == "success":
            score = score_example(state["answer"], example)
        else:
            score = {"prediction": None, "correct": False}
        row = {"sample_id": example.sample_id, "dataset": example.dataset, "split": example.split,
               "target": example.target, "group": group, **score, "execution": execution, "routing": routing,
               "result": state, "elapsed_seconds": perf_counter() - started}
        rows.append(row)
        if progress is not None:
            progress(row)
        if state["status"] == "success":
            continue
        if state["status"] == "failed" and continue_on_transient:
            call = state["trace"][-1]
            if call["real_api_attempted"] and call["error_kind"] in TRANSIENT_MODEL_ERRORS:
                status = "completed_with_errors"
                continue
        status = "cancelled" if state["status"] == "cancelled" else "failed"
        break
    summary = summarize_evaluation(rows, {group: diagnostic})[group]
    return {"status": status, "rows": rows, "summary": summary}
