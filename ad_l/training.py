"""Numeric and multiple-choice rewards for REINFORCE edge training."""

import math
import re
from decimal import Decimal, DecimalException

import torch

from ad_l.roles import create_team
from ad_l.routing import ROUTES, routing_candidate
from ad_l.system import build_system
from ad_l.datasets import Example, load_examples


def answer_number(text: str):
    number = r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    number = number + r"(?:\s*/\s*" + number + r")?"
    matches = re.findall(r"(?:the answer is|####)\s*\$?(" + number + r")", text, flags=re.IGNORECASE)
    if not matches:
        matches = re.findall(r"\\boxed\{(" + number + r")\}", text)
    if not matches:
        return None
    try:
        parts = matches[-1].replace(",", "").split("/")
        value = Decimal(parts[0])
        if len(parts) == 2:
            value /= Decimal(parts[1])
    except DecimalException:
        return None
    return value if value.is_finite() else None


def _answer_line(answer):
    matches = re.findall(r"^[ \t]*(?:the answer is[ \t]+|answer[ \t]*:[ \t]*)([^\r\n]+)",
                         answer, flags=re.IGNORECASE | re.MULTILINE)
    value = matches[-1].strip() if matches else answer.strip()
    if not value or "\n" in value or "\r" in value:
        return None
    wrapped = re.fullmatch(r"`([^`]+)`|\*\*(.+)\*\*", value)
    return (wrapped.group(1) or wrapped.group(2)).strip() if wrapped else value


def score_example(answer: str, example: Example):
    if example.answer_type == "numeric":
        prediction = answer_number(answer)
        correct = prediction is not None and prediction == Decimal(example.target)
        return {"prediction": str(prediction) if prediction is not None else None, "correct": correct}
    if example.answer_type == "text":
        prediction = _answer_line(answer)
        return {"prediction": prediction, "correct": prediction == example.target}
    if example.answer_type == "multi_choice":
        letters = _answer_line(answer)
        available = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(example.choices)])
        prediction = None
        if letters and re.fullmatch(r"[A-Z](?:\s*,\s*[A-Z])*", letters.upper()):
            labels = {letter.strip() for letter in letters.upper().split(",")}
            if labels <= available:
                prediction = ",".join(sorted(labels))
        return {"prediction": prediction, "correct": prediction == example.target}
    if example.answer_type != "choice":
        raise ValueError("Unsupported answer type")
    matches = re.findall(r"(?:the answer is|answer\s*:|####)\s*(?:option\s*)?\(?([A-Z])\)?\s*[.!]?\s*$",
                         answer, flags=re.IGNORECASE | re.MULTILINE)
    if not matches:
        matches = re.findall(r"\\boxed\{([A-Z])\}", answer, flags=re.IGNORECASE)
    if not matches:
        matches = re.findall(r"^\s*([A-Z])\s*[.)]?\s*$", answer, flags=re.IGNORECASE | re.MULTILINE)
    prediction = matches[-1].upper() if matches else None
    if prediction is None or prediction not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(example.choices)]:
        prediction = None
    return {"prediction": prediction, "correct": prediction == example.target}


def train_step(policy, optimizer, examples, adapters, generator, *, sparsity=0.01, temperature=1.0,
               allow_real_api=False, roles=None, role_prompts=None, should_stop=None, retry_transient=False,
               routing_offset=None):
    if not examples or not math.isfinite(sparsity) or sparsity < 0:
        raise ValueError("Provide a nonempty batch and a finite nonnegative sparsity coefficient")
    if any(example.split != "train" for example in examples):
        raise ValueError("Topology training accepts only training examples")
    if {id(value) for value in policy.parameters()} != {
            id(value) for group in optimizer.param_groups for value in group["params"]}:
        raise ValueError("Optimizer parameters must match the policy")
    team = create_team(policy.config.agents, roles, role_prompts=role_prompts)
    rng_before = generator.get_state()
    losses, episodes = [], []
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    def play(example, execution, route):
        graph = build_system(team, execution, adapters, allow_real_api=allow_real_api,
                             should_stop=should_stop, retry_transient=retry_transient)
        state = graph.invoke({"task": example.task, "answer_type": example.answer_type, "dataset": example.dataset})
        score = score_example(state["answer"], example) if state["status"] == "success" else {"prediction": None, "correct": False}
        reward = float(score["correct"])
        episodes.append({"sample_id": example.sample_id, "dataset": example.dataset, "split": example.split,
                         "answer_type": example.answer_type, "target": example.target, "reward": reward, **score,
                         "execution": execution, "result": state,
                         "routing": {"route": route, "source": "training_exploration"}})
        return reward, state["status"]

    fixed = policy.sample(generator, mode="fixed").execution if routing_offset is not None else None
    alternatives = ROUTES[1:]
    for index, example in enumerate(examples):
        sampled = policy.sample(generator, temperature=temperature)
        reward, status = play(example, sampled.execution, "policy")
        if status == "success" and fixed is not None:
            route = alternatives[(routing_offset + index) % len(alternatives)]
            _, status = play(example, routing_candidate(fixed, route, example.task, team), route)
        if status != "success":
            generator.set_state(rng_before)
            return {"status": status, "episodes": episodes, "updated": False}
        losses.append(-sampled.log_prob * reward)
    policy_loss = torch.stack(losses).mean()
    regularization = policy.sparsity_loss()
    loss = policy_loss + sparsity * regularization
    loss.backward()
    if not torch.isfinite(loss) or not all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in policy.parameters()):
        optimizer.zero_grad(set_to_none=True)
        generator.set_state(rng_before)
        raise RuntimeError("Nonfinite training loss or gradient")
    before = [value.detach().clone() for value in policy.parameters()]
    optimizer.step()
    return {"status": "success", "updated": any(not torch.equal(old, new) for old, new in zip(before, policy.parameters())),
            "loss": loss.detach().item(), "policy_loss": policy_loss.detach().item(),
            "sparsity_loss": regularization.detach().item(), "episodes": episodes}
