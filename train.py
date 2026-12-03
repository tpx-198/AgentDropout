"""Train and prune edge probabilities on selected or mixed reasoning benchmarks."""

import argparse
import json
import math
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from ad_l.cli import ROOT, add_arguments, adapters_from_args, print_plan, resolve_policy
from ad_l.roles import PROMPTS
from ad_l.routing import fit_router, routing_profile
from ad_l.topology import save_policy
from ad_l.training import load_examples, train_step
from ad_l.datasets import TRAIN_DATASETS, load_training_mix
from ad_l.model_config import load_agent_config, model_call_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    data_source = parser.add_mutually_exclusive_group()
    data_source.add_argument("--data", type=Path, help="One legacy GSM8K or normalized training JSONL file")
    data_source.add_argument("--datasets", choices=TRAIN_DATASETS, nargs="+", help="Datasets to mix; default all four")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--limit", type=int, default=6, help="Selected training questions per dataset")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--sparsity", type=float, default=0.01)
    parser.add_argument("--prune-rate", type=float, default=0.25)
    parser.add_argument("--node-prune-count", type=int, default=0, help="Discussion agents pruned per round after training")
    parser.add_argument("--retry-transient", action=argparse.BooleanOptionalAction, default=True,
                        help="Retry timed-out or disconnected model requests once during training (default: enabled)")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/topology.pt")
    args = parser.parse_args()
    try:
        if args.steps < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("steps, batch-size and lr must be positive")
        if not math.isfinite(args.sparsity) or args.sparsity < 0:
            raise ValueError("sparsity must be finite and nonnegative")
        if not math.isfinite(args.sampling_temperature) or args.sampling_temperature <= 0:
            raise ValueError("sampling-temperature must be finite and positive")
        if not 0 <= args.prune_rate <= 1:
            raise ValueError("prune-rate must be in [0, 1]")
        if args.output.exists():
            raise ValueError("output already exists; choose a new file")
        policy, team = resolve_policy(args)
        if not 0 <= args.node_prune_count < policy.config.workers:
            raise ValueError("--node-prune-count must leave at least one discussion agent in every round")
        agent_config = load_agent_config(args.api_config, team) if args.api_config else None
        if args.data is not None:
            examples, dataset = load_examples(args.data, args.limit, args.seed)
        else:
            examples, dataset = load_training_mix(args.data_dir, args.datasets or TRAIN_DATASETS, args.limit, args.seed)
        plan = print_plan(policy, team, 2 * args.steps * args.batch_size)
        plan["training_rollouts_per_example"] = 2
        plan["node_prune_count"] = args.node_prune_count
        plan["planned_real_api_calls"] = plan["planned_model_calls"] if args.deepseek else 0
        plan["dataset"] = dataset
        plan["sample_ids"] = [example.sample_id for example in examples]
        if agent_config is not None:
            plan.update(model_call_plan(agent_config, team, policy.config.rounds, args.steps * args.batch_size,
                                        calls_by_node=plan["planned_model_calls_by_agent"]))
        plan["real_api_attempt_limit"] = plan["planned_real_api_calls"] * (2 if args.retry_transient else 1)
        if args.plan:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return
        adapters, settings = adapters_from_args(args, team, agent_config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    except Exception as error:
        parser.error(f"Initialization failed ({type(error).__name__})")
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    history = []
    backends = {value.backend for value in settings.values()}
    metrics_kind = "mock_diagnostic" if backends == {"mock"} else (
        "mixed_backend_diagnostic" if "mock" in backends else "model_training")
    metadata = {**plan, "settings": {node: asdict(value) for node, value in settings.items()},
                "roles": [agent.role for agent in team[:-1]],
                "hyperparameters": {name: getattr(args, name) for name in (
                    "seed", "steps", "batch_size", "lr", "sparsity", "prune_rate", "node_prune_count",
                    "sampling_temperature", "retry_transient")},
                "metrics_kind": metrics_kind,
                "prompt_source": PROMPTS["source"], "history": history, "pruning": None,
                "versions": {name: version(name) for name in ("torch", "langgraph", "langchain-core", "langchain-deepseek")}}
    profile = routing_profile(team, metadata["settings"])
    for step in range(args.steps):
        batch = [examples[(step * args.batch_size + offset) % len(examples)] for offset in range(args.batch_size)]
        report = train_step(policy, optimizer, batch, adapters, generator, sparsity=args.sparsity,
                            temperature=args.sampling_temperature, allow_real_api=args.deepseek or args.allow_real_api,
                            roles=metadata["roles"], role_prompts=metadata["role_prompts"],
                            retry_transient=args.retry_transient, routing_offset=step * args.batch_size)
        history.append({"step": step + 1, **report})
        real_calls = sum(episode["result"]["real_api_calls"] for item in history for episode in item["episodes"])
        metadata.update(real_api_calls=real_calls, completed_steps=step + int(report["status"] == "success"),
                        status="running" if report["status"] == "success" else "failed")
        if report["status"] == "success":
            metadata["task_router"] = fit_router(history, profile)
        save_policy(args.output, policy, metadata)
        print(f"Step {step + 1}/{args.steps} | status {report['status']} | loss {report.get('loss')} | real calls {real_calls}")
        if report["status"] != "success":
            episode = report["episodes"][-1]
            call = episode["result"]["trace"][-1]
            raise SystemExit(f"{episode['sample_id']} | {call['node_id']} | round {call['round']} | "
                             f"{call['error_type']} | API attempts {call['real_api_attempts']}. "
                             "The current batch was not updated.")
    node_pruning = policy.prune_nodes(args.node_prune_count)
    pruning = policy.prune(args.prune_rate)
    metadata.update(pruning=pruning, node_pruning=node_pruning, status="success")
    save_policy(args.output, policy, metadata)
    print(f"Saved {args.output.resolve()}")
    print(f"Pruning {json.dumps(pruning)}")
    if node_pruning:
        print(f"Pruned discussion node indices by round {json.dumps(node_pruning)}")


if __name__ == "__main__":
    main()
