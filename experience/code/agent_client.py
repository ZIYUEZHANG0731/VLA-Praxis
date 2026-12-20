"""RPent's native API loop with stable tool order, observations and RPC traces."""

import os
from pathlib import Path

from agent_components import OUT, SEED, record

COUNTERS = {"pi": 0, "sam": 0}
TIME_FIELDS = {
    "agent_elapsed_s",
    "elapsed_s",
    "elapsed_seconds",
    "duration_s",
    "wall_s",
    "latency_s",
}


def current_turn():
    path = OUT / "active_round.txt"
    return int(path.read_text()) if path.is_file() else 0


def policy_count():
    raise RuntimeError("Install the native step counter before running the agent")


def normalize(value, steps, original, route=()):
    if isinstance(value, dict):
        output = {}
        for k, v in value.items():
            if k in TIME_FIELDS:
                original[".".join((*route, k))] = v
                output[k] = steps
            else:
                output[k] = normalize(v, steps, original, (*route, k))
        return output
    if isinstance(value, list):
        return [normalize(v, steps, original, (*route, str(i))) for i, v in enumerate(value)]
    return value


def install():
    from pydantic_ai import Agent
    from rpent.planner import api_loop
    from rpent.tools.base import ToolResult
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    from io_guard import check

    agent_init = Agent.__init__

    def init(self, *args, **kwargs):
        kwargs["end_strategy"] = "graceful"
        return agent_init(self, *args, **kwargs)

    Agent.__init__ = init

    from pydantic_ai.tool_manager import ToolManager
    from pydantic_ai import _agent_graph

    original_calls = _agent_graph.process_tool_calls

    async def serial_calls(*args, **kwargs):
        with ToolManager.parallel_execution_mode("sequential"):
            async for event in original_calls(*args, **kwargs):
                yield event

    _agent_graph.process_tool_calls = serial_calls

    original_rpc = HttpRpcClient.call

    def call(self, method, args=(), kwargs=None, **other):
        kind = {"vla.predict": "pi", "sam3.segment": "sam"}.get(method)
        if kind:
            COUNTERS[kind] += 1
            trace = {
                "seed": SEED,
                "call": COUNTERS[kind],
                "case": str(OUT),
                "round": current_turn(),
            }
            if kind == "pi":
                args = (args[0], {**(args[1] or {}), "g5_trace": trace})
            else:
                kwargs = {**(kwargs or {}), "g5_trace": trace}
        return original_rpc(self, method, args=args, kwargs=kwargs, **other)

    HttpRpcClient.call = call

    run_tool = Toolkit.execute_tool

    def execute(self, name, args):
        if name in ("read_text_file", "list_dir", "write_text_file"):
            requested = args.get("path")
            allowed, resolved = check(
                name, requested, os.environ["RPENT_REPO_ROOT"], OUT, os.environ["G5_MEMORY"]
            )
            if not allowed:
                record(
                    OUT,
                    "io_denied",
                    {"tool": name, "path": str(args.get("path")), "resolved": resolved},
                )
                return ToolResult(data={"error": "Path outside the permitted experiment scope"})
            args = {**args, "path": resolved}
        result = run_tool(self, name, args)
        if name in ("read_text_file", "list_dir") and Path(resolved).is_relative_to(
            Path(os.environ["RPENT_REPO_ROOT"]) / "robots/libero/guides"
        ):
            record(OUT, "guides", {"path": resolved, "success": not bool(result.data.get("error"))})
        times = {}
        steps = policy_count()
        result.data = normalize(result.data, steps, times)
        if times:
            record(OUT, "tool_times", {"name": name, "policy_steps": steps, "actual_times": times})
        return result

    Toolkit.execute_tool = execute

    original_execute = api_loop._HarnessToolkit.execute

    async def observed(self, name, args, ctx):
        record(
            OUT,
            "tools",
            {
                "name": name,
                "args": args,
                "tool_call_id": ctx.tool_call_id,
                "round": current_turn(),
                "policy_steps": policy_count(),
            },
        )
        return await original_execute(self, name, args, ctx)

    api_loop._HarnessToolkit.execute = observed

    original_image = api_loop._HarnessToolkit.read_image

    async def read_image(self, ctx, name, step=-1):
        record(
            OUT,
            "tools",
            {
                "name": "read_image",
                "args": {"name": name, "step": step},
                "tool_call_id": ctx.tool_call_id,
                "round": current_turn(),
                "policy_steps": policy_count(),
            },
        )
        return await original_image(self, ctx, name, step)

    api_loop._HarnessToolkit.read_image = read_image
