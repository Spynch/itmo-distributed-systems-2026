"""Run the UDP dissemination controller, participant or experiment CLI."""

import argparse
import asyncio
import logging
import os
import sys
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .algorithms import STRATEGIES
from .config import RunConfig
from .control import CLI_PORT, DEFAULT_LAB_NET, METRICS_PORT, NODE_PORT, STREAM_LIMIT, ControlError, read_message, write_message
from .controller import Controller
from .node import Node
from .transport import UDP_PORT

DEFAULTS = RunConfig()


def tcp_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def static_arp_enabled() -> bool:
    value = os.environ.get("LAB_STATIC_ARP", "0")
    if value not in ("0", "1"):
        raise ValueError("LAB_STATIC_ARP must be 0 or 1")
    return value == "1"


def add_trial_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nodes", type=int, default=DEFAULTS.nodes, help="participants including the source")
    parser.add_argument("--algorithms", nargs="+", choices=tuple(STRATEGIES), default=list(STRATEGIES))
    parser.add_argument("--loss", type=float, default=DEFAULTS.loss, help="probability of discarding an incoming UDP copy")
    parser.add_argument("--down", type=int, default=DEFAULTS.down, help="number of logically disabled receivers")
    parser.add_argument("--fanout", type=int, help="neighbors per tick, defaults to min(3, nodes - 1)")
    parser.add_argument("--interval-ms", type=float, default=DEFAULTS.interval_ms, help="gossip tick interval")
    parser.add_argument("--group-size", type=int, default=DEFAULTS.group_size, help="receivers per multicast group")
    parser.add_argument("--delay-ms", type=float, default=DEFAULTS.delay_ms, help="processing delay per incoming UDP copy")
    parser.add_argument("--seconds", type=float, default=DEFAULTS.seconds, help="measurement window per trial")
    parser.add_argument("--repeat", type=int, default=DEFAULTS.repeat, help="number of seeds to run for each strategy")
    parser.add_argument("--seed", type=int, default=DEFAULTS.seed, help="seed for the first repetition")
    parser.add_argument("--step-ms", type=float, default=DEFAULTS.step_ms, help="coverage curve sampling step")
    parser.add_argument("--retries", "--max-retries", type=int, default=DEFAULTS.retries, help="technical retries per trial")
    parser.add_argument("--registration-timeout", "--register-timeout", type=float,
                        default=DEFAULTS.registration_timeout, help="seconds to wait for exactly N nodes")
    parser.add_argument("--control-timeout", type=float, default=DEFAULTS.control_timeout,
                        help="seconds allowed for each TCP phase, outside the measurement window")


def make_parser() -> argparse.ArgumentParser:
    status = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    serve = modes.add_parser("serve", help="start the controller", formatter_class=status)
    serve.add_argument("--results", type=Path, default=Path(os.environ.get("LAB_RESULTS", "/results")), help="results directory")
    serve.add_argument("--lab-net", default=os.environ.get("LAB_NET", DEFAULT_LAB_NET), help="IPv4 subnet of the lab bridge")
    serve.add_argument("--node-port", type=tcp_port, default=NODE_PORT, help="TCP registration port")
    serve.add_argument("--cli-port", type=tcp_port, default=CLI_PORT, help="TCP experiment command port on loopback")
    serve.add_argument("--metrics-port", type=tcp_port, default=METRICS_PORT, help="Prometheus HTTP port")

    node = modes.add_parser("node", help="start a participant", formatter_class=status)
    node.add_argument("--controller", default=os.environ.get("LAB_CONTROLLER", "controller"), help="controller hostname")
    node.add_argument("--node-port", type=tcp_port, default=NODE_PORT, help="controller TCP registration port")
    node.add_argument("--udp-port", type=tcp_port, default=UDP_PORT, help="UDP port of the participant")

    run = modes.add_parser("run", help="run a series on an existing controller", formatter_class=status)
    add_trial_options(run)
    run.add_argument("--groups", choices=("native", "emulated"), default=DEFAULTS.groups, help="group delivery mode")
    run.add_argument("--cli-port", type=tcp_port, default=CLI_PORT, help="local TCP experiment command port")

    local = modes.add_parser("local", help="run all participants locally with emulated groups", formatter_class=status)
    add_trial_options(local)
    local.add_argument("--results", type=Path, default=Path("results"), help="results directory")
    return parser


def experiment_config(args: argparse.Namespace) -> RunConfig:
    values = {key: getattr(args, key) for key in asdict(DEFAULTS) if hasattr(args, key)}
    if values["fanout"] is None:
        values["fanout"] = min(DEFAULTS.fanout, args.nodes - 1)
    if args.mode == "local":
        values["groups"] = "emulated"
    return RunConfig.from_message(values)


async def request_run(config: RunConfig, port: int) -> dict:
    async with asyncio.timeout(5):
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=STREAM_LIMIT)
    try:
        await write_message(writer, {"type": "run", "config": asdict(config)})
        result = await read_message(reader)
        if result.get("type") != "result":
            raise ControlError("unexpected reply from the controller")
        return result
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


async def run_local(config: RunConfig, results: Path) -> dict:
    controller = Controller(results, DEFAULT_LAB_NET)
    node_port, cli_port = await controller.start("127.0.0.1", 0, 0, None)
    nodes = [asyncio.create_task(Node("127.0.0.1", node_port, 0, "127.0.0.1").run()) for _ in range(config.nodes)]
    client = asyncio.create_task(request_run(config, cli_port))
    try:
        done, _ = await asyncio.wait([client, *nodes], return_when=asyncio.FIRST_COMPLETED)
        for task in done - {client}:
            task.result()
            raise ControlError("a local node stopped unexpectedly")
        return client.result()
    finally:
        for task in [client, *nodes]:
            task.cancel()
        await asyncio.gather(client, *nodes, return_exceptions=True)
        await controller.close()


async def serve_controller(args: argparse.Namespace) -> None:
    controller = Controller(args.results, args.lab_net, static_arp=static_arp_enabled())
    await controller.start("0.0.0.0", args.node_port, args.cli_port, args.metrics_port)
    logging.info("Controller listening on TCP %s, CLI 127.0.0.1:%s and HTTP %s",
                 args.node_port, args.cli_port, args.metrics_port)
    try:
        await asyncio.Future()
    finally:
        await controller.close()


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.mode == "serve":
            asyncio.run(serve_controller(args))
            return 0
        if args.mode == "node":
            asyncio.run(Node(args.controller, args.node_port, args.udp_port, static_arp=static_arp_enabled()).run())
            return 0
        try:
            config = experiment_config(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.mode == "run":
            result = asyncio.run(request_run(config, args.cli_port))
        else:
            result = asyncio.run(run_local(config, args.results))
    except (OSError, EOFError, ControlError, ValueError) as exc:
        print(f"lab: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    if "directory" in result:
        print(result["directory"])
        print(f"{result['valid_runs']} valid trials, {result['failed_runs']} failed trials, "
              f"{result['technical_errors']} technical errors, {result['diagnostics']} diagnostics")
    if not result["ok"]:
        print(f"lab: {result['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
