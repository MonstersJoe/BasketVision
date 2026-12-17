"""CLI entrypoint for the BasketVision Companion Web Stats Panel."""

from __future__ import annotations

import argparse
import webbrowser
from typing import Optional

from .server import create_server


def main(argv: Optional[list[str]] = None) -> int:
    """Parse CLI arguments and serve the loopback BasketVision Companion Web UI."""
    parser = argparse.ArgumentParser(
        description="BasketVision Companion Web Stats Panel (loopback-only local server)"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1; non-loopback hosts are rejected)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="HTTP port to bind (default: 8765; 0 assigns an ephemeral port)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional MiniProject repository root override",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the companion dashboard in the default browser after binding",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request access logs",
    )
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        repo_root=args.repo_root,
        quiet=args.quiet,
    )
    url = f"http://{server.bind_host}:{server.server_port}/"
    print(f"[BasketVision Stats Web] Listening on {url}", flush=True)
    print(f"[BasketVision Stats Web] Repo root: {server.repo_root}", flush=True)
    print("[BasketVision Stats Web] Local LLM mode: UI Preview (inference backend deferred)", flush=True)

    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[BasketVision Stats Web] Shutting down...", flush=True)
    finally:
        server.server_close()
    return 0
