"""Start the API: python -m api"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import sys

import uvicorn

from app_core.config import AppSettings
from app_core.factory import llm_key_is_set

from .app import create_app

logger = logging.getLogger("support_api")


def _is_local(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP API of the customer support agent.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--scripted", action="store_true", help="prepared replies instead of an LLM, no key needed"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if args.scripted:
        os.environ["SUPPORT_AGENT_MODE"] = "scripted"

    try:
        settings = AppSettings.from_env()
        app = create_app(settings)
    except ValueError as error:
        sys.exit(f"Wrong setting: {error}")

    if settings.mode == "openai" and not llm_key_is_set():
        logger.warning(
            "OPENAI_API_KEY is not set: messages will fail. Set it, or start with --scripted."
        )
    if not _is_local(args.host) and settings.api_token is None:
        logger.warning(
            "The API listens on %s without SUPPORT_API_TOKEN: whoever reaches it can use it.",
            args.host,
        )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
