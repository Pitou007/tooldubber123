"""Entry point for Hakz Tool — Chinese-to-Khmer AI Drama Studio."""

from __future__ import annotations

from app.application import run_app


def main() -> int:
    """Launch the Hakz Tool desktop application."""
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
