"""Module entrypoint.

This enables:

  python -m sri_autogov ...

which is often more reliable than console-script discovery on some Windows setups.
"""

from .cli import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
