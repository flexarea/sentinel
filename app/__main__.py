"""Run the server with HOST/PORT from settings: `python -m app`."""

import uvicorn

from app.config import get_settings


class _Server(uvicorn.Server):
    """Uvicorn server that signals long-lived streams to end as soon as shutdown starts.

    Uvicorn drains open connections before running the lifespan shutdown, so
    MJPEG and SSE generators need an earlier signal to stop.
    """

    def handle_exit(self, sig, frame) -> None:
        """Set the app's shutdown event, then defer to uvicorn's handler.

        Args:
            sig: Signal number received.
            frame: Current stack frame (unused).
        """
        from app.main import shutdown_event

        shutdown_event.set()
        super().handle_exit(sig, frame)


def main() -> None:
    """Start uvicorn using the configured host and port."""
    s = get_settings()
    config = uvicorn.Config(
        "app.main:app",
        host=s.host,
        port=s.port,
        timeout_graceful_shutdown=3,
    )
    _Server(config).run()


if __name__ == "__main__":
    main()
