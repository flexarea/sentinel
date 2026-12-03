from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
ZONE_FILE = DATA_DIR / "zone.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`.

    Attributes:
        camera_index: Fixed AVFoundation device index; None means auto-discover.
        camera_name_match: Substring used to pick the device during discovery.
        model: Ultralytics weights file name or path.
        device: Torch device for inference ("mps" or "cpu").
        imgsz: Inference image size.
        conf: Detection confidence threshold.
        max_fps: Upper bound on inference frames per second.
        enter_frames: Consecutive in-zone frames required to enter.
        exit_grace: Seconds out of zone before a track exits.
        dwell_limit: Seconds in zone before `dwell_exceeded`; 0 disables it.
        cooldown: Seconds after exit during which re-entry events are suppressed.
        snapshot_keep: Newest snapshots to keep on disk; 0 keeps all.
        host: Bind address for the HTTP server.
        port: Bind port for the HTTP server.
    """

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    camera_index: Optional[int] = None
    camera_name_match: str = "iPhone"
    model: str = "yolo26n.pt"
    device: str = "mps"
    imgsz: int = 416
    conf: float = 0.4
    max_fps: float = 5.0
    enter_frames: int = 3
    exit_grace: float = 1.5
    dwell_limit: float = 0.0
    cooldown: float = 5.0
    snapshot_keep: int = 500
    host: str = "127.0.0.1"
    port: int = 8000

    @field_validator("camera_index", mode="before")
    @classmethod
    def _blank_index_is_none(cls, v):
        """Treat an empty `CAMERA_INDEX=` as unset.

        Args:
            v: Raw value from the environment.
        Returns:
            None for blank strings, otherwise the original value.
        """
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Returns:
        The cached Settings object.
    """
    return Settings()
