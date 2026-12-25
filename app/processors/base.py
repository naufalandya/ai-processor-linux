"""
Base contract for all multimodal processors.

A *processor* generalises the original image-only `BaseDetector` to any
modality (image / text / audio / document). Every processor:

* Declares the pip modules it needs (`requires`) so availability can be
  checked WITHOUT importing heavy libraries.
* Lazy-loads its model on first use (`ensure_loaded`), so the service boots
  fast and stays up even when a capability's extras are not installed.
* Surfaces missing dependencies as a structured `EngineNotInstalledError`
  rather than crashing the process.

Concrete processors implement `_load()` and their own capability-specific
`run(...)` coroutine (signatures differ per modality, so `run` is not part
of this ABC).
"""

import abc
import asyncio
import importlib.util
from typing import Any, ClassVar

from app.core.exceptions import EngineNotInstalledError, ProcessingError
from app.core.logger import get_logger

logger = get_logger(__name__)


class BaseProcessor(abc.ABC):
    """Contract shared by every multimodal processor."""

    #: Stable capability key, e.g. "ocr", "nsfw", "stt". Used in the registry
    #: and in the `requirements/<capability>.txt` install hint.
    capability: ClassVar[str] = ""

    #: Human-readable engine name, e.g. "rapidocr", "faster-whisper".
    engine: ClassVar[str] = ""

    #: Importable module names required for this engine (checked, not imported).
    requires: ClassVar[list[str]] = []

    #: One-line description surfaced by GET /v1/capabilities.
    summary: ClassVar[str] = ""

    def __init__(self) -> None:
        self._loaded = False
        self._model: Any = None

    # ── Availability ────────────────────────────────────────────────────────

    def available(self) -> tuple[bool, list[str]]:
        """Return (is_installed, missing_modules) without importing anything heavy."""
        missing = [m for m in self.requires if importlib.util.find_spec(m) is None]
        return (not missing, missing)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        """Load the model on first use; raise if dependencies are missing."""
        if self._loaded:
            return
        ok, missing = self.available()
        if not ok:
            raise EngineNotInstalledError(self.capability, self.engine, missing)
        logger.info("Loading processor", extra={"capability": self.capability, "engine": self.engine})
        self._load()
        self._loaded = True
        logger.info("Processor loaded", extra={"capability": self.capability, "engine": self.engine})

    # ── Overridable ─────────────────────────────────────────────────────────

    @abc.abstractmethod
    def _load(self) -> None:
        """Instantiate the underlying model. Called once, lazily, by ensure_loaded()."""

    # ── Helpers for subclasses ──────────────────────────────────────────────

    async def _run_blocking(self, fn, *args) -> Any:
        """Run a blocking inference callable in the default thread-pool executor."""
        self.ensure_loaded()
        try:
            return await asyncio.get_event_loop().run_in_executor(None, fn, *args)
        except EngineNotInstalledError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProcessingError(self.capability, str(exc)) from exc
