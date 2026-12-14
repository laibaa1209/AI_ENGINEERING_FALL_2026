"""Request logging: console + data/requests.log (persistent, never holds the API key).

Python hides INFO logs by default, so without this the "before the call" lines
(model, request hash, budget counters) would never be seen.
"""

import logging
import os
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def setup_logging(log_file: Path | None) -> None:
    logger = logging.getLogger("rubik")
    if getattr(logger, "_rubik_configured", False):
        return
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None and not os.environ.get("RUBIK_NO_FILE_LOG"):
        log_file.parent.mkdir(parents=True, exist_ok=True)
        to_file = logging.FileHandler(log_file, encoding="utf-8")
        to_file.setFormatter(formatter)
        logger.addHandler(to_file)
    logger._rubik_configured = True
