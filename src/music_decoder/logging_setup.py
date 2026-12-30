from __future__ import annotations

import logging


def get_logger(module: str) -> logging.Logger:
    return logging.getLogger(f"music_decoder.{module}")
