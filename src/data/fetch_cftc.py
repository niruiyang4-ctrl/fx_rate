"""CFTC TFF positioning download (stub for stage 2).

Official endpoint:
https://publicreporting.cftc.gov/resource/yw9f-hn96.json

Inspect metadata and sample rows before bulk download. Do not invent
contract sizes or SEK/NOK coverage.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

CFTC_TFF_ENDPOINT = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"


def main() -> None:
    logger.warning(
        "Stage-2 stub: implement CFTC TFF download after FX coverage is verified. "
        "Endpoint: %s",
        CFTC_TFF_ENDPOINT,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
