"""Cross-asset MTD inputs for month-end Flow Proxy (stub for stage 2)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def main() -> None:
    logger.warning(
        "Stage-2 stub: fetch US/ex-US equity and bond total-return proxies "
        "(e.g. SPY, ACWX, AGG, BNDX) after documenting source coverage."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
