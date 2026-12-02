# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check ECMWF's IFS ENS indexes before starting a live AIFS2ENS smoke test."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from functools import cache

import requests


_CYCLE = timedelta(hours=6)
_SEARCH_CYCLES = 6
_INDEX_LIMIT = 6 * 1024 * 1024
_INDEX_TIMEOUT = 5

# The pinned AIFS ENS 2.0 input contract, translated through Earth2Studio's
# IFS lexicon to ECMWF index keys (parameter, level type, level). The wave
# direction is used twice (sine and cosine), and fixed invariants are mounted.
# All live inputs are instantaneous, so T and T−6h use their own 0h indexes.
_PRESSURE_LEVELS = (
    "10",
    "50",
    "100",
    "150",
    "200",
    "250",
    "300",
    "400",
    "500",
    "600",
    "700",
    "850",
    "925",
    "1000",
)
_ATMOSPHERIC_FIELDS = frozenset(
    {
        (param, "sfc", "")
        for param in ("10u", "10v", "2d", "2t", "msl", "sd", "skt", "sp", "tcw")
    }
    | {(param, "sol", level) for param in ("sot", "vsw") for level in ("1", "2")}
    | {
        (param, "pl", level)
        for param in ("gh", "q", "t", "u", "v", "w")
        for level in _PRESSURE_LEVELS
        if param != "q" or level != "10"
    }
)
_WAVE_FIELDS = frozenset(
    (param, "sfc", "")
    for param in (
        "cdww",
        "mwd",
        "mwp",
        "swh",
        "h1012",
        "h1214",
        "h1417",
        "h1721",
        "h2125",
        "h2530",
    )
)


def _member_index(cycle: datetime, stream: str) -> set[tuple[str, str, str]]:
    date, hour = cycle.strftime("%Y%m%d"), cycle.strftime("%H")
    url = (
        f"https://data.ecmwf.int/forecasts/{date}/{hour}z/ifs/0p25/{stream}/"
        f"{date}{hour}0000-0h-{stream}-ef.index"
    )
    try:
        content = bytearray()
        with requests.get(url, timeout=_INDEX_TIMEOUT, stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                content.extend(chunk)
                if len(content) > _INDEX_LIMIT:
                    return set()
        fields = set()
        for line in content.splitlines():
            if not line:
                continue
            row = json.loads(line)
            if (
                isinstance(row, dict)
                and str(row.get("number")) == "1"
                and row.get("type") == "pf"
                and str(row.get("step")) == "0"
                and str(row.get("date")) == date
                and str(row.get("time")).zfill(4) == f"{hour}00"
                and row.get("stream") == stream
                and isinstance(row.get("_length"), int)
                and row["_length"] > 0
            ):
                fields.add(
                    (
                        str(row.get("param")),
                        str(row.get("levtype")),
                        str(row.get("levelist", "")),
                    )
                )
        return fields
    except (requests.RequestException, ValueError):
        return set()


def latest_ecmwf_cycle(now: datetime | None = None) -> datetime:
    """Return the newest of six UTC cycles with both complete member-1 inputs."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    newest = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)

    @cache
    def available(cycle: datetime) -> bool:
        return _ATMOSPHERIC_FIELDS <= _member_index(
            cycle, "enfo"
        ) and _WAVE_FIELDS <= _member_index(cycle, "waef")

    for offset in range(_SEARCH_CYCLES):
        cycle = newest - offset * _CYCLE
        if available(cycle) and available(cycle - _CYCLE):
            return cycle
    raise ValueError(
        "ECMWF has no complete IFS ENS member-1 pair in the six most recent cycles. "
        "Retry when the feed is available or set QA_AIFS2ENS_START_TIME explicitly."
    )
