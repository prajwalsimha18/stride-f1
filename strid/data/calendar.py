"""Championship calendar order for the races contained in the dataset.

The CSV has no round numbers or dates, so chronological ordering inside a season
is supplied here as reference data (publicly known calendars).  It is used for:

* "information available before this race" (driver-pace priors use only earlier races),
* chronological strategy back-testing.

Races that were scheduled but are absent from the dataset (e.g. the 2026 Bahrain and
Saudi Arabian rounds, or races after the data was collected) are simply not listed.
"""
from __future__ import annotations

CALENDAR: dict[int, list[str]] = {
    2023: [
        "Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix",
        "Azerbaijan Grand Prix", "Miami Grand Prix", "Monaco Grand Prix",
        "Spanish Grand Prix", "Canadian Grand Prix", "Austrian Grand Prix",
        "British Grand Prix", "Hungarian Grand Prix", "Belgian Grand Prix",
        "Dutch Grand Prix", "Italian Grand Prix", "Singapore Grand Prix",
        "Japanese Grand Prix", "Qatar Grand Prix", "United States Grand Prix",
        "Mexico City Grand Prix", "São Paulo Grand Prix", "Las Vegas Grand Prix",
        "Abu Dhabi Grand Prix",
    ],
    2024: [
        "Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix",
        "Japanese Grand Prix", "Chinese Grand Prix", "Miami Grand Prix",
        "Emilia Romagna Grand Prix", "Monaco Grand Prix", "Canadian Grand Prix",
        "Spanish Grand Prix", "Austrian Grand Prix", "British Grand Prix",
        "Hungarian Grand Prix", "Belgian Grand Prix", "Dutch Grand Prix",
        "Italian Grand Prix", "Azerbaijan Grand Prix", "Singapore Grand Prix",
        "United States Grand Prix", "Mexico City Grand Prix", "São Paulo Grand Prix",
        "Las Vegas Grand Prix", "Qatar Grand Prix", "Abu Dhabi Grand Prix",
    ],
    2025: [
        "Australian Grand Prix", "Chinese Grand Prix", "Japanese Grand Prix",
        "Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Miami Grand Prix",
        "Emilia Romagna Grand Prix", "Monaco Grand Prix", "Spanish Grand Prix",
        "Canadian Grand Prix", "Austrian Grand Prix", "British Grand Prix",
        "Belgian Grand Prix", "Hungarian Grand Prix", "Dutch Grand Prix",
        "Italian Grand Prix", "Azerbaijan Grand Prix", "Singapore Grand Prix",
        "United States Grand Prix", "Mexico City Grand Prix", "São Paulo Grand Prix",
        "Las Vegas Grand Prix", "Qatar Grand Prix", "Abu Dhabi Grand Prix",
    ],
    2026: [
        "Australian Grand Prix", "Chinese Grand Prix", "Japanese Grand Prix",
        "Miami Grand Prix", "Canadian Grand Prix", "Monaco Grand Prix",
        "Barcelona Grand Prix", "Austrian Grand Prix", "British Grand Prix",
        "Belgian Grand Prix", "Hungarian Grand Prix", "Dutch Grand Prix",
        "Italian Grand Prix", "Spanish Grand Prix", "Azerbaijan Grand Prix",
    ],
}


def round_index(year: int, race: str) -> int:
    """0-based calendar position; races not in the table sort last (stable)."""
    races = CALENDAR.get(int(year), [])
    return races.index(race) if race in races else 10_000


def race_order_key(year: int, race: str) -> tuple[int, int, str]:
    return (int(year), round_index(year, race), race)
