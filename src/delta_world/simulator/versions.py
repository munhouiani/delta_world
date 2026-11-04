"""The pinned stack (`pins` in config.yaml), asserted when a simulator starts."""

from dataclasses import asdict

from delta_world.config import load

PINS: dict[str, str] = asdict(load().pins)


def check(found: dict[str, str]) -> None:
    """Raises unless every found version matches its pin. A pin matches itself followed by a
    version boundary, so "17" accepts "17.0.21" and "4.2.0" accepts "4.2.0 <git hash>"."""
    bad = [
        f"{name} pinned {PINS[name]}, found {version}"
        for name, version in found.items()
        if not _matches(PINS[name], version)
    ]
    if bad:
        raise RuntimeError("version pins violated: " + "; ".join(bad))


def _matches(pin: str, found: str) -> bool:
    return found == pin or found.startswith((pin + ".", pin + " "))
