"""Local application preferences, separate from credentials and research."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, Field, model_validator


SETTINGS_PATH = Path(__file__).resolve().parents[3] / "data" / "ui_settings.json"


class ValuationDefaults(BaseModel):
    """Illustrative scenario, not a company-specific forecast."""

    enabled: bool = True
    automatic_growth: bool = True
    growth_rate: float = Field(default=0.05, ge=-0.99, le=2)
    discount_rate: float = Field(default=0.10, ge=0.001, le=1)
    terminal_growth_rate: float = Field(default=0.02, ge=-0.99, le=1)
    years: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def validate_rates(self):
        if self.discount_rate <= self.terminal_growth_rate:
            raise ValueError("Cost of equity must exceed terminal growth.")
        return self


class Preferences(BaseModel):
    valuation: ValuationDefaults = Field(default_factory=ValuationDefaults)
    refresh_quote: bool = True
    background_pattern: bool = True


def load_preferences(path: Path = SETTINGS_PATH) -> Preferences:
    """Load saved preferences; absent settings use the documented defaults."""
    if not path.exists():
        return Preferences()
    raw = json.loads(path.read_text(encoding="utf-8"))
    valuation = raw.get("valuation", {})
    if "automatic_growth" not in valuation:
        # Upgrade the old stock scenario; preserve non-default custom rates.
        valuation["automatic_growth"] = valuation.get("growth_rate", 0.05) == 0.05
        if valuation["automatic_growth"] and valuation.get("years", 5) == 5:
            valuation["years"] = 10
        raw["valuation"] = valuation
    return Preferences.model_validate(raw)


def save_preferences(settings: Preferences, path: Path = SETTINGS_PATH) -> None:
    """Replace preferences atomically, without storing API keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(settings.model_dump_json(indent=2))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
