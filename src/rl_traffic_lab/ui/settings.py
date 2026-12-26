"""What the lab remembers between visits: your settings, your agent's look and your games.

Plain Python, no NiceGUI. The browser keeps the data (in its localStorage), so nothing is
stored on the server and nobody else on the network sees it. Trained agents are not part of it:
those are saved as runs (see experiments.py).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.game import GameResult

DEFAULT_AGENT_NAME = "Your agent"
MAX_NAME = 24
MAX_GAMES = 50
SETTINGS_KEY = "rl-traffic-lab.settings"
GAMES_KEY = "rl-traffic-lab.games"  # on its own, so that two tabs can both add to it


def taken_names() -> set[str]:
    """Names that would make a race hard to follow, because somebody else has them."""
    linked = ExperimentConfig().with_updates(sim={"junction": "linked_crossroads"})
    return {name.casefold() for name in (*make_baselines(linked), "You", "Untrained agent")}


def clean_name(text: str | None) -> str:
    """A name as it will be shown ("" = no name of its own). Raises ValueError if it is taken."""
    name = " ".join((text or "").split())[:MAX_NAME].strip()
    if name.casefold() in taken_names():
        raise ValueError(f"{name} is already the name of another player.")
    return "" if name.casefold() == DEFAULT_AGENT_NAME.casefold() else name


class Settings(BaseModel):
    """Everything that is remembered. ``None`` or "" means: not customised."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    light: bool = False
    agent_name: str = ""
    agent_color: int | None = Field(None, ge=0, le=7)  # a slot of theme.SERIES
    config: ExperimentConfig | None = None
    live_speed: float = Field(4, gt=0, le=64)
    game_opponent: str = "agent"
    game_speed: int = Field(4, ge=1, le=8)
    game_length: int = Field(300, ge=0, le=7200)
    game_hidden: bool = False
    advanced: bool = False  # show every setting in the Experiment Lab
    tour_seen: bool = False  # taken or declined: do not offer it again
    games: list[GameResult] = Field(default_factory=list)

    @field_validator("agent_name")
    @classmethod
    def _clean(cls, name: str) -> str:
        return clean_name(name)

    @property
    def agent_label(self) -> str:
        return self.agent_name or DEFAULT_AGENT_NAME


def parse_settings(data: Any) -> Settings:
    """Settings from the browser. Whatever is damaged or outdated falls back to its default."""
    settings = Settings()
    if not isinstance(data, dict):
        return settings
    for key in Settings.model_fields.keys() - {"games"}:
        if key in data:
            try:
                setattr(settings, key, data[key])
            except ValidationError:
                continue
    games = data.get("games")
    for item in games[-MAX_GAMES:] if isinstance(games, list) else ():
        try:
            settings.games.extend(Settings(games=[item]).games)
        except ValidationError:
            continue
    return settings


# ---------------------------------------------------------------------- the browser's side
READ_JS = f"""
(() => {{
  const read = (key, empty) => {{
    try {{ return JSON.parse(localStorage.getItem(key)) ?? empty; }} catch {{ return empty; }}
  }};
  try {{ localStorage.length; }} catch {{ return null; }}  // storage is blocked
  return {{ ...read("{SETTINGS_KEY}", {{}}), games: read("{GAMES_KEY}", []) }};
}})()
"""

FORGET_JS = f"""
try {{
  localStorage.removeItem("{SETTINGS_KEY}");
  localStorage.removeItem("{GAMES_KEY}");
}} catch {{}}
"""


def _literal(value: Any) -> str:
    """A JavaScript literal that is also safe inside a <script> element."""
    return json.dumps(value).replace("<", "\\u003c")


def remember_js(settings: Settings, keys: Iterable[str]) -> str:
    """Stores only what has changed, so that two open tabs do not undo each other."""
    patch = settings.model_dump(mode="json", include=set(keys))
    return f"""
try {{
  let old = {{}};
  try {{ old = JSON.parse(localStorage.getItem("{SETTINGS_KEY}")) ?? {{}}; }} catch {{}}
  localStorage.setItem("{SETTINGS_KEY}", JSON.stringify({{ ...old, ...{_literal(patch)} }}));
}} catch {{}}
"""


def add_game_js(settings: Settings) -> str:
    """Adds the newest game to the browser's list and keeps the last ones."""
    game = settings.model_dump(mode="json", include={"games"})["games"][-1]
    return f"""
try {{
  let games = [];
  try {{ games = JSON.parse(localStorage.getItem("{GAMES_KEY}")) ?? []; }} catch {{}}
  if (!Array.isArray(games)) games = [];
  games.push({_literal(game)});
  localStorage.setItem("{GAMES_KEY}", JSON.stringify(games.slice(-{MAX_GAMES})));
}} catch {{}}
"""
