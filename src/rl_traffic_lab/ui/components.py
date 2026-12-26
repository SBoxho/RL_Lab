"""Small reusable UI pieces and text helpers (HTML snippets are built from numbers only)."""

from __future__ import annotations

import html

from nicegui import Client, ui

from rl_traffic_lab.agents.base import DecisionRecord
from rl_traffic_lab.config import Sight
from rl_traffic_lab.junction import Junction
from rl_traffic_lab.sim.signal import Stage
from rl_traffic_lab.ui.theme import (
    INK_2,
    INSET,
    KEEP_COLOR,
    LIGHT_COLORS,
    MARK,
    NEUTRAL,
    SWITCH_COLOR,
    css,
    recolor,
)


def phase_text(junction: Junction, frame: dict) -> str:
    """What the signal is doing in a simulator frame, e.g. "North–South green"."""
    name = junction.phases[frame["phase"]].name
    stage = Stage(frame["stage"])
    text = f"All red → {name}" if stage is Stage.ALL_RED else f"{name} {stage}"
    return text + (" (maximum green reached)" if frame["forced"] else "")


def card(title: str | None = None, help_text: str | None = None):
    """A card with an optional title and a one-line explanation."""
    c = ui.card().classes("lab-card w-full p-4 gap-2")
    with c:
        if title:
            ui.label(title).classes("lab-section-title")
        if help_text:
            ui.label(help_text).classes("lab-help")
    return c


def kpi(label: str, value: str = "–") -> ui.label:
    with ui.column().classes("gap-0 min-w-[110px]"):
        ui.label(label).classes("lab-kpi-label")
        return ui.label(value).classes("lab-kpi-value")


def set_echart(chart: ui.echart, options: dict) -> None:
    """Show ``options`` in the colours of the page's theme."""
    chart.lab_options = options  # as built, for a change of theme
    chart.options.clear()
    chart.options.update(recolor(options, chart.client.storage.get("light", False)))
    chart.update()


def set_theme(client: Client, light: bool) -> None:
    """Translate all charts of the page. Everything else follows by CSS."""
    client.storage["light"] = light
    for element in list(client.elements.values()):
        if isinstance(element, ui.echart) and hasattr(element, "lab_options"):
            set_echart(element, element.lab_options)


def color_dot(color: str) -> ui.element:
    """The small square that shows a controller's colour next to its name."""
    dot = ui.element("span").style("width:12px;height:12px;border-radius:3px;flex:none")
    return dot.style(f"background:{css(color)}")


def q_bars_html(
    q_values: tuple[float, ...] | None,
    chosen: int | None,
    labels: tuple[str, str] = ("KEEP", "SWITCH"),
) -> str:
    """Both Q-values plus one bar that points to the better action (★ = greedy choice).

    The bar shows the *difference*. Drawing |Q| itself would be misleading: with negative
    rewards the worse action would get the longer bar.
    """
    if not q_values:
        note = "No Q-values: this controller follows a fixed rule."
        return f'<div style="color:{css(INK_2)}">{note}</div>'
    keep, switch = q_values
    if keep == switch == 0:
        best, share = None, 0.0
    else:
        best = None if keep == switch else int(switch > keep)
        share = min(1.0, abs(switch - keep) / max(abs(keep), abs(switch)))

    cells = []
    for i, (name, v) in enumerate(zip(labels, q_values, strict=True)):
        ring = f"box-shadow:0 0 0 2px {css(MARK)};" if chosen == i else ""
        star = " ★" if i == best else ""
        cells.append(
            f'<div style="flex:1;background:{css(INSET)};border-radius:6px;padding:4px 8px;{ring}'
            f'text-align:{"left" if i == 0 else "right"}">'
            f'<div style="font-size:12px;color:{css(INK_2)}">'
            f'<span style="color:{css((KEEP_COLOR, SWITCH_COLOR)[i])}">■</span> '
            f"Q({name}){star}</div>"
            f'<div class="lab-mono">{v:+.3f}</div></div>'
        )
    bar = ""
    if best is not None:
        side = "right:50%" if best == 0 else "left:50%"
        bar = (
            f'<span style="position:absolute;{side};top:0;bottom:0;'
            f"width:{max(1.0, 50 * share):.1f}%;background:{css((KEEP_COLOR, SWITCH_COLOR)[best])};"
            f'border-radius:4px"></span>'
        )
    track = (
        f'<div style="position:relative;height:12px;background:{css(INSET)};border-radius:4px;'
        f'margin:8px 0 4px">{bar}<span style="position:absolute;left:50%;top:-3px;bottom:-3px;'
        f'width:1px;background:{css(INK_2)}"></span></div>'
    )
    if keep == switch == 0:
        note = (
            "State never updated yet: both values are the initial Q, so the agent picks at random."
        )
    elif best is None:
        note = "Both actions look equally good, so the agent picks at random."
    else:
        note = (
            f"{labels[best]} looks better by {abs(switch - keep):.3f} "
            f"({100 * share:.0f} % of the larger |Q|). Higher Q is better; ★ = greedy choice."
        )
    return (
        f'<div style="display:flex;gap:8px;margin:4px 2px">{"".join(cells)}</div>{track}'
        f'<div style="color:{css(INK_2)};font-size:12px">{note}</div>'
    )


def lights_html(names: tuple[str, ...], lights: list[str]) -> str:
    chips = []
    for name, state in zip(names, lights, strict=True):
        color = LIGHT_COLORS.get(state, css(NEUTRAL))
        chips.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px">'
            f'<span style="width:11px;height:11px;border-radius:50%;background:{color};'
            f'box-shadow:0 0 8px {color}"></span>{name}</span>'
        )
    return "".join(chips)


def queues_html(names: tuple[str, ...], queues: list[int], scale: int = 15) -> str:
    rows = []
    chars = max(len(name) for name in names)
    for name, q in zip(names, queues, strict=True):
        width = min(100.0, 100.0 * q / scale)
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
            f'<span style="min-width:max(16px,{chars}ch);color:{css(INK_2)}">{name}</span>'
            f'<span style="flex:1;background:{css(INSET)};border-radius:5px;height:10px">'
            f'<span style="display:block;height:10px;width:{width:.0f}%;border-radius:5px;'
            f'background:{css(SWITCH_COLOR)}"></span></span>'
            f'<span class="lab-mono" style="width:28px;text-align:right">{q}</span></div>'
        )
    return "".join(rows)


def td_update_text(rec: DecisionRecord, names: tuple[str, ...]) -> str:
    """The exact Q-learning arithmetic of one update, as monospace text.

    ``names`` are the names of the lanes and crossings, in the order of ``rec.counts``.
    """
    a_name = ("KEEP", "SWITCH")[rec.action]
    how = "exploration (random action)" if rec.explored else "greedy (argmax Q)"
    gamma_tau = rec.discount_factor**rec.elapsed
    max_next = max(rec.next_q) if rec.next_q else 0.0
    lines = [
        f"State s     : {rec.state_label}",
        f"{'Queues     ' if rec.sees is Sight.HALTED else 'Cars seen  '} : "
        + "  ".join(f"{a} {n}" for a, n in zip(names, rec.counts, strict=True)),
        f"Q(s,·) before: KEEP {rec.q_before[0]:+.3f}   SWITCH {rec.q_before[1]:+.3f}",
        f"Choice      : {a_name}  via {how}, ε = {rec.epsilon:.3f}",
        "",
        f"Outcome over τ = {rec.elapsed} s:  Σ r = {rec.reward_sum:+.3f}",
        f"G = Σ γ^k·r_k = {rec.discounted_return:+.3f}        (γ = {rec.discount_factor:g} per s)",
        f"Next state s': {rec.next_state_label}",
        f"Bootstrap   = γ^τ · max Q(s',·) = {gamma_tau:.3f} · {max_next:+.3f} = "
        f"{rec.bootstrap:+.3f}" + ("   (terminal: 0)" if rec.terminated else ""),
        f"TD target   = G + bootstrap = {rec.td_target:+.3f}",
        f"TD error δ  = target − Q(s,a) = {rec.td_target:+.3f} − ({rec.q_before[rec.action]:+.3f})"
        f" = {rec.td_error:+.3f}",
        f"Q(s,{a_name}) ← {rec.q_before[rec.action]:+.3f} + α·δ = {rec.q_before[rec.action]:+.3f}"
        f" + {rec.learning_rate:.3g}·({rec.td_error:+.3f}) = {rec.q_after[rec.action]:+.3f}",
    ]
    if rec.truncated:
        lines.append("Episode ended by time limit (truncation): still bootstrapped.")
    return html.escape("\n".join(lines))
