"""Render a game to a self-contained HTML page (inline SVG map, no dependencies; JS only when hover=True).

Use it through GameHighLevel.render_html(); the output is meant to be saved, shown in Jupyter, or put in an iframe.
"""
from __future__ import annotations
from html import escape
from typing import Dict, Iterable, Optional, Tuple

from .map_shapes import VIEWBOX, TERRITORY_SHAPES, SEA_LANES, CONTINENT_LABELS

# The core's color names, drawn with the ai-at-risk dashboard palette
PLAYER_COLORS = {"Blue": "#3498db", "Red": "#e74c3c", "Green": "#27ae60",
                 "Orange": "#f39c12", "Purple": "#9b59b6", "Teal": "#1abc9c"}
UNOWNED = "#bdc3c7"
HEAT_LOW, HEAT_HIGH = "#fff7ec", "#b30000"
GAIN, LOSS = "#1e8449", "#c0392b"
INK = "#2c3e50"


def _mix(a: str, b: str, t: float) -> str:
    """Linear blend of two #rrggbb colors, t in [0, 1]."""
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def player_colors(core) -> Dict[str, str]:
    return {pid: PLAYER_COLORS.get(p.color, UNOWNED) for pid, p in core.players.items()}


def _arrow(x1, y1, x2, y2):
    """Arrow segments from (x1, y1) to (x2, y2), wrapping round the map edge when that's shorter (Alaska <-> Kamchatka)."""
    width = VIEWBOX[0]
    if abs(x2 - x1) <= width / 2:
        return [(x1, y1, x2, y2, True)]
    edge, other = (width, 0) if x2 < x1 else (0, width)
    span = (edge - x1) + (x2 - other)  # horizontal distance travelled across the seam
    y_mid = y1 + (y2 - y1) * (edge - x1) / span
    return [(x1, y1, edge, y_mid, False), (other, y_mid, x2, y2, True)]


def _arrow_svg(start: str, end: str, color: str) -> str:
    (x1, y1), (x2, y2) = TERRITORY_SHAPES[start]["label"], TERRITORY_SHAPES[end]["label"]
    out = []
    for sx1, sy1, sx2, sy2, head in _arrow(x1, y1, x2, y2):
        if head:  # stop short of the target's army count
            length = max(((sx2 - sx1) ** 2 + (sy2 - sy1) ** 2) ** 0.5, 1e-9)
            sx2, sy2 = sx2 - (sx2 - sx1) * 9 / length, sy2 - (sy2 - sy1) * 9 / length
        coords = f'x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}"'
        out.append(f'<line {coords} stroke="#fff" stroke-width="4"/>')
        out.append(f'<line {coords} stroke="{color}" stroke-width="2"' + (' marker-end="url(#arrowhead)"' if head else "") + '/>')
    return "".join(out)


def _last_move_marks(move):
    """(arrows, outlined territories, {territory: (text, color)}) for a GameHighLevel.last_move dict."""
    if not move:
        return [], set(), {}
    if move["type"] == "place":
        return [], {move["to"]}, {move["to"]: (f"+{move['armies']}", GAIN)}
    arrows, deltas = [(move["from"], move["to"])], {}
    if move["type"] == "attack":
        if move["attacker_losses"]:
            deltas[move["from"]] = (f"−{move['attacker_losses']}", LOSS)
        if move["defender_losses"]:
            deltas[move["to"]] = (f"−{move['defender_losses']}", LOSS)
        return arrows, ({move["to"]} if move["conquered"] else set()), deltas
    deltas[move["from"]] = (f"−{move['armies']}", LOSS)
    deltas[move["to"]] = (f"+{move['armies']}", GAIN)
    return arrows, {move["to"]}, deltas


def _describe(move, names) -> str:
    who = names.get(move["player_id"], "?")
    if move["type"] == "place":
        return f"{who} placed {move['armies']} on {move['to']}"
    if move["type"] == "attack":
        verb = "conquered" if move["conquered"] else "attacked"
        return f"{who} {verb} {move['to']} from {move['from']} (lost {move['attacker_losses']}, killed {move['defender_losses']})"
    verb = "moved" if move["type"] == "move_in" else "fortified"
    return f"{who} {verb} {move['armies']} from {move['from']} to {move['to']}"


def render_svg(game, highlight: Iterable[Tuple[str, str]] = (), annotations: Optional[Dict[str, str]] = None,
               heat: Optional[Dict[str, float]] = None, show_last_move: bool = False, hover: bool = False) -> str:
    """The board as an <svg> string. See render_html for the arguments."""
    annotations = annotations or {}
    core = game.game
    colors = player_colors(core)
    names = {pid: p.name for pid, p in core.players.items()}
    move_arrows, outlined, deltas = _last_move_marks(game.last_move if show_last_move else None)

    if heat:
        lo, hi = min(heat.values()), max(heat.values())
        def heat_color(v):
            return _mix(HEAT_LOW, HEAT_HIGH, 0.5 if hi == lo else (v - lo) / (hi - lo))

    w, h = VIEWBOX
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" class="risk-map" '
           'font-family="\'Segoe UI\', system-ui, sans-serif">',
           '<defs><marker id="arrowhead" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="9" markerHeight="9" '
           'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#111" stroke="#fff" stroke-width="1"/></marker>'
           '<linearGradient id="ocean" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e3f2fd"/>'
           '<stop offset="1" stop-color="#bbdefb"/></linearGradient>'
           '<filter id="shadow" x="-5%" y="-5%" width="110%" height="110%">'
           '<feDropShadow dx="0.6" dy="0.6" stdDeviation="0.8" flood-opacity="0.3"/></filter></defs>',
           f'<rect width="{w}" height="{h}" fill="url(#ocean)"/>',
           f'<rect width="{w}" height="{h}" fill="#4a90e2" fill-opacity="0.15"/>']

    out.append(f'<g stroke="{INK}" stroke-width="0.8" stroke-dasharray="3,3" fill="none" opacity="0.7">')
    out += [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>' for _, _, (x1, y1, x2, y2) in SEA_LANES]
    out.append('</g>')

    out.append(f'<g stroke="{INK}" stroke-width="1" stroke-linejoin="round" filter="url(#shadow)">')
    for name, shape in TERRITORY_SHAPES.items():
        terr = core.territory_manager.get_territory(name)
        fill = (heat_color(heat[name]) if name in heat else UNOWNED) if heat else colors.get(terr.owner, UNOWNED)
        attrs = f' class="territory" data-name="{escape(name)}"'
        if hover:
            lines = [name, f"Owner: {names.get(terr.owner, 'none')}", f"Armies: {terr.army_count}", f"Continent: {terr.continent}"]
            if heat and name in heat:
                lines.append(f"Value: {heat[name]:.4g}")
            if name in annotations:
                lines.append(str(annotations[name]))
            if name in deltas:
                lines.append(f"Last move: {deltas[name][0]}")
            lines.append("Connects to: " + ", ".join(terr.adjacent_territories))
            attrs += f' data-tip="{escape(chr(10).join(lines))}"'
        out.append(f'<path d="{shape["path"]}" fill="{fill}"{attrs}/>')
    out.append('</g>')

    # Outline of the territory the last move landed on: dark casing under a white line
    out.append('<g fill="none" stroke-linejoin="round" pointer-events="none">')
    for name in outlined:
        d = TERRITORY_SHAPES[name]["path"]
        out.append(f'<path d="{d}" stroke="#111" stroke-width="3.2"/><path d="{d}" stroke="#fff" stroke-width="1.4"/>')
    out.append('</g>')

    out.append('<g text-anchor="middle" font-weight="700" stroke="#fff" paint-order="stroke" stroke-linejoin="round" pointer-events="none">')
    for name, shape in TERRITORY_SHAPES.items():
        terr = core.territory_manager.get_territory(name)
        x, y = shape["label"]
        if heat:  # owner no longer shows in the fill, so put the count on an owner-colored disc
            out.append(f'<circle cx="{x}" cy="{y}" r="7.5" fill="{colors.get(terr.owner, UNOWNED)}" stroke="#fff" stroke-width="1.2"/>'
                       f'<text x="{x}" y="{y + 4}" font-size="11.5" fill="#fff" stroke="{INK}" stroke-width="1.6">{terr.army_count}</text>')
        else:
            out.append(f'<text x="{x}" y="{y + 4}" font-size="12" fill="{INK}" stroke-width="2.6">{terr.army_count}</text>')
        if name in deltas:
            text, color = deltas[name]
            out.append(f'<text x="{x + 11}" y="{y - 4}" font-size="9.5" fill="{color}" stroke-width="2.4" text-anchor="start">{text}</text>')
        if name in annotations:
            out.append(f'<text x="{x}" y="{y + 14}" font-size="8" fill="#111" stroke-width="2.2">{escape(str(annotations[name]))}</text>')
    out.append('</g>')

    out.append('<g stroke-linecap="round" fill="none" pointer-events="none">')
    out += [_arrow_svg(start, end, "#111") for start, end in highlight]
    out += [_arrow_svg(start, end, "#111") for start, end in move_arrows]
    out.append('</g>')

    # Continent names on top; translucent so the counts underneath stay readable
    out.append(f'<g font-size="14" font-weight="700" fill="{INK}" fill-opacity="0.45" pointer-events="none">')
    out += [f'<text x="{x}" y="{y}">{escape(c)}</text>' for c, x, y in CONTINENT_LABELS]
    out.append('</g>')
    out.append('</svg>')
    return "\n".join(out)


_HOVER_CSS = """
  .risk-map .territory { cursor: pointer; transition: filter 0.15s; }
  .risk-map .territory:hover { filter: brightness(1.12); stroke: #fff; stroke-width: 1.8; }
  #map-tip { position: fixed; pointer-events: none; opacity: 0; transition: opacity 0.15s; z-index: 10;
             background: rgba(0,0,0,0.92); color: #fff; padding: 10px 14px; border-radius: 8px; max-width: 280px;
             border: 2px solid #3498db; box-shadow: 0 4px 15px rgba(0,0,0,0.4); font-size: 13px; line-height: 1.4; }
  #map-tip.visible { opacity: 1; }
  #map-tip .name { font-weight: 700; }
  #map-tip .adj { margin-top: 5px; padding-top: 5px; border-top: 1px solid #555; font-size: 12px; color: #ccc; }
"""

_HOVER_JS = """
<div id="map-tip"></div>
<script>
(() => {
  const tip = document.getElementById("map-tip");
  document.querySelectorAll(".risk-map .territory").forEach(path => {
    path.addEventListener("mousemove", event => {
      const lines = path.dataset.tip.split("\\n");
      tip.replaceChildren(...lines.map((line, i) => {
        const div = document.createElement("div");
        div.textContent = line;
        div.className = i === 0 ? "name" : (i === lines.length - 1 ? "adj" : "");
        return div;
      }));
      tip.classList.add("visible");
      const box = tip.getBoundingClientRect();
      tip.style.left = Math.min(event.clientX + 15, innerWidth - box.width - 8) + "px";
      tip.style.top = Math.min(event.clientY + 15, innerHeight - box.height - 8) + "px";
    });
    path.addEventListener("mouseleave", () => tip.classList.remove("visible"));
  });
})();
</script>
"""


# Clicking a territory tells the page around the iframe which one: window.addEventListener("message", e => e.data.territory)
# Clicking the sea instead posts {deselect: true}
_CLICK_JS = """
<style>.risk-map .territory { cursor: pointer; }</style>
<script>
document.querySelector(".risk-map").addEventListener("click", event => {
  const territory = event.target.closest(".territory");
  parent.postMessage(territory ? {territory: territory.dataset.name} : {deselect: true}, "*");
});
</script>
"""


def render_html(game, highlight: Iterable[Tuple[str, str]] = (), annotations: Optional[Dict[str, str]] = None,
                heat: Optional[Dict[str, float]] = None, title: Optional[str] = None,
                show_last_move: bool = False, hover: bool = False, map_only: bool = False, clickable: bool = False) -> str:
    """A full HTML page: header (turn, phase, player to move), the map, and a player legend.

    highlight:      [(from, to), ...] territory pairs drawn as arrows, e.g. a candidate attack.
    annotations:    {territory: text} drawn under the army count, e.g. {"Brazil": "p=0.73"}.
    heat:           {territory: value}; territories are filled on a light-to-dark scale instead of by owner
                    (owner moves to a colored disc under the army count). Territories left out are grey.
    show_last_move: draw game.last_move: an arrow for attacks/move-ins/fortifies, an outline for placements,
                    and +x / -x next to the counts it changed.
    hover:          tooltip with owner, armies, continent and neighbours (adds a small inline script).
    map_only:       just the map filling the page (no header or legend), for embedding.
    clickable:      in an iframe, clicking a territory posts {"territory": name} to the parent page.
    """
    svg = render_svg(game, highlight, annotations, heat, show_last_move, hover)
    if map_only:
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title or "Risk Board")}</title>
<style>
  html, body {{ margin: 0; background: #e3f2fd; }}
  .risk-map {{ width: 100%; height: auto; display: block; }}{_HOVER_CSS if hover else ""}
</style>
</head>
<body>
{svg}{_HOVER_JS if hover else ""}{_CLICK_JS if clickable else ""}
</body>
</html>
"""

    core = game.game
    current = core.get_current_player()
    colors = player_colors(core)
    names = {pid: p.name for pid, p in core.players.items()}
    on_board = {pid: 0 for pid in core.players}
    for terr in core.territory_manager.get_all_territories():
        if terr.owner in on_board:
            on_board[terr.owner] += terr.army_count

    status = f"Turn {core.turn_number} &middot; {core.game_phase.name.replace('_', ' ').title()}"
    if current and core.game_phase.name != "GAME_OVER":
        status += f" &middot; {escape(current.name)} to move"
    if core.pending_move_in:
        pm = core.pending_move_in
        status += f" &middot; moving {pm['min']}&ndash;{pm['max']} into {escape(pm['to'])}"
    if show_last_move and game.last_move:
        status += f'<br>Last move: {escape(_describe(game.last_move, names))}'

    rows = []
    for pid in core.player_order or list(core.players):
        p = core.players[pid]
        style = ' class="out"' if p.is_eliminated else ""
        mark = "&#9654;" if current and pid == current.player_id else ""
        rows.append(f'<tr{style}><td class="mark">{mark}</td>'
                    f'<td><span class="swatch" style="background:{colors[pid]}"></span>{escape(p.name)}</td>'
                    f'<td>{len(p.territories)}</td><td>{on_board[pid]}</td><td>{len(p.cards)}</td></tr>')

    heat_key = ""
    if heat:
        lo, hi = min(heat.values()), max(heat.values())
        heat_key = (f'<div class="heat"><span>{lo:.3g}</span><span class="bar" style="background: linear-gradient(90deg, '
                    f'{HEAT_LOW}, {HEAT_HIGH})"></span><span>{hi:.3g}</span></div>')

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title or "Risk Board")}</title>
<style>
  body {{ margin: 0; padding: 12px 16px; background: #f4f6f8; color: #1d2733; font: 14px/1.4 'Segoe UI', system-ui, sans-serif; }}
  main {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 16px; margin: 0 0 2px; }}
  .status {{ color: #4a5867; margin-bottom: 8px; }}
  .risk-map {{ width: 100%; height: auto; display: block; border-radius: 10px; border: 2px solid #e0e0e0; }}
  table {{ border-collapse: collapse; margin-top: 8px; }}
  th, td {{ padding: 2px 12px 2px 0; text-align: left; }}
  th {{ font-weight: 600; color: #4a5867; }}
  td.mark {{ width: 12px; padding-right: 4px; color: #4a5867; }}
  tr.out {{ text-decoration: line-through; opacity: 0.5; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; border: 1px solid #0003; }}
  .heat {{ display: flex; gap: 6px; align-items: center; margin-top: 6px; color: #4a5867; }}
  .heat .bar {{ width: 140px; height: 10px; border-radius: 3px; border: 1px solid #0002; }}{_HOVER_CSS if hover else ""}
</style>
</head>
<body>
<main>
<h1>{escape(title or "Risk")}</h1>
<div class="status">{status}</div>
{svg}
{heat_key}
<table>
<tr><th></th><th>Player</th><th>Territories</th><th>Armies</th><th>Cards</th></tr>
{"".join(rows)}
</table>
</main>{_HOVER_JS if hover else ""}{_CLICK_JS if clickable else ""}
</body>
</html>
"""
