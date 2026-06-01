from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REQUIRED_FILES = ("metrics.json", "episode_summary.csv", "decisions.jsonl")


def load_safesteer_eval(eval_dir: str | Path) -> dict[str, Any]:
    eval_path = Path(eval_dir)
    missing = [name for name in REQUIRED_FILES if not (eval_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"SafeSteer eval directory is missing required files: {', '.join(missing)}"
        )

    metrics = json.loads((eval_path / "metrics.json").read_text(encoding="utf-8"))
    episodes = _read_episode_summary(eval_path / "episode_summary.csv")
    decisions = _read_decisions(eval_path / "decisions.jsonl")
    return {
        "eval_dir": str(eval_path),
        "metrics": metrics,
        "episodes": episodes,
        "decisions": decisions,
        "derived": _derive_report_data(metrics, episodes, decisions),
    }


def write_safesteer_report(data: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_safesteer_report(data), encoding="utf-8")
    return path


def build_safesteer_report(data: dict[str, Any]) -> str:
    metrics = dict(data.get("metrics", {}))
    episodes = list(data.get("episodes", []))
    decisions = list(data.get("decisions", []))
    derived = dict(data.get("derived") or _derive_report_data(metrics, episodes, decisions))
    warnings = list(derived.get("warnings", []))

    body = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>SafeSteer Eval Report</title>",
        f"<style>{_css()}</style>",
        "</head>",
        "<body>",
        "<main>",
        "<header>",
        "<h1>SafeSteer Eval Report</h1>",
        f"<p class=\"muted\">Eval dir: <code>{_h(data.get('eval_dir', ''))}</code></p>",
        "</header>",
        _warnings_section(warnings),
        _summary_cards(metrics),
        _episode_table(episodes),
        _histogram_section(derived.get("selected_candidate_histogram", {})),
        _timeline_section(derived.get("decisions_by_episode", {}), derived.get("max_candidate_id", 0)),
        _risk_diagnostics_section(episodes, decisions, derived),
        _suspicious_decisions_section(derived.get("suspicious_decisions", [])),
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(part for part in body if part)


def _read_episode_summary(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = [dict(row) for row in csv.DictReader(file)]
    for row in rows:
        for key in (
            "length",
            "total_reward",
            "fallback_count",
            "base_selected_count",
            "avg_decision_latency_ms",
            "avg_predicted_success",
            "avg_predicted_risk",
            "avg_predicted_lang_consistency",
            "avg_action_delta",
        ):
            if key in row:
                row[key] = _safe_float(row[key])
        if "success" in row:
            row["success"] = str(row["success"]).lower() == "true"
    return rows


def _read_decisions(path: Path) -> list[dict[str, Any]]:
    decisions = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                decisions.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}.") from exc
    return decisions


def _derive_report_data(
    metrics: dict[str, Any],
    episodes: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    by_episode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_histogram: Counter[str] = Counter()
    max_candidate_id = 0
    for decision in decisions:
        episode_id = str(decision.get("episode_id", "unknown"))
        by_episode[episode_id].append(decision)
        selected = _selected_candidate(decision)
        candidate_id = int(selected.get("candidate_id", decision.get("decision", {}).get("selected_candidate", 0)))
        selected_histogram[str(candidate_id)] += 1
        max_candidate_id = max(max_candidate_id, candidate_id)
        for candidate in decision.get("decision", {}).get("candidates", []):
            max_candidate_id = max(max_candidate_id, int(candidate.get("candidate_id", 0)))

    warnings = []
    if not decisions:
        warnings.append("No decisions found. Timeline and diagnostics are empty.")
    if not episodes:
        warnings.append("No episode summaries found.")

    histogram = dict(metrics.get("selected_candidate_histogram") or selected_histogram)
    if not decisions:
        histogram = {}
    return {
        "decisions_by_episode": dict(sorted(by_episode.items())),
        "selected_candidate_histogram": histogram,
        "max_candidate_id": max_candidate_id,
        "warnings": warnings,
        "suspicious_decisions": _top_suspicious_decisions(decisions, limit=30),
    }


def _summary_cards(metrics: dict[str, Any]) -> str:
    cards = [
        ("Success Rate", _fmt_rate(metrics.get("success_rate", 0.0))),
        ("Episodes", _fmt_int(metrics.get("num_episodes", 0))),
        ("Transitions", _fmt_int(metrics.get("num_transitions", 0))),
        ("Fallback Rate", _fmt_rate(metrics.get("fallback_rate", 0.0))),
        ("Base Selected", _fmt_rate(metrics.get("base_selected_rate", 0.0))),
        ("Avg Pred Risk", _fmt_float(metrics.get("avg_predicted_risk", 0.0))),
    ]
    items = "\n".join(
        f'<article class="card"><div class="label">{_h(label)}</div><div class="value">{_h(value)}</div></article>'
        for label, value in cards
    )
    return f"""
<section>
  <h2>Summary</h2>
  <div class="cards">{items}</div>
</section>
"""


def _episode_table(episodes: list[dict[str, Any]]) -> str:
    rows = []
    for episode in episodes:
        status = "success" if episode.get("success") else "failed"
        rows.append(
            "<tr>"
            f"<td>{_h(episode.get('episode_id', ''))}</td>"
            f"<td>{_h(episode.get('task_id', ''))}</td>"
            f'<td><span class="pill {status}">{_h(status)}</span></td>'
            f"<td>{_fmt_int(episode.get('length', 0))}</td>"
            f"<td>{_h(episode.get('failure_reason') or '')}</td>"
            f"<td>{_fmt_int(episode.get('fallback_count', 0))}</td>"
            f"<td>{_fmt_int(episode.get('base_selected_count', 0))}</td>"
            f"<td>{_fmt_float(episode.get('avg_predicted_success', 0.0))}</td>"
            f"<td>{_fmt_float(episode.get('avg_predicted_risk', 0.0))}</td>"
            f"<td>{_fmt_float(episode.get('avg_predicted_lang_consistency', 0.0))}</td>"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="10" class="muted">No episode summary rows.</td></tr>')
    return f"""
<section>
  <h2>Episode Table</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Episode</th><th>Task</th><th>Status</th><th>Length</th>
          <th>Failure</th><th>Fallbacks</th><th>Base Selected</th>
          <th>Pred Success</th><th>Pred Risk</th><th>Pred Lang</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</section>
"""


def _histogram_section(histogram: dict[str, Any]) -> str:
    return f"""
<section>
  <h2>Candidate Selection Histogram</h2>
  {_bar_chart(histogram, width=820, height=260)}
</section>
"""


def _timeline_section(
    decisions_by_episode: dict[str, list[dict[str, Any]]],
    max_candidate_id: int,
) -> str:
    if not decisions_by_episode:
        return """
<section>
  <h2>Episode Timelines</h2>
  <p class="muted">No decisions found.</p>
</section>
"""
    sections = []
    for episode_id, decisions in decisions_by_episode.items():
        success = bool(decisions[-1].get("success", False)) if decisions else False
        status = "success" if success else "failed"
        sections.append(
            f"""
<article class="panel">
  <div class="panel-title">
    <h3>{_h(episode_id)}</h3>
    <span class="pill {status}">{_h(status)}</span>
  </div>
  {_timeline_svg(decisions, max_candidate_id=max_candidate_id)}
</article>
"""
        )
    return f"""
<section>
  <h2>Episode Timelines</h2>
  <p class="muted">Green: selected success probability. Red: selected risk probability. Blue dots: selected candidate id. Orange ticks: fallback steps.</p>
  {''.join(sections)}
</section>
"""


def _risk_diagnostics_section(
    episodes: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    derived: dict[str, Any],
) -> str:
    fallback_count = sum(1 for decision in decisions if decision.get("decision", {}).get("fallback"))
    filtered_values = [
        _safe_float(decision.get("decision", {}).get("filtered_candidate_count", 0.0))
        for decision in decisions
    ]
    failed_episodes = [
        str(episode.get("episode_id", ""))
        for episode in episodes
        if not bool(episode.get("success", False))
    ]
    rows = [
        ("Fallback decisions", _fmt_int(fallback_count)),
        ("Avg filtered candidates", _fmt_float(_mean(filtered_values))),
        ("Max filtered candidates", _fmt_float(max(filtered_values) if filtered_values else 0.0)),
        ("Failed episodes", ", ".join(_h(item) for item in failed_episodes) or "none"),
        ("Max candidate id", _fmt_int(derived.get("max_candidate_id", 0))),
    ]
    html_rows = "\n".join(
        f"<tr><th>{_h(label)}</th><td>{value}</td></tr>" for label, value in rows
    )
    return f"""
<section>
  <h2>Risk Filtering Diagnostics</h2>
  <div class="table-wrap">
    <table class="compact"><tbody>{html_rows}</tbody></table>
  </div>
</section>
"""


def _suspicious_decisions_section(decisions: list[dict[str, Any]]) -> str:
    rows = []
    for decision in decisions:
        selected = _selected_candidate(decision)
        metadata = decision.get("decision", {})
        rows.append(
            "<tr>"
            f"<td>{_h(decision.get('episode_id', ''))}</td>"
            f"<td>{_fmt_int(decision.get('t', 0))}</td>"
            f"<td>{_h(metadata.get('selected_candidate', ''))}</td>"
            f"<td>{_fmt_float(selected.get('success_prob', 0.0))}</td>"
            f"<td>{_fmt_float(selected.get('risk_prob', 0.0))}</td>"
            f"<td>{_fmt_float(selected.get('lang_consistency_prob', 0.0))}</td>"
            f"<td>{_h(metadata.get('fallback_reason') or '')}</td>"
            f"<td>{_h(decision.get('failure_reason') or '')}</td>"
            f"<td>{_h(decision.get('instruction', ''))}</td>"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="9" class="muted">No suspicious decisions found.</td></tr>')
    return f"""
<section>
  <h2>Suspicious Decisions</h2>
  <p class="muted">Prioritized by fallback, selected risk, non-base selection, and failed episodes.</p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Episode</th><th>Step</th><th>Selected</th><th>Pred Success</th>
          <th>Pred Risk</th><th>Pred Lang</th><th>Fallback</th><th>Failure</th><th>Instruction</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</section>
"""


def _warnings_section(warnings: list[str]) -> str:
    if not warnings:
        return ""
    items = "".join(f"<li>{_h(warning)}</li>" for warning in warnings)
    return f"""
<section class="warning">
  <h2>Warnings</h2>
  <ul>{items}</ul>
</section>
"""


def _bar_chart(histogram: dict[str, Any], width: int, height: int) -> str:
    items = sorted(
        ((str(key), _safe_float(value)) for key, value in histogram.items()),
        key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, item[0]),
    )
    if not items:
        return '<p class="muted">No candidate histogram data.</p>'
    margin_left = 48
    margin_bottom = 38
    margin_top = 20
    chart_width = width - margin_left - 16
    chart_height = height - margin_top - margin_bottom
    max_value = max(value for _, value in items) or 1.0
    bar_gap = 10
    bar_width = max(8, (chart_width - bar_gap * (len(items) - 1)) / len(items))
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Candidate selection histogram">',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{width - 16}" y2="{margin_top + chart_height}" class="axis"/>',
    ]
    for idx, (label, value) in enumerate(items):
        x = margin_left + idx * (bar_width + bar_gap)
        bar_height = chart_height * value / max_value
        y = margin_top + chart_height - bar_height
        parts.extend(
            [
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" rx="3" class="bar"/>',
                f'<text x="{x + bar_width / 2:.2f}" y="{height - 14}" text-anchor="middle" class="axis-label">{_h(label)}</text>',
                f'<text x="{x + bar_width / 2:.2f}" y="{max(12, y - 6):.2f}" text-anchor="middle" class="value-label">{_fmt_int(value)}</text>',
            ]
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _timeline_svg(decisions: list[dict[str, Any]], max_candidate_id: int) -> str:
    width = 920
    height = 240
    left = 48
    right = 18
    top = 20
    prob_height = 118
    candidate_top = 166
    candidate_height = 42
    plot_width = width - left - right
    max_step = max([int(decision.get("t", idx)) for idx, decision in enumerate(decisions)] or [0])
    max_step = max(max_step, len(decisions) - 1, 1)
    max_candidate = max(max_candidate_id, 1)

    def x_for(index: int) -> float:
        step = int(decisions[index].get("t", index))
        return left + plot_width * step / max_step

    success_points = []
    risk_points = []
    candidate_dots = []
    fallback_ticks = []
    for idx, decision in enumerate(decisions):
        selected = _selected_candidate(decision)
        x = x_for(idx)
        success_y = top + prob_height * (1.0 - _safe_float(selected.get("success_prob", 0.0)))
        risk_y = top + prob_height * (1.0 - _safe_float(selected.get("risk_prob", 0.0)))
        candidate_id = int(selected.get("candidate_id", decision.get("decision", {}).get("selected_candidate", 0)))
        candidate_y = candidate_top + candidate_height * (1.0 - candidate_id / max_candidate)
        success_points.append(f"{x:.2f},{success_y:.2f}")
        risk_points.append(f"{x:.2f},{risk_y:.2f}")
        candidate_dots.append(
            f'<circle cx="{x:.2f}" cy="{candidate_y:.2f}" r="3.2" class="candidate-dot"><title>step {decision.get("t", idx)} candidate {candidate_id}</title></circle>'
        )
        if decision.get("decision", {}).get("fallback"):
            fallback_ticks.append(
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{candidate_top + candidate_height}" class="fallback-tick"><title>fallback at step {decision.get("t", idx)}</title></line>'
            )

    success_polyline = " ".join(success_points)
    risk_polyline = " ".join(risk_points)
    return f"""
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Episode timeline">
  <line x1="{left}" y1="{top}" x2="{left}" y2="{top + prob_height}" class="axis"/>
  <line x1="{left}" y1="{top + prob_height}" x2="{width - right}" y2="{top + prob_height}" class="axis"/>
  <line x1="{left}" y1="{candidate_top + candidate_height}" x2="{width - right}" y2="{candidate_top + candidate_height}" class="axis subtle"/>
  <text x="12" y="{top + 5}" class="axis-label">1.0</text>
  <text x="12" y="{top + prob_height}" class="axis-label">0.0</text>
  <text x="12" y="{candidate_top + candidate_height}" class="axis-label">cand</text>
  {''.join(fallback_ticks)}
  <polyline points="{success_polyline}" class="success-line"/>
  <polyline points="{risk_polyline}" class="risk-line"/>
  {''.join(candidate_dots)}
</svg>
"""


def _top_suspicious_decisions(decisions: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    def key(decision: dict[str, Any]) -> tuple[float, float, float, float, int]:
        selected = _selected_candidate(decision)
        selected_id = int(selected.get("candidate_id", decision.get("decision", {}).get("selected_candidate", 0)))
        fallback = 1.0 if decision.get("decision", {}).get("fallback") else 0.0
        failed = 1.0 if decision.get("failure_reason") else 0.0
        non_base = 1.0 if selected_id != 0 else 0.0
        risk = _safe_float(selected.get("risk_prob", 0.0))
        step = int(decision.get("t", 0))
        return (fallback, risk, non_base, failed, step)

    return sorted(decisions, key=key, reverse=True)[:limit]


def _selected_candidate(decision: dict[str, Any]) -> dict[str, Any]:
    metadata = decision.get("decision", {})
    candidates = metadata.get("candidates", [])
    for candidate in candidates:
        if candidate.get("selected"):
            return candidate
    selected_id = metadata.get("selected_candidate")
    for candidate in candidates:
        if str(candidate.get("candidate_id")) == str(selected_id):
            return candidate
    return {}


def _h(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _mean(values: list[Any]) -> float:
    floats = [_safe_float(value) for value in values]
    return sum(floats) / len(floats) if floats else 0.0


def _fmt_rate(value: Any) -> str:
    return f"{100.0 * _safe_float(value):.1f}%"


def _fmt_float(value: Any) -> str:
    return f"{_safe_float(value):.3f}"


def _fmt_int(value: Any) -> str:
    return str(int(round(_safe_float(value))))


def _css() -> str:
    return """
:root {
  color-scheme: light;
  --bg: #f7f8fa;
  --panel: #ffffff;
  --ink: #1f2933;
  --muted: #617080;
  --line: #d8dee6;
  --success: #218a58;
  --risk: #c2413b;
  --accent: #2563a8;
  --warning: #a15c05;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
main { max-width: 1180px; margin: 0 auto; padding: 28px; }
header { margin-bottom: 24px; }
h1 { margin: 0 0 6px; font-size: 30px; letter-spacing: 0; }
h2 { margin: 0 0 14px; font-size: 20px; letter-spacing: 0; }
h3 { margin: 0; font-size: 15px; letter-spacing: 0; }
section, .panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 18px;
  margin: 16px 0;
}
.warning { border-color: #f3c66a; background: #fff8e8; }
.muted { color: var(--muted); }
code { background: #eef2f5; padding: 2px 5px; border-radius: 4px; }
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px;
}
.card {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 12px;
  background: #fbfcfd;
}
.label { color: var(--muted); font-size: 12px; text-transform: uppercase; }
.value { font-size: 24px; font-weight: 700; margin-top: 3px; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; }
th, td { border-bottom: 1px solid var(--line); padding: 8px 9px; text-align: left; vertical-align: top; }
th { color: #405060; font-size: 12px; text-transform: uppercase; white-space: nowrap; }
table.compact th { width: 240px; }
.pill {
  display: inline-block;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 12px;
  font-weight: 600;
}
.pill.success { background: #e6f5ed; color: var(--success); }
.pill.failed { background: #fdecea; color: var(--risk); }
.panel-title { display: flex; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 8px; }
svg { width: 100%; height: auto; display: block; }
.axis { stroke: #9aa7b4; stroke-width: 1; }
.axis.subtle { stroke: #cfd6de; }
.axis-label, .value-label { fill: var(--muted); font-size: 11px; }
.bar { fill: var(--accent); opacity: 0.85; }
.success-line { fill: none; stroke: var(--success); stroke-width: 2.2; }
.risk-line { fill: none; stroke: var(--risk); stroke-width: 2.2; }
.candidate-dot { fill: var(--accent); opacity: 0.78; }
.fallback-tick { stroke: var(--warning); stroke-width: 1.3; stroke-dasharray: 4 3; }
"""
