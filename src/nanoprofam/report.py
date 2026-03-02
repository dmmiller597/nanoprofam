"""Run report aggregation utilities for canonical nanoprofam runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_SECTIONS: list[tuple[str, Any]] = []


def reset() -> None:
    """Clear previously logged sections."""
    _SECTIONS.clear()


def log_section(title: str, payload: Any) -> None:
    """Append a section to the current report payload."""
    _SECTIONS.append((title, payload))


def _format_payload(payload: Any) -> str:
    if payload is None:
        return "_Not available_"
    if isinstance(payload, (dict, list)):
        return f"```json\n{json.dumps(payload, indent=2, sort_keys=True)}\n```"
    return str(payload)


def generate(
    output_path: str,
    *,
    artifact_paths: Mapping[str, str] | None = None,
    runtime_hours: float | None = None,
    hardware_fingerprint: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Generate a markdown report from accumulated sections."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gpu_hours = runtime_hours if runtime_hours is not None else None
    cost_per_hour = None
    estimated_cost = None
    if metadata and "a100_hourly_cost_usd" in metadata:
        try:
            cost_per_hour = float(metadata["a100_hourly_cost_usd"])
            if gpu_hours is not None:
                estimated_cost = gpu_hours * cost_per_hour
        except (TypeError, ValueError):
            cost_per_hour = None
            estimated_cost = None

    lines: list[str] = []
    lines.append("# Nanoprofam Canonical Report")
    lines.append("")
    lines.append(
        f"Generated UTC: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`"
    )
    lines.append("")

    lines.append("## Compute and Runtime")
    lines.append("")
    lines.append("| field | value |")
    lines.append("| --- | --- |")
    lines.append(
        f"| runtime_hours | `{runtime_hours:.4f}` |"
        if runtime_hours is not None
        else "| runtime_hours | `n/a` |"
    )
    lines.append(
        f"| gpu_hours | `{gpu_hours:.4f}` |" if gpu_hours is not None else "| gpu_hours | `n/a` |"
    )
    lines.append(
        f"| a100_hourly_cost_usd | `${cost_per_hour:.2f}` |"
        if cost_per_hour is not None
        else "| a100_hourly_cost_usd | `n/a` |"
    )
    lines.append(
        f"| estimated_compute_cost_usd | `${estimated_cost:.2f}` |"
        if estimated_cost is not None
        else "| estimated_compute_cost_usd | `n/a` |"
    )
    lines.append(
        f"| hardware_fingerprint | `{hardware_fingerprint}` |"
        if hardware_fingerprint
        else "| hardware_fingerprint | `n/a` |"
    )
    lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    if artifact_paths:
        for name, path in artifact_paths.items():
            lines.append(f"- `{name}`: `{path}`")
    else:
        lines.append("- _No artifacts registered_")
    lines.append("")

    lines.append("## Run Metadata")
    lines.append("")
    lines.append(
        "```json\n"
        + json.dumps(dict(metadata or {}), indent=2, sort_keys=True)
        + "\n```"
    )
    lines.append("")

    for title, payload in _SECTIONS:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(_format_payload(payload))
        lines.append("")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return str(out_path)

