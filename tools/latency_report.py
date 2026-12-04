"""Post-match report and latency histogram from CallOut SQLite logs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Optional

from callout.core.metrics import percentile


@dataclass(slots=True)
class PostMatchReport:
    """Aggregated command and latency metrics from a CallOut SQLite DB."""

    commands_issued: int
    succeeded: int
    failed: int
    success_rate: float
    mishear_rate: float
    latencies_ms: list[float]
    avg_ms: Optional[float]
    p50_ms: Optional[float]
    p95_ms: Optional[float]


def compute_report(db_path: Path) -> PostMatchReport:
    """Query SQLite and compute post-match command and latency statistics."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cmds = conn.execute("SELECT plan_id, status FROM commands").fetchall()
        total = len(cmds)
        succeeded = sum(1 for r in cmds if r["status"] == "done")
        failed = sum(1 for r in cmds if r["status"] in ("failed", "expired"))

        rows = conn.execute(
            """
            SELECT plan_id,
                   MAX(CASE WHEN stage = 'speech_end' THEN t_perf END) AS t_start,
                   MAX(CASE WHEN stage = 'tapped' THEN t_perf END) AS t_end
            FROM stage_latencies
            GROUP BY plan_id
            """
        ).fetchall()

        latencies_ms = [
            (float(r["t_end"]) - float(r["t_start"])) * 1000.0
            for r in rows
            if r["t_start"] is not None and r["t_end"] is not None
        ]
    finally:
        conn.close()

    avg_ms = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else None
    return PostMatchReport(
        commands_issued=total,
        succeeded=succeeded,
        failed=failed,
        success_rate=(succeeded / total) if total else 0.0,
        mishear_rate=(failed / total) if total else 0.0,
        latencies_ms=latencies_ms,
        avg_ms=avg_ms,
        p50_ms=percentile(latencies_ms, 50.0),
        p95_ms=percentile(latencies_ms, 95.0),
    )


def format_histogram(values: list[float], bins: int = 6, width: int = 24) -> str:
    """Render an ASCII histogram for a list of latency values (ms)."""
    if not values:
        return "  (no latency samples)"
    lo, hi = min(values), max(values)
    if lo == hi:
        return f"  [{lo:6.1f} ms] {'#' * width} ({len(values)})"

    step = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(bins - 1, int((v - lo) / step))
        counts[idx] += 1

    max_c = max(counts) or 1
    lines: list[str] = []
    for i, c in enumerate(counts):
        b_lo = lo + i * step
        b_hi = lo + (i + 1) * step
        bar = "#" * int(round((c / max_c) * width))
        lines.append(f"  [{b_lo:6.1f} - {b_hi:6.1f} ms] {bar:<{width}} ({c})")
    return "\n".join(lines)


def format_report(report: PostMatchReport) -> str:
    """Format a human-readable post-match summary and histogram."""
    avg_s = f"{report.avg_ms:.1f} ms" if report.avg_ms is not None else "n/a"
    p50_s = f"{report.p50_ms:.1f} ms" if report.p50_ms is not None else "n/a"
    p95_s = f"{report.p95_ms:.1f} ms" if report.p95_ms is not None else "n/a"
    lines = [
        "=== CallOut Post-Match Report ===",
        f"Commands issued : {report.commands_issued}",
        f"Success rate    : {report.success_rate * 100:.1f}% ({report.succeeded}/{report.commands_issued})",
        f"Mishear/fail    : {report.mishear_rate * 100:.1f}% ({report.failed}/{report.commands_issued})",
        f"Latency avg     : {avg_s}",
        f"Latency p50     : {p50_s}",
        f"Latency p95     : {p95_s}",
        "Latency histogram (speech_end -> tapped):",
        format_histogram(report.latencies_ms),
    ]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CallOut post-match latency report")
    parser.add_argument("--db", type=Path, default=Path("callout_data.db"), help="SQLite DB path")
    args = parser.parse_args(argv)
    if not args.db.exists():
        print(f"Database not found: {args.db}")
        return 1
    report = compute_report(args.db)
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
