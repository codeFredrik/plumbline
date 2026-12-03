"""Automated live browser & visual screenshot verification for Plumbline UI."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Playwright, sync_playwright


def _launch_browser(pw: Playwright) -> Browser:
    """Launch Edge or Chrome on Windows, falling back to bundled Chromium."""
    errors: list[Exception] = []
    for channel in ("msedge", "chrome", None):
        try:
            if channel:
                return pw.chromium.launch(channel=channel, headless=True)
            return pw.chromium.launch(headless=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    raise RuntimeError(f"Could not launch Edge, Chrome, or Chromium via Playwright: {errors[-1]}")


def run_audit(base_url: str, out_dir: Path) -> dict[str, Any]:
    """Run live DOM assertions and capture the 3 audit PNG screenshots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []

    with sync_playwright() as pw:
        browser = _launch_browser(pw)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on(
            "console",
            lambda msg: (
                console_errors.append(msg.text) if msg.type == "error" else None
            ),
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "response",
            lambda resp: (
                failed_requests.append({"url": resp.url, "status": resp.status})
                if resp.status >= 400
                else None
            ),
        )

        page.goto(base_url, wait_until="networkidle", timeout=30000)
        try:
            page.wait_for_selector("#leaderboard-tbody tr[data-station-id]", timeout=15000)
            page.wait_for_selector("#psi-bars-list .psi-item", timeout=15000)
            page.wait_for_selector("#hydrograph-chart svg.main-svg", timeout=15000)
        except Exception as exc:
            diag = {
                "error": str(exc),
                "console_errors": console_errors,
                "page_errors": page_errors,
                "failed_requests": failed_requests,
                "chart_html": page.locator("#hydrograph-chart").inner_html()[:300],
            }
            print(json.dumps(diag, indent=2), file=sys.stderr)
            raise
        page.wait_for_timeout(700)  # allow CSS entrance & PSI bar transitions to settle

        # Screenshot 1 & 2: Initial above-the-fold and full-page views
        shot_above = out_dir / "01_above_the_fold.png"
        shot_full = out_dir / "02_full_page.png"
        page.screenshot(path=str(shot_above), full_page=False)
        page.screenshot(path=str(shot_full), full_page=True)

        # Evaluate layout & data assertions in live DOM
        metrics = page.evaluate(
            """() => {
                const docW = document.documentElement.scrollWidth;
                const winW = window.innerWidth;
                const briefing = document.getElementById("briefing-panel");
                const briefingRect = briefing ? briefing.getBoundingClientRect() : null;
                const briefingCols = Array.from(document.querySelectorAll(".briefing-col"))
                    .map((el) => {
                        const r = el.getBoundingClientRect();
                        return { x: r.x, y: r.y, width: r.width, height: r.height };
                    });
                const thCount = document.querySelectorAll(".leaderboard-table thead th").length;
                const firstRowTdCount = document.querySelectorAll(
                    "#leaderboard-tbody tr:first-child td"
                ).length;
                const cbText = document.querySelector(".circuit-strip")?.innerText || "";
                const wassText = document.getElementById("res-pred-wass")?.innerText?.trim() || "";
                const stNameInitial = document.getElementById("detail-station-name")?.innerText?.trim() || "";
                return {
                    scrollWidth: docW,
                    innerWidth: winW,
                    briefingHeight: briefingRect ? Math.round(briefingRect.height) : null,
                    briefingCols,
                    thCount,
                    firstRowTdCount,
                    cbText,
                    wassText,
                    stNameInitial,
                };
            }"""
        )

        # Interaction test: select Nimhans_1 (or second row) + Peak Summer preset
        target_row = page.locator('#leaderboard-tbody tr[data-station-id="Nimhans_1"]')
        if target_row.count() == 0:
            target_row = page.locator("#leaderboard-tbody tr[data-station-id]").nth(1)
        target_station_id = target_row.get_attribute("data-station-id")
        target_row.click()
        page.wait_for_function(
            """(sid) => {
                const el = document.getElementById("detail-station-name");
                return el && el.innerText.trim() === sid;
            }""",
            arg=target_station_id,
            timeout=10000,
        )
        page.wait_for_timeout(400)

        page.locator('button.preset-btn[data-preset="summer"]').click()
        page.wait_for_function(
            """() => {
                const e = document.getElementById("et0-val")?.innerText?.trim();
                const p = document.getElementById("pump-val")?.innerText?.trim();
                const rows = document.querySelectorAll("#sim-table-body tr").length;
                return e === "+25%" && p === "+40%" && rows === 3;
            }""",
            timeout=10000,
        )
        page.wait_for_timeout(300)

        sim_rows_text = page.locator("#sim-table-body").inner_text()

        # Open collapsible Evidently drawer and wait for iframe to render
        drawer = page.locator("#evidently-drawer")
        drawer.scroll_into_view_if_needed()
        page.locator("#evidently-drawer > summary").click()
        page.wait_for_function(
            """() => {
                const d = document.getElementById("evidently-drawer");
                const iframe = d ? d.querySelector("iframe.evidently-iframe") : null;
                if (!d || !d.open || !iframe || !iframe.contentDocument) return false;
                return (
                    iframe.contentDocument.readyState === "complete" &&
                    iframe.contentDocument.body &&
                    iframe.contentDocument.body.innerText.length > 50
                );
            }""",
            timeout=20000,
        )
        page.wait_for_timeout(500)
        shot_drawer = out_dir / "03_evidently_drawer_open.png"
        drawer.screenshot(path=str(shot_drawer))

        browser.close()

    # Validate assertions
    cols = metrics["briefingCols"]
    assert len(cols) == 3, f"Expected 3 briefing columns, got {len(cols)}"
    y_coords = [c["y"] for c in cols]
    y_spread = max(y_coords) - min(y_coords)
    assert y_spread <= 2.0, f"Briefing cards not on same row (y spread={y_spread}): {cols}"
    assert metrics["briefingHeight"] is not None and metrics["briefingHeight"] <= 180, (
        f"Briefing panel height {metrics['briefingHeight']}px exceeds 180px cap"
    )
    assert metrics["scrollWidth"] <= metrics["innerWidth"], (
        f"Horizontal overflow: scrollWidth={metrics['scrollWidth']} > innerWidth={metrics['innerWidth']}"
    )
    assert metrics["thCount"] == 5 and metrics["firstRowTdCount"] == 5, (
        f"Leaderboard column mismatch: th={metrics['thCount']}, td={metrics['firstRowTdCount']}"
    )
    assert "30.0%" in metrics["cbText"], f"Missing 30.0% in circuit breaker: {metrics['cbText']}"
    assert "40%" not in metrics["cbText"] and "40.0%" not in metrics["cbText"], (
        f"Unexpected 40% in circuit breaker: {metrics['cbText']}"
    )
    assert re.match(r"^\d+\.\d+$", metrics["wassText"]), (
        f"Prediction Wasserstein is not numeric: {metrics['wassText']!r}"
    )
    assert not failed_requests, f"Failed network requests: {failed_requests}"
    assert not console_errors, f"Browser console errors: {console_errors}"
    assert not page_errors, f"Uncaught page errors: {page_errors}"

    return {
        "console_errors": len(console_errors),
        "page_errors": len(page_errors),
        "failed_requests": len(failed_requests),
        "scroll_width": metrics["scrollWidth"],
        "inner_width": metrics["innerWidth"],
        "briefing_height_px": metrics["briefingHeight"],
        "briefing_y_spread_px": round(y_spread, 2),
        "leaderboard_cols": {"th": metrics["thCount"], "td": metrics["firstRowTdCount"]},
        "prediction_wasserstein": metrics["wassText"],
        "switched_station_id": target_station_id,
        "peak_summer_sim_rows": len(sim_rows_text.strip().splitlines()),
        "screenshots": [
            str(shot_above),
            str(shot_full),
            str(shot_drawer),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live Plumbline UI via Playwright.")
    parser.add_argument("--url", default="http://127.0.0.1:7865", help="Base dashboard URL")
    parser.add_argument("--out-dir", default="reports/ui_audit", help="Screenshot output directory")
    args = parser.parse_args()

    result = run_audit(args.url, Path(args.out_dir))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
