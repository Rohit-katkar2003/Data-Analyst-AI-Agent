"""Headless UI smoke test: upload, analyze, and screenshot each result tab."""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
URL = "http://localhost:8000"
CSV = ROOT / "Data" / "sales_data_sample.csv"
OUT = ROOT / "ui_screens"
OUT.mkdir(exist_ok=True)


def main() -> int:
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1200})
        page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))

        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(4500)
        print("provider badge:", page.locator("#providerBadge").inner_text())
        print("mcp badge:", page.locator("#mcpBadge").inner_text())
        page.screenshot(path=str(OUT / "01-home.png"), full_page=True)

        page.set_input_files("#fileInput", str(CSV))
        page.wait_for_selector("#datasetSummary:not(.hidden)", timeout=15000)
        print("dataset:", page.locator("#dsRows").inner_text(), "rows,", page.locator("#dsCols").inner_text(), "cols")

        page.fill("#queryInput", "Which product line generates the most revenue?")
        page.click("#runBtn")
        page.wait_for_selector("#results:not(.hidden)", timeout=300000)
        page.wait_for_timeout(1200)
        print("headline:", page.locator("#resultHeadline").inner_text())
        print("kpis:", page.locator("#kpis").inner_text().replace("\n", " | "))
        page.screenshot(path=str(OUT / "02-insights.png"), full_page=True)

        page.click('.tab[data-tab="charts"]')
        page.wait_for_timeout(1800)
        plots = page.locator(".chart-card").count()
        print("chart cards:", plots)
        page.screenshot(path=str(OUT / "03-charts.png"), full_page=True)

        page.click('.tab[data-tab="quality"]')
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "04-quality.png"), full_page=True)

        page.click('.tab[data-tab="agent"]')
        page.wait_for_timeout(500)
        print("trace rows:", page.locator(".trace-table tbody tr").count())
        page.screenshot(path=str(OUT / "05-agent.png"), full_page=True)

        # Dark mode
        page.click("#themeToggle")
        page.wait_for_timeout(500)
        page.click('.tab[data-tab="charts"]')
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "06-dark-charts.png"), full_page=True)

        browser.close()

    if errors:
        print("\nBROWSER ERRORS:")
        for error in errors:
            print(" -", error)
        return 1
    print("\nNo browser errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
