"""Playwright driver for the temporary Dashboard visualization fixture."""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from playwright.sync_api import Page, Route, expect, sync_playwright


URL = os.environ["XDL_VIS_URL"]
HISTORY = "browser-history-20001"
VALIDATION = "browser-validation"
PREVIEW = "browser-preview"
TYPED = "browser-typed"
FAILED = "browser-failed"


def request(path: str, *, post: bool = False) -> dict[str, Any]:
    with urlopen(
        Request(URL + path, method="POST" if post else "GET"), timeout=10
    ) as response:
        return json.load(response)


def until_ready(root: Path, gate: str) -> None:
    deadline = monotonic() + 35
    while not (root / f"{gate}.waiting").exists():
        assert monotonic() < deadline, f"worker did not reach {gate} in {root}"
        sleep(0.025)


def select(page: Page, run: str) -> None:
    page.locator(".run-item").filter(has_text=run).click()
    expect(page.get_by_role("heading", name=run, exact=True)).to_be_visible()
    expect(page.get_by_role("region", name="Validation summary")).to_be_visible()


def test_failure_digest(page: Page) -> None:
    page.locator(".run-item").filter(has_text=FAILED).click()
    expect(page.get_by_role("heading", name=FAILED, exact=True)).to_be_visible()
    digest = page.locator(".failure-digest")
    expect(digest.locator("summary")).to_contain_text("ValueError", timeout=25000)
    expect(digest.locator("pre")).to_contain_text("Traceback (most recent call last)")
    expect(digest.locator("pre")).to_contain_text("intentional CPU fixture failure")
    print("CPU failure: worker traceback surfaced in Overview Facts", flush=True)


def test_worker_log_history(page: Page) -> None:
    select(page, HISTORY)
    panel = page.locator(".worker-log")
    lines = panel.get_by_label("Worker log entries").locator(".log-line")
    expect(lines).to_have_count(100)
    expect(lines.last).to_contain_text("100000")
    search = panel.get_by_role("searchbox", name="Find")
    search.fill("cursor-sentinel")
    current = panel.locator(".worker-log-current")
    expect(current).to_contain_text("oldest", timeout=45000)
    expect(search).to_be_focused()
    request("/fixture/log", post=True)
    expect(panel.get_by_text("1/2 matches", exact=True)).to_be_visible()
    expect(current).to_contain_text("oldest")
    expect(search).to_be_focused()
    search.press("Shift+Enter")
    expect(current).to_contain_text("live")
    search.fill("")
    expect(lines).to_have_count(100)
    print("Worker log: 100,000 rows, 100 mounted, pinned through SSE", flush=True)


def event_trial(run: str, kind: str, gate: Path, visible: Callable[[], None]) -> None:
    # Gate release precedes the commit, giving a conservative upper bound as well.
    start = monotonic()
    gate.touch()
    visible()
    observed = datetime.now(timezone.utc)
    upper_bound = monotonic() - start
    records = request(f"/api/runs/{run}/events")["events"]
    event = next(item for item in reversed(records) if item["type"] == kind)
    recorded = datetime.fromisoformat(event["created_at"].replace("Z", "+00:00"))
    print(
        f"{kind} {gate.name} id={event['id']} event={recorded.isoformat()} visible={observed.isoformat()} elapsed={(observed - recorded).total_seconds():.3f}s upper_bound={upper_bound:.3f}s",
        flush=True,
    )
    assert upper_bound <= 3


def test_live(page: Page) -> None:
    validation_root = Path(os.environ["XDL_VIS_VAL"])
    preview_root = Path(os.environ["XDL_VIS_PREVIEW"])
    until_ready(validation_root, "preview-1")
    until_ready(preview_root, "preview-1")
    select(page, VALIDATION)
    expect(page.get_by_text("Waiting for first validation", exact=True)).to_be_visible()
    for index in range(1, 4):
        until_ready(validation_root, f"preview-{index}")
        (validation_root / f"preview-{index}").touch()
        until_ready(validation_root, f"validation-{index}")

        def validation_visible() -> None:
            expect(page.get_by_test_id("val_loss").locator("b").first).to_have_text(
                f"0.{8 - index}", timeout=3000
            )
            expect(page.get_by_test_id("val_accuracy").locator("b").last).to_have_text(
                f"0.{index}", timeout=3000
            )
            expect(
                page.locator(".u-legend").get_by_text("val_loss", exact=False)
            ).to_be_visible(timeout=3000)

        event_trial(
            VALIDATION,
            "validation_epoch_end",
            validation_root / f"validation-{index}",
            validation_visible,
        )
    page.locator(".metric-chooser summary").click()
    page.get_by_role("checkbox", name="train_aux batch").check()
    expect(
        page.locator(".u-legend").get_by_text("train_aux", exact=False)
    ).to_be_visible()
    select(page, PREVIEW)
    expect(page.get_by_text("Validation not configured", exact=True)).to_be_visible()
    gallery = page.get_by_role("region", name="Preview images")
    expect(gallery.get_by_text("No completed images")).to_be_visible()
    for index in range(1, 4):
        gate = f"preview-{index}"
        until_ready(preview_root, gate)
        assert (preview_root / "images" / f"{gate}.png.tmp").exists()
        expect(gallery.locator("figure.preview-card")).to_have_count(index - 1)

        def preview_visible() -> None:
            image = gallery.get_by_role("img", name=f"{gate}.png")
            expect(image).to_be_visible(timeout=3000)
            assert image.evaluate(
                "image => image.complete && image.naturalWidth > 0"
            ) or image.evaluate("image => image.decode().then(() => true)")

        event_trial(PREVIEW, "artifact_ready", preview_root / gate, preview_visible)
        expect(page.locator(".run-subline .status-word")).to_have_text("running")
    with page.expect_response(
        lambda response: urlsplit(response.url).path == f"/api/runs/{PREVIEW}/artifacts"
    ):
        request("/fixture/duplicate-preview", post=True)
    expect(gallery.locator("figure.preview-card")).to_have_count(3)
    request("/fixture/disconnect", post=True)
    expect(page.get_by_text("Reconnecting to training…")).to_be_visible()
    expect(page.get_by_text("Reconnecting to training…")).to_have_count(0)
    gallery.get_by_role("button", name="Open preview-3.png").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    dialog.get_by_label("Compare same sample").select_option("images/preview-1.png")
    expect(dialog.get_by_role("img")).to_have_count(2)
    expect(dialog.get_by_text(re.compile(r"Step 3 · epoch \d+"))).to_be_visible()
    dialog.get_by_role("button", name="Close").click()
    select(page, HISTORY)
    expect(gallery.locator("figure.preview-card")).to_have_count(0)
    select(page, PREVIEW)
    expect(gallery.locator("figure.preview-card")).to_have_count(3)
    page.context.set_offline(True)
    request("/fixture/disconnect", post=True)
    expect(page.get_by_text("Reconnecting to training…")).to_be_visible()
    until_ready(preview_root, "preview-4")
    (preview_root / "preview-4").touch()
    until_ready(validation_root, "preview-4")
    (validation_root / "preview-4").touch()
    until_ready(validation_root, "validation-4")
    (validation_root / "validation-4").touch()
    deadline = monotonic() + 15
    for run in (PREVIEW, VALIDATION):
        while request(f"/api/runs/{run}")["status"] != "succeeded":
            assert monotonic() < deadline, (
                f"worker {run} did not finish while the browser was offline"
            )
            sleep(0.025)
    page.context.set_offline(False)
    expect(page.locator(".run-subline .status-word")).to_have_text(
        "succeeded", timeout=15000
    )


def test_typed_snapshot(page: Page) -> None:
    committed: dict[str, Any] = {}

    def hold_snapshot(route: Route) -> None:
        snapshot = route.fetch()
        committed.update(request("/fixture/typed", post=True))
        route.fulfill(response=snapshot)

    page.route(
        re.compile(rf"/api/runs/{TYPED}/metrics\?view=recent(?:&|$)"),
        hold_snapshot,
        times=1,
    )
    select(page, TYPED)
    metrics = page.get_by_role("region", name="Training metrics")
    expect(metrics).to_have_attribute("data-event-id", str(committed["id"]))
    expect(page.get_by_test_id("val_loss").locator("b").first).to_have_text("1.6")
    page.locator(".metric-chooser summary").click()
    page.get_by_role("checkbox", name="train_loss epoch mean").check()
    legend = page.locator(".u-legend")
    expect(legend.get_by_text("train_loss · batch", exact=True)).to_be_visible()
    expect(legend.get_by_text("train_loss · epoch mean", exact=True)).to_be_visible()
    page.reload(wait_until="domcontentloaded")
    select(page, TYPED)
    snapshot = request(f"/api/runs/{TYPED}/metrics?view=recent")
    assert [sample["metrics"] for sample in snapshot["metrics"]] == [
        {"train_loss": 1.2},
        {"train_loss": 1.45},
        {"val_loss": 1.6, "val_accuracy": 0.55},
    ]
    request("/fixture/empty-validation", post=True)
    expect(
        page.get_by_text("Validation completed without scalar metrics")
    ).to_be_visible()
    gallery = page.get_by_role("region", name="Preview images")
    expect(gallery.get_by_text("Step unknown · epoch unknown")).to_be_visible()
    expect(gallery.get_by_text("Image unavailable")).to_be_visible()
    request("/fixture/repair-image", post=True)
    gallery.get_by_role("button", name="Retry image").click()
    expect(gallery.get_by_role("img", name="old.png")).to_be_visible()
    with page.expect_response(
        lambda response: urlsplit(response.url).path == f"/api/runs/{TYPED}/artifacts"
    ):
        page.get_by_role("button", name="Refresh", exact=True).click()
    gallery.get_by_role("button", name="Open old.png").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_role("img", name="old.png")).to_be_visible()
    expect(dialog.get_by_label("Compare same sample")).to_have_count(0)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    dialog.get_by_role("button", name="Copy path").click()
    assert page.evaluate("navigator.clipboard.readText()").endswith("/old.png")
    dialog.get_by_role("button", name="Close").click()


def test_history(page: Page) -> None:
    select(page, HISTORY)
    bounds = page.get_by_test_id("metric-range")
    expect(bounds).to_have_text("Steps 18002–20001")
    page.get_by_role("button", name="Full run").click()
    expect(bounds).to_have_text("Steps 1–20001")
    loss = page.get_by_test_id("val_loss")
    expect(loss.locator("b").last).to_have_text("0.4")
    page.get_by_label("From step").fill("19000")
    page.get_by_label("To step").fill("19010")
    page.get_by_role("button", name="Apply", exact=True).click()
    expect(bounds).to_have_text("Steps 19000–19010")
    expect(loss.locator("b").last).to_have_text("0.4")
    page.get_by_role("button", name="Recent", exact=True).click()
    expect(bounds).to_have_text("Steps 18002–20001")
    chart = page.locator(".run-metrics .u-over")
    box = chart.bounding_box()
    assert box is not None
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.22, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.68, y, steps=8)
    page.mouse.up()
    axes = page.locator(".run-metrics .u-axis").first
    zoom = axes.inner_text()
    assert "20,000" not in zoom, zoom
    first = request("/fixture/advance?count=1", post=True)
    expect(bounds).to_have_text("Steps 18003–20002", timeout=3000)
    expect(page.get_by_role("region", name="Training metrics")).to_have_attribute(
        "data-event-id", str(first["id"])
    )
    expect(axes).to_have_text(zoom)
    for trial in range(1, 4):
        page.context.set_offline(True)
        request("/fixture/disconnect", post=True)
        expect(page.get_by_text("Reconnecting to training…")).to_be_visible(
            timeout=5000
        )
        last = request("/fixture/advance?count=1100", post=True)
        start = monotonic()
        page.context.set_offline(False)
        expect(bounds).to_have_text(
            f"Steps {last['step'] - 1999}–{last['step']}", timeout=5000
        )
        expect(loss.locator("b").last).to_have_text("0.33", timeout=5000)
        elapsed = monotonic() - start
        print(
            f"C3 reconnect {trial} id={last['id']} end={last['step']} elapsed={elapsed:.3f}s",
            flush=True,
        )
        assert elapsed <= 5
    page.reload(wait_until="domcontentloaded")
    select(page, HISTORY)
    expect(bounds).to_have_text(f"Steps {last['step'] - 1999}–{last['step']}")
    expect(loss.locator("b").last).to_have_text("0.33")


def test_composer_and_compare(page: Page) -> None:
    trigger = page.get_by_role("button", name="New run", exact=True).first
    trigger.click()
    dialog = page.get_by_role("dialog", name="New training run")
    expect(dialog).to_be_visible()
    dialog.get_by_label("Template").press("Escape")
    expect(dialog).to_be_visible()
    dialog.get_by_label("Run name").press("Escape")
    expect(dialog).to_have_count(0)
    expect(trigger).to_be_focused()
    page.keyboard.press("ControlOrMeta+k")
    palette = page.get_by_role("dialog", name="Command palette")
    search = palette.get_by_role("searchbox")
    expect(search).to_be_focused()
    search.fill("Compare")
    search.press("Enter")
    expect(palette).to_have_count(0)
    picker = page.get_by_role("region", name="Experiment comparison")
    picker.get_by_role("button", name="Clear").click()
    filter_runs = picker.get_by_role("textbox", name="Filter runs")
    filter_runs.focus()
    filter_runs.press("ControlOrMeta+k")
    expect(palette).to_have_count(0)
    page.keyboard.press("Tab")
    expect(picker.get_by_label("Filter status")).to_be_focused()
    for index in range(3):
        page.keyboard.press("Tab")
        check = picker.locator(".cw-list").get_by_role("checkbox").nth(index)
        expect(check).to_be_focused()
        page.keyboard.press("Space")
        expect(check).to_be_checked()
    page.keyboard.press("Enter")
    expect(picker.get_by_role("region", name="Comparison charts")).to_be_focused()
    print("Compare keyboard: palette, input guard, three runs, chart focus", flush=True)
    page.get_by_role("button", name="Select visible").click()
    chart = page.locator(".cw-chart").filter(
        has=page.get_by_label("train_loss comparison chart")
    )
    expect(chart.locator(".u-legend")).to_have_count(0)
    legend = chart.locator(".cw-legend")
    history = legend.get_by_role("button", name=re.compile(HISTORY))
    expect(history).to_have_attribute("aria-pressed", "true")
    history.click()
    expect(history).to_have_attribute("aria-pressed", "false")
    history.click()
    chart.locator(".u-over").hover()
    expect(history).to_contain_text("EMA")
    page.get_by_role("navigation").get_by_role(
        "button", name=re.compile("Overview")
    ).click()


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("XDL_VIS_CHROMIUM")
        )
        page = browser.new_page(
            viewport={"width": 1440, "height": 1080}, locale="en-US"
        )
        page.on("pageerror", lambda error: print(f"browser error: {error}", flush=True))
        page.goto(URL, wait_until="domcontentloaded")
        test_live(page)
        test_composer_and_compare(page)
        test_typed_snapshot(page)
        test_history(page)
        test_worker_log_history(page)
        test_failure_digest(page)
        browser.close()


if __name__ == "__main__":
    main()
