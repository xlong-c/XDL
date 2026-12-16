"""浏览器验收训练回调. 无参数时作为缺少 Timer 的隔离语义检查器."""

from __future__ import annotations

import json
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

DRAFT_KEY = "xdl.dashboard.workflow.v2"
COMPONENTS_API = "/api/workflows/components"
WORKFLOWS_API = "/api/workflows"
TIMER = "registry:Timer"
LR_MONITOR = "registry:LearningRateMonitor"


def _port_center(port: Locator) -> tuple[float, float]:
    x, y, hit = port.evaluate(
        """port => {
            const box = port.getBoundingClientRect();
            const x = box.left + box.width / 2;
            const y = box.top + box.height / 2;
            return [x, y, document.elementFromPoint(x, y) === port];
        }"""
    )
    assert hit, f"端口 {port} 在 ({x}, {y}) 无法点击"
    return x, y


def _open_editor(page: Page) -> None:
    page.get_by_role("button", name="Workflow editor", exact=True).click()


def _select_callback(page: Page, name: str) -> None:
    page.locator(".workflow-node strong").get_by_text(name, exact=True).click()


def _load_snapshot(page: Page, name: str) -> None:
    page.get_by_role("button", name="流程设置", exact=True).click()
    page.locator(".workflow-history button").filter(has_text=name).click()


def _callback_payload(
    snapshot: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    nodes = {
        node["target"]: node for node in snapshot["nodes"] if node["kind"] == "callback"
    }
    node_ids = {node["id"] for node in nodes.values()}
    edges = {
        edge["id"]: edge for edge in snapshot["edges"] if edge["to"]["node"] in node_ids
    }
    return nodes, edges


def _add_callbacks(page: Page, url: str) -> dict[str, Any]:
    from playwright.sync_api import expect

    cpu_fixture = (
        Path(__file__).resolve().parents[2]
        / "templates/workflows/synthetic-cpu-demo.json"
    )
    snapshot = json.loads(cpu_fixture.read_text(encoding="utf-8"))
    # Keep the Trainer and the two new library slots within the same viewport.
    next(node for node in snapshot["nodes"] if node["id"] == "trainer")["position"] = {
        "x": 520,
        "y": 390,
    }
    assert page.goto(url).ok
    page.evaluate(
        "([key, draft]) => localStorage.setItem(key, JSON.stringify(draft))",
        [DRAFT_KEY, snapshot],
    )
    with page.expect_response(f"**{COMPONENTS_API}", timeout=30_000) as metadata:
        _open_editor(page)
    assert metadata.value.ok, metadata.value.status
    callback_info = [
        item
        for item in metadata.value.json()["components"]
        if item["kind"] == "callback"
    ]
    assert {item["target"] for item in callback_info if item["available"]} == {
        TIMER,
        LR_MONITOR,
    }

    library = page.locator(".workflow-library-item").filter(has_text="训练回调")
    page.get_by_role("button", name="训练步", exact=True).click()
    expect(library).to_have_count(0)
    page.get_by_role("button", name="装配图", exact=True).click()
    expect(library.locator("..")).to_contain_text("运行")
    library.click()
    selector = page.get_by_label("组件 target")
    expect(selector).to_have_value(TIMER)
    page.get_by_text("Python 构造参数", exact=True).click()
    expect(page.locator(".workflow-component-signature")).to_contain_text("默认 true")
    expect(page.get_by_text("该节点是终端节点")).to_be_visible()
    expect(page.get_by_text("必需, 未连接", exact=True)).to_be_visible()
    verbose = page.get_by_label("详细日志")
    expect(verbose).to_have_attribute("aria-pressed", "false")
    verbose.click()
    page.get_by_role("button", name="节点库", exact=True).click()
    library.click()
    selector.select_option(LR_MONITOR)
    interval = page.get_by_label("记录间隔")
    expect(interval).to_have_value("epoch")
    interval.select_option("step")
    page.get_by_role("button", name="收起详情", exact=True).click()

    source = page.locator('.workflow-port-out[data-node="trainer"][data-port="run"]')
    targets = page.locator('.workflow-port-in[data-node^="callback"][data-port="run"]')
    expect(targets).to_have_count(2)
    expect(page.locator('.workflow-port-out[data-node^="callback"]')).to_have_count(0)
    for target in targets.all():
        start, end = _port_center(source), _port_center(target)
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(*end, steps=8)
        page.mouse.up()
        expect(target.locator("..")).to_have_class(re.compile(r"\bconnected\b"))
    page.wait_for_function(
        """key => JSON.parse(localStorage.getItem(key)).edges.filter(
            edge => edge.to.node.startsWith('callback')).length === 2""",
        arg=DRAFT_KEY,
    )
    draft = page.evaluate("key => JSON.parse(localStorage.getItem(key))", DRAFT_KEY)
    nodes, edges = _callback_payload(draft)
    assert nodes[TIMER]["params"] == {"verbose": True}
    assert nodes[LR_MONITOR]["params"] == {"logging_interval": "step", "verbose": False}
    assert all(
        set(node) == {"id", "kind", "target", "params", "position", "metadata"}
        for node in nodes.values()
    )
    assert {edge["to"]["node"] for edge in edges.values()} == {
        node["id"] for node in nodes.values()
    }
    assert all(
        edge["from"] == {"node": "trainer", "port": "run"}
        and edge["to"]["port"] == "run"
        for edge in edges.values()
    )
    return draft


def _verify_degraded_save(page: Page, url: str, draft: dict[str, Any]) -> None:
    from playwright.sync_api import expect

    page.route(f"**{COMPONENTS_API}", lambda route: route.fulfill(status=503, json={}))
    page.reload()
    _open_editor(page)
    connected = page.locator('.workflow-port-row.connected [data-node^="callback"]')
    expect(connected).to_have_count(2)
    _select_callback(page, "LearningRateMonitor")
    expect(page.get_by_text("组件信息暂不可用", exact=False)).to_be_visible()
    expect(page.get_by_label("记录间隔")).to_have_value("step")
    _select_callback(page, "Timer")
    expect(page.get_by_label("详细日志")).to_have_attribute("aria-pressed", "true")

    # The API still performs semantic validation when the metadata fetch fails.
    invalid = deepcopy(draft)
    nodes, edges = _callback_payload(invalid)
    timer_id = nodes[TIMER]["id"]
    missing_edge = next(
        edge for edge in edges.values() if edge["to"]["node"] == timer_id
    )
    invalid["edges"].remove(missing_edge)
    preflight = page.request.post(
        url + WORKFLOWS_API + "/validate", data={"snapshot": invalid}
    )
    assert preflight.ok and preflight.json()["valid"] is False, preflight.text()
    rejected = page.request.post(url + WORKFLOWS_API, data=invalid)
    assert rejected.status == 400, rejected.text()
    for response in (preflight, rejected):
        assert any(
            issue["code"] == "missing_port" and issue["node_id"] == timer_id
            for issue in response.json()["issues"]
        ), response.text()

    saved = page.request.post(url + WORKFLOWS_API, data=draft)
    assert saved.status == 201, saved.text()
    record = saved.json()
    assert record["version"] == 1
    assert _callback_payload(record["snapshot"]) == _callback_payload(draft)
    page.get_by_role("button", name="清空", exact=True).click()
    expect(connected).to_have_count(0)
    page.reload()
    _open_editor(page)
    with page.expect_response(f"**{WORKFLOWS_API}/{record['id']}") as loaded:
        _load_snapshot(page, draft["name"])
    assert loaded.value.ok
    assert _callback_payload(loaded.value.json()["snapshot"]) == _callback_payload(
        draft
    )
    expect(connected).to_have_count(2)
    _select_callback(page, "LearningRateMonitor")
    expect(page.get_by_label("记录间隔")).to_have_value("step")
    _select_callback(page, "Timer")
    expect(page.get_by_label("详细日志")).to_have_attribute("aria-pressed", "true")
    page.unroute(f"**{COMPONENTS_API}")


def _verify_missing_timer(page: Page, url: str, draft: dict[str, Any]) -> None:
    from playwright.sync_api import expect

    nodes, _ = _callback_payload(draft)
    timer_id = nodes[TIMER]["id"]
    assert page.goto(url).ok
    with page.expect_response(f"**{COMPONENTS_API}", timeout=30_000) as metadata:
        _open_editor(page)
    assert metadata.value.ok
    _load_snapshot(page, draft["name"])
    _select_callback(page, "Timer")
    selector = page.get_by_label("组件 target")
    missing = selector.locator(f"option[value='{TIMER}']")
    expect(selector).to_have_value(TIMER)
    expect(page.get_by_text("当前 Python 环境无法加载此组件.")).to_be_visible()
    connected = page.locator('.workflow-port-row.connected [data-node^="callback"]')
    expect(connected).to_have_count(2)
    with page.expect_response(
        f"**{WORKFLOWS_API}/validate", timeout=30_000
    ) as preflight:
        page.get_by_role("button", name="校验并排队", exact=True).click()
    report = preflight.value.json()
    assert report["valid"] is False and any(
        issue["code"] == "unknown_target"
        and issue["node_id"] == timer_id
        and TIMER in issue["message"]
        for issue in report["issues"]
    ), report
    # Remove the other LR monitor before switching the unavailable Timer target.
    page.get_by_role("button", name="删除LearningRateMonitor", exact=True).click()
    _select_callback(page, "Timer")
    selector.select_option(LR_MONITOR)
    expect(selector).to_have_value(LR_MONITOR)
    expect(missing).to_be_disabled()
    expect(connected).to_have_count(1)
    expect(page.locator(".workflow-preflight")).to_have_class(
        re.compile(r"\b(ok|warn)\b")
    )
    page.wait_for_function(
        """([key, id, target]) => {
            const nodes = JSON.parse(localStorage.getItem(key)).nodes.filter(node => node.kind === 'callback');
            return nodes.length === 1 && nodes[0].id === id && nodes[0].target === target;
        }""",
        arg=[DRAFT_KEY, timer_id, LR_MONITOR],
    )
    repaired = page.evaluate("key => JSON.parse(localStorage.getItem(key))", DRAFT_KEY)
    preflight = page.request.post(
        url + WORKFLOWS_API + "/validate", data={"snapshot": repaired}
    )
    assert preflight.ok and preflight.json()["valid"], preflight.text()

    page.get_by_role("button", name="节点库", exact=True).click()
    page.locator(".workflow-library-item").filter(has_text="训练回调").click()
    expect(selector).to_have_value(LR_MONITOR)
    expect(missing).to_be_disabled()
    expect(missing).to_contain_text("不可用")


def browser_check(url: str, missing_url: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("XDL_VIS_CHROMIUM"), args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1800, "height": 1150})
        page.set_default_timeout(8000)
        draft = _add_callbacks(page, url)
        _verify_degraded_save(page, url, draft)
        _verify_missing_timer(page, missing_url, draft)
        print(
            "训练回调节点库, 签名, 双回调连线, 快照回读, 503 降级及不可用组件修复通过"
        )
        browser.close()


def main() -> int:
    if len(sys.argv) > 1:
        browser_check(sys.argv[1], sys.argv[2])
        return 0
    from dashboard.worker.workflow_cli import main as run_checker
    from xdl.utils.registry import CALLBACK_REGISTRY

    CALLBACK_REGISTRY.list_available()  # 完成内置注册后, 仅从当前测试子进程移除 Timer.
    CALLBACK_REGISTRY._registry.pop("Timer")
    return run_checker()


if __name__ == "__main__":
    raise SystemExit(main())
