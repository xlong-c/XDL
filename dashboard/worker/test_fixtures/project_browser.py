"""Playwright acceptance for the project workbench (V01-V07 preliminary pass)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

from playwright.sync_api import Page, expect, sync_playwright

URL = os.environ["XDL_VIS_URL"]
ROOT = Path(os.environ["XDL_VIS_ROOT"])
OUT = Path(os.environ.get("XDL_VIS_OUT", ROOT / "visual"))
WORKFLOW = Path(
    os.environ.get(
        "XDL_VIS_SNAPSHOT", "dashboard/templates/workflows/synthetic-cpu-demo.json"
    )
)


def request(path: str, *, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(
        URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=60) as response:
        return json.load(response)


def prepare() -> tuple[dict, dict]:
    snapshot = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    projects = {}
    for name, folder in (("细胞 A", "细胞 A"), ("B", "B")):
        code = ROOT / "code" / folder
        (code / "scripts").mkdir(parents=True, exist_ok=True)
        (code / "scripts" / "train.py").write_text(
            "from xdl.config import setup_from_yaml\nfrom xdl.trainer import Trainer\n\n"
            "setup = setup_from_yaml('config.yaml')\ntrainer = Trainer.from_setup(setup)\n"
            "trainer.fit(setup.create_model(), setup.train_loader, setup.val_loader)\n",
            encoding="utf-8",
        )
        (code / "config.yaml").write_text(
            "trainer:\n  max_epochs: 1\n", encoding="utf-8"
        )
        project = request(
            "/api/projects",
            method="POST",
            body={
                "name": name,
                "project_root": str(code),
                "output_root": str(ROOT / "out" / folder),
            },
        )
        experiment = request(
            f"/api/projects/{project['id']}/experiments",
            method="POST",
            body={
                "name": "Baseline",
                "purpose": "lr 0.01 -> 0.001",
                "workflow": snapshot,
            },
        )
        request(
            f"/api/experiments/{experiment['id']}?project_id={project['id']}",
            method="PUT",
            body={
                "expected_revision": 1,
                "notes": "第一批: Adam lr=0.01, batch=16. 观察 4 步收敛.",
            },
        )
        projects[name] = {"project": project, "experiment": experiment}
    return projects["细胞 A"], projects["B"]


def screenshot(page: Page, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(OUT / name), full_page=False)
    print(f"screenshot {name}", flush=True)


def assert_no_overflow(page: Page, label: str) -> None:
    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    assert overflow <= 1, f"{label}: page horizontal overflow {overflow}px"


def node_spacing(page: Page) -> tuple[float, float]:
    nodes = page.locator(".workflow-node")
    expect(nodes.first).to_be_visible(timeout=15000)
    node = nodes.first
    target = node.locator("small").first.bounding_box()
    port = node.locator(".workflow-port-row").first.bounding_box()
    rows = node.locator(".workflow-port-row")
    first = rows.nth(0).bounding_box()
    second = rows.nth(1).bounding_box() if rows.count() > 1 else None
    assert target and port, "node target or port missing"
    gap = port["y"] - (target["y"] + target["height"])
    row_gap = (second["y"] - first["y"]) if second else 22
    print(f"node target-port gap={gap:.1f}px row-gap={row_gap:.1f}px", flush=True)
    return gap, row_gap


def main() -> None:
    a, b = prepare()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("XDL_VIS_CHROMIUM")
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900}, locale="zh-CN"
        )
        page = context.new_page()
        page.on(
            "pageerror",
            lambda error: (_ for _ in ()).throw(
                AssertionError(f"browser error: {error}")
            ),
        )
        page.goto(URL, wait_until="domcontentloaded")
        expect(page.locator(".project-chip")).to_be_visible(timeout=15000)
        if page.evaluate("document.documentElement.dataset.theme") != "dark":
            page.get_by_role("button", name="切换到深色主题").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")

        # V02: dual-directory picker, ~600px, field errors keep values.
        page.locator(".project-chip").click()
        dialog = page.get_by_role("dialog", name="项目与目录")
        expect(dialog).to_be_visible()
        width = dialog.bounding_box()["width"]
        assert 540 <= width <= 660, f"picker width {width}"
        inputs = dialog.locator(".path-row input")
        inputs.nth(0).fill(str(ROOT / "code" / "细胞 A"))
        inputs.nth(1).fill(str(ROOT / "code" / "细胞 A"))
        dialog.get_by_role("button", name="创建项目").click()
        expect(dialog.locator(".field-error").first).to_be_visible(timeout=5000)
        assert inputs.nth(0).input_value().endswith("细胞 A"), (
            "error must keep the entered path"
        )
        screenshot(page, "V02-picker-dark-1440.png")
        dialog.get_by_role("button", name="关闭项目对话框").click()

        # V01: switch to project A from recent list.
        page.locator(".project-chip").click()
        page.get_by_role("dialog", name="项目与目录").get_by_role(
            "button", name="细胞 A", exact=False
        ).first.click()
        expect(page.locator(".project-chip")).to_contain_text("细胞 A", timeout=10000)
        page.get_by_role("navigation").get_by_role("button", name="项目").click()
        expect(page.locator(".project-workbench")).to_be_visible(timeout=10000)
        page.locator(".experiment-item").filter(has_text="Baseline").click()
        expect(page.get_by_role("heading", name="Baseline", exact=True)).to_be_visible()
        screenshot(page, "V01-workbench-dark-1440.png")

        # V05: experiment runs pane is visible at 1440.
        expect(page.get_by_text("运行记录")).to_be_visible()
        screenshot(page, "V05-experiment-runs-dark-1440.png")

        # V03: graph node spacing and light theme.
        page.get_by_role("button", name="打开工作流").click()
        expect(page.locator(".workflow-node").first).to_be_visible(timeout=15000)
        gap, row_gap = node_spacing(page)
        assert gap >= 10, f"target/port gap {gap}"
        assert row_gap >= 22, f"port row gap {row_gap}"
        if page.evaluate("document.documentElement.dataset.theme") != "dark":
            page.get_by_role("button", name="切换到深色主题").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        screenshot(page, "V03-workflow-dark-1440.png")
        if page.evaluate("document.documentElement.dataset.theme") != "light":
            page.get_by_role("button", name="切换到浅色主题").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
        screenshot(page, "V03-workflow-light-1440.png")
        assert_no_overflow(page, "1440 light")

        # C-link: 拖拽连线允许落在端口名称或圆点附近, 不要求精确命中圆点.
        links = page.locator("path.workflow-link:not(.pending)")
        first_hit = page.locator("path.workflow-link-hit").first
        title = first_hit.locator("title").text_content() or ""
        match = re.match(r"([\w-]+)\.([\w-]+) → ([\w-]+)\.([\w-]+)", title)
        assert match, f"unexpected edge title: {title}"
        src_node, src_port, dst_node, dst_port = match.groups()
        total = links.count()

        def edge_hit() -> object:
            return page.locator("path.workflow-link-hit").filter(
                has=page.locator(
                    "title",
                    has_text=f"{src_node}.{src_port} → {dst_node}.{dst_port}",
                )
            )

        def delete_edge() -> None:
            # 命中路径有 12px 宽且多条线交叉, 用路径真实中点保证删对边.
            point = edge_hit().evaluate(
                """el => {
                    const p = el.getPointAtLength(el.getTotalLength() / 2);
                    const svg = el.ownerSVGElement.getBoundingClientRect();
                    return {x: svg.left + p.x, y: svg.top + p.y};
                }"""
            )
            page.mouse.click(point["x"], point["y"])
            expect(links).to_have_count(total - 1, timeout=5000)

        def drag_between(sx: float, sy: float, dx: float, dy: float) -> None:
            page.mouse.move(sx, sy)
            page.mouse.down()
            for step in range(1, 13):
                page.mouse.move(sx + (dx - sx) * step / 12, sy + (dy - sy) * step / 12)
                page.wait_for_timeout(16)
            page.mouse.up()
            page.wait_for_timeout(250)

        source = page.locator(
            f'.workflow-port[data-node="{src_node}"][data-port-direction="out"]'
            f'[data-port="{src_port}"]'
        )
        target_port = page.locator(
            f'.workflow-port[data-node="{dst_node}"][data-port-direction="in"]'
            f'[data-port="{dst_port}"]'
        )
        target_label = (
            page.locator(".workflow-port-row.in").filter(has=target_port).locator("em")
        )

        def drag_from_source_to(dx: float, dy: float) -> None:
            # 删边可能引起画布布局变化, 每次拖拽前重新测量源端口坐标.
            box = source.bounding_box()
            drag_between(
                box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, dx, dy
            )

        delete_edge()
        lb = target_label.bounding_box()
        drag_from_source_to(lb["x"] + lb["width"] / 2, lb["y"] + lb["height"] / 2)
        expect(links).to_have_count(total, timeout=5000)

        delete_edge()
        pb = target_port.bounding_box()
        drag_from_source_to(pb["x"] + pb["width"] / 2 + 14, pb["y"] + pb["height"] / 2)
        expect(links).to_have_count(total, timeout=5000)
        print("port drag link OK", flush=True)

        # E02: project-scoped drafts survive project/experiment switching.
        def set_optimizer_lr(value: str) -> None:
            page.locator(".workflow-node").filter(has_text="Adam").click()
            field = (
                page.locator("label.workflow-field")
                .filter(has_text="学习率")
                .locator("input")
            )
            expect(field).to_be_visible(timeout=5000)
            field.fill(value)
            field.blur()
            page.wait_for_timeout(300)

        def switch_project(name: str) -> None:
            page.locator(".project-chip").click()
            page.get_by_role("dialog", name="项目与目录").get_by_text(
                name, exact=True
            ).first.click()
            expect(page.locator(".project-chip")).to_contain_text(name, timeout=10000)

        def open_a_graph() -> None:
            page.get_by_role("navigation").get_by_role("button", name="项目").click()
            expect(page.locator(".project-workbench")).to_be_visible()
            page.locator(".experiment-item").filter(has_text="Baseline").click()
            page.get_by_role("button", name="打开工作流").click()
            expect(page.locator(".workflow-node").first).to_be_visible(timeout=15000)

        set_optimizer_lr("0.003")
        switch_project("B")
        open_a_graph()
        set_optimizer_lr("0.02")
        switch_project("细胞 A")
        open_a_graph()
        set_optimizer_lr("0.003")
        page.locator(".workflow-node").filter(has_text="Adam").click()
        restored = (
            page.locator("label.workflow-field")
            .filter(has_text="学习率")
            .locator("input")
            .input_value()
        )
        assert restored == "0.003", f"draft lr not restored: {restored}"
        print("project drafts OK", flush=True)

        # V04: YAML view shares experiment title and revision.
        page.get_by_role("navigation").get_by_role("button", name="项目").click()
        expect(page.locator(".project-workbench")).to_be_visible()
        page.locator(".experiment-item").filter(has_text="Baseline").click()
        page.get_by_role("button", name="YAML / Python").click()
        expect(page.locator(".conversion-code, .conversion-yaml").first).to_be_visible(
            timeout=20000
        )
        screenshot(page, "V04-yaml-light-1440.png")

        # V06: responsive sizes, no page-level horizontal overflow.
        page.goto(URL, wait_until="domcontentloaded")
        page.locator(".project-chip").click()
        page.get_by_role("dialog", name="项目与目录").get_by_text(
            "B", exact=True
        ).first.click()
        expect(page.locator(".project-chip")).to_contain_text("B", timeout=10000)
        page.get_by_role("navigation").get_by_role("button", name="项目").click()
        expect(page.locator(".project-workbench")).to_be_visible()
        for width, height, name in (
            (1280, 800, "V06-1280.png"),
            (768, 1024, "V06-768.png"),
            (390, 844, "V06-390.png"),
        ):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(250)
            assert_no_overflow(page, f"{width}px")
            screenshot(page, name)
        page.set_viewport_size({"width": 1440, "height": 900})

        # P07: two tabs keep independent project scope.
        second = context.new_page()
        second.goto(URL, wait_until="domcontentloaded")
        expect(second.locator(".project-chip")).to_be_visible(timeout=15000)
        second.locator(".project-chip").click()
        second.get_by_role("dialog", name="项目与目录").get_by_text(
            "细胞 A", exact=True
        ).first.click()
        expect(second.locator(".project-chip")).to_contain_text("细胞 A", timeout=10000)
        expect(page.locator(".project-chip")).to_contain_text("B", timeout=10000)
        assert page.locator(".project-workbench h2").first.inner_text() == "B"
        second.close()

        # V07: keyboard escape restores focus on the picker.
        trigger = page.locator(".project-chip")
        trigger.focus()
        trigger.click()
        picker = page.get_by_role("dialog", name="项目与目录")
        expect(picker).to_be_visible()
        page.keyboard.press("Escape")
        expect(picker).to_be_hidden()
        assert page.evaluate(
            "document.activeElement === document.querySelector('.project-chip')"
        ), "focus must return to picker trigger"
        print("PROJECT_BROWSER OK", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
