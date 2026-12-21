"""浏览器验收组件选择器和目录降级."""

import os
import sys

from playwright.sync_api import Page, expect, sync_playwright


def open_editor(page: Page) -> None:
    page.get_by_role("button", name="打开命令面板").click()
    search = page.get_by_role("dialog", name="命令面板").get_by_role("searchbox")
    search.fill("Workflow editor")
    search.press("Enter")


def main(url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("XDL_VIS_CHROMIUM"), args=["--no-sandbox"]
        )
        page = browser.new_page(
            viewport={"width": 1600, "height": 1000}, locale="zh-CN"
        )
        page.set_default_timeout(8000)
        assert page.goto(url).ok
        page.get_by_role("button", name="关闭项目对话框").click()
        open_editor(page)
        page.locator(".workflow-node").filter(has_text="VGG").first.click()
        selector = page.get_by_label("组件 target")
        expect(selector.locator("option[value='registry:resnet18']")).to_contain_text(
            "注册组件"
        )
        selector.select_option("registry:resnet18")
        page.get_by_text("Python 构造参数", exact=True).click(timeout=20000)
        signature = page.locator(".workflow-component-signature")
        expect(signature).to_contain_text("num_classes: int")
        expect(signature).to_contain_text("默认 1000")
        missing = selector.locator("option[value='registry:NotInstalled']")
        expect(missing).to_be_disabled()
        expect(missing).to_contain_text("不可用")
        expect(page.get_by_text("输出端口", exact=True)).to_be_visible()
        expect(
            page.locator(".workflow-port-status").filter(has_text="module")
        ).to_be_visible()
        page.reload()
        page.route(
            "**/api/workflows/components",
            lambda route: route.fulfill(status=503, body="{}"),
        )
        open_editor(page)
        page.locator(".workflow-node").filter(has_text="ResNet").first.click()
        expect(selector).to_have_value("registry:resnet18")
        expect(page.get_by_text("组件信息暂不可用", exact=False)).to_be_visible()
        expect(page.get_by_text("输出端口", exact=True)).to_be_visible()
        print("组件切换、构造签名、输出端口、503 降级与草稿恢复通过")
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1])
