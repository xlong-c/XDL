# XDL Dashboard 项目与实验工作台实施计划 / Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 让用户打开已有训练项目, 选定代码和产物两个目录, 在脚本, 配置与图之间工作, 能从一次运行追溯到当时的实验定义和权重.

**Architecture:** 保留一套全局调度器和资源监控. 项目持有实验, 每次运行绑定不可变快照和独立产物路径. 可编辑图以 Workflow IR 为准, 现有 Python 源文件保留原文, 只通过明确的导入和差异确认同步.

**Tech Stack:** Go, SQLite, Preact, TypeScript, Python AST, OmegaConf, XDL Trainer, Vitest, pytest, Playwright Chromium.

---

**评审稿 | 2026-12-13 | 功能待实施**　[打开交互样稿](2026-12-13-dashboard-project-workbench.html) · [验收用例](#cases) · [视觉验收](#visual) · [执行与交付](#release)

## 1. 最终演示要走通的两条路径

1. **已有脚本**. 打开项目 A, 单独指定产物盘. 选中 `scripts/train.py`, 分析脚本, 点一个节点定位源行. 在图上把 Adam 的 lr 从 0.01 改成 0.001, 核对差异, 另存新实验并运行. 原脚本字节不变. 切换到 B 时 A 继续训练. 切回 A 后能从实验记录找到本次配置, 曲线和 checkpoint.
2. **从图出发**. 在项目 B 创建实验, 导入 CPU 图, 切换 YAML 修改 batch_size, 回图确认生效. 导出可运行的 Python 包, 关闭对 Dashboard 的访问后从另一工作目录运行. 对照平台结果核对训练步数和参数. 导入双层图时保留训练步和指标分支, 展示 YAML 不可用的原因.

两条路径均要求普通用户无须改服务配置来切换已授权的项目. 任意 Python 的无损往返不在承诺内. 完整识别, 部分识别和无法识别必须分别给出可执行的下一步.

## 2. 基线与设计决定

现状以工作树为准. [配置解析](../../../dashboard/backend/internal/config/config.go#L78-L120) 把前端, 目录文件, 数据库和默认输出都定位到 `project_root`. [队列](../../../dashboard/backend/internal/queue/manager.go#L417-L488) 将运行写到全局 `OutputRoot/run_id`. [编辑器](../../../dashboard/frontend/src/workflow_editor.tsx#L125-L168) 使用一个浏览器草稿键. [编译器](../../../dashboard/worker/workflow_compiler.py#L75-L158) 已支持标准配置和 DAG 两条路径. 后续沿用 [现行 IR 契约](../../md/architecture/dashboard-workflow-ir.md) 和 [worker 构建入口](../../../dashboard/worker/train_worker.py#L166-L218).

| 决策 | 采用方案与代价 | 可观察的结果 |
|---|---|---|
| D1 项目上下文 | 保留 `project_root` 为安装根. 引入稳定 `project_id`, 每个请求显式携带作用域. 增加索引和查询条件 | 两个浏览器页可同时打开不同项目, 更换项目无需重启. GPU 互斥跨项目有效 |
| D2 两个根目录 | 项目目录保存小文件与实验笔记. 产物目录保存运行证据和大文件. 本机绑定与可移植项目描述分开 | 更换硬盘只影响后续运行. 旧运行仍能定位原路径. 共享数据根独立可选 |
| D3 快照与复现 | 每次排队冻结实验修订, 目录, 环境标识, 代码和图摘要. 增加少量快照空间 | 训练期间修改脚本, 节点或项目设置不改变历史. 恢复使用父运行的快照 |
| D4 转换保真 | JSON 保留结构与布局. YAML 只对可表达的受支持子集比较生效语义. Python 用静态分析和差异预览 | 不执行导入脚本. 不能表达的分支保留源码范围并阻止不完整的图直接运行 |
| D5 交互状态 | 草稿, 已保存实验, 已排队快照和实际运行分开标记. 代码视图显示来源及修订 | 编辑中不会出现虚构运行进度. 切回历史只读快照后要先复制才能改动 |

### 2.1 文件与归属

```text
<安装根>/dashboard/                  服务, 前端, worker, 共享组件目录
<服务数据>/dashboard.sqlite          项目绑定, 实验索引, 运行索引, 事件, 调度及恢复租约

<项目根 A>/                         例 /mnt/d/Projects/Cells
  xdl.project.yaml                  version, project_id, name, 相对路径, 环境别名
  scripts/train.py                  用户源文件, 默认只读
  models/  components/  configs/     项目代码与公共配置
  workflows/                        可复用工作流
  experiments/<experiment_id>/
    experiment.yaml                 标题, 目的, 修订, 来源, 已关联 run_id
    workflow.json                   当前已保存图, 外层 version=1, node_graph_version=2
    notes.md                        实验观察与结论
    exports/<revision>/             train.py, workflow.json, 环境说明, 标准图另带 config.yaml
  .xdl/                             本机编辑状态, 不加入 Git

<产物根 A>/                         例 /mnt/f/XDL-Outputs/Cells
  <experiment_id>/<run_id>/
    manifest.json  control.json     保留现有运行协议
    workflow.json                   本次不可变的 canonical JSON
    config.yaml                     仅标准图由编译器生成
    snapshot/                       实验修订, 来源文件副本, 文件摘要和环境版本
    logs/  checkpoints/  previews/   沿用现有 worker 布局
    metrics/  weights/  reports/    有对应生产者才显示. 结束后输出可重建索引的摘要
```

- **项目创建**. 服务端从允许的根目录中列出文件夹, 支持手填 WSL 绝对路径, 面包屑, 新建子目录, 最近使用, 剩余空间和写入检查. Windows 盘显示对应 `/mnt/<盘符>` 实际挂载点. 只显示后端可访问的根. 数据集只引用, 不复制.
- **打开已有项目**. 存在描述文件就按 ID 打开. 普通代码目录先预览将新增的文件, 确认后才初始化. 路径已绑定时定位已有项目. 相同 ID 的异地拷贝需选择重新绑定或创建新 ID. 不覆盖已有同名文件.
- **写入语义**. 两个根独立选择. 新项目禁止相同, 互相嵌套, 与其他项目已占用的根重叠. 服务端在预检和实际写入时都校验真实归属及可写性. 加载旧数据时保留原有嵌套例外. 新运行按 ID 建目录, 名称可更改. 目录与数据库提交失败须能重试, 只清理本次创建的临时内容.
- **持久化**. SQLite 保存本机目录和环境绑定, 切换时不改全局配置. 保存实验使用 `expected_revision` 检查冲突. 排队请求带修订和幂等键, 返回 `project_id`, `experiment_id`, `run_id`, `snapshot_hash`, `output_dir`. 可从结束摘要重建历史索引, 重建不产生可执行队列任务. 缺失的事件或文件明确标记.

### 2.2 转换契约

| 输入或动作 | 成功标准 | 降级与保护 |
|---|---|---|
| JSON 导入和导出 | v1 按目录显式转 v2, v2 保留两层节点, edges, 布局, mode, fields, metadata 与 settings | 未知类型, 版本, 未准入实现或字段返回详细路径. 已打开的草稿保持不变 |
| 标准 YAML | 使用 OmegaConf 与 XDL schema 解析. 支持 dataset, transforms, loader, model, loss, optimizer, scheduler, trainer, metrics, callback, checkpoint 和 seed 的已映射字段 | 导入预览列出不支持的键与无法解析的插值. 不能证明等价时禁止应用. DAG 页解释原因并提供 JSON / Python 导出 |
| 已有 XDL 脚本 | 先识别常量路径 `setup_from_yaml(...)` 和配套 Trainer 入口. 再支持目录内构造器, 别名, 字面量和可追踪变量引用 | Python 仅 `ast.parse`, 不 import 用户模块, 不触发顶层代码. 路径动态或文件缺失时给源行和选择配置入口 |
| 普通 PyTorch | 识别已映射构造器及参数依赖. 已识别节点可查看源行. 未解析控制流展示为可定位的只读源码块 | 提供编辑接口和绑定已注册可信组件的路径. 所有影响训练的未解析块处理并重新校验前禁用运行和可执行导出 |
| 生成 Python | 默认包包含相对自身文件定位的入口, 环境清单和 IR. 标准图走 `setup_from_yaml`, DAG 走 `WorkflowExecutor.build_setup`, 共用 Trainer. 展开式导出按支持表列出组件和训练逻辑 | 展开式不支持的图提示选择标准包. 导出目录冲突时给出新版本, 不覆盖. 要求安装清单内的 XDL 和项目依赖, 无需 Dashboard 服务或数据库 |
| 修改代码 | 区分原脚本和生成副本. 修改生成副本后重新分析, 逐项显示字段, 旧值, 新值和源行. 应用后使原导出标记过期 | 分析基于源文件 SHA-256 和工作流 revision. 外部修改导致冲突时可重新分析或另存, 取消后两侧不变 |

## 3. 实施顺序与提交范围

下表以仓库根为起点. `+` 表示建议新建的文件. 每个编号按以下步骤独立验证. 先把对应验收行写成失败测试, 确认失败原因, 完成最小实现, 重跑定向测试并审阅差异. 每项独立提交时只暂存该项改动. 现有未提交改动保留. 每期交付附带命令输出, 截图和反例证据.

| 任务 | 实施动作与文件 | 测试文件与放行条件 |
|---|---|---|
| M1.1 项目注册 | 在 `dashboard/backend/internal/store/schema.sql`, `store.go`, `+store/projects.go` 增加 projects, experiments, 运行与工作流归属及唯一索引. 备份并幂等迁移历史数据到默认项目 | `+dashboard/backend/internal/store/projects_test.go` 跑 P01, P04. 不搬旧文件 |
| M1.2 目录 | 在 `dashboard/backend/internal/config/config.go`, `+internal/api/directories.go`, `+internal/api/projects.go`, `internal/api/server.go` 处理根列表, 枚举, 创建, 预检与注册. 分离服务根和用户根 | `+dashboard/backend/internal/api/projects_test.go` 跑 P02-P06 |
| M1.3 选择器 | 在 `dashboard/frontend/src/main.tsx`, `api.ts`, `+project_picker.tsx`, `+directory_dialog.tsx`, `styles.css` 完成创建, 打开, 最近项目, 设置和切换. 空态引导首个项目 | `+dashboard/frontend/src/project_picker.test.ts`, `+dashboard/worker/test_fixtures/project_browser.py` 跑 P02-P07, V01-V02 |
| M2.1 实验和文件 | 在 `+dashboard/backend/internal/api/experiments.go`, `+project_files.go`, `dashboard/frontend/src/+project_tree.tsx`, `+experiments.tsx` 实现限域文件树, 新建, 笔记, 另存和复制实验. 提供保存且不运行 | `+dashboard/backend/internal/api/experiments_test.go` 跑 E01-E03 |
| M2.2 隔离 | 修改 `dashboard/frontend/src/workflow_editor.tsx`, `workflow/serialization.ts`, `main.tsx`, `compare_workspace.tsx`, `dashboard/backend/internal/api/workflows.go`, `run_stream.go`, `store/store.go`. 使用项目和实验键隔离草稿, 列表, SSE, 缓存与对比 | `+dashboard/frontend/src/workflow/project_scope.test.ts`, `+dashboard/backend/internal/api/project_scope_test.go` 跑 P07, E02-E05 |
| M2.3 排队 | 修改 `dashboard/backend/internal/queue/manager.go`, `checkpoints.go`, `internal/runner/runner.go`, `dashboard/worker/train_worker.py`. 两种提交路径都传入冻结的项目环境和输出目录. 延续全局资源互斥 | `+dashboard/backend/internal/queue/project_test.go`, `dashboard/backend/internal/api/workflow_e2e_test.go` 跑 R01-R05 |
| M3.1 JSON 与 YAML | 在 `dashboard/worker/+workflow_import.py`, `workflow_compiler.py`, `workflow_cli.py`, `dashboard/frontend/src/workflow/serialization.ts` 增加严格转换与生效参数比较. 复用现有 catalog 与 validator | `+dashboard/worker/test_workflow_import.py`, `dashboard/frontend/src/workflow/serialization.test.ts` 跑 C01-C05 |
| M3.2 Python 导出 | 在 `dashboard/worker/+workflow_export.py`, `dashboard/backend/internal/api/+workflow_conversion.go`, `dashboard/frontend/src/+workflow_views.tsx` 实现导出预览和可运行包. 先完成标准包, 后按支持表交付展开式 | `+dashboard/worker/test_workflow_export.py` 跑 C06-C08, R01-R02 |
| M4.1 脚本导入 | 在 `dashboard/worker/+script_analysis.py`, `workflow_cli.py` 实现 AST 子集与节点到源位置映射. 在 `dashboard/frontend/src/+conversion_review.tsx` 展示覆盖范围, 跳转, 自定义接口和差异确认 | `+dashboard/worker/test_script_analysis.py`, `+dashboard/frontend/src/workflow/conversion.test.ts` 跑 C09-C14, V04 |
| M5.1 历史与复现 | 在 `dashboard/backend/internal/store/+project_index.go`, `internal/api/+project_artifacts.go`, `dashboard/frontend/src/+experiment_history.tsx`, `compare_workspace.tsx` 增加版本差异, 复跑, 产物重扫和显式跨项目只读检索 | `+dashboard/backend/internal/api/project_e2e_test.go` 跑 R03-R08, V05 |
| M5.2 回归与文档 | 在 `dashboard/backend/internal/api/+project_browser_test.go` 接入隔离测试服务器, 调用 `dashboard/worker/test_fixtures/project_browser.py`. 实现落地后更新 `docs/md/architecture/dashboard-workflow-ir.md`, `dashboard/README.md` 和 `docs/md/usage/+dashboard-project-acceptance.md` | V01-V07, 全部 P/E/C/R 用例. 按第 6 节归档 |

**发布顺序**. 第一批交付 M1-M2 的独立项目, 双目录和真实运行. 第二批交付 M3 的双向配置和图转脚本. 第三批交付 M4-M5 的脚本分析与历史复现. 未实现的转换入口不显示可用状态. 任一批失败可撤回新入口, 使用迁移前备份在副本上验证回退. 不删除已生成的运行目录.

<a id="cases"></a>
## 4. 可复验的测试用例

### 4.1 固定环境与输入

使用 `t.TempDir()` 或 `tmp_path` 创建 `T`, 测试服务使用独立 SQLite, 临时端口和 CPU. 允许根仅含 `T/code`, `T/out` 和只读数据根 `T/data`. 创建 A = `T/code/细胞 A` + `T/out/A`, B = `T/code/B` + `T/out/B`. 两个项目都创建名为 `Baseline` 的实验. 不接触真实实验目录或生产数据库. 禁写与磁盘满采用确定性故障注入, 避免 root 权限或真实磁盘容量影响结果.

| 编号 | 已有输入与修改 | 可核对的结果 |
|---|---|---|
| S | [标准 CPU 图](../../../dashboard/templates/workflows/synthetic-cpu-demo.json), 原始 6 节点, 6 边, 64 个样本, batch=16, epoch=1, seed=42, workers=0, Adam lr=0.01 | 标准图 4 个训练微步. batch 改为 8 后为 8 步. 检查点由队列的 save_last 开启 |
| D | [原子双层图](../../../dashboard/templates/workflows/atomic-nodes-cpu-demo.json), 12 个装配节点, 14 条装配边, 7 个训练步节点. 按 [真实 E2E](../../../dashboard/backend/internal/api/workflow_e2e_test.go#L95-L110) 在副本中将 `ds.num_samples=168`, `trainer.batch_size=8`, `trainer.max_epochs=4`, `ckpt.save_top_k=4` | 训练集 126 个样本, 每轮 16 微步, 共 64 微步, 4 轮. `train/accuracy` 在 [0,1]. 第 1 轮 checkpoint 可从 step 16 续训. 原文件默认值不同 |
| Y | 用下方命令从 S 生成 YAML. 另用 [CIFAR 固定配置](../../../config/vgg_cifar10_dashboard_demo.yaml) 校验 transforms 和 scheduler | `optimization.optimizer.params.lr` 生效值为 0.01, `train_dataloader.dataset` 保留对训练集的引用. CIFAR 对照 [现有比较项](../../../dashboard/worker/test_workflow_compiler.py#L96-L146) |

**现有编译器基线**. 在仓库根用安装了 XDL 的 Python 执行. 运行后打印临时目录供后续导入案例使用. 这里只生成输入并检查 lowering, 不启动训练.

```bash
python - <<'PY'
import json
import tempfile
from pathlib import Path
from dashboard.worker.workflow_compiler import CompileOptions, compile_workflow

root = Path(tempfile.mkdtemp(prefix="xdl-plan-"))
fixtures = Path("dashboard/templates/workflows")
s = json.loads((fixtures / "synthetic-cpu-demo.json").read_text())
d = json.loads((fixtures / "atomic-nodes-cpu-demo.json").read_text())
for node in d["nodes"]:
    for key, value in {"ds": {"num_samples": 168}, "trainer": {"batch_size": 8, "max_epochs": 4}, "ckpt": {"save_top_k": 4}}.get(node["id"], {}).items():
        node["fields"][key]["value"] = value
y = compile_workflow(s, CompileOptions(output_path=str(root / "config.yaml")))
assert y.ok and y.config["optimization"]["optimizer"]["params"]["lr"] == 0.01, y.issues
assert y.config["train_dataset"]["params"]["num_samples"] // y.config["trainer"]["batch_size"] == 4
r = compile_workflow(d)
assert r.ok and not r.config_path and r.runtime_manifest["profile"] == "dag-runtime", r.issues
(root / "dag.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
print("BASELINE OK", root)
PY
```

脚本输入 X 放在 Y 同目录. 输入 P 独立保存. X 的常量相对路径按脚本所在目录解析. 两份输入只交给分析器. 运行验收使用生成包.

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config.yaml")
trainer = Trainer.from_setup(setup)
trainer.fit(setup.create_model(), setup.train_loader, setup.val_loader)
```

```python
from torch.optim import Adam as Opt
from pathlib import Path

Path("must-not-exist").touch()
model = build_teacher() if use_teacher else build_student()
opt = Opt(model.parameters(), lr=0.001)
```

### 4.2 项目与目录

| ID | 输入与动作 | 通过条件与证据 |
|---|---|---|
| P01 | 准备旧版库含 1 张图, 1 个已完成 run 和 1 个排队 run. 迁移两次 | 仅 1 个默认项目. 原 ID, 状态, 哈希和绝对路径逐项一致, 无重复排队. 比较前后 SQL 导出 |
| P02 | 空库创建 A. 在浏览器里选择带中文和空格的项目根, 手输产物根, 新建子目录, 刷新 | 两栏同时显示最终路径和各自检查结果. 实际文件按 2.1 写入. 最近列表只有一个 A. 项目描述不含本机绝对路径 |
| P03 | 分别选相同根, 项目下的产物子目录, 指向同目录的链接, 已被 A 使用的产物根和未授权路径 | 每种在对应字段显示原因, 禁止创建. 直接提交同样请求也被拒, 数据库和既有目录清单不变 |
| P04 | 打开含用户脚本的目录. 先取消初始化, 再确认, 再用别名路径重复打开 | 取消时无新增文件. 确认后脚本 SHA-256 不变. 重开返回同一项目 ID. 拷贝描述到另一目录时提示 ID 冲突 |
| P05 | 模拟输出盘掉线, 目录只读, 可用空间不足及预检后写入失败. 重试 | 显示出错的根和恢复动作. 失败时无可调度 run, 无残留半成品. 恢复后一次重试仅一条记录 |
| P06 | 已完成 A1, 将 A 的产物根改为 `T/out/A2`, 新跑 A2. 在 WSL 挂载盘另做一次选择 | A1 的产物和续训入口仍可定位. A2 仅写新根. 未挂载的 Windows 盘不显示为可用. 无挂载盘时记录环境限制 |
| P07 | 打开两个标签页分别选 A 和 B. 将 A 列表响应延迟 2 秒, 第一页快速切 A → B → A | 标签页互不抢占. 延迟响应不改变当前项目. GPU 监控连续. 对照请求项目 ID, 页面标题和列表 |

### 4.3 实验与工作区

| ID | 输入与动作 | 通过条件与证据 |
|---|---|---|
| E01 | 新建 Baseline, 写实验目的与笔记, 单击保存. 重启测试服务并打开 | 文件树和实验列表各一项, 笔记一致. 数据库运行数仍为 0. 保存修订可单独读取 |
| E02 | A 与 B 的同名实验分别未保存地改 lr 为 0.001 和 0.02, 切换并刷新 | 以项目, 实验, 文档键恢复各自草稿. 旧单键草稿只提示一次导入默认项目. 历史快照不变 |
| E03 | 从 A 的 revision 1 同时打开两页. 第一页保存 revision 2, 第二页继续提交 revision 1 | 第二页收到 409 和差异提示, 可另存为独立实验. 原 revision 2 和笔记不变. 复制不继承运行归属 |
| E04 | 在 B 请求 A 的工作流, run 明细, SSE, 指标, 下载, 续训并打开默认对比 | 所有项目限定接口均无 A 内容, 直接请求返回 404. 旧无作用域接口只读写默认项目. 切换后旧订阅关闭 |
| E05 | 在 A 文件树依次打开 Python, YAML, JSON, 超长路径和权重文件 | 前三者进入正确视图. 长路径可查看全文. 权重只显示元数据, 不作为文本读入. 切换文件不丢未保存修改 |

### 4.4 脚本, YAML 和图的往返

| ID | 输入与动作 | 通过条件与证据 |
|---|---|---|
| C01 | S 导入转 v2, 移动模型到 (125, 248), 导出 JSON 再导入 | 6 节点 6 边, `model.module` 同时供给 optimizer 和 trainer. 坐标, ID 和设置一致. 无混合 legacy 节点字段 |
| C02 | D 导出再导入. 分别将训练步 type 改为未知值, version 改为 99, 删除实现 target | 正例两层拓扑和 MetricCall 绑定一致. 反例逐一定位 `step_graph` 节点及字段. 原草稿不被替换 |
| C03 | Y 导入后把图上 lr 改成 0.001. 切 YAML 把 batch_size 改成 8, 预览差异后应用 | 与原配置按生效值比较仅这两项不同. 图, 导出文件和真实训练均为 0.001 与 8. S 完成 8 步 |
| C04 | CIFAR 配置转图再编译. 再输入错误缩进, 未知键, 未解析插值, 不合法 lr | 正例核对 transform 顺序, 两个 loader 的有效参数与 scheduler. 反例有行号或字段路径, 无静默删除, 不产生 run |
| C05 | D 点击 YAML 和展开式导出 | 明示训练步无法用标准 YAML 表达并保留图. Python 包和 JSON 仍可用, 不生成丢失训练步的 YAML |
| C06 | S 导出标准 Python 包. 复制到带空格的新目录, 从另一个 cwd 用已配置环境运行入口 | 不依赖 Dashboard 地址, 数据库或原项目路径. 退出码 0, epoch=1, step=4, 产出非空检查点. 留存 stdout 和运行摘要 |
| C07 | D 导出后在 CPU 运行, 对照 R02 | 4 轮 64 步, 有 `train/accuracy`, 训练步分支仍参与计算. 参数和指标键一致. 不以浮点结果逐字相同为通过条件 |
| C08 | S 导出展开式, 检查组件构造与优化顺序. 同一目录再次导出并取消 | 展开代码能定位 dataset, loader, MLP, Adam, loss 和训练步. 运行完成 4 步且参数更新. 取消后原文件摘要逐项不变 |
| C09 | 导入 X. 点击图中的 trainer 再跳转至代码. 移走 Y 后重试 | 正例定位第 4-6 行及 Y 中的配置来源. 缺失时提示选择配置. 分析不启动训练, 不改 X |
| C10 | 导入 P, 在脚本目录和临时 cwd 检查 `must-not-exist` | 标出第 4 行副作用, 第 5 行动态分支, 第 6 行解析到 Adam 及 lr. 两处均无标记文件. 未解析依赖使运行按钮不可用 |
| C11 | 将 P 改为语法错误 `model = (` 后分析. 再导入只有 `print(1)` 的文件 | 前者定位行列, 后者显示未识别训练组件并提供保留独立脚本. 两者都不生成空白可运行图 |
| C12 | 从生成副本改 lr, 先取消差异, 再应用. 预览后在外部改源文件再提交 | 取消不改 IR. 应用只产生目标字段变更. 外部修改触发冲突, 核对两份源文件摘要, 无自动覆盖 |
| C13 | 将动态模型块映射到目录中已注册且接口匹配的组件. 另测错误端口和未注册目标 | 仅合规绑定可重新校验. 其他未解析块仍然阻止执行. 错误可回到具体源码行, 无任意代码执行入口 |
| C14 | 用 `torch.optim.Adam(model.parameters(), lr=0.001)` 和别名形式各分析一次, 再将 lr 改为 `read_lr()` | 两个常量形式得到同一组件和依赖引用. 动态表达式保留原文并要求确认输入, 不用默认值代替 |

### 4.5 训练与恢复

| ID | 输入与动作 | 通过条件与证据 |
|---|---|---|
| R01 | A 通过浏览器保存 S 并双击运行, 排队后改草稿 lr | 同幂等键只生成一个 run. 事件依次 queued → validating → running → succeeded, `worker_exit` 成功. 最终 1 轮 4 步, 快照哈希与落盘字节相符, 原 lr=0.01 |
| R02 | B 提交 D. 等待真实 worker 退出, 从 API 取指标与产物 | 4 轮, 64 步, `config.max_epochs=4`, 末步覆盖 64, 有合法 accuracy, 非空 checkpoint. 对照数据库和磁盘. 禁止在 DAG 分支跳过元数据断言 |
| R03 | A 正在跑 D 时切到 B 排队 S. 测试限制单并发. 另以模拟 GPU 0 验证同卡互斥 | A 持续运行, B 等待 A 释放再启动. 两项目的 logs, 快照, 权重互不混写. 收集调度事件时间线 |
| R04 | D 从 epoch 1 续训, 再尝试末轮及跨项目续训 | 子运行关联父 ID, 首步 16, 终步 64. 末轮与跨项目请求被拒, 无新增排队项 |
| R05 | 分别运行模板任务和工作流任务. 在一个活跃 run 期间重启隔离服务, 随后注入 worker 失败 | 两类输出均遵守项目根. 已托管任务不重复启动. 失败展示真实阶段, 错误与可定位节点, 无成功徽标 |
| R06 | 复制实验仅改 lr, 对比两次运行后从旧修订复跑 | 差异仅含 lr 及各次运行元数据, 图能定位 Adam. 新 run_id 唯一, 复用旧快照摘要与已冻结参数 |
| R07 | 将结束后的两个项目根和产物复制到全新临时库, 删除一份测试副本权重, 重扫两次 | 已结束运行各恢复一次, 缺失权重标明不可用, 摘要可查. 不创建活动任务, 不推断遗失日志 |
| R08 | 默认在 A 搜索同名权重, 再显式选择 A+B 跨项目检索 | 默认只有 A, 选中两项目后每行明确归属, 可按指标排序和只读打开. 不允许将 B 权重当作 A 的续训父记录 |

**已知回归点**. [workflowMaxEpochs](../../../dashboard/backend/internal/queue/manager.go#L354-L370) 只读取旧节点的 `kind/params`. 当前 E2E 仅对 schema-v1 断言 `config.max_epochs`. R02 先验证该问题, 由 Python 预检返回生效训练摘要, 保存到工作流记录供排队读取. Go 不复制 atomic 语义表. 元数据未就绪时显示待确认, 不显示 0 轮.

<a id="visual"></a>
## 5. 视觉验收

[交互样稿](2026-12-13-dashboard-project-workbench.html) 使用本地演示数据. 可切项目, 看双目录, 选节点, 看 Python / YAML, 切换主题, 查看导入问题和实验结果. 样稿只用于对齐布局和交互, 真实功能须独立验收.

| ID | 屏幕与动作 | 目标画面与可测标准 |
|---|---|---|
| V01 | 首次打开和项目切换 | 顶栏持续显示当前项目与实验, 最近项目带选中标记和可区分路径. 空态提供新建和打开. 切换中显示目标项目, 禁止对旧数据发起操作 |
| V02 | 新建项目与浏览目录 | 桌面居中对话框约 600px 宽. 两个路径上下排列, 名称, 用途, 浏览按钮和各自的错误同屏可见. 预检中按钮禁用. 错误出现后输入值保留, 首个错误获得焦点 |
| V03 | 工作流画布 | 顶栏下方为文件树, 点阵画布和属性栏. 选中节点用强调边框, 右栏同步显示同一组件. 标题, 状态, target, 端口分行. target 底与首端口行顶间距至少 10 CSS px, 相邻端口行中心距至少 22px. 连接端点距圆心不超过 2px. 长文本省略后可聚焦查看全文 |
| V04 | Python, YAML, 转换检查 | 三个视图共享同一实验标题与修订. 源行有行号和选中高亮. 差异同时显示旧值与新值, 部分识别显示数量, 位置, 原因和下一步. 运行禁用原因可由键盘读到 |
| V05 | 实验与运行详情 | 实验笔记与实际运行分区. 列表按 run 展示状态, 步数, 指标, 产物入口. 选中运行后只显示该次曲线与可用产物. 无数据时用文字提示, 不画假曲线或补零 |
| V06 | 小屏, 缩放与长名称 | 1440x900 左 232px, 右 288px, 中间画布自适应. 1280x800 可收起侧栏. 768x1024 侧栏改抽屉. 390x844 保留项目和视图切换, 单面板, 操作可展开. 允许画布或代码区内部滚动, `scrollWidth <= clientWidth + 1` 对页面成立 |
| V07 | 主题, 键盘与异常 | 深浅两套主题. 正文建议 14px, 辅助文字 12px, 等宽参数不小于 11px. 用 4/8/12/16/24px 间距. 正文对比度至少 4.5:1, 控件边界和焦点指示至少 3:1. 状态有文字. Tab 顺序合理, Esc 关闭弹层并恢复焦点, 触屏主操作至少 44px. 加载, 空, 失败和重试四态可区分 |

**截图协议**. 固定 Chromium 版本, 字体和数据, 等待 `document.fonts.ready`, 关闭过渡, 遮蔽动态时间. 四种尺寸 x 两种主题 x 五个主场景 V01-V05 共 40 张. 另在 1280 宽以 125% 和 150% 缩放复测 V03, 覆盖 `torchvision.transforms:ToTensor`, `torchvision.datasets:FakeData`, 多端口 Trainer, 80 字符 target 和 32 字中文项目名. 量测布局需折算画布缩放. 对遮挡, 文本重叠, 丢焦点, 错项目或错连线零容忍. 首次人工核准基准图, 后续同环境差异超过 0.5% 时逐张复核, 不自动更新基准.

<a id="release"></a>
## 6. 执行与交付

仓库根执行. 下方前五条可用于现有回归, 最后两条要求新增测试已落地. 确认输出出现指定子用例且未跳过. 正常回归无法替代 CPU 实跑.

```bash
python -m pytest tests/workflow dashboard/worker tests/config
pnpm --dir dashboard/frontend run test && pnpm --dir dashboard/frontend run build
(cd dashboard/backend && go test ./... -count=1)
export XDL_DASHBOARD_E2E_PYTHON="$(python -c 'import sys; print(sys.executable)')"
(cd dashboard/backend && go test ./internal/api -run 'TestWorkflowTrainingE2E/atomic-nodes-cpu-demo' -count=1 -v)
(cd dashboard/backend && go test ./internal/api -run '^TestProjectE2E$' -count=1 -v)
(cd dashboard/backend && XDL_DASHBOARD_VISUALIZATION_BROWSER=1 go test ./internal/api -run '^TestProjectBrowser$' -count=1 -v)
```

**验收记录模板**

| 用例 ID | 提交与环境 | 实际输入与操作 | 实测结果 | 证据路径 | 结论与负责人 |
|---|---|---|---|---|---|
| R02 | 待填 | D 的四项覆盖 | 待测 epoch, step, max_epochs, accuracy, 文件大小 | 事件, 运行 JSON, 哈希清单, 产物目录 | 未执行 |
| V03 | 待填 | 深色 1280, 150% | 待测最小间距与端点偏移 | 截图, DOM 边界, 控制台 | 未执行 |

每个 ID 独立记录 `通过 / 失败 / 未执行 / 环境受限`. 每批仅在该批所有必测用例通过, 无未解释的控制台错误, 无项目串写, 无源文件改写, 无未解决的数据丢失时发布. 实机挂载盘未验证时单列兼容性限制. 保留一次失败和随后复跑的两份证据. 真正实施结构变更后刷新 xdl 知识图谱. 本次交付仅为计划, 设计样稿和基线检查.
