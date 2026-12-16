# Training Inspector Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 从项目脚本查看训练逻辑, 配置一次运行并查看实际指标.

**Architecture:** 项目文件经 Go 校验后发给 Python AST 分析器. 用户确认后保存入口快照, 由现有队列与独立 worker 调用原脚本和 Trainer, 沿用 DashboardCallback.

**Tech Stack:** Python ast, OmegaConf, Go, Preact, Chromium.

---

### Task 1. 分析

1. 在 dashboard/worker/test_script_inspector.py 定义三个入口, 参数使用, 动态表达式和无副作用测试.
2. 在 dashboard/worker/script_inspector.py 实现语法树提取与类型校验, 经 workflow_cli.py 公开.
3. 运行 python -m pytest dashboard/worker/test_script_inspector.py, 检查来源行与覆盖值.

### Task 2. 运行

1. 在 dashboard/backend/internal/api/scripts.go 加入项目作用域和摘要校验. 在 internal/queue/scripts.go 写快照并复用队列.
2. 在 dashboard/worker/train_worker.py 接入脚本, 保持 control, summary 和指标事件.
3. 在 dashboard/backend 运行 go test -p 1 ./..., 验证边界及原运行兼容性.

### Task 3. 界面和验收

1. 在 dashboard/frontend/src/script_inspector.tsx 展示步骤与来源, 接入 project_workbench.tsx 和 main.tsx.
2. 在 dashboard/frontend 运行 pnpm run test 和 pnpm run build, 使用临时服务和 GRPO 验证 CPU 训练及历史记录.
3. 记录可信执行边界, 配置覆盖和动态限制, 检查标点与变更.
