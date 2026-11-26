# Overview 重设计稿 · 单机多卡场景

日期: 2026-11-26. 状态: 已选型 C 并落地 (含 GPU 中长期历史与 1~8 卡自适应), 见 docs/plans/2026-11-26-overview-console-redesign.md 与 dashboard-feature-review.md 第 15 节. 本目录保留为设计过程档案.

针对单机多卡 (示例数据: 4 x RTX 4090, torchrun DDP, resnet50-imagenet) 的 Overview 面板三个方向. 现有 Overview 把 GPU 遥测压成一条小横条, 多卡场景下利用率/显存/温度/功耗的均衡性才是第一关注点, 三个方案都把 per-GPU 遥测提升为一等公民.

## 方案

| 文件 | 方向 | 主题 | 特征 |
| --- | --- | --- | --- |
| design-a-cockpit.html | GPU 机舱 | 石墨夜间 | 4 张 GPU 卡置顶 (大号利用率 + LED 分段表 + 显存条 + 温度/功耗 + 60s sparkline), host 收敛为细条, 图表/队列/日志在下. Rajdhani + IBM Plex. |
| design-b-journal.html | 训练志 | 暖纸日间 | 编辑排版: 衬线大标题 + 五格数字账栏, 图表带 Fig. 1 图注, GPU 遥测是 Table 1 台账表格 (行内条 + sparkline), 右栏队列/事实/checkpoint. Fraunces + IBM Plex. |
| design-c-console.html | 控制台 | 石墨夜间 | nvitop 式全等宽单屏: 反向视频状态条, 左列 GPU 块字符表 (█/░) + host + 队列, 中列 recent 窗口 loss + 吞吐 sparkline, 右列 record/checkpoint/进程, 底部 tail -f 日志. IBM Plex Mono. |

## 数据面

- 已有字段 (后端 nvidia_provider 已上报): per-GPU index/utilization/memory_used_mib/memory_total_mib/temperature_c/power_w; cpu/memory/disk/processes.
- 需新增或推导: GPU 与 rank/进程映射 (nvidia-smi compute apps), 吞吐 img/s 与 step 时长 (worker 指标或 step 时间戳推导), ETA (进度推导), launcher/batch/precision 等 run facts (来自 run 配置).
- 三稿共用现有主题 token 族 (夜间 #14171c 系 + 橙 #f08a4b / 青 #4fc3c7, 日间暖纸 + #bd4e1e / #087477), 选定后任一方案都可做双主题.

## 查看

浏览器直接打开 HTML (字体在 fonts/, 已本地化), 或看渲染图 A-cockpit-dark.png / B-journal-light.png / C-console-dark.png (1600px 宽, 2x).