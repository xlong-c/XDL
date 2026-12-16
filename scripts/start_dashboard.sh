#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"

config=dashboard/config.json
binary=dashboard/bin/xdl-dashboard

if [[ ! -f "$config" ]]; then
    printf '缺少 Dashboard 配置。请先在仓库根目录运行:\n  cp dashboard/config.example.json dashboard/config.json\n' >&2
    exit 1
fi

if [[ ! -x "$binary" ]]; then
    printf '缺少 Dashboard 后端。请先在仓库根目录运行:\n  (cd dashboard/backend && go build -o ../bin/xdl-dashboard ./cmd/xdl-dashboard)\n' >&2
    exit 1
fi

if [[ ! -f dashboard/frontend/dist/index.html ]]; then
    printf '缺少 Dashboard 前端。请先在仓库根目录运行:\n  (cd dashboard/frontend && pnpm install && pnpm run build)\n' >&2
    exit 1
fi

printf '前台启动 (非托管). 生产环境请用 bash scripts/dashboard.sh start, 该脚本记录实例身份并支持 stop/restart/status.\n' >&2
exec "./$binary" -config "./$config"
