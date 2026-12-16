#!/usr/bin/env bash
# 托管 Dashboard 主服务: start/stop/restart/status.
# 只管理 Go HTTP/队列主进程; 已启动的训练 run 由各自 supervisor 持有, stop 不影响训练.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"

config="${XDL_DASHBOARD_CONFIG:-dashboard/config.json}"
binary="${XDL_DASHBOARD_BINARY:-dashboard/bin/xdl-dashboard}"
readiness_timeout="${XDL_DASHBOARD_READY_TIMEOUT:-30}"

usage() {
    printf 'usage: %s {start|stop|restart|status}\n' "$0" >&2
    exit 2
}

# 绝对路径用于测试构建产物; 相对路径按仓库根解析.
bin_run() {
    if [[ "$binary" == /* ]]; then
        "$binary" "$@"
    else
        "./$binary" "$@"
    fi
}

build_output() {
    if [[ "$binary" == /* ]]; then
        printf '%s' "$binary.new"
    else
        printf '%s.new' "$repo_root/$binary"
    fi
}

# 路径由二进制自己按配置基准解析, 脚本不重复实现路径规则.
path_field() {
    bin_run paths -config "$config" | awk -F '\t' -v key="$1" '$1 == key { print $2 }'
}

log_path() {
    path_field log_path
}

check_config() {
    if [[ ! -f "$config" ]]; then
        printf 'missing dashboard config: %s\n  cp dashboard/config.example.json dashboard/config.json\n' "$config" >&2
        exit 1
    fi
}

check_binary() {
    if [[ ! -x "$binary" ]]; then
        printf 'missing dashboard backend: %s\n  (cd dashboard/backend && go build -o ../bin/xdl-dashboard ./cmd/xdl-dashboard)\n' "$binary" >&2
        exit 1
    fi
}

is_running() {
    bin_run status -config "$config" 2>/dev/null | grep -q '^dashboard running:'
}

# 就绪必须以 /api/health 的 ready 为准: 缺前端产物时 /health 不存在,
# 而前端回退页面还可能对任意路径返回 200.
wait_ready() {
    local host port deadline listen_addr health
    listen_addr="$(path_field listen_addr)"
    host="${listen_addr%:*}"
    port="${listen_addr##*:}"
    health="http://${host}:${port}/api/health"
    deadline=$((SECONDS + readiness_timeout))
    while ((SECONDS < deadline)); do
        if ! is_running; then
            printf 'dashboard exited during startup; see %s\n' "$(log_path)" >&2
            return 1
        fi
        if curl -fsS --max-time 1 "$health" 2>/dev/null | grep -q '"ready"[[:space:]]*:[[:space:]]*true'; then
            return 0
        fi
        sleep 0.2
    done
    printf 'dashboard not ready within %ss (%s); see %s\n' "$readiness_timeout" "$health" "$(log_path)" >&2
    return 1
}

start() {
    check_config
    check_binary
    if is_running; then
        printf 'dashboard already running; not starting a second instance\n'
        return 0
    fi
    local log
    log="$(log_path)"
    mkdir -p "$(dirname "$log")"
    nohup "$binary" -config "$config" >>"$log" 2>&1 &
    if ! wait_ready; then
        return 1
    fi
    printf 'dashboard started; log %s\n' "$log"
}

stop() {
    check_config
    check_binary
    if ! is_running; then
        # 实例文件存在但身份不可信时不发信号, 交给 Go 侧报错.
        if bin_run status -config "$config" | grep -q 'stale instance file'; then
            bin_run stop -config "$config"
            return 1
        fi
        printf 'dashboard already stopped\n'
        return 0
    fi
    bin_run stop -config "$config"
}

restart() {
    check_config
    check_binary
    local staged absolute_binary
    if [[ "$binary" == /* ]]; then
        absolute_binary="$binary"
    else
        absolute_binary="$repo_root/$binary"
    fi
    staged="$absolute_binary.new"
    mkdir -p "$(dirname "$absolute_binary")"
    # 先构建到同一文件系统的临时路径, 构建失败保留旧服务继续运行.
    if ! (cd dashboard/backend && go build -o "$staged" ./cmd/xdl-dashboard); then
        printf 'build failed; the running dashboard was left untouched\n' >&2
        return 1
    fi
    chmod +x "$staged"
    mv -f "$staged" "$absolute_binary"
    printf 'binary replaced: %s (%s)\n' "$absolute_binary" "$(date -r "$absolute_binary" '+%Y-%m-%dT%H:%M:%S%z')"
    stop
    start
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    restart) restart ;;
    status)
        check_config
        check_binary
        bin_run status -config "$config"
        ;;
    *) usage ;;
esac