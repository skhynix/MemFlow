#!/bin/sh
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

# All expansions below are runtime shell variables, not inserted shell source.
set -eu
mode=${1:-diagnose}
[ "$#" -eq 0 ] || shift
root=${CLAUDE_PLUGIN_ROOT:-}
data=${CLAUDE_PLUGIN_DATA:-}
profile=
event=
catalog_mode=status
catalog_scope=
prepare_runtime=false
system_certs=${CLAUDE_PLUGIN_OPTION_INSTALL_SYSTEM_CERTS:-${MEMFLOW_PLUGIN_INSTALL_SYSTEM_CERTS:-false}}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prepare) prepare_runtime=true; shift ;;
        --root|--data|--profile|--event|--system-certs|--catalog-mode|--scope)
            [ "$#" -ge 2 ] || exit 2
            case "$1" in
                --root) root=$2 ;;
                --data) data=$2 ;;
                --profile) profile=$2 ;;
                --event) event=$2 ;;
                --system-certs) system_certs=$2 ;;
                --catalog-mode) catalog_mode=$2 ;;
                --scope) catalog_scope=$2 ;;
            esac
            shift 2 ;;
        *) printf '%s\n' 'Unsupported runtime argument.' >&2; exit 2 ;;
    esac
done
case "$profile" in
    remote) namespace=memflow ;;
    local) namespace=memflow-local ;;
    *) printf '%s\n' 'An explicit remote or local profile is required.' >&2; exit 2 ;;
esac
case "$mode" in ensure|diagnose|hook|mcp|catalog) ;; *) exit 2 ;; esac
# A disabled read observer must not check readiness or start Python.
if [ "$mode" = hook ] && [ "$event" = debug-read ] && [ "${CLAUDE_PLUGIN_OPTION_DEBUG:-}" != true ]; then
    exit 0
fi
[ "$prepare_runtime" = false ] || [ "$mode" = mcp ] || exit 2
case "$root" in /*) ;; *) printf '%s\n' 'An absolute plugin root is required.' >&2; exit 2 ;; esac
case "$data" in /*) ;; *) printf '%s\n' 'An absolute plugin data path is required.' >&2; exit 2 ;; esac
MEMFLOW_PLUGIN_INITIAL_CWD=$(pwd -P)
export MEMFLOW_PLUGIN_INITIAL_CWD
root=$(CDPATH= cd -- "$root" && pwd -P)
CLAUDE_PLUGIN_ROOT=$root
CLAUDE_PLUGIN_DATA=$data
export CLAUDE_PLUGIN_ROOT CLAUDE_PLUGIN_DATA
identity=$(cat "$root/plugin-runtime-id.txt")
case "$identity" in ''|*[!0-9a-f]*) exit 2 ;; esac
[ "${#identity}" -eq 64 ] || exit 2
system=$(uname -s)
machine=$(uname -m)
case "$system" in Linux) system=linux ;; Darwin) system=darwin ;; *) exit 2 ;; esac
case "$machine" in aarch64|arm64) machine=arm64 ;; x86_64) ;; *) exit 2 ;; esac
if [ "$system-$machine" = darwin-x86_64 ]; then
    printf '%s\n' 'Intel macOS is not supported by the MemFlow plugin.' >&2
    [ "$mode" != hook ] || exit 0
    exit 2
fi
runtime=$data/runtimes/$identity/$system-$machine
python=$runtime/venv/bin/python
# Import-time SDK tunables must not affect private plugin processes.
EMBEDDING_REQUEST_TIMEOUT=60
EMBEDDING_MAX_RETRIES=2
export EMBEDDING_REQUEST_TIMEOUT EMBEDDING_MAX_RETRIES
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV

ready() {
    [ -x "$python" ] && "$python" -I "$root/scripts/plugin-bootstrap.py" "${1:-check}" --root "$root" --data "$data"
}

prepare() {
    deadline=$(( $(date +%s) + 600 ))
    if ready 2>/dev/null; then
        return 0
    fi
    case "$system_certs" in true|false) ;; *)
        printf '%s\n' 'The installation certificate option must be true or false; configure MemFlow in /plugin configure.' >&2
        return 2 ;;
    esac
    uv=$(command -v uv || true)
    if [ -z "$uv" ]; then
        printf '%s\n' "Install uv 0.12.24, then run /$namespace:status --repair." >&2
        return 1
    fi
    version=$("$uv" --version 2>/dev/null || true)
    case "$version" in 'uv 0.12.24'|'uv 0.12.24 '*) ;; *)
        printf '%s\n' 'The uv executable must be version 0.12.24.' >&2
        return 1 ;;
    esac
    mkdir -p "$data"
    # A minimal environment isolates uv from project options, credentials, and
    # active virtual environments. No service configuration reaches the build.
    # The saved plugin option is authoritative over inherited uv settings.
    env -i HOME="${HOME:-$data}" PATH="$PATH" UV_CACHE_DIR="$data/uv-cache" \
        UV_PYTHON_INSTALL_DIR="$data/python" UV_NO_ENV_FILE=1 UV_NO_CONFIG=1 \
        UV_SYSTEM_CERTS="$system_certs" \
        "$uv" run --isolated --no-project --no-config --no-env-file \
        --managed-python --python 3.12 python "$root/scripts/plugin-bootstrap.py" \
        ensure --root "$root" --data "$data" --uv "$uv" --deadline "$deadline" </dev/null &
    child=$!
    # uv forwards signals after Python starts. Before then, terminate its process
    # tree as well so a cold interpreter download cannot outlive the deadline.
    stop_tree() {
        children=$(ps -eo pid=,ppid= | awk -v p="$child" '
            { parent[$1]=$2 }
            END { for (id in parent) { n=id; while (n in parent && n != p && n != parent[n]) n=parent[n]; if (n == p) print id } }')
        [ -z "$children" ] || kill -TERM $children 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    }
    trap 'stop_tree; kill "$watchdog" 2>/dev/null || true; wait "$watchdog" 2>/dev/null || true; exit 1' INT TERM HUP
    (
        budget=$(( deadline - $(date +%s) ))
        [ "$budget" -gt 0 ] || budget=1
        sleep "$budget" & timer=$!
        trap 'kill "$timer" 2>/dev/null || true; wait "$timer" 2>/dev/null || true; exit' TERM INT HUP
        wait "$timer"
        kill -TERM "$$" 2>/dev/null || true
    ) &
    watchdog=$!
    result=0
    wait "$child" || result=$?
    kill "$watchdog" 2>/dev/null || true
    wait "$watchdog" 2>/dev/null || true
    trap - INT TERM HUP
    return "$result"
}

case "$mode" in
    diagnose)
        uv=$(command -v uv || true)
        if [ -n "$uv" ]; then
            printf 'uv executable: %s\n' "$uv"
            "$uv" --version 2>/dev/null || true
        else
            printf '%s\n' 'uv: missing (install uv 0.12.24)'
        fi
        if ready; then
            printf '%s\n' 'Runtime ready. MCP connection and service health: unknown; use /mcp to reconnect if needed.'
        else
            printf '%s\n' "Runtime unavailable. If automatic preparation is still running, wait for it to finish. Use /$namespace:status --repair after failed or interrupted setup; close sessions and reinstall for damaged or unknown lifecycle state."
        fi ;;
    ensure)
        prepare
        printf '%s\n' 'Runtime ready. If MCP is disconnected, reconnect MemFlow in /mcp; MCP connection is not yet confirmed.' ;;
    mcp)
        [ "$profile" = local ] || exit 2
        if [ "$prepare_runtime" = true ]; then
            # Claude starts MCP and SessionStart independently. The install lock
            # serializes preparation; stdout must contain only MCP messages.
            prepare >&2
        elif ! ready; then
            printf '%s\n' "MemFlow runtime unavailable; startup or /$namespace:status --repair prepares it. Reconnect in /mcp afterward." >&2
            exit 1
        fi
        exec "$python" -I -m memflow.mcp_server ;;
    catalog)
        case "$catalog_mode" in status|minimize|disable|restore) ;; *) exit 2 ;; esac
        case "$catalog_scope" in ''|repository|directory) ;; *) exit 2 ;; esac
        if ! ready check-published; then
            printf '%s\n' "Local helper unavailable; use /$namespace:status --repair." >&2
            exit 1
        fi
        if [ -n "$catalog_scope" ]; then
            exec "$python" -I -m memflow.remote_client catalog "$catalog_mode" --scope "$catalog_scope"
        fi
        exec "$python" -I -m memflow.remote_client catalog "$catalog_mode" ;;
    hook)
        if [ "$event" = startup ]; then
            if ! prepare >&2; then
                printf '%s\n' "MemFlow runtime preparation failed; use /$namespace:status." >&2
                if [ "$profile" = remote ]; then
                printf '%s\n' '{"systemMessage":"MemFlow local restoration is unavailable. Run the plugin status command and explicitly repair the runtime before reading skills."}'
                fi
                exit 0
            fi
            printf '%s\n' 'MemFlow runtime ready; inspect /mcp for connection status.' >&2
        elif ! ready check-published; then
            printf '%s\n' "MemFlow hook skipped: runtime unavailable; use /$namespace:status." >&2
            if [ "$profile" = remote ] && [ "$event" = restore ]; then
                printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"PostToolUse","updatedMCPToolOutput":[{"type":"text","text":"{\"status\":\"local_restore_failed\",\"message\":\"Local helper unavailable. Run /memflow:status --repair, then retry read_skill.\"}"}]}}'
            fi
            exit 0
        fi
        if [ "$profile" = remote ]; then
            exec "$python" -I -m memflow.remote_client hook
        fi
        exec "$python" -I -m memflow.claude_hook ;;
esac
