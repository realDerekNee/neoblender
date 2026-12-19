#!/bin/bash
# Run this script from the root of an isolated renderer-core worktree.
set -euo pipefail
rev=$(git rev-parse --verify "${1:-HEAD}^{commit}")
audit=$(git rev-parse --verify "44e679e53ec85a1d907f5fd3e2ce08570ee2adff^{commit}")
root=$(pwd -P)
tool="$root/.audit/tools-r2"
target_dir="$root/../../neoblender-renderer/core/physics-r2/${rev:0:12}"
if test -e "$target_dir"; then
    echo "Output already exists. Use accept.py --score and boundary.py --score." >&2
    exit 2
fi
mkdir -p "$tool"
git archive "$audit" bench/physics | tar -x -C "$tool"
# The audit defaults to another Mac's lock. Replace just the launcher,
# never the score, sampling configurations, or compiled snapshot.
cat >"$tool/bench/physics/lock.sh" <<'LAUNCHER'
#!/bin/sh
set -eu
exec "$AUDIT_CORE_PY" "$AUDIT_CORE_ROOT/bench/core/audit_lease.py" "$@"
LAUNCHER
while read -r name; do
    case "$name" in NB_*|HB_*) unset "$name";; esac
done < <(compgen -e)
export AUDIT_CORE_PY="$root/.core-env/bin/python" AUDIT_CORE_ROOT="$root"
export NB_BENCH_LOCK="$(cd "$root/../.." && pwd -P)/.gpu-bench.lock"
set -- "${2:-}"
if test -n "$1"; then
    set -- --cycles-from "$1"
else
    set --
fi
code=0
"$AUDIT_CORE_PY" -u "$tool/bench/physics/accept.py" --repo "$root" --ref "$rev" --profile both --dark --out "$target_dir" "$@" || code=$?
test -s "$target_dir/manifest.json" || exit 2
if ! test -s "$target_dir/probe-0-${rev:0:12}/summary.csv"; then
    echo "Audit incomplete"
    exit 2
fi
"$AUDIT_CORE_PY" -u "$tool/bench/physics/boundary.py" --out "$target_dir"
exit "$code"
