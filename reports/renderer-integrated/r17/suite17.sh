#!/bin/zsh
set -euo pipefail
r=$PWD/../../neoblender-renderer/integrated/r17
test -e "$r/qa/ready"
dest=$PWD/.integrate/neoblender-renderer
target=$(cd ../../neoblender-renderer && pwd -P)
test ! -e "$dest" && test ! -L "$dest"
ln -s "$target" "$dest"
trap 'if [[ -L "$dest" && "$(readlink "$dest")" == "$target" ]]; then unlink "$dest";fi' EXIT
/bin/zsh "$r/submit.sh" "${1:-tests}" "${2:-checks}"
