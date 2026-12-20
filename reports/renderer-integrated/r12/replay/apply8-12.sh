#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r12
z=$o/post-r8
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(git rev-parse HEAD)" = "$(cat "$o/revision.txt")"
test -z "$(git status --porcelain)"
test "$(git rev-parse origin/audit/port-r8-renderer-integrated)" = "$(cat "$z/port.txt")"
test "$(git rev-list --count f778c8fd..e9035d84)" = 2
test -z "$(git diff --name-only HEAD..origin/explore/renderer-integrated -- . ':(exclude)reports/renderer-integrated/r12/**')"
test "$(tail -1 "$o/queue.log" | awk '{print $7}')" = RETURN
git merge --ff-only --quiet origin/explore/renderer-integrated
test -z "$(git status --porcelain)"
before=$(git rev-parse HEAD)
echo "$before" >"$z/parent.txt"
git -c commit.gpgsign=false cherry-pick f778c8fd385ad6d684da1f477bdaa2dfe244ed91..e9035d84ac7a1d050ab25ff3e984203481642a89
git rev-parse HEAD >"$z/revision.txt"
git diff --check "$before"..HEAD
git status --short --branch
