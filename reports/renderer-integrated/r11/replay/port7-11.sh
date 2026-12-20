#!/bin/zsh
set -eu
o=../../neoblender-renderer/integrated/r11
z=$o/post-r7
ref=f778c8fd385ad6d684da1f477bdaa2dfe244ed91
stem=$(cat "$o/revision.txt")
test "$(git branch --show-current)" = explore/renderer-integrated
test -z "$(git status --porcelain --untracked-files=normal)"
test "$(git rev-parse "$stem")" = 170b2ebe337b48c05d9b789ff595c792f31b221b
test "$(git rev-list --count "$stem..$ref")" = 4
test "$(git rev-parse "$ref~4")" = "$stem"
test "$(git log --format='%h' --reverse "$stem..$ref" |paste -sd ' ' -)" = 'ab765a8b 8ebdc688 a10f5717 f778c8fd'
git merge-base --is-ancestor 6e36967 HEAD
test "$(git log --format='%B' "$stem..$ref" |grep -c '^Co-authored-by: Agent.Space <noreply@agent.space>$')" = 4
git rev-parse HEAD >"$z/before.txt"
git -c commit.gpgsign=false cherry-pick "$stem..$ref"
git log --reverse -4 --format='%H %s' > "$z/landed.txt"
git rev-parse HEAD > "$z/revision.txt"
git diff --exit-code "$ref" HEAD -- crates neoblender_bridge bench/production
git status --short --branch
