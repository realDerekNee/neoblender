set -eu
o=../../neoblender-renderer/integrated/r12
base=$(cat "$o/revision.txt")
test "$(git branch --show-current)" = "explore/renderer-integrated"
{
  date
  while read -r name freeze count;do
    next=$(git rev-parse "refs/remotes/origin/$name")
    git merge-base --is-ancestor "$freeze" "$base"
    git merge-base --is-ancestor "$freeze" "$next"
    echo "$name $freeze $next $(git rev-list --count "$base..$next")"
  done < "$o/refs.txt"
} > "$o/pending-refs.txt"
awk 'NR>1 {print $3}' "$o/pending-refs.txt" |git rev-list --topo-order --reverse --stdin "^$base" > "$o/pending.txt"
wc -l "$o/pending.txt"
awk 'NR>1 {print $1,substr($3,1,8),$4}' "$o/pending-refs.txt"
