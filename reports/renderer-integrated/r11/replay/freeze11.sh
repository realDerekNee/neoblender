set -eu
o=../../neoblender-renderer/integrated/r11
[[ "$(git rev-parse HEAD)" == "$(cat $o/revision.txt)" ]]
git diff --exit-code HEAD -- crates
shasum -a256 -c $o/executables.sha256
cp -cf target/intbin11/* target/intbin/
sed -i '' 's@target/intbin11/@target/intbin/@' $o/executables.sha256
shasum -a256 -c $o/executables.sha256
strings target/intbin/production |grep -q 'oidn-full-joint-metal'
date >$o/ready
