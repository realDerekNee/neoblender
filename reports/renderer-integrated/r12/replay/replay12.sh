set -eu
o=../../neoblender-renderer/integrated/r12
mkdir -p "$o"/replay/film12
for p in .integrate/*12.py .integrate/*12.sh .integrate/check_only9.py .integrate/pre8.py .integrate/film12/*.py;do
  cp "$p" "$o/replay/${p#.integrate/}"
done
cat >"$o/replay/README.txt" <<'EOF'
这些脚本保存测量时的实现。使用工作树中的相对路径，需要已安装的 Blender、Rust 和本地场景。
R7 计时的源码取 revision.txt 所列提交，R8 验证的源码取 post-r8/revision.txt 所列提交。
先将脚本放入工作树 .integrate/，为重放创建新的输出目录和截止时间，保持输入、设备和程序散列不变。
不要覆盖旧轮或在多个会话同时启动客户端。正式作业都经 fifo12.sh 或 fifo8-12.sh 提交一张票，不能直接执行锁内脚本。
合并脚本记录当时的操作，重放评估不需要再次执行合并、提交或推送。
EOF
