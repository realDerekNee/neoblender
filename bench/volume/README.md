# 光束、雾与烟

[本轮画面与数据](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume/round1/REPORT.md) · [暗场光束](beam.nb) · [均匀雾](haze.nb) · [舞台烟](smoke.nb) · [窗格](window.nb) · [瓶内发光板](liquid.nb) · [瓶外条灯](outside.nb)

```python
env("dark_studio", strength=0, fog=0.23, fog_size=(5,3,3), fog_center=(0,0,1.4), smoke_scale=2.8, smoke_phase=1.3, fog_color=#ffffff, fog_anisotropy=0.35, volume_bounces=2)
light_spot("shaft",pos=(-2.8,0.7,4.1),target=(0,0,0.4),spot=19,blend=0.4,energy=2800,color=#c8dcff)
```

## 介质

- `fog` 是每场景单位的峰值散射系数，线性 RGB 的 `fog_color` 逐通道乘它。零密度关闭。系数同时用于消光，尚无独立吸收项。默认是无限世界雾，太阳光需要有限的雾区。
- `fog_size` 为轴对齐盒的完整三边，`fog_center` 默认为原点。相机、反射、折射和阴影光程分别裁剪。盒子本身没有可见表面，只支持单个盒子。瓶子需手动放置盒子，介质不会跟踪液面或随玻璃运动。
- 省略 `smoke_scale` 或设为 0 得均匀密度。正值为程序烟空间频率，`smoke_phase` 控制漂移。用新相位重新解算场景。五层嵌套正弦和边缘衰减生成密度，16 点中点求积估计消光。高频、长距离或厚烟可能有偏差。
- `fog_anisotropy` 正值表示前向散射。默认 `volume_bounces=0` 沿每段积分直接散射。设为 1 到 4 的整数，额外追踪相应次数的散射，仍受全局反弹上限约束。按 RGB 等概率选一个通道，对均匀介质反演指数分布，对烟按 16 格分段常数反演。用三通道混合密度或透射概率校正权重，方向按 Henyey–Greenstein 取样。直接光单独积分，续接射线直接命中已取样的发光体时跳过重复贡献。
- 新内核 Metal 在至多 16 个纯解析灯的场景中先选灯。点状聚光灯只在射线与光锥相交的角区间内取样，按密度校正，保留柔边。无限雾的面光灯还按投影余弦取样。CPU 对有界介质的直接光在线段内均匀取样。旧版 CUDA 遇到局部介质或额外散射显式返回不支持，调用方可走原回退路径。Blender 桥接器用 Volume Scatter 与数学节点重建密度场。
- 玻璃测试使用单个实心折射体内的局部介质。没有任意形状或嵌套介质、专用折射焦散求解、流体求解与 VDB。比较时不要叠加 `visibility`、`ground_fog` 静帧后处理。

## 复现

从仓库根目录执行。需要 Blender 5.3、Python 3.10+、NumPy、Pillow、SciPy，视频另需 ffmpeg 和 ffprobe。使用 macOS 字体绘制并排图。渲染使用 Apple Silicon Metal，脚本经过 `bench/core/quiet.py`，默认与工作树上两级目录的 `.gpu-bench.lock` 协作，其他布局用 `NB_BENCH_LOCK` 指定同一个锁。每批独立获取和归还锁，出现设备错误停止。请使用空的结果目录，避免跨版本混合记录。

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --locked --release -j 4 --example gpu_bench --example volume_ir --example volume_frames --bin neoblender
cargo test --locked -j 2 -p neoblender-render --lib pathtracer::volume
cargo test --locked -j 2 -p neoblender-dsl --test fog
python3 bench/volume/sampling_test.py
python3 bench/volume/bench.py '{"scene":"beam","tag":"quick","spp":"4,16,64"}'
```

完整复测先将 `229325e` 用相同 release 参数构建的 `gpu_bench` 放在 `target/base/gpu_bench`。历史比较图保留各轮原始结果。下列脚本在当下版本验证各用例，不会重建开发中的中间二进制。初始选择的参数和独立复测分开。若只需多次散射，单独执行 `multiple.py` 那一行即可。

```sh
python3 bench/volume/baseline.py
python3 bench/volume/final_runs.py
python3 bench/volume/confirm.py
python3 bench/volume/multiple.py references test high outside outside-seeds
python3 bench/volume/parity.py
python3 bench/volume/verify.py
python3 bench/volume/film.py target/film phone perfume stage
python3 bench/volume/editorial.py
python3 bench/volume/recheck.py
python3 bench/volume/encode.py target/film target/delivery/shots
python3 bench/volume/report.py target/delivery/proof confirm multiple outside film recheck
python3 bench/volume/sheets.py target/delivery/proof
```

`bench.py` 的 tag 以 cy 开头表示 Cycles，base 开头表示原版，其余为当前版本。每档首次调用后再取三次中位数。Cycles 使用持久数据并强制写图，减去单独重写相同 PNG 的计时。NeoBlender 不计场景解析和写图。默认关闭自适应，例外见报告。各组的 `times.jsonl`、完整日志和图在 `target/vol/<tag>`。单次参考图没有热计时。评分直接比较同一份 Cycles 参考下的 AgX 8 位 RGB，无单独颜色修正或对齐。

视频以 24 fps 独立解算 60 帧，每批最多六帧。三个镜头使用明确的三维场景、材质、灯光和运镜，生成器见 [shots.py](shots.py)。`python3 bench/volume/shots.py perfume 0.6 > target/perfume.nb` 可取任意归一化时间点。每帧固定种子并独立降噪，批处理日志只用于查错。归档脚本 `archive.py` 打包原始实验目录中的历史记录和逐帧场景。
