# R8 增量移植 · 逐线取用

**每组只包含本线 R7 之后的提交。** 先核对下表的前置状态，旧线须先按 [R7 取用说明](../../r7/measurements/CURRENT.md) 补齐。最终试套时，有 9 条线已接齐 R7。fuzz-vs-cycles、material-nodes、render-layers、render-studio 仍在 R6。若转交后已经接齐 R7，直接取用下面本线的 R8。请在对应的干净工作树中执行，取完全部提交再编译。

若当前工作树已接过同一 R8 补丁，请跳过。远端头若晚于表中试套点，可先在隔离工作树试套。以下命令按本机 DK 的提交身份编写，其他成员请按本机对应的 GitHub 身份运行，其他机器没有 act-as 时使用本人的 git。没有执行下列取用命令修改各线。

|工作分支|取用起点（不含）|取用终点|提交数|试套时已含|已试套头|
|---|---|---|---:|---|---|
|explore/first-frame|`9c7077b9db`|`88fec63526`|1|R7|`ccc9d0f5b4`|
|explore/fuzz-vs-cycles|`5a7d72fdf9`|`168d461f76`|1|R6|`0885ca349a`|
|explore/huge-scenes|`c5fe8fe89e`|`ba960cb31f`|3|R7|`f2adb3ca52`|
|explore/material-nodes|`b3aecae3dd`|`db9cb7bcfe`|4|R6|`5a70da066c`|
|explore/production-scenes|`495278f68b`|`7dd43e8fd4`|2|R7|`2973d5ce54`|
|explore/render-layers|`f39979a648`|`8b9091365f`|4|R6|`96a0ee9fb3`|
|render-studio|`4b49e59de4`|`7d6a2b977e`|1|R6|`85323c71eb`|
|explore/renderer-caustics|`55c6e52070`|`6e2e0cd343`|1|R7|`42a87d5805`|
|explore/renderer-core|`e05f45af85`|`47c2aa2a22`|1|R7|`c26333a63d`|
|explore/renderer-integrated|`f778c8fd38`|`e9035d84ac`|2|R7|`c02cd7cd91`|
|explore/video-10x|`eb94c6427c`|`3750c3a3f9`|1|R7|`a3c54a96a6`|
|explore/video-denoise|`6262c5a7ba`|`0c14d021ff`|1|R7|`8aff6dce66`|
|explore/volume-light|`b4037b9d2f`|`997879c1a1`|1|R7|`6fb27944f0`|

试套在私有临时索引中完成。对未接齐的来源头，仅在临时索引内先复原其余 R7 补丁。逐提交三方应用和合并增量一次应用，分别与 Git 试合树逐项对比。当前分支头的兼容性与实际跑图所用提交分列记录。

## explore/first-frame

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-first-frame &&
act-as nzmax git cherry-pick 9c7077b9db2b22622769000790ed660338a2c497..88fec635263b594772080860f72f4f6976812c4e
```


## explore/fuzz-vs-cycles

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-fuzz-vs-cycles &&
act-as nzmax git cherry-pick 5a7d72fdf97ca7474930198c0b35036ce6315f9a..168d461f763ec3f07a3099200c69286143af9f49
```


## explore/huge-scenes

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-huge-scenes &&
act-as nzmax git cherry-pick c5fe8fe89e543538f197c01f80cc4f51430f005e..ba960cb31f7e0398aca3f31bfc15d3088574d04e
```


## explore/material-nodes

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-material-nodes &&
act-as nzmax git cherry-pick b3aecae3dd7c12f3ae4645d3072bab255453856e..db9cb7bcfe1063790c8118ee230c7f18be32481a
```


## explore/production-scenes

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-production-scenes &&
act-as nzmax git cherry-pick 495278f68b777eda1f9a9986b6f1fe901e35a2fb..7dd43e8fd46bdb38f8ba0e4330a7f9ac99307327
```


## explore/render-layers

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-render-layers &&
act-as nzmax git cherry-pick f39979a64881b7078ba1a6dc8aed0f0547f4bf25..8b9091365f5a2f1ea4a2de2c68ea8bcba0e7b05c
```


## render-studio

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-render-studio &&
act-as nzmax git cherry-pick 4b49e59de4bde1e95af76d035a24e4f0c7b5d3b4..7d6a2b977e56fedac4cd92d682453384096b3af8
```


## explore/renderer-caustics

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-renderer-caustics &&
act-as nzmax git cherry-pick 55c6e5207049cdc24a8d187eda9a931feba1002b..6e2e0cd343b7cf5406bcbecca6be59e06ecf6f53
```


## explore/renderer-core

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-renderer-core &&
act-as nzmax git cherry-pick e05f45af8504576f3d835034e1ea571271a93c22..47c2aa2a22f7b53b1ae40918400bf93472e373bf
```


## explore/renderer-integrated

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-renderer-integrated &&
act-as nzmax git cherry-pick f778c8fd385ad6d684da1f477bdaa2dfe244ed91..e9035d84ac7a1d050ab25ff3e984203481642a89
```


## explore/video-10x

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-video-10x &&
act-as nzmax git cherry-pick eb94c6427c93b32f3978256e2a4288c9faa00600..3750c3a3f9e7ad1bbbdb281badb7b1535b3eece9
```


## explore/video-denoise

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-video-denoise &&
act-as nzmax git cherry-pick 6262c5a7bac65c1314c810a4f2dc93e613fdb9fd..0c14d021ff8ebe5a72cbf5e5450d8652d583f331
```


## explore/volume-light

```sh
git fetch --no-tags origin refs/heads/audit/port-r8-volume-light &&
act-as nzmax git cherry-pick b4037b9d2f4c12fcdd697ac989af8469a3e10e41..997879c1a1ce9a3beb0f82724d4da0475b8e3a31
```

## 离线取用

补丁包带 13 个按试套头所需范围命名的增量和 `manifest.json`。每张补丁是本线 R7 到 R8 的合并差异。若已执行上面的命令，跳过离线方式。离线时只在本线使用对应的 `git apply --3way --index <本线文件.patch>`，检查暂存差异后按本线规范提交。

重新采集场景才能带入 Cycles 设置和新的材质输出。通用部分处理无灯光树的抽样。生产与整合线保留发光贴图的专用抽样。节点、分层和超大场景线另有带体积的路径终止和缺图修复。官网 d110 的完整材质、缺图和旧粒子导出复验只对应材质节点线。各线的增量范围见 manifest.json，分层和超大场景沿用各自的曲线通道。R8 未更改任一来源分支。
