# R7 增量移植 · 逐线取用

**体积线已接前三笔，只取最后两笔。** 在体积线试套头上，已核对 05695d04、6daea37f、efb45a7b 三笔补丁与审查移植完全一致。其他线按表取用。

每条命令仅用于标题指定的工作分支。请在已接入 R6、工作区干净的本线工作树中运行自己的两行命令。已固定本次移植的起止提交，取用范围不含基线，也不会把物理审查分支的其他提交带过来。多笔依序摘取，全部取完再构建。

若当前工作树已接过同一 R7 补丁，请跳过。远端头若晚于表中试套点，可先在隔离工作树试套。以下命令按本机 DK 的提交身份编写，其他成员请按本机对应的 GitHub 身份运行，其他机器没有 act-as 时使用本人的 git。没有执行下列取用命令修改各线。

|工作分支|取用起点（不含）|取用终点|提交数|已试套头|
|---|---|---|---:|---|
|explore/first-frame|`dd2279a840`|`9c7077b9db`|5|`693a3a5063`|
|explore/fuzz-vs-cycles|`0885ca349a`|`5a7d72fdf9`|4|`0885ca349a`|
|explore/huge-scenes|`c8f17b390f`|`c5fe8fe89e`|6|`c8f17b390f`|
|explore/material-nodes|`5a70da066c`|`b3aecae3dd`|5|`5a70da066c`|
|explore/production-scenes|`1c00ffc933`|`495278f68b`|5|`1c00ffc933`|
|explore/render-layers|`96a0ee9fb3`|`f39979a648`|6|`96a0ee9fb3`|
|render-studio|`85323c71eb`|`4b49e59de4`|4|`85323c71eb`|
|explore/renderer-caustics|`7296a7959d`|`55c6e52070`|6|`d32e8bfc12`|
|explore/renderer-core|`090bfcffc7`|`e05f45af85`|5|`e9ed999ec0`|
|explore/renderer-integrated|`170b2ebe33`|`f778c8fd38`|4|`170b2ebe33`|
|explore/video-10x|`926f2a866a`|`eb94c6427c`|5|`926f2a866a`|
|explore/video-denoise|`d13a43c3e4`|`6262c5a7ba`|4|`eeb8d5cb14`|
|explore/volume-light|`2f3ff30991`|`b4037b9d2f`|2|`cfbb21c288`|

试套在私有临时索引中完成。逐提交三方应用和合并增量一次应用，分别与 Git 试合树逐项对比。当前分支头的兼容性与实际跑图所用提交分列记录。

## explore/first-frame

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-first-frame &&
act-as nzmax git cherry-pick dd2279a8401adf59842fcc0ef505945d4ce771bc..9c7077b9db2b22622769000790ed660338a2c497
```


## explore/fuzz-vs-cycles

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-fuzz-vs-cycles &&
act-as nzmax git cherry-pick 0885ca349a3224c2c5d3f4dfaea904830e2f3f23..5a7d72fdf97ca7474930198c0b35036ce6315f9a
```


## explore/huge-scenes

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-huge-scenes &&
act-as nzmax git cherry-pick c8f17b390f3ab724ef1935a4eb9176f04d622a1e..c5fe8fe89e543538f197c01f80cc4f51430f005e
```


## explore/material-nodes

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-material-nodes &&
act-as nzmax git cherry-pick 5a70da066ce0bdfb9999f2eeb18c16060efa3365..b3aecae3dd7c12f3ae4645d3072bab255453856e
```


## explore/production-scenes

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-production-scenes &&
act-as nzmax git cherry-pick 1c00ffc933c0097ed275c10c7d586a7ba36f35fa..495278f68b777eda1f9a9986b6f1fe901e35a2fb
```


## explore/render-layers

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-render-layers &&
act-as nzmax git cherry-pick 96a0ee9fb3f2b143f1b798fcb461b72bb5449f38..f39979a64881b7078ba1a6dc8aed0f0547f4bf25
```


## render-studio

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-render-studio &&
act-as nzmax git cherry-pick 85323c71ebc74109f239918d480ac43b7a62b3bf..4b49e59de4bde1e95af76d035a24e4f0c7b5d3b4
```


## explore/renderer-caustics

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-renderer-caustics &&
act-as nzmax git cherry-pick 7296a7959d0096f204ca591031957889cac526a7..55c6e5207049cdc24a8d187eda9a931feba1002b
```


## explore/renderer-core

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-renderer-core &&
act-as nzmax git cherry-pick 090bfcffc72f1ae7ea0476f086c6d3a3d7599a92..e05f45af8504576f3d835034e1ea571271a93c22
```


## explore/renderer-integrated

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-renderer-integrated &&
act-as nzmax git cherry-pick 170b2ebe337b48c05d9b789ff595c792f31b221b..f778c8fd385ad6d684da1f477bdaa2dfe244ed91
```


## explore/video-10x

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-video-10x &&
act-as nzmax git cherry-pick 926f2a866a2eb5867093e09ca2a2a59b489743ac..eb94c6427c93b32f3978256e2a4288c9faa00600
```


## explore/video-denoise

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-video-denoise &&
act-as nzmax git cherry-pick d13a43c3e4faddcfe80bbffbc6f71a8a8791f701..6262c5a7bac65c1314c810a4f2dc93e613fdb9fd
```


## explore/volume-light

```sh
git fetch --no-tags origin refs/heads/audit/port-r7-volume-light &&
act-as nzmax git cherry-pick 2f3ff30991ddfb58da79a946660147524a75864b..b4037b9d2f4c12fcdd697ac989af8469a3e10e41
```

## 离线取用

补丁包带 13 个按试套头所需范围命名的增量和 `manifest.json`。每张补丁为本线起点到终点的合并差异。若已执行上面的命令，跳过离线方式。离线时只在本线使用对应的 `git apply --3way --index <本线文件.patch>`，检查暂存差异后按本线规范提交。

体积线当前使用 volume-light.patch，仅含剩余两笔。若从未接 R7 的体积线 R6 起点 53171427 制作，请只用 volume-light-from-r6.patch。二者只能选一个。

生产线和整合线已继承 R26 的背光修正，勿重复摘取 6e36967。材质节点线还含 RoughDiffuse 修正。旧快照若无 `cycles`，请优先重新采集，以保留原文件的焦散、透明和体积设置。
