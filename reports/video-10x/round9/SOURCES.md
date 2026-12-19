# 第九轮素材与改动

三份新素材均取自本机 OpenUniverse 已转换的 NeoBlender 场景。取景、灯光、材质和时间轨道详见 [inputs.py](inputs.py)，源 GLB 与双方公用文件的 SHA-256 见 [inputs.json](inputs.json)。未打包原始模型、工程或贴图。影片、截图和评测参考均使用下述改编。并排片有简短署名，独立编码的评测流不加水印，本页为配套署名。

| 影片 | 作者和获取位置 | 许可依据 | 本轮改动 |
|---|---|---|---|
| `pavilion` | Barcelona Pavilion，Hamza Cheggour（[eMirage](https://www.emirage.org)），基础模型 Claudio Andres。[Blender 源文件](https://download.blender.org/demo/test/pabellon_barcelona_v1.scene_.zip) | 本机 OpenUniverse `library.json` 的 `blender-barcelona-pavilion` 标注 CC BY，源工程内注明 Creative Commons。目录未写版本，另有[同作者场景的公开说明](https://github.com/mmp/pbrt-v4-scenes/tree/master/barcelona-pavilion)和[CC BY 2.0 条款](https://creativecommons.org/licenses/by/2.0/)。使用 Blender 包，没有混用 PBRT 文件。 | 保留石材颜色和法线，改用日照和天空色，按材质重设粗糙度、金属度，窗和水为有色反射面。横移镜头。 |
| `washer` | Archiviz，Marek Moravec。[源文件](https://download.blender.org/demo/eevee/archiviz/archiviz.blend) | 本机同目录 [README](https://download.blender.org/demo/eevee/archiviz/README.txt) 明示 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。未使用床等其他模型。 | 单独使用 Washing-Machine，去除室内摆位，新建弧形背景、三盏棚灯、深蓝金属饰面与相机轨道。窗体为深色高光材质，无真实折射。 |
| `traffic` | [Neon Town](https://opengameart.org/content/neon-town)，[leonkin](https://opengameart.org/users/leonkin) | 本机 `library.json` 的 `blender-neon-town` 与 `sources.md` 均为 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。 | 保留街道、交通灯、汽车和自发光招牌，改动照明。给原车五个材质部件添加共同刚体位移，跟拍 12 米。 |

飞船是已有开发片。沿用[第四轮来源及拍摄说明](../round4/README.md)，不计入这三条新片。
