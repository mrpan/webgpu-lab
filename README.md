# webgpu-lab

公众号「小明学GIS」· AI学WebGPU 系列的交互实验页，通过 GitHub Pages 发布：

https://mrpan.github.io/webgpu-lab/

每篇文章对应一个目录，目录下的 `index.html` 是该篇的实验索引：

| 目录 | 对应文章 | 实验 |
|------|---------|------|
| `01/` | AI学WebGPU①：我的浏览器能跑WebGPU吗 | `webgpu-stack.html` WebGPU 分层结构；`env-check.html` WebGPU 环境检测；`gpu-steps.html` GPU 入口步进器 |
| `02/` | AI学WebGPU②：三角形里的三种着色器 | `triangle-anatomy.html` 三角形解剖；`three-shaders.html` 三种着色器；`triangle-steps.html` 九步步进器；`triangle-min.html` 最小三角形 |
| `03/` | AI学WebGPU③：WGSL插值与旧语法陷阱 | `interpolation.html` 顶点颜色怎么插值；`io-wiring.html` 阶段间变量改一项看报错；`triangle-colors.html` 三色三角形 |
| `04/` | AI学WebGPU④：地图怎么从数据变成像素 | `geojson-to-pixels.html` 从 GeoJSON 到屏幕像素（成都市边界五步拆解） |
| `05/` | AI学WebGPU⑤：地图瓦片就是一张纹理 | `texture-min.html` 最小纹理，切换 nearest / linear |
| `06/` | AI学WebGPU⑥：拖动地图时GPU在忙什么 | `pan-zoom-min.html` 平移缩放，数每帧写入 GPU 的字节 |
| `07/` | AI学WebGPU⑦：移动地图时瓦片的加载与释放 | `tile-loading-min.html` 按需加载 NASA Blue Marble 影像瓦片，显示请求、取消、destroy 次数（需联网） |
| `08/` | AI学WebGPU⑧：计算着色器算100万个数 | `compute-sum-min.html` GPU 求和 + 10 桶直方图，和 JS 逐个对照；可切去掉 barrier 等四种改法，各连跑 10 次 |
| `09/` | AI学WebGPU⑨：在3D山谷里下一场雨 | `valley-rain.html` 虎跳峡一带 3D 地形上下雨，雨滴数、地形夸张、深度测试、每帧搬回 CPU 可调；地形数据 `09-valley-dem.bin`（Copernicus DEM GLO-30，512×512，署名见页脚）和页面放在同一目录 |
| `10/` | AI学WebGPU⑩：在3D山谷里蓄一座湖 | `valley-lake.html` 3D 山谷积水成湖，开放 / 封闭边界、暴雨、放空可调，对照实验里可切单块 buffer 与乒乓缓冲（差异标红）、工作组大小、水面画法；模块 `10-valley-lake.js`，地形数据 `09-valley-dem.bin` 与第 9 篇同一份 |
| `11/` | AI学WebGPU⑪：给山谷加平行光、点光源和聚光灯 | `valley-light.html` 虎跳峡一带 3D 地形上的平行光、点光源（OpenStreetMap 村镇点）和聚光灯（沿金沙江飞的直升机探照灯），衰减方式、锥角可调，对照实验里可切白模、模拟结构体未对齐、加灯看帧率；模块 `11-valley-light.js`，地形数据 `09-valley-dem.bin` 与第 9 篇同一份，村镇点和河道 `11-valley-osm.json`（© OpenStreetMap contributors，ODbL，署名见页脚） |

纯静态 HTML，无构建步骤、无外部依赖，单个文件可直接复制运行。
WebGPU 只在安全上下文（HTTPS 或 localhost）下可用，本地调试请起一个本地服务，例如：

```bash
python -m http.server 8000
```
