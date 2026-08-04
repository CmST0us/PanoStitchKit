# DJI Studio 传统 PISFlowAB SunGlare 恢复记录

本文记录 DJI Studio 1.1.45（26798）`DualStitcher.framework` 中传统
`PISFlowAB::calcSunGlare` 与 `PISFlowAB::calcBidirection` 前导 SunGlare
处理的恢复证据。实现位于
`include/panostitchkit/pis_flow_ab_sun_glare.hpp` 和
`src/pis_flow_ab_sun_glare.cpp`；它复用已经逐阶段恢复的 CPU
`SunGlarePass`，并补齐宿主控制流和 `antiAliasingDownsample`。

## 宿主控制流

### simple

`PISFlowAB::calcSunGlare` 位于 ARM64 `0xcf930`。其顺序是：

1. 校验 U/D 与 context seam 的宽高，并校验 U/D 宽高相同；
2. `DebugCommitWait`；
3. 无条件执行 `antiAliasingDownsample(U,D)`，刷新对象内的 U-low/D-low；
4. 无条件调用 `[SunGlarePass enableSG:enable]`；
5. 只有 `enable != 0 && gamma != nil` 时才调用
   `renderWithUp:down:upLowTex:downLowTex:gammaVTex:cmdBuf:`。

因此禁用 SG 或 gamma 为 nil 都不会修改 U/D/gamma，但仍会重新生成两张
私有 low 纹理。`calcSunGlare` 签名中的两张 flow 纹理、尾部布尔值和
`deviceType` 均未被函数体读取。

simple 的调用点惰性创建 `PISFlowAB(coarsest_scale=2)`，随后以 flow=nil、
尾部布尔=false、device=2 调用 `calcSunGlare`，再进入补偿与融合。没有 gamma
参数的旧便捷 selector 即使传 enable=true，也只会走 gamma=nil 的不渲染分支。

simple 的惰性构造点把 SunGlare 正常档写死为 `kernel_min=5,
kernel_max=8`；Stitcher setup 的低档字节在该入口无效。

### dynamic flow

`PISFlowAB::calcBidirection` 位于 `0xcfad4`。SunGlare 前导与 simple 相同，
但它还揭示了不能交换的光流顺序：

1. `0xcfbbc` 先从原始 U/D 构造 low；
2. `0xcfbd8`、`0xcfbec` 立即从对象的 `+0x270/+0x278` low 纹理制作边框；
3. `0xcfc14..0xcfc30` SunGlare 读取同一对 low，并原位更新全分辨率 U/D；
4. `0xcfc4c` 之后的灰度/alpha、金字塔和 PIS 光流仍从 SG 前的
   `+0x270/+0x278` low 开始；
5. `0xcffd4..0xcfff4` 最终 warp 才读取 SG 后的全分辨率 U/D。

也就是说，产品是“SG 前 low 估流，SG 后 full image warp”。把 SG 后 U/D
直接传给会自行下采样的现有光流入口，会重新建立另一套 low，结果不等价。
精确接入必须让估流内核接受已经准备好的 U-low/D-low，禁止二次 Gaussian，
然后用同一 flow 去 warp SG 返回的 U/D。

传统 `PISFlow::calcBidirection`（`0x71374`）也采用相同的数据依赖：先构造
`+0x210/+0x218` low，SunGlare 可能更新 full U/D，光流继续读取原 low，最终
warp 才读取 full U/D。

dynamic 的 PISFlowAB 构造器会读取 setup `+0x79` 的低档标志：正常档使用
K=31/63/127/255（`kernel_max=8`），低档使用 K=31/63/127
（`kernel_max=7`）。非并行 `initWithStitcherInfo:`、`stitch_method=0` 的同尺寸
黑盒对照证明 scale 由产品构造分支决定，而不是由输入尺寸决定：

| product | `product_typ` / `DEVICE_TYPE` | `coarsest_scale` |
|---|---:|---:|
| `10.1.0` | 2 | 1 |
| `10.2.0` | 4 | 1 |
| `53.0.0` | 3 | 2 |

未知 product 落入构造器默认的 type 2，因而也是 scale 1。独立低层接口要求
调用方显式提供并与光流配置保持一致；非并行 dispatcher 必须按上述产品映射
覆盖，不能使用一个全局默认值覆盖三种产品。

### 应用可选并行分支边界

主程序 `-[DualStitcher isParallelStitchingEnabled]` 还存在一层不能忽略的应用
路由。首先，独立 AB 键 `enable_parallel_stitch` 必须恰好为字符串 `"1"`；其
代码缺省值是 `"0"`。总开关开启后，`stitchType=0` 才检查
`ParallelStitchingMask` bit 0，`stitchType=3` 检查 bit 1；
`MltConfig::ParallelStitchingMask` 的缺省值为 `0xff`。HighPrecision 还必须关闭，
且产品必须精确属于 `10.1.0`、`10.2.0`、`00.1.0`，才会走
`initWithStitcherInfoSep:`；`53.0.0` 和未知产品始终走非并行初始化。

framework 中的 `PISFlowAB_Sep`/`PISFlow_Sep` 是独立类，具有各自构造器、CPU
PIS、滤波和 warp 链，不能把本文件恢复的 `PISFlowAB` 静默当成等价实现。
因此本实现和上述逐字节 oracle 只证明传统非并行 PISFlowAB SunGlare 前导；
若调用方复现的是总开关已开启的 AB 配置，则 10.x 的 Sep 后端仍是明确的独立
契约，应调用对应 Host 或返回 unsupported，而不能降级到 non-Sep 后再宣称 1:1。

## low 纹理几何与重采样

目标高度为 `15 << coarsest_scale`，目标宽度为
`floor(full_width * target_height / full_height)`。simple 固定 scale=2，故
目标高度为 60；dynamic 常见高度为 30 或 60。

`prepareDownsampleBuffers` 的二分条件不是普通的 `>`：当
`(full_height/2)/target_height >= 4` 时至少创建一个半尺寸层，等于 4 也会
创建。随后只要当前层与目标高度之比仍大于 4，就继续二分。最后总是以
`gaussianBlur_Sigma1_5_RenderShader` 从当前层生成目标 low。

数值探针确认了下列 Apple GPU 细节：

- 双线性采样的小数权重先量化到 1/256；
- RGBA8/BGRA8 的过滤值落在字节域 8.4 定点网格；
- 8.4 整数 N 转 normalized binary32 时必须直接计算 `N / 4080.0f`；把
  `1/4080` 预先折叠再相乘最多会偏 1 ULP；
- Gaussian 使用反编译出的 25 个 binary16 系数和相同的 FMA 累加顺序；
- 最终 low 的 RGBA8 收窄使用 ties-to-even；
- SunGlare 内部 `resizeColorLinear` 的采样纹理写回需要保留 normalized
  float 对精确半格的轻微下偏，专用写回以 double 做 `*255` 后再
  `floor(x+0.5)`。通用 SunGlare 输出写回规则不能一起改动。

## oracle 结果

固定输入为 U/D `128x16`、gamma `128x64`。simple 的 low 是 `480x60`。
表中值均为 packed bytes 的 FNV-1a 64 位哈希。

| 场景 | U-low | D-low | U 输出 | D 输出 | gamma 输出 |
|---|---:|---:|---:|---:|---:|
| RGBA8，正常档 active | `7f3cb5f124e5caed` | `8f33b39b289eff74` | `dec869b89e924116` | `49a446b9b9d90a75` | `2725be4540d6fddc` |
| BGRA8，正常档 active | `7f3cb5f124e5caed` | `8f33b39b289eff74` | `f6b9d85cf27f7210` | `17518844b84f005f` | `5d6fc2b0dfbbf3bd` |
| dynamic PISFlowAB，低档 active | `7f3cb5f124e5caed` | `8f33b39b289eff74` | `b3a11339d4f89e8e` | `14c3b7ecb1725e6b` | `22be12d7b75aa9e9` |

正常档 RGBA8 的关键中间阶段也逐字节一致：

| 阶段 | 产品与本地共同哈希 |
|---|---:|
| `alphaTex` | `6dbac0942a0b2f25` |
| `wTex` | `c26f9ad6470e3325` |
| `upDS` | `54a5a2db09a35a20` |
| `dnDS` | `452a9a9a48bf8df2` |
| `alpha_stripe_low` | `bf7d0efc6738e125` |
| `w_stripe_low` | `8d81e52eb3d71b25` |
| `I_stripe_low` | `0be462a9fed9d990` |
| `deltaTex` | `323eb41551654525` |
| `wwDDTex` | `37315757dd904125` |
| `wS1Tex` | `60df2cfdae3a4a67` |
| `wS2Tex` | `8f08aeea80424837` |
| `gammaCpTex` | `9e08af0659449745` |

禁用场景中，产品与本地都返回 `rendered=false`：U 保持
`ebbfab746ea6a9ec`，D 保持 `a210b5d56242b1fb`，已有 gamma 保持
`f1b708c164423c3b`，但 low 哈希仍与 active 相同。enable=true、gamma=nil
同样不 render，且 `enableSG:` 仍收到 true。

## 研究工具

- `tools/research_pis_flow_ab_sun_glare_oracle.mm`：动态加载产品 framework，
  swizzle `enableSG:`/`renderWithUp:...`，捕获 low 和各个内部 Metal 阶段；
  `--initializer normal --method 0 --product ...` 可复核动态构造分支；
- `tools/research_pis_flow_ab_sun_glare_local.cpp`：生成相同输入，打印 CPU
  wrapper 和裸 SunGlare 核心哈希；
- `tools/research_pis_flow_ab_sun_glare_sampler.mm`：单像素、25 tap 的 Metal
  双线性采样和 Gaussian 累加逐 bit 对照。

产品 oracle 需要 macOS Metal 和 DJI Studio 1.1.45 随附 framework。本地 CPU
工具以 `-Wall -Wextra -Werror` 编译；active RGBA8、active BGRA8、dynamic
低档、disabled 和 gamma=nil 均已验证。大尺寸二分层的创建条件来自 Host
反汇编；当前哈希矩阵没有把该分支列为逐字节黑盒证据。
