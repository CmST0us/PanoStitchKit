# PanoRect/PanoSphere 与 EIS 对齐审查

本文只针对 DJI Studio 1.1.45（build 26798）。结论来自该版本主程序、
`pano.metallib`、`eis.metallib`、`Stitcher-Mac.bundle` 静态映射资源的审计，
以及公开 CPU mesh ABI 的已记录 Rosetta 数值探针。其他版本不能直接沿用这些
ABI、常量表或对齐声明。

## 结论

当前库已经恢复 seam 分发、多个拼接后端、CPU sphere/rect 网格、静态
`remap_0.bin`/`remap_1.bin` 解码、LensType 0/1/2/3 下 CamLensType 5/8
的双相机坐标，以及 OQ101 的逐帧 rolling PanoRect、条件 16UI
cylinder 和 D/E 全局旋转实验消费链。现在应按下列边界表述：

- 产品 ordinary 10-bit 的静态路径是 `RGBA16Float`/half Pano 渲染到
  BGRA8 AI seam；当前 CPU 基础链已按这个格式和纹理拓扑实现
  PanoRect、MNN seam、cylinder 与 global rotation；
- PanoRect 的 Apple 线性采样权重为 1/256，sRGB mask 采样结果按
  Metal 实测 RTZ 收窄为 half，BGRA8 MRT 写回为 RNE；最小 float4 fragment
  已证明 RGBA16Float attachment 对非 half-exact 值按 RTZ 收窄。raw/global
  oracle 的 sampler 已先返回 half4，因而不能拿它反推 attachment 是 RNE；
- `pano_stitch_dji_eis_mnn_10bit_stream` 已删除 `uint16/257` 代理与
  RGBA16Uint seam 重建，现在直接运行
  `half → BGRA8 MNN seam → half cylinder/global`；
- 本素材项目的 `color_adjust=1`；ordinary cylinder 已消费同帧
  `getCpstFactorsResult` 的 7 路 CPST 数据，factor00/01、alpha R/G、edge
  factor/alpha 的分支与 YCrCb 公式已通过直接 metallib 8×16 全像素
  half-bit oracle。该子阶段闭合不等于解码、色彩管理和编码端到端 1:1；
- `rgba64le`↔half 边界转换和 ffmpeg 编码是试跑适配器，没有
  Studio 解码/上传/色彩管理黄金图；global shader 的 fast-math 也仍需
  目标 GPU 全尺寸验收；
- 资源、MNN 模型、状态位、seam/flow 几何和已知 ABI 校验保持
  失败闭合；
- `stitchDualFisheyeWithDjiStudioDispatch` 默认 fail-closed，只有显式设置
  `allow_approximate_pano_passes=true` 才运行旧的中央裁剪便携近似。

产品 ordinary 10-bit 的静态数据流为：

```text
10-bit 解码纹理（RGBA16Float/half）+ tc0/tc1 + mask
        │
        ▼
PanoRectPass（half shader → BGRA8 MRT seam）
        │
        ▼
DualStitcher ordinary AI（BGRA8 seam）
        │
        ▼
PanoSphere/Cylinder（RGBA16Float 原图 + BGRA8 stitched seam）
        │
        ▼
RGBA16Float/half 全景
```

## PanoRectPass 的已锁定 ABI

普通 `renderSeamToUpSeamTexture:...` 的 CPU 网格上传格式如下：

- vertex buffer 0：`float4` rect 顶点；
- vertex buffer 1：master `float2` 纹理坐标；
- vertex buffer 2：slave `float2` 纹理坐标；
- vertex buffer 3：`float` overlap ratio；
- texture 0/1：两颗相机原图；
- fragment buffer 0：`{ int32 tex_size; int32 padding; }`，其中
  `tex_size=raw0.height`；
- 图元：`MTLPrimitiveTypeTriangleStrip`，索引类型 `UInt32`；
- MRT attachment 0 是 down seam，attachment 1 是 up seam。该顺序与上层方法
  参数文字中的 up/down 顺序相反，不能按名字猜测交换。

三个正式变体的额外绑定不能混写：

- 普通 seam 只绑定 raw0/raw1 到 texture 0/1，不绑定 fragment buffer 1；
- 非 CPU 的 EIS mask 变体依次把 raw0/raw1、mask0/mask1、rolling0/rolling1
  绑定到 texture 0..5，并把 `intraFrameStabilize` 作为 4 字节 fragment
  buffer 1；
- `renderEisCpuMaskToUpSeamTexture:...` 依次把 raw0/raw1、mask0/mask1 绑定到
  texture 0..3，并把 `PanoContext+0x460` 作为 4 字节 fragment buffer 1；
  `pano.metallib` 将该参数命名为 `track_order`。

build 26798 创建 context 时仅当产品为 `10.1.0` 才将 `track_order` 置 1，
其余产品置 0。它与非 CPU 变体同一索引上的 `intraFrameStabilize` 语义不同，
两者不能混用。

fragment buffer 0 的 padding 来自固定字典：高度
`1472/1920/2880/2976/3840/5632/5984` 均映射到 0，未知高度经
`nil.intValue` 也得到 0。`buildDjiPanoRectPaddingParams` 已恢复该 8 字节
CPU 契约。

mask 文件链也已锁定：`panorama.mask00Path` 写入 context `+0x118`，随后
成为 inward texture；`panorama.mask01Path` 写入 `+0x120`，随后成为 outward
texture。非空调用方路径优先；缺省时 `53.0.0` 使用
`default-mask-slave.png`/`default-mask-master.png`，`10.2.0` 与 `00.1.0`
使用 `102_mask_01.png`/`102_mask_00.png`，其余产品使用
`101_mask_fisheye_91_8_l.png`/`101_mask_fisheye_91_8_r.png`。这里的顺序按
正式 writer/consumer，而不是按文件名中的 master/slave、左右或 00/01 猜测。

`buildDjiPanoRectCpuGrid` 已恢复 `[-1,1]×[1,-1]` 顶点及相邻行之间的两个退化
索引。10.1 正式 CPU PanoRect 的 innate 宽为 240、高为 `240/2=120`，不是
240×240。`pano_rect` 模块现已恢复像素中心、BL↔TR 对角的两片三角形插值、
闭区间 UV、normalized-linear/clamp-to-edge、两张 mask 的 sRGB EOTF 后线性
滤波、binary16 收窄、MRT 的 upper=slave/lower=master 顺序以及 mask 不预乘
RGB 的语义。默认 JPEG mask 以 MTKTextureLoader 实际上传的 8 位码值派生资源
锁定，避免换 JPEG 解码器造成漂移。

8K 16UI 实验重建使用 `renderDjiPanoRectCpuMeshRgba16`：预计算横纵轴的
`{cell,fraction}`，按输出行并行，并在单次像素遍历内融合 mesh、mask 与原图
采样，不再分配约 0.8 GiB 的逐像素 remap。7680×3840 单帧探针的融合核心耗时
0.160 秒、进程峰值 RSS 740,622,336 字节（本机 10 核 arm64）；该数值只说明
当前 CPU 实现性能，不等价于产品 Metal 调度耗时，也不是产品
ordinary Main10 的 `RGBA16Float`/half 像素 oracle。

## OQ101 条件 16UI CPU cylinder 与最终全局旋转

`initCylinderWithCpuGrid` 的真实运行时探针证明：网格为 240×120，顶行顶点
`(-1,+1)` 的 `tc02=(0,0)`，底行顶点 `(-1,-1)` 的 `tc02=(0,1)`。
因此 cylinder framebuffer 顶部的模型 `v=0`，底部的模型 `v=1`；Metal
不会自动翻转 varying。以下证据对应显式
`out_tex_format=0x8D76` 时的 `rectEisCpuCylinder16UISamplingShader`：

- 顶部外围采 texture 0/Camera01/slave；
- 底部外围采 texture 1/Camera00/master；
- 中央 seam 从 seam 纹理顶部向底部递增采样；
- 随后的 `eisCylinderRotatePass` 按产品 framebuffer 约定翻转 V，两段不能
  各自“看起来更正常”地额外翻转。

直接调用 DJI `pano.metallib` 的 4×4 非对称 fixture 得到以下第一通道码值，
`renderDjiEisCpuCylinderRgba16` 的 CPU oracle 逐项相等：

```text
1302 1301 1300 1299
3000 3001 3002 3003
3099 3100 3101 3102
2299 2300 2301 2302
```

16UI 采样保留产品的定制双线性：以 `ushort/65535` 归一化，
`uv*size-0.5`、floor/clamp 取四点，浮点融合后乘 65535 并截断回
`ushort`。CPU 光栅在共边的采样位置使用已由上述 Metal fixture 锁定的
`1/65536` 子像素偏置，不是用于隐藏方向错误的经验常数。

最终全局旋转先使用版本锁定 Runtime Host 生成
`(C^T*(D*E)*C)^T`。最后一次转置由 wrapper 连续行值被原样作为
GLK/Metal 列而产生，使 `M*d` 执行反向采样；再按产品顺序组成
`user_rotation * runtime * Ry(-pi/2)`。最右侧固定坐标基的
`cosf(pi/2)` 位型为 `-4.371138828673793e-08f`，它不是用户 Euler。
直接 Metal oracle 已锁定 `eisCylinderRotatePass` 的坐标、边界与
RGBA16 量化。这些证据仅适用于
`colorAdjust=0, enable_gamma=0` 的条件 16UI 基础 cylinder；不能外推为
ordinary Main10 的 `RGBA16Float`/half 渲染或默认 color-adjust 已恢复。

## 静态 remap 的格式与 rect 构建

`Stitcher-Mac.bundle/case_00/remap_0.bin` 与 `remap_1.bin` 都是
`3840×1920` 项、每项 8 字节的行主序数组，单文件大小固定为 58,982,400
字节。磁盘单项不是 `float2`，而是固定 little-endian 的：

```text
struct Entry {
    uint32 x_centipixel;
    uint32 y_centipixel;
}
```

两个整数的单位都是 0.01 个源图像像素。当前
`decodeDjiPanoRemapLittleEndian`/`loadDjiPanoRemapLittleEndian` 明确按
little-endian 解码，要求文件大小精确等于 `W*H*8`，并在分配前检查尺寸范围、
乘法溢出和尾随字节；解码阶段保留磁盘行序，不提前翻转。

`initRectWithGridInt(W,H)` 对输出点 `(x,y)` 使用同一位置读取两份 remap：

```text
src = (H-1-y)*W + x
u   = float((double(entry[src].x_centipixel) / 3840.0) / 100.0)
v   = float((double(entry[src].y_centipixel) / 3840.0) / 100.0)

vx = float(2.0 * (double(x)/(W-1) - 0.5))
vy = float(2.0 * (double(y)/(H-1) - 0.5))
vertex = (vx,vy,0,1)
```

这里的 3840 是产品固定归一化常量，不是 remap 的 `W`。输入 remap 纵向翻转，
但输出顶点的 `vy` 从 -1 增长到 +1；这与 `initRectWithCpuGrid` 从 +1 降到
-1 的方向相反，不能共用后者的顶点数组。当前
`buildDjiPanoRectGridInt` 已逐操作保留该除法和 float 收窄顺序。

triangle strip 对每个相邻行 `y` 依次写入
`y*W+x,(y+1)*W+x`。相邻 strip 之间插入上一 strip 的最后索引和下一 strip
的第一索引作为两个退化点，因此总索引数为：

```text
2*W*(H-1) + 2*(H-2)
```

`initRectWithCSV` 还从上下文取得源图宽高 `SW,SH` 和采样步长 `S`。令
`C=ceil(W/S)`、`R=ceil(H/S)`，输出点 `(x,y)` 的两份 remap 取样位置并不
完全相同：

```text
column     = x*S
remap_0 行 = S*(R-1-y)
remap_1 行 = H-1-y*S

u = float((double(raw_x)/(SW-1))/100.0)
v = float((double(raw_y)/(SH-1))/100.0)
```

该路径的 rect 顶点仍按 `C,R` 从 `(-1,-1)` 增长到 `(1,1)`，另写模型 UV
`(x/(C-1),1-y/(R-1))`，strip 索引规则与上面相同。两眼在 `S>1` 时可能选到
不同的纵向端点，不能把 `remap_0` 的行公式复制给 `remap_1`。当前
`buildDjiPanoRectCsvGrid` 已保留这一差异；不过主程序中没有观察到
`initRectWithCSV` 的直接调用交叉引用，因此它是已精确恢复的导出/遗留辅助路径，
不是对 build 26798 当前必经路径的声明。

已确认 `rect.eisMesh`/`rect.eisMaskMesh` 在非零 `stitcherMeshType` 下经
`setBinCSV` 进入 `initRectWithGridInt`；零类型仍走逐帧 `GridData`。这里新增的
loader 和构建器只闭合静态 UV、顶点与索引的 CPU 结果，尚未把静态资源或动态
`GridData` 接入真实 Metal renderer。

## PanoSpherePass 的已锁定 ABI

CPU/Metal 输入如下：

- vertex buffer 0：`float4` sphere 顶点；
- vertex buffer 1/2：master/slave `float2` 纹理坐标；
- vertex buffer 3：静态 `tc02`；
- vertex buffer 4：三张 `float4x4`，共 192 字节；
- vertex buffer 5：`float deDistortion`；
- vertex buffer 6：`float4` 系数；
- texture 0/1：两颗相机原图；
- texture 2：拼接后的 seam；
- texture 3：gamma；
- texture 4 起：补偿纹理；
- fragment buffer 0：`EffectControl`；
- fragment buffer 1：overlap ratio；
- fragment buffer 2：color adjust；
- fragment buffer 3/4：extension 与 edge-extension alpha 高度；
- fragment buffer 5：track order；
- fragment buffer 6：gamma enable；
- fragment buffer 7：texture LOD；
- 图元：`MTLPrimitiveTypeTriangle`，索引类型 `UInt32`。

着色器按 `v=tc02.y` 和 seam 比例 `r` 划分三段。上下段从 raw0/raw1 采样；
中段从 stitched seam 采样，其纵坐标为 `0.5-(v-0.5)/r`。raw UV 还会应用
padding 扩展，gamma 的减/加只发生在 raw 区域。仅把 seam 贴到中央行带不会
复现该行为。

`buildDjiPanoSphereCpuGrid` 已按产品先计算经纬步长，再生成重复经度端点：

```text
alpha = (pi / (H-1)) * row
lon   = (2*pi / (W-1)) * column + pi/2
xyz   = (-R*sin(alpha)*cos(lon),
          R*sin(alpha)*sin(lon),
          R*cos(alpha))
```

每个格子的索引顺序为 `tl,bl,tr,tr,bl,br`，`tc02=(x/(W-1),1-y/(H-1))`。

### Sphere CSV 两个导出的静态闭合

arm64 主程序只观察到两处 `initSphereWithCSV` 直接调用：

- `PanoRectPass -setupVertexWithPanoContext:` 的 `rect.mesh` 分支，调用地址
  `0x101ee3054`；
- `PanoSpherePass -setupModelVertexWithPanoContext:` 的 `sphere.mesh` 分支，
  调用地址 `0x101eeff34`。

两处都传 `radius=1.0f` 和第二个 `float=360.0f`。第二个 float 在
`0x101efb77c..0x101efbcdc` 内没有任何读取；函数入口只把 `v0` 保存为半径。
对整个 arm64 `__text` 的直接分支交叉引用扫描没有发现
`initSphereWithCSV2`（`0x101efbce0`）调用。因此已锁定的 Pano pass setup
分派不存在 CSV1/CSV2 选择条件：CSV1 是当前可达路径，没有证据表明产品运行时
会选择仍被导出的 CSV2 遗留实现。

令 remap 宽高为 `W,H`、采样步长为 `S=PanoContext+0x88`，则两个导出都先做：

```text
C = ceil(double(W)/double(S))
R = ceil(double(H)/double(S))
```

这里 `C,R` 是下采样后的列/行数量，不是最终分配的顶点尺寸。活动 CSV1 分配
`(C+1)*(R+1)` 个顶点，遍历 `c=0..C,r=0..R`：

```text
alpha = pi*r/(R-1)
lon   = 2*pi*c/C + (PanoContext+0x8c != 0 ? pi/2 : 0)
xyz   = (radius*sin(alpha)*cos(lon),
         radius*sin(alpha)*sin(lon),
         radius*cos(alpha))
tc02  = (c/(C-1), 1-r/(R-1))
```

这不是普通 CPU sphere 的负 `x` 公式。静态证据也排除了 float 三角函数猜测：
CSV1 在 `0x101efb9f0`、`0x101efba80` 调用 double
`___sincos_stret`，以 `d0/d1` 做 double 乘法，直到
`0x101efba88..0x101efba98` 才 `fcvt` 成 float 写顶点；CSV2 在
`0x101efbf4c`、`0x101efbfdc` 使用同一序列。

两眼静态 UV 对有效行 `r<R` 使用：

```text
column      = (c % C)*S
remap_0 行  = S*(R-1-r)
remap_1 行  = H-1-r*S
u           = float((double(raw_x)/(sourceWidth-1))/100)
v           = float((double(raw_y)/(sourceHeight-1))/100)
```

CSV1 的额外 `r=R` 行不是实现推断：`0x101efba08..0x101efbac8` 先以 32 位
有符号式形成两个线性索引，再用
`bic index,index,index,asr #31` 把负数变成 0。代入 `r=R` 后两式必为负，
所以整条额外行确实读取两份 `remap[0]`。同一段在
`0x101efb9a0..0x101efbb3c` 明确以 `C-1`、`R-1` 作为模型 UV 分母，不能按
分配后的 `C+1,R+1` 归一化。

CSV1 索引遍历 `r=0..R-2,c=0..C`，每项仍写
`tl,bl,br,tl,br,tr`。`c=C` 会跨到下一行；额外顶点行保证最后一次跨行仍在
分配范围内。CSV2 的 `madd w24,w8,w25,w8` 同样 calloc
`(C+1)*(R+1)`，却只填前 R 行，最后一行的所有 float 保持 0；经度和模型
`u` 都除以 `C-1`，索引还故意以 `C` 为行跨度，单格序列为
`tl,bl,tr,tr,br,br`。`buildDjiPanoSphereCsvGrid` 与
`buildDjiPanoSphereCsv2Grid` 已分别保留这些异常布局；CSV2 API 仅用于版本
审计，不宣称产品当前会选择它。

## EIS CPU mesh 的已恢复范围

LensType 0 的基础射线使用网格端点，不使用像素中心：

```text
phi    = fma(y/(H-1), pi_float, -pi_float/2)
lambda = float(-pi_float + 2*pi_float*(x/(W-1)))
ray    = (cos(phi)*sin(lambda), sin(phi), cos(phi)*cos(lambda), 1)
```

LensType 1/2/3 并不改用另一套经纬网格，而是在标准射线进入相机投影前替换其
`y` 分量。`EisBase::initPart0` 从 arm64 slice 的 `__TEXT,__const` 拷贝一张
common 输入轴和当前 LensType 的一张输出轴，每张都是 121 个 little-endian
`float`，即 `0x1e4` 字节。已锁定的原始字节指纹如下：

| 表 | arm64 slice 文件偏移 | SHA-256 |
| --- | ---: | --- |
| common（精确为 0..120） | `0x344d7e0` | `bd6027cadbd48769ed300eeb688835f75fa48e813cda22a36a790e699b0d5a05` |
| LensType 1 | `0x344d418` | `9fad21f1bd68f232fe3c5daadfa49d90e17230273d35469136bdfa21e61a636d` |
| LensType 2 | `0x344d5fc` | `c3ba159233ca24f34603467716f6a8d67c712aebd2e30000518c883bd5239dc8` |
| LensType 3 | `0x344d9c4` | `e04f7ee9c24898b92bad21e1ffbf44a7acf2e3408e2d1532c5ffbeab34ddee99` |

令 `A` 为 common、`B` 为所选 LensType 表、`n=121`。产品
`findThetaOut(theta)` 的关键不是普通 double 线性插值，而是以下边界和收窄
顺序：

```text
first = 第一个满足 theta <= trunc(A[i]) 的 i；未找到时为 n
lo    = clamp(first-1, 0, n-1)
hi    = min(lo+1, n-1)
t     = (hi == lo) ? 0.0f
                   : float((theta-A[lo])/(A[hi]-A[lo]))

out = float(fma(double(B[lo]),
                1.0-double(t),
                double(float(t*B[hi]))))
```

最后一项先执行 float 乘法再提升为 double，不能把整个表达式改写成一次普通
double 插值。`A` 在该版本恰好都是整数，但搜索仍按产品的向零截断比较实现。

对标准射线 `(x,y,z,1)`，先以 float/FMA 顺序求
`r=sqrt(fma(x,x,z*z))`。slave 与 master 随后分别执行：

```text
theta_slave = float(double(float(atan2f(r,-y)*180.0f)) / pi)
theta_master = float(double(float(atan2f(r,+y)*180.0f)) / pi)

mapped = findThetaOut(theta)
signed_mapped = float((theta/abs(theta))*mapped)

slave.y = float(-double(r) /
                tan(double(signed_mapped)/180.0*pi))
master.y = float(+double(r) /
                tan(double(signed_mapped)/180.0*pi))
```

输出的 `x,z,w` 保持标准射线值。实现不增加产品没有的零值或 NaN 清洗。
`djiEisLensThetaTables1145` 已按 float 原始位保存四张表，
`buildDjiEisDualCameraPanoRays` 已恢复两眼不同的 `atan2f` 符号和 `y` 重建；
`buildDjiEisDualCameraCpuMesh` 因此接受 Pano LensType 0/1/2/3，只对其他枚举值
返回 `unsupported`。此前“私有表缺失、非零 LensType 必须 fail-closed”的结论
已经失效。

双相机输出为连续 `float2[W*H]`：slave 写
`[0,trunc(0.65H))`，master 写 `[trunc(0.35H),H)`，未写区域保持零。
Camera00 对应 master，Camera01 对应 slave。UV 分母均为
`sensorWidth-1`、`sensorHeight-1`，但产品先以 `scvtf` 收窄成 float，再提升
为 double 参与除法；大于 `2^24` 的传感器尺寸不能跳过这一级舍入。

当前实现还锁定：

- 外参的产品裸索引顺序和每个切片旋转矩阵的 0/1/2、4/5/6、8/9/10 读取；
- CamLensType 8 的五项 f-theta 径向模型与两项切向畸变；
- CamLensType 5 的 unified central 模型、`D=Z+xi` 无效分支、skew 和
  `computeFr` 的 0..9/通用分支；
- 产品 FMA 与 float 收窄顺序，包括切向平方和、type 5 skew，以及温度平滑；
- 两颗相机共同启用温补、`valid`、`-100` 阈值、NaN 行为、与 DirectionLock
  最近帧相差不超过 29 时的
  `fma(input,0.8,previous*0x1.9999999999998p-3)` 状态；previous 权重不是
  最近的 double `0.2`；
- Pano rolling 从上一轮 W×H UV 的 `.v` 生成 2400 张矩阵索引，以及产品有效
  的 1 轮/3 轮迭代和 level-2 静态缓存。该 API 明确不冒充连续相位的
  `derollingMapHex`。

## Pano rolling 层级与 level-2 cache

正式配置链已经闭合，但两个 renderer 入口使用的属性名不同：

- node-graph 路径：`filter_mika_panorama_init` 在
  `0x101e039a4..0x101e039b4` 把 `panorama.eis.derolling_level` 默认设为 1；
  `CreateLegacyPanoContext` 在 `0x101dfdf0c..0x101dfdf1c` 读取它，并在双视频
  输入时于 `0x101dfdfd4..0x101dfdff0` 强制写 0，最后在
  `0x101dfe910..0x101dfe914` 保存到 `PanoContext+0x3e0`。
  `MLTEisNode::process` 于 `0x101dd6654..0x101dd6660` 调用
  `setDeRollingLevel:`；`EisWrapper` 的 IMP `0x101ec3800` 只是保存该整数。
  `fetchRollingShutterCalibrationMeshForCamera` 随后把 getter 返回值作为
  `RollingShutterAsyncWorker::SetParam` 的 `w4`。
- legacy renderer 路径：`setEisDeRollingLevel:` 的输入实际来自
  `panorama.eis.performance_level`（读取点 `0x101e05800`/`0x101e0b82c`），
  不是上述 `derolling_level`；双视频输入也分别在
  `0x101e05bec..0x101e05c08`/`0x101e0c124..0x101e0c140` 强制为 0。
  `PanoRendererImpl` 的 IMP `0x101ef8670` 同时转发到 `EisWrapper` 和
  `PanoPipeline`；`PanoPipeline::fetchRollingShutterCalibrationMeshForCamera`
  再于 `0x101edd600..0x101edd62c` 把该值作为 AsyncWorker 的 `w4`。

两条正式路径最终都使用 `RollingShutterAsyncWorker`。`SetParam`
`0x101ec4210..0x101ec4218` 把 `w4` 保存到 worker `+0x10`，`process_task` 在
`0x101ec4d38`/`0x101ec4d78` 读取同一个请求值，并于
`0x101ec4d50`/`0x101ec4d90` 传给 master/slave ABI。`RollingShutterHelper`
的 `+0x298`/`workerThread` 虽能观察到相同的原样转发，但它的构造、setter 与
start 在主程序内没有调用交叉引用，应视为遗留不可达实现，不能冒充正式路径。
VideoMode 4 的 caller 只把元数据查询帧改为 0；它没有提前改写 level。

真正的层级归一化只发生在 `EisBase`：

```text
effective = (VideoMode == 4) ? 2 : requested

effective == 1  -> 静态起点 + 1 轮 rolling 迭代
effective == 2  -> 首次静态计算，之后复制 cache
其他任意值      -> 归一为 3，静态起点 + 3 轮 rolling 迭代
```

slave 入口 `0x101e21ed8..0x101e21eec` 与 master 入口
`0x101e22cac..0x101e22cbc` 都从 `EisBase+0x8b4` 读取 VideoMode，并把值 4
强制改为 level 2。请求 1/2 的分支分别位于
`0x101e21f68..0x101e21ffc` 和 `0x101e22d3c..0x101e22dd0`；其他值会显式写成
3。因此上层为双视频写入的请求值 0 在这个入口并不表示“关闭”，而是三轮分支。

level-2 cache 的行为刻意简单且反直觉：slave 指针位于 `EisBase+0x678`，master
指针位于 `+0x680`。`0x101e21f78..0x101e21ff4` 与
`0x101e22d4c..0x101e22dc8` 只在指针为空时按
`gridW*gridH*componentCount*4` 分配、清零并调用静态 CPU mesh；命中后只
`memcpy`。同一 EIS 区域对这两个字段的全部访问仅来自静态 getter、上述 level-2
分支和析构；析构 `0x101e27998..0x101e279b4` 才 free 并置空。由此可知：

- cache 作用域严格是 `EisBase 实例生命周期 × 相机侧`；
- 不存在 frame、温度、请求 level 或元数据 key，也不存在 seek/跨帧失效；
- 先走 level 1/3 不会填 cache，已填 cache 后切到 level 1/3 也不会清空；
- 下一次 level-2 命中会无条件返回首次捕获的静态 mesh 字节。

`DjiEisPanoRollingCpuMeshState`、`resolveDjiEisPanoRollingLevel` 与
`updateDjiEisPanoRollingCpuMesh` 已按这个生命周期实现。调用方只能在等价于
销毁/重建 `EisBase`（换流、换固定网格或换标定）的时机 reset；不能因为 seek
或温度变化自行增加产品不存在的 cache key。

## 尚未闭合且必须拒绝的范围

ordinary Main10 的正式像素拓扑现已恢复为
`RGBA16Float PanoRect → BGRA8 AI seam → 带 7 路 CPST 的 RGBA16Float
cylinder/global`；旧的 `uint16/257` 代理和 RGBA16 重建已退出本工具正式
路径。以下任一项未闭合仍会阻断最终增稳图像的端到端 1:1 声明：

1. `rgba64le` UNORM16↔half 与 ffmpeg BT.709/P010 是测试工具边界适配，
   尚无 Studio 解码器、Metal 上传、色彩管理和编码器的同源像素黄金图。
2. `--backend mnn` 为验收随包 `.bin` 而强制 MNN；Studio 应用默认的
   `--backend studio` 是 dInfer 优先，不能把两种后端路由混称为同一次执行。
3. cylinder CPST 已在直接 metallib 8×16 fixture 上做到 512/512 个 half
   位型一致，但 global fragment 的 `fast_*`/fast-math 和完整 8K
   off-center 采样还没有目标 GPU 全图黄金图。
4. 尚未取得使用同一解码像素、标定、元数据、运行时开关和色彩管理的
   DJI Studio Main10 最终帧/视频对照。

显式 `out_tex_format=0x8D76` 的条件 16UI color-adjust 仍是另一条独立
子分支；其 selector 7 纹理 ABI 与 rect16 的 2 纹理/9 缓冲 ABI 不一致，
不能用 type5/raw 参数替代。但该矛盾不属于 ordinary Main10 默认 half 路径。

此前列出的 CPU PanoRect mask/raster、Pano rolling、D/E 消费者和条件
16UI 基础 cylinder 子阶段已有独立证据：产品 shader 的 direct Metal
oracle、MTK sRGB mask 码值、240×120 triangle-strip raster、双 MRT 顺序、
8K RGBA16 实验融合、条件 16UI 基础 cylinder 与最终 rotate pass 均已验证。
ordinary Main10 的 16F/half 像素链及 CPST 子阶段已有上述独立证据，但这些
证据仍未闭合端到端色彩链。独立连续相位
`CameraModel::derollingMapHex/getQuaternionForSlice` 不是当前正式 Pano 2400
张矩阵整数索引路径，不再把它误列为本 OQ101 Pano 重放链的阻断项。

主程序中的 Pano pass 类位于 DJI Studio 可执行文件而非普通 framework。
当前通过版本锁定派生 bundle、直接 Metal oracle 和真实 OQ101 素材检查子链；
资源和已知 ABI 校验失败时拒绝回退；工具与产品最终像素的差异只写入可观察
日志，不因差异非零而中止。安全口径是明确标注
试验性及差异边界，而不是将最终输出标记为逐像素 1:1。

本次锁定的产品资源 SHA-256 为：

- `Stitcher-Mac.bundle/case_00/remap_0.bin`：
  `af501677d2258b8b3fc048a6d5d9cb7f6994d0d9bea7c79dd6da1560c4d71116`
- `Stitcher-Mac.bundle/case_00/remap_1.bin`：
  `cdd683e7ec46e2d3332f478ebeab328e98e18a9f5d635dbe6e8ecf81824a1a27`

- `pano.metallib`：
  `910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f`
- `eis.metallib`：
  `361c7ddddb277a8d251094871a51e75ba3be06ba1dd75112a9d1514101514abe`
