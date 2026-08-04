# DJI Studio 1.1.45 SunGlarePass 对抗式恢复记录

## 结论

本记录针对 DJI Studio `1.1.45`（build `26798`）内置
`DualStitcher.framework` 的 SunGlare 预处理。结论有三点：

1. `SunGlarePass` 的宿主调度、模式路由、默认常量、纹理尺寸和活跃
   Metal kernel 像素语义已恢复，并已落地 CPU 参考实现。在
   `512×320 / low 128×64 / gamma 128×64` 的三组正式 GPU
   oracle 上，RGBA8 正常档、BGRA8 正常档和 RGBA8 low-level 的
   `U/D/G` 九个最终哈希均逐字节一致。
2. **普通 `PISFlowAi` 和 `PISFlowAi_Sep` 确实不会执行这个
   `SunGlarePass`。** 二进制中只有 `PISFlowAiAB` 和
   `PISFlowAiAB_Sep` 创建并调用该 pass。在同步
   `Stitcher::aiStitchSeams` 路由中，只有内部模式值为 `3` 时才调用
   `PISFlowAiAB::calcBidirection(..., sgGammaTex, enableSunGlare)`；其他 AI
   分支的 `PISFlowAi::calcBidirection(...)` 签名不带 gamma/SunGlare 参数。
3. 上一条不能推广为“所有非 AiAB 路径都不做防眩光”。
   `-[Stitcher simpleStitchSeams:...enableSunGlare:sgGammaTex:]`
   在 `0x4ce94–0x4ceb8` 会另行调用
   `PISFlowAB::calcSunGlare(src0,src1,nil,nil,enable,gamma,false,device=2)`。
   这是独立实现，不是本文恢复的 `SunGlarePass`；本记录不对其
   内部像素语义做 1:1 声明。

早期记录曾把半精度写回假定为 RNE，这一假设已被正式 GPU
逐 half 探针否定：该路径实测为 RTZ。本文后文保留对抗性数据、
中间纹理哈希和九个最终哈希。“逐字节 1:1”仅限文首版本和
本文明确的三组确定性 fixture，不外推为整个 DJI Studio 所有素材的
普遍证明。

## 样本身份与可追溯性

- DJI Studio：`CFBundleShortVersionString=1.1.45`，`CFBundleVersion=26798`。
- DJIStudio 主程序 SHA-256：
  `3e1de6610043d0d225fa6ed5819ff0d223159877909471d9e70719270912cb54`。
- DualStitcher 二进制 SHA-256：
  `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17`。
- `default.metallib` SHA-256：
  `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e`。
- 主要 ARM64 证据地址：`SunGlarePass` 初始化方法 `0x547c8`，
  完整 render `0x58558`，`PISFlowAiAB` 创建点 `0x31198`，
  `PISFlowAiAB_Sep` 创建点 `0x379ec`，同步 AI 路由分支
  `0x4df60`，AB 调用 `0x4dfd0`，普通 AI 调用 `0x4e0a0`。
- `SunGlarePass` 完整 Objective-C 实例大小是 `1088` 字节，runtime 可见
  `141` 个 ivar。独立 oracle 通过官方 getter 打印其中 `77` 个纹理，
  不依赖猜测的结构体投影。

## 创建常量与模式路由

### 唯一创建点

对 DualStitcher ARM64 全文搜索 `Objc class ref: SunGlarePass` 只得到两处：

| 持有者 | 创建点 | 存储偏移 | render 调用点 |
|---|---:|---:|---:|
| `PISFlowAiAB` | `0x31198` | `+0x688` | `0x35838` |
| `PISFlowAiAB_Sep` | `0x379ec` | `+0x590` | `0x3c178` |

`PISFlowAi::calcBidirection(up, down, flow1, flow2, ..., bool)` 和
`PISFlowAi_Sep::calcBidirection(...)` 的 C++ 签名都不含 gamma 纹理或
SunGlare 布尔值。AB 两类的签名则额外含 `gamma texture + bool`。
这与两处唯一创建点互相印证。

“唯一创建点”只是对 `SunGlarePass` Objective-C 类引用的结论。
simple stitch 路由在 `0x4ce94–0x4ceb8` 还会经
`PISFlowAB::calcSunGlare` 下传 `enableSunGlare` 和 gamma；它没有创建这个
pass，因此不与上述类引用搜索矛盾。

### 应用传入的初始化参数

私有初始化方法的 runtime 类型编码为：

```text
@80@0:8@16@24@32f40f44i48i52i56i60i64i68Q72
```

对应选择子：

```objc
initWithDevice:library:commandQueue:ssim_eps:ssim_c:
kernel_min:kernel_max:sg_on:use_ai:resolution_w:
resolution_h:pixelFormat:
```

两个 AB 构造器使用完全相同的配置规则：

| 参数 | 无配置默认值 | 来源/备注 |
|---|---:|---|
| `ssim_eps` | `1.0f` | `/Tmp/params.json` 键 `ssim_eps` 可覆盖 |
| `ssim_c` | `0.001f` | 键 `ssim_c` 可覆盖 |
| `kernel_min` | `5` | 键 `kernel_min` 可覆盖 |
| `kernel_max` | `8 - low_level` | 先取正常 `8`/低档 `7`，键 `kernel_max` 可覆盖 |
| `sg_on` | `0` | 键 `sg_on` 可覆盖；帧级 `enableSG:` 会再覆盖 |
| `use_ai` | `1` | 两个产品创建点都硬编码为 `1` |
| `resolution_w/h` | 拼接上下文宽高 | 不是 low/gamma 尺寸 |
| `pixelFormat` | 现有 CVMetal 纹理的格式 | 产品路径观察为 `BGRA8Unorm(80)` |

配置文件路径是大写 `T` 的绝对路径 `/Tmp/params.json`。键值既接受
`NSNumber` 也接受字符串，字符串经 `NSNumberFormatter` 转换。DJI Studio
设置对象 `+0x79` 的字段对应 MLT 键
`panorama.stitcher.sun_glare_low_level`。

初始化时 `scaleFactor=(resolution_w/7680.0)*(292.0/30.0)`；首次
`ensureScaleResources...` 会将它覆盖为先做整数除法的
`float(up.height / upLow.height)`。在该版本后续 render 反汇编中未见该值被读取。

### 帧级路由

`PISFlowAiAB::calcFlow` 和 `_Sep::calcFlow` 的帧级步骤一致：

1. 下采样两路全尺寸 seam。
2. 调用 `[sunGlarePass enableSG:enableSunGlare]`。
3. 仅在 `enableSunGlare != 0 && sgGammaTex != nil` 时调用：

   ```objc
   renderWithUp:down:upLowTex:downLowTex:gammaVTex:cmdBuf:
   ```

4. `render` 入口再检查 `sg_on`，为假则在编码任何 GPU 阶段前直接返回。

AB 普通版传入对象内 `+0x90/+0x98` 的两张 low 纹理和上下文
`+0x30` 的 command buffer；Sep 版传入 `+0x88/+0x90` 和上下文
`+0x38` 的 command buffer。

## 输入、输出与资源尺寸

定义：

- 全尺寸上/下 seam 为 `U,D`，尺寸 `W×H`。
- 低分辨率上/下 seam 为 `UL,DL`。
- 调用者 gamma 纹理为 `G`，尺寸 `GW×GH`。
- `HW = use_ai ? 292 : H`，`GH4 = floor(GH/4)`。

输入 `U,D,UL,DL` 必须具有相同的颜色格式语义。当前产品路径是
`BGRA8Unorm`，研究 oracle 额外支持 `RGBA8Unorm`。`G` 由 `updateGamma`
完整覆写。render 也会修改 `U,D`：先写入临时 `up_update_out/dn_update_out`，
再 blit 回原输入纹理。

首次 ensure 的主要纹理如下：

| 纹理组 | 尺寸 | 格式 |
|---|---|---|
| `upDS,dnDS` | `GW×30` | 输入颜色格式 |
| `alphaTex,wTex` | `W×HW` | `R16Float` |
| `upTexdownsample,lowTexdownsample` | `W×HW` | 输入颜色格式 |
| `delta,meanNum,meanNumClip,sim,wDDC` | `GW×30` | `R16Float` |
| `wwDD,meanWwDD` | `GW×30` | `RG16Float` |
| `wS1,wS2,均值/方差/协方差,tar,wSD,gammaTmp` | `GW×30` | `RGBA16Float` |
| `gammaTex,gamma_low_whole` | `GW×GH` | `RGBA16Float` |
| `gammaCp,gammaCp2,meanGammaTmp,gamma_low_whole_hd4` | `GW×GH4` | `RGBA16Float` |
| `gamma_low_stripe` | `GW×30` | `RGBA16Float` |
| `ai_cutTex` | 固定 `789×78` | `RGBA16Float` |
| 全尺寸更新输出 | `W×H` | 输入颜色格式 |
| 水平 wrap/integral scratch | `(GW+510)×30` 或 `(GW+510)×GH` | `R16/RGBA16Float` |

所有运行时内部纹理都观察为 `storageMode=Private(2)`、
`usage=ShaderRead|ShaderWrite|RenderTarget(0x7)`。

资源分配有一个重要的版本行为：只要 `gamma_low_stripe` 已经存在，
ensure 就不会因新输入尺寸重新分配。因此一个 pass 实例必须固定使用
第一帧的 `W,H,GW,GH`，改尺寸后继续调用不安全。

反汇编可直接得出的最小约束：

- AI 路径会中心裁取 `292` 行，所以 `H >= 292`。
- low 路径固定拷贝 `30` 行，所以 low 高度 `>= 30`。
- `U,D` 必须同尺寸；AI 路径要完整初始化 `upDS,dnDS`，low 宽度还应
  `>= GW`。宿主容许更小宽度，但只拷贝 `min(low.width,GW)`，右侧剩余私有纹理区域未被该 blit 写入。
- `GH4=floor(GH/4)` 必须非零，所以 `GH >= 4`。
- 水平环绕的最大半径必须小于源宽。正常序列最大 `K=255`
  要求 `GW >= 128`；low-level 最大 `K=127` 要求 `GW >= 64`。
- stripe 水平 kernel 有 `2048` 元素的静态 threadgroup 数组，对每个
  `K` 要求 `GW + 2*floor(K/2) <= 2048`。产品预分配的
  `GW+510` scratch 给出更保守的 `GW <= 1538`边界，宿主代码本身没有显式报错。
- AI 最终会把 gamma 全宽复制进固定 `789×78` 的 `ai_cutTex`，
  因此参考实现对 AI 路径额外明确要求 `GW <= 789`，避免复制越界。

## 宿主编码顺序

### 公共前处理

1. 检查 `sg_on`，ensure 资源，将 command buffer label 设为 `SunglarePass`。
2. AI 路径：
   - 从 `U,D` 中心裁 `292` 行到内部全尺寸条带。
   - 从 `UL,DL` 中心裁 `30` 行到 `upDS,dnDS`，宽度为
     `min(low.width,GW)`。
3. 非 AI 路径：用 `vs_main + fs_bilinear` 全屏 render pass 将
   low 上/下图缩放到 `GW×30`。`fs_bilinear` 实际读取
   `sample(src, float2(u,1-v))`；该处传入线性 sampler，地址模式是
   `clampToEdge(0)`。
4. 运行 `alpha_w_real_cs`，宿主 uniform 固定为：
   `{blendEraseRatio=0, topBottomCutRatio=0.3,
   thresholdNorm=128/255, mode=use_ai}`。
5. render 期间将活跃条带指针别名到 `upDS,dnDS`。将 alpha 条带线性
   resize 到 `GW×30`，将 w 条带最近邻 resize 到 `GW×30`。
6. `mixUpDownCanvasToI(upLow,downLow,alphaLow -> I_low)`。
7. `buildConstantsC2Canvas(upLow,downLow,alphaLow,wLow -> delta,wwDD,wS1,wS2)`。

### 逆向多尺度：建立 SSIM 相似度

核序列是 `K=2^e-1`。正常配置为从小到大
`[31,63,127,255]`，low-level 为 `[31,63,127]`。对第 `i` 个 `K`：

1. `i==0`：对 `wwDD,wS1,wS2` 做真实 `K×K` box mean，得到
   `meanWwDD[0],meanWUp,meanWDn`。`kernelClampK` 还会生成
   `meanNumClip`，但后续活跃 render 未再读取它。
2. `i>0`：
   - `meanWwDD[i]=kernel_fast_box_r1(meanWwDD[i-1], k=K-1,
     k_sum=4)`。
   - `meanWUp=kernel_fast_box(wS1, k=K-1, k_sum=4)`。
   - `meanWDn=kernel_fast_box(wS2, k=K-1, k_sum=4)`。

   后两项每层都从原始 `wS1/wS2` 读取，而不是从前一层均值读取；
   这是产品的确切行为。
3. `normalize_box_var` 生成两路局部均值 `muUp,muDn`。
4. 依次执行 `kernel_var(channel=0)`、`kernel_var(channel=1)`、
   `kernel_cov`，用一张 RGBA scratch 的 R/G/B 保存上方差、下方差、
   协方差。
5. 对该 scratch 做 `K×K` box mean，然后 `kernel_sim(c=ssim_c)`
   生成 `sim[i]`。

### 正向多尺度：累加 gamma

以从大到小的序列执行：正常 `[255,127,63,31]`，low-level
`[127,63,31]`。每层使用对应的 `sim[i]` 和 `meanWwDD[i]`：

1. `SGCutImgSingleBlit(flag=false)` 将当前 `gammaCp` 的中心条带复制到
   `gamma_low_stripe`。条带高度为
   `round(source.width * 292 / 7680)`，并被源/目标高度裁剪。
2. `kernel_tar`生成当前残差 `tar`。
3. `kernel_w_s_delta_tar` 生成 `wSD`，再做 `K×K` box mean 得
   `meanWSD`。
4. `kernel_clamp` 从 `meanWwDD[i].g` 生成 `wDDC`。
5. `kernel_gamma_tmp(eps=ssim_eps)` 生成 `gammaTmp`。
6. 将 `gammaTmp` 按
   `round(gamma_hd4.width * 292 / 7680)` 的中心带裁剪/零填充到
   `gamma_low_whole_hd4`。
7. 对 `gamma_low_whole_hd4` 做 `K×K` box mean 得 `meanGammaTmp`。
8. `gammaCp2=gammaCp+meanGammaTmp`，然后 `gamma_cp(gammaCp2 -> gammaCp)`。

`gammaCp` 和 `gamma_low_whole_hd4` 在进入循环前都被清零。

### 最终输出

1. `updateGamma(gammaCp -> G)`。AI 分支 uniform `invert=1`，非 AI 分支
   `invert=0`。
2. AI 分支用 `SGCutImgSingleBlit(flag=true)` 将 `gammaCp` 中心 `78`
   行复制到固定 `789×78` 的 `ai_cutTex`；非 AI 分支用
   `flag=false` 复制到 `gamma_low_stripe`。
3. `updateI` 用上一步的 gamma 更新全尺寸 `U,D`。AIR 中该 kernel
   没有读取 `invert` uniform，也没有读取传入的 `alphaTex`；两者是死参数。
4. blit 更新结果回调用者的 `U,D`。

## 活跃 Metal kernel 像素语义

下文的坐标边界判断、通道写入和常量均来自提取后的 AIR/LLVM IR，
不是从输出图像反推。设：

```text
lum(v) = 0.114*v.r + 0.587*v.g + 0.299*v.b
```

注意该权重顺序是 `R=0.114,G=0.587,B=0.299`，不可自行换成常见 RGB
顺序的亮度系数。

### alpha 与权重

`alpha_w_real_cs(maskL[0],maskR[1],alpha[2],w[3],AlphaWUniforms[buffer0])`
只使用 `(x,0)` 的线程，每个 x 串行扫描整列 y：

1. 先将该列 alpha/w 清为 `(0,0,0,1)`。
2. 对于 `maskL.a > 128/255 && maskR.a > 128/255` 的 y，将 `w.r=1`，
   并记录首尾重叠行。无重叠时保持全零 R 通道并返回。
3. 外层中心窗口半高是
   `floor(round(width*292/7680)/2)`，与实际重叠首尾取交集。
   两侧再裁掉 `floor(span*blendEraseRatio)`；产品传 `0`，所以不裁。
4. 内层中心窗口半高是
   `floor(round(width*146/7680)/2)`，再与上一步区间取交集。
5. `mode=1`（AI）时，alpha.r 在内区间上方为 `0`，区间内为
   `(y-start)/(end-start)`，下方为 `1`。`mode=0` 则上方为
   `1`，区间内为 `1-(y-start)/(end-start)`，下方为 `0`。

uniform 中偏移 `+4` 的 `topBottomCutRatio=0.3` 在 AIR 中从未加载，是死字段。

### 基础合成与常量

- `mixUpDownCanvasToI(up[0],down[1],alpha[2],I[3])`：
  `I.rgb = alpha.r*up.rgb + (1-alpha.r)*down.rgb`，`I.a=1`。
- `buildConstantsC2Canvas(up[0],down[1],alpha[2],w[3],delta[4],wwDD[5],wS1[6],wS2[7])`：

  ```text
  delta.r = alpha.r - 0.5
  wwDD.rg = (w.r, w.r*delta.r*delta.r)
  wS1 = (w.r*up.rgb,   1)
  wS2 = (w.r*down.rgb, 1)
  ```

- 已保留但当前 render 未走的旧 canvas kernel：
  `buildAlphaCanvas` 以 `y<height/2` 生成 1/0 alpha；
  `blitUpSmallToCanvasTop` 从顶部放置源；
  `blitDownSmallToCanvasBottom` 从 `dstH-srcH` 开始放置源。

### box 过滤器族

`StripeBoxParams` 的 28 字节布局为：

```text
int width, height, kx, ky, rx, ry, normalize
```

对高度小于 `60` 的条带，宿主调用
`stripe_box_h_{r1,rgba}` 再调用 `stripe_box_v_{r1,rgba}`：

- x 方向是环绕边界，窗口为包含两端的 `2*rx+1=kx`。
- y 方向不环绕，越界行被略过。
- `normalize!=0` 时除以 `kx * 当前 y 位置的有效行数`；否则保留和。
- R1 变体处理 R/RG 有效通道，RGBA 变体处理四通道。

对更高纹理，宿主使用以下等价语义的积分图路径：

```text
build_horizontal_wrap_{r1,rgba}
-> prefix_sum_horizontal_{r1,rgba}
-> prefix_sum_vertical_{r1,rgba}
-> box_from_integral_{r1,rgba}
```

`BoxParams2D` 的 20 字节布局为
`{width,height,kx,ky,normalize}`。该路径与上述 stripe 路径一样：
x 环绕、y 截断、可选除以实际样本数。

`kernel_fast_box(src[0],dst[1],k[buffer0],k_sum[buffer1])` 不是完整 box：
令 `r=floor(k/2)`，只读取 `(x±r,y±r)` 四个角。x 使用真正取模环绕，
y 夹到 `[0,H-1]`，RGB 除以 `k_sum`，A 强制为 `1`。
R1 变体对 RG 执行同样运算，然后将两通道都夹到
`[1/(k+1)^2,1]`，BA 写 `0`。宿主传 `k=K-1,k_sum=4`。

### 均值、方差和 SSIM

- `normalize_box_var(sum[0],denom[1],mu[2])`：
  `mu.rgb=sum.rgb/max(denom.r,1e-6)`，`mu.a=1`。
- `kernel_var(w[0],s[1],mus[2],scratchIn[3],scratchOut[4],channel[buffer0])`：
  计算 `lum(w.r*(s.rgb-mus.rgb)^2)`，`channel=0/1` 时分别写 scratch
  的 R/G，保留其他方差/协方差通道，A 写 `1`。
- `kernel_cov(w[0],s1[1],mu1[2],s2[3],mu2[4],scratchIn[5],scratchOut[6])`：
  将 `lum(w.r*(s1.rgb-mu1.rgb)*(s2.rgb-mu2.rgb))` 写 B，保留 RG，A 写 `1`。
- `kernel_sim(cov[0],num[1],sim[2],c[buffer0])`：

  ```text
  sim.r = (2*cov.b + num.r*c) / (cov.r + cov.g + num.r*c)
  sim.gba = 0
  ```

- `kernelClampK` 将均值 R 夹到 `[1/K^2,1]`，但当前生成的
  `meanNumClip` 未被后续活跃阶段使用。

### gamma 求解

- `kernel_tar(s1[0],s2[1],I[2],gamma[3],delta[4],tar[5])`：

  ```text
  tar.rgb = 0.5*(s1.rgb+s2.rgb)
            - (sample_nearest_normalized(I).rgb + gamma.rgb*delta.r)
  tar.a = 1
  ```

  采样坐标是 `(gid+0.5)/tar.size`。独立 GPU 探针已确认这个内嵌
  sampler 是最近邻，不是线性。
- `kernel_w_s_delta_tar(w[0],tar[1],delta[2],wSD[3])`：
  `wSD.rgb=w.r*tar.rgb*delta.r`，A 写 `1`。
- `kernel_clamp(meanWwDD[0],wDDC[1])`：
  `wDDC.r=clamp(meanWwDD.g,1e-4,1)`。
- `kernel_gamma_tmp(meanWSD[0],wDDC[1],sim[2],out[3],eps[buffer0])`：

  ```text
  penalty = eps * clamp((1-sim.r)^2, 1e-4, 1)
  out.rgb = meanWSD.rgb / (wDDC.r + penalty)
  out.a = 1
  ```

- `gamma_add(a[0],b[1],out[2])`：RGB 相加，A 强制为 `1`。
- `gamma_cp(src[0],dst[1])`：复制 RGB，A 强制为 `1`。

### 展开 gamma 与修改原图

`updateGamma(src[0],dst[1],GammaUniforms{invert}[buffer0])` 不做水平缩放：
`sx=clamp(x,0,srcW-1)`。令：

```text
start = clamp(dstH/2-srcH/2, 0, dstH-1)
end   = clamp(start+srcH-1, 0, dstH-1)
lo=min(start,end), hi=max(start,end)
```

- `y<=lo`：读源第 `0` 行，乘 `lo==0 ? 1 : y/lo`。
- `lo<y<hi`：
  `sy=round((srcH-1)*(y-lo)/max(hi-lo,1))`。
- `y>=hi`：读源最后一行，当 `dstH-1-hi>0` 时乘
  `1-(y-hi)/(dstH-1-hi)`，否则乘 `1`。
- 衰减作用于整个 RGBA，因此 gamma 输出 alpha 也是坡度。
  `invert!=0` 只反转 RGB 符号，不反转 alpha。

`updateI(gamma[0],up[1],down[2],GammaUniforms[buffer0],alpha[3],upOut[4],downOut[5])`：

```text
g = sample_linear_normalized(gamma, (gid+0.5)/up.size)
upOut.rgb   = up.rgb   + 0.5*g.rgb
downOut.rgb = down.rgb - 0.5*g.rgb
upOut.a=up.a, downOut.a=down.a
```

独立 GPU 探针确认该内嵌 sampler 是线性。`GammaUniforms` 和
`alpha[3]` 在该版 AIR 中均未加载。

## 可复现 oracle

### 编译和执行

```bash
xcrun clang++ -std=c++17 -fobjc-arc \
  tools/research_sun_glare_oracle.mm \
  -framework Foundation -framework Metal \
  -o /private/tmp/research_sun_glare_oracle

env \
  DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  /private/tmp/research_sun_glare_oracle inspect

env \
  DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  /private/tmp/research_sun_glare_oracle render

env \
  DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  /private/tmp/research_sun_glare_oracle probe-sampler
```

`inspect` 只 ensure 并打印内部纹理和 K 序列；`render` 使用确定性
RGBA8/BGRA8 图案执行完整 pass；`probe-sampler` 用 2 列 `[0,1]`
浮点 ramp 放大到 4 列，直接区分最近邻与线性采样。

默认尺寸是 `U,D=512×320`、`UL,DL=128×64`、`G=128×64`。
正式 GPU 基线与 CPU 对照程序中固定的 FNV-1a 64 如下：

| 配置 | U | D | G |
|---|---:|---:|---:|
| RGBA8，正常 | `0x575e625549f24a13` | `0xb058fc920f157464` | `0x27fded53d4479f25` |
| BGRA8，正常 | `0x7d5c8efcad45ea9c` | `0xe3658aed70377345` | `0x2a9032476c491105` |
| RGBA8，low-level | `0x3b071d23624cc618` | `0xfa18f4bcee2468b9` | `0x8c9ac5f2a4cd1945` |

gamma 的附加摘要也与 GPU 一致：RGBA8 正常档的逻辑 G 均值为
`0.454589844`，BGRA8 正常档为 `0.452880859`，low-level 为
`0.335449219`；三者 alpha 均值均为 `155.40625`。

同一命令连续运行两次的字节输出与哈希完全一致。采样器探针实测：

```text
kernel_tar: 0.000000 0.000000 1.000000 1.000000
updateI:    0.000000 0.250000 0.750000 1.000000
```

### CPU 正式对照

CPU 对照程序同时核对上表九个哈希，任一 U/D/G 不同都以非零
退出码失败：

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude \
  src/sun_glare.cpp tools/research_sun_glare_local.cpp \
  -o /private/tmp/research_sun_glare_local
/private/tmp/research_sun_glare_local
```

2026-08-01 复跑结果为三组 `U/D/G` 全部逐字节通过。该实现在
第一次成功 `render` 后锁定 `U/D`、`UL/DL`、gamma 的尺寸及
颜色格式；改几何前必须调用 `reset()`，与 DJI 只分配一次资源的
生命周期相对应。

一次性调用接口如下；连续帧应复用 `SunGlarePass` 实例：

```cpp
panostitchkit::SunGlareOptions options;
options.low_level = false;
auto result = panostitchkit::applySunGlare(
    upper, lower, upper_low, lower_low, gamma_width, gamma_height, options);
if (!result) {
    // 向上层传递 result.status()，不应在几何错误后继续拼接。
}
// result.value().upper / lower / gamma 分别是更新后的 U/D/G。
```

### 半精度舍入的对抗性证据

早期假定的 RNE 在第一个活跃中间纹理 `alphaTex` 就与 GPU
分歧。对正式 GPU 逐 half 探针后，141 个可覆盖输入中：

- RTZ 匹配 `141/141`；
- RNE 仅匹配 `73/141`；
- 例如 byte `44` 的精确 `44/255` 写入 binary16，GPU 为
  `0x3185`（RTZ），RNE 会得到 `0x3186`。

因此 CPU 实现在每一个 `R16/RG16/RGBA16Float` kernel 写回边界都做
binary32→binary16 RTZ，而不是只在最终输出前量化。这是对早期 RNE
结论的明确更正，正式 GPU oracle 优先。

`updateGamma` 的 UNorm alpha 还暴露了两个最后一位边界：通用
`lround` 在正式 fixture 的 `y=43` 和 `y=59` 会比 GPU 大 1。
GPU float 探针表明上坡 fast-div 偏向半格上方，下坡的减法落在半格下方；
对恒为 1 的 gammaCp alpha，参考实现分别用上坡 half-up、下坡
ties-to-even 的精确整数比值量化，消除了这两行差异。

`updateI` 最后剩下的分歧只有 RGBA8 正常档 `(x=28,y=64)` 的
G 通道 1 byte。定点 ramp 及目标点探针确认 Apple 纹理单元对
RGBA16Float 使用 8 位定点插值权重，并将采样结果落回 binary16
RTZ 网格。该点实测修正值为 `-0.0039215087890625`（half
`0x9c04`）；复现后 U/D 也与 GPU 逐字节相同。

### 中间纹理覆盖

在 RGBA8 正常档上，CPU 与 GPU 对以下活跃中间纹理的原始 half
字节做 FNV-1a 64，哈希一致：

| 阶段 | 哈希 |
|---|---:|
| `alphaTex` | `0x3d37e666b79cab25` |
| `wTex` | `0x81156fd1ac77afa5` |
| `alpha_stripe_low` | `0xe5b06984a1474025` |
| `w_stripe_low` | `0xbee329e2ed4586c5` |
| `I_stripe_low` | `0x9c2048fb4b565a65` |
| `deltaTex` | `0x8d5d0c41c6091b25` |
| `wwDDTex` | `0xe4930cd6788fb0e5` |
| `wS1Tex` | `0xac4a0db19be4ae8f` |
| `wS2Tex` | `0x970d436185c1b56f` |
| `meanWwDD[0..3]` | `0x445f073f360ca1cd`, `0x9ab866bfeb99e53d`, `0x52711c7536b6b485`, `0x723f0e8fd91f7425` |
| `sim[0..3]` | `0x6d5ba21bd871f9a5`, `0x6eb54d757f19651d`, `0xe0041e3fcc57cf65`, `0x5a1c45872260733d` |
| 最后 K=31 的 `gamma_low_stripe` | `0xb6316d30f3750e25` |
| 最后 K=31 的 `gamma_low_whole_hd4` | `0x2febeecb39f7078d` |
| 最后 K=31 的 `meanGammaTmp` | `0x645b4c762e2f0525` |
| 最后 K=31 的 `gammaCp` | `0xac60dff12836dd25` |
| `ai_cut` | `0xb1f608eb5c6390e5` |

runtime getter 暴露的整张 `gammaTmpTex` 属性哈希不同，但其中真正被裁到
`gamma_low_whole_hd4` 的 5 行活跃中心带与 GPU 一致，随后的
`meanGammaTmp`、`gammaCp` 和三张最终输出也全部一致。这更像是
私有 scratch 的未用行/后续覆写，因此本文不把整张 `gammaTmpTex`
属性哈希列为逐字节证据。

### AIR 提取

`default.metallib` 内每个 AIR 载荷有一个 magic 为
`de c0 17 0b` 的 20 字节封装头，`+12` 是 little-endian bitcode
字节数，`+20` 开始为 `42 43 c0 de` LLVM bitcode。复现命令：

```bash
python3 tools/research_metallib_air.py \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  --out /private/tmp/sunglare_air
```

工具实测提取 `159` 个 AIR 模块，同时保存 `.air.bc`、`.air.ll`
和带容器偏移/大小/哈希的 `manifest.tsv`。它使用 Xcode clang：

```bash
/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang \
  -S -emit-llvm -x ir input.air.bc -o output.air.ll
```

因此系统未安装可选 Metal Toolchain/没有 `metal-objdump` 已不是阻塞。

## CPU 实现边界

当前 CPU 实现已逐边界模拟中间 half RTZ、RGBA/BGRA 逻辑通道、
UNorm 夹取/量化、Apple 纹理单元的 8 位线性权重以及主要 FMA
求值顺序。对文中三组正式 fixture，验收标准已从“语义/容差”
提升为 U/D/G 逐字节对齐。

仍需保留以下范围边界：

1. AIR 带 `fast_math_enable` 和 `denorms_disable`。当前 fixture 已通过，
   但它们不能枚举所有非规格数、溢出、NaN 和所有 fast-div 边界。
2. 产品真实帧的 `UL,DL,sgGammaTex` 尺寸与内容由更上层 MNN/拼接
   管线产生。独立 pass oracle 已将 SunGlare 本身固定，要验证“整个应用
   对一条真实素材”，仍需上层使用同一输入并捕获这三张纹理。
3. simple stitch 中的 `PISFlowAB::calcSunGlare` 是另一条实现，
   本 CPU pass 只对齐 `PISFlowAiAB` / `_Sep` 持有的 `SunGlarePass`。
4. 该实现是版本私有 ABI。上述偏移、方法签名和 hash 只对文首指定的
   DJI Studio `1.1.45 (26798)` 样本成立。

因此准确的声明是：**SunGlarePass 在三组固定正式 oracle 上字节级
1:1**；不是“DJI Studio 全应用、所有路径和所有输入已被穷尽证明”。
