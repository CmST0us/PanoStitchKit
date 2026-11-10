// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把一段用 `sampler2D` 采两眼的片元着色器改写成用 `samplerExternalOES` 采的版本。
//!
//! DMA-BUF 导入进来的 YUV 与 AFBC 面必须绑到 `GL_TEXTURE_EXTERNAL_OES`，而 GLSL 里外部
//! 纹理是另一种采样器类型——同一段着色器不能同时服务两者。
//!
//! ## 为什么是**改写**，不是另写一份
//!
//! 两个变体必须逐行对应：改了基础着色器而忘了改外部变体，结果是 DMA-BUF 路径与 host
//! 路径给出不同的画面，**而且不报错**。改写依赖源码里的两个锚点，所以两个锚点都显式
//! 校验，找不到就失败，不静默跳过。
//!
//! ## 裁剪与存储尺寸
//!
//! EGL 图像覆盖的是**整块存储**，`crop_left` / `crop_top` 没有告诉驱动。所以采样方必须
//! 自己换算：线性（NV12 / NV15）的 EGL 图像就是可见尺寸，uv 原样用；AFBC 的 EGL 图像是
//! 存储尺寸，要先在**可见坐标系**里把 uv 钳到像素中心，再加裁剪原点、除以存储尺寸。
//!
//! 改写后每个采样器多两个 uniform：
//!
//! - `<name>_visible`：vec4(可见宽, 可见高, cropLeft, cropTop)
//! - `<name>_storage`：vec2(存储宽, 存储高)；**线性布局填 (0, 0)**，它同时是"走线性
//!   分支"的标记。

use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::{Image, PixelFormat};

use crate::gl_api::{GlApi, check_gl_error};
use crate::gl_types::{GL_EXTENSIONS, GlUint};

/// 被改写的 master 采样器名。
pub const MASTER_SAMPLER_NAME: &str = "master_texture";
/// 被改写的 slave 采样器名。改写按 master、slave 的顺序逐个处理。
pub const SLAVE_SAMPLER_NAME: &str = "slave_texture";

const EXTERNAL_EXTENSION: &str = "GL_OES_EGL_image_external_essl3";

fn invalid_format(message: String) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidFormat, message)
}

fn rewrite_one(source: &mut String, name: &str) -> Status {
    // 顺序：先换采样调用，再换声明。
    //
    // 声明替换插进去的辅助函数体里也有一个 `texture(<name>,…)`，如果它还能匹配调用的
    // 锚点，就会被改成 `sample_<name>(<name>, …)`，着色器里出现无限递归。当前挡住它的
    // 是空格（锚点带逗号后的空格，辅助函数体不带），顺序是**不依赖格式**的那道防线。
    let sample = format!("texture({name}, ");
    let call = format!("sample_{name}(");
    let Some(mut at) = source.find(&sample) else {
        return Err(invalid_format(format!(
            "外部改写找不到 {name} 的采样调用锚点"
        )));
    };
    loop {
        source.replace_range(at..at + sample.len(), &call);
        let resume = at + call.len();
        match source.get(resume..).and_then(|rest| rest.find(&sample)) {
            Some(offset) => at = resume + offset,
            None => break,
        }
    }

    let declaration = format!("uniform highp sampler2D {name};");
    let Some(at) = source.find(&declaration) else {
        return Err(invalid_format(format!(
            "外部改写找不到 {name} 的采样器声明锚点"
        )));
    };
    // 钳位在**可见坐标系**里做，再加裁剪原点换算到存储坐标系。线性分支保持原样——它的
    // EGL 图像本来就是可见尺寸。
    let replacement = format!(
        "uniform highp samplerExternalOES {name};\n\
         uniform vec4 {name}_visible;\n\
         uniform vec2 {name}_storage;\n\
         vec4 sample_{name}(vec2 uv){{\n    \
         if({name}_storage.x==0.0)return texture({name},uv);\n    \
         vec2 p=clamp(uv*{name}_visible.xy,vec2(0.5),{name}_visible.xy-0.5);\n    \
         return texture({name},(p+{name}_visible.zw)/{name}_storage);\n}}"
    );
    source.replace_range(at..at + declaration.len(), &replacement);
    Ok(())
}

/// 把 `source` 改写成外部纹理版本。
///
/// 对每个采样器名，源码里必须同时存在声明 `uniform highp sampler2D <name>;` 与至少一处
/// `texture(<name>, ` 调用。改写还会在 `#version` 之后插入
/// `#extension GL_OES_EGL_image_external_essl3 : require`——源码里已经有就不重复插。
///
/// # Errors
///
/// 少任何一个锚点、或源码没有 `#version` 行时返回 [`ErrorCode::InvalidFormat`]——那说明
/// 基础着色器改动之后锚点失配了，静默跳过会让外部变体少改一处。
pub fn external_sampling_source(source: &str) -> Result<String> {
    let mut source = source.to_owned();
    for name in [MASTER_SAMPLER_NAME, SLAVE_SAMPLER_NAME] {
        rewrite_one(&mut source, name)?;
    }
    // 扩展指令要在 `#version` 之后。源码里已经有就不重复插——重复的 #extension 是合法的，
    // 但会让"这段源码从哪来"变得难说清。
    if !source.contains(EXTERNAL_EXTENSION) {
        let Some(first_line) = source.find('\n') else {
            return Err(invalid_format("外部改写需要源码带 #version 行".to_owned()));
        };
        source.insert_str(
            first_line + 1,
            "#extension GL_OES_EGL_image_external_essl3 : require\n",
        );
    }
    Ok(source)
}

/// 这台机器是否支持外部纹理的 ESSL3 采样。
///
/// **必须在改写之前问**：缺这个扩展时改写出来的着色器编译不过，错误信息是一句语法错误，
/// 与"这台机器不支持"毫无关联。
#[must_use]
pub fn external_sampling_supported(api: &GlApi) -> bool {
    api.get_string(GL_EXTENSIONS)
        .is_some_and(|extensions| extensions.contains(EXTERNAL_EXTENSION))
}

/// 给改写后的 program 绑上裁剪与存储尺寸。
///
/// `name` 必须是 [`MASTER_SAMPLER_NAME`] 或 [`SLAVE_SAMPLER_NAME`]。线性布局写 (0, 0) 的
/// 存储尺寸——着色器按它选分支。
///
/// # Errors
///
/// program 为零或名字为空返回 [`ErrorCode::InvalidArgument`]；描述非法或 GL 报错时返回
/// 对应错误。
pub fn bind_external_sampling(api: &GlApi, program: GlUint, name: &str, image: &Image) -> Status {
    if name.is_empty() || program == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "外部采样绑定需要非零 program 与采样器名",
        ));
    }
    image.validate()?;
    let afbc = image.format == PixelFormat::AfbcYuv420_10bit;
    api.use_program(program);
    api.uniform_4f(
        api.get_uniform_location(program, &format!("{name}_visible")),
        image.width as f32,
        image.height as f32,
        image.crop_left as f32,
        image.crop_top as f32,
    );
    // 线性布局写 (0, 0)：它同时是"走线性分支"的标记，不是"尺寸未知"。
    api.uniform_2f(
        api.get_uniform_location(program, &format!("{name}_storage")),
        if afbc {
            image.storage_width as f32
        } else {
            0.0
        },
        if afbc {
            image.storage_height as f32
        } else {
            0.0
        },
    );
    check_gl_error(api, "绑定外部采样的裁剪与存储尺寸")
}
