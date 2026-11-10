// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 域对外的连接能力。
//!
//! **它的回答依赖这台机器**，这正是"两端各自确认"的意义：
//!
//! - `can_import` 要问 EGL 有没有 `EGL_EXT_image_dma_buf_import`。板子上有（Mali /
//!   Panfrost），桌面驱动上常常没有。
//! - AFBC 还要 `..._import_modifiers`。只有基础导入时 AFBC **不能**退化成线性——那会
//!   得到一张错位的图。所以非线性布局要单独查询。
//! - `can_export` 是 no：把一张 GL 纹理导出成别人能直连的东西需要
//!   `EGL_MESA_image_dma_buf_export`，新树里没有走那条路。
//!
//! `can_import` 只对 DMA-BUF 排布的布局说 yes。别的 producer 的 token 意味着那块内存
//! 不是一个 fd，EGL 收不了它——而"收不了"必须在协商时说出来，不是在导入时。

use pano_contracts::{
    Access, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDomainId, SampleType,
};
use pano_interop_dmabuf::DMABUF_DOMAIN;
use pano_interop_negotiator::DomainInterop;

use crate::context::{GlesContext, GlesContextHandle};
use crate::dmabuf_import::query_dma_buf_import_support;
use crate::resource_pool::GLES_DOMAIN;

/// 这个域里有对应纹理格式的面。与资源池能分配的那一组一致。
fn representable(image: &ImageDescriptor) -> bool {
    if !image.valid() {
        return false;
    }
    match image.channels {
        ChannelOrder::Rgba | ChannelOrder::Bgra => {
            image.sample == SampleType::Unorm8 || image.sample == SampleType::Float16
        }
        ChannelOrder::Rg => image.sample == SampleType::Float32,
        ChannelOrder::R => image.sample == SampleType::Unorm8,
        // 半平面的 YUV 只能作为**导入**的外部纹理，不是这个池分配的格式。
        _ => false,
    }
}

/// GLES 域的 `DomainInterop`。见模块文档。
#[derive(Debug)]
pub struct GlesDomainInterop {
    context: GlesContextHandle,
}

impl GlesDomainInterop {
    /// 以上下文构造。能力查询要问它的 EGL display；上下文复位后所有查询答 no。
    #[must_use]
    pub fn new(context: &GlesContext) -> Self {
        Self {
            context: context.handle().clone(),
        }
    }
}

impl DomainInterop for GlesDomainInterop {
    fn domain(&self) -> ResourceDomainId {
        GLES_DOMAIN
    }

    fn can_export(
        &self,
        _image: &ImageDescriptor,
        _layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        false
    }

    fn can_import(
        &self,
        image: &ImageDescriptor,
        layout: &NativeLayoutToken,
        intended_use: Access,
    ) -> bool {
        if !self.context.ready() {
            return false;
        }
        // **导入的面只能被采样。** 作为 render target 用的话要的是这个池自己分配的纹理；
        // 把导入的外部纹理当 FBO 附件在 GLES 上是未定义的。
        if intended_use.contains(Access::DEVICE_WRITE) {
            return false;
        }
        if !image.valid() {
            return false;
        }
        let support = query_dma_buf_import_support(&self.context);
        if !support.basic_import {
            return false;
        }
        if layout.linear() {
            // 线性的 DMA-BUF：RGBA8 与半平面 YUV 都能导入（后者绑
            // `GL_TEXTURE_EXTERNAL_OES`）。
            return matches!(
                image.channels,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Yuv420SemiPlanar
            );
        }
        if layout.producer() != DMABUF_DOMAIN.name() {
            // 不是一个 fd，EGL 收不了它。
            return false;
        }
        // 非线性的 DMA-BUF 排布（AFBC）要 modifier 扩展。
        support.modifiers
    }

    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool {
        // `GlesResourceAccess::copy_to_host` 把纹理挂到 FBO 上用 glReadPixels 读。
        self.context.ready() && representable(image)
    }

    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool {
        self.context.ready() && representable(image)
    }
}
