// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 域对外的连接能力。
//!
//! 设备指针只有 CUDA 自己能解引用，本域没有把它导出成 fd 或纹理的通道（那要
//! `cuMemExportToShareableHandle` / EGL interop，本 provider 未实现），所以
//! `can_export` / `can_import` 都是 no——**不是"暂不支持"，是这一端确实没有那条路**。
//!
//! 主机搬运是真的：`cuMemcpy2D` 两个方向都有实现，协商方据此在计划里插入显式的
//! `HostTransfer` 边并计入预算。

use pano_contracts::{
    Access, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDomainId, SampleType,
};
use pano_interop_negotiator::DomainInterop;

use crate::resource_pool::CUDA_DOMAIN;

/// 这个域里有对应排布的格式。与资源池能分配的那一组**必须一致**。
fn representable(image: &ImageDescriptor) -> bool {
    if !image.valid() {
        return false;
    }
    if image.channels == ChannelOrder::Yuv420SemiPlanar {
        return image.height % 2 == 0
            && (image.sample == SampleType::Unorm8 || image.sample == SampleType::Unorm16);
    }
    matches!(
        (image.sample, image.channels),
        (SampleType::Unorm8, ChannelOrder::Rgba | ChannelOrder::Bgra)
            | (
                SampleType::Unorm16 | SampleType::Float16,
                ChannelOrder::Rgba
            )
            | (SampleType::Float32, ChannelOrder::Rgba | ChannelOrder::Rg)
    )
}

/// CUDA 域的协商 adapter。
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaDomainInterop;

impl DomainInterop for CudaDomainInterop {
    fn domain(&self) -> ResourceDomainId {
        CUDA_DOMAIN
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
        _image: &ImageDescriptor,
        _layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        false
    }

    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }

    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }
}
