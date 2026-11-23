// SPDX-License-Identifier: LicenseRef-Proprietary

//! 平台专用后端路由模块（严格 crate 内部私有，上层不可见）。

#[cfg(target_vendor = "apple")]
mod apple;

#[cfg(not(target_vendor = "apple"))]
mod generic;

mod pano_bridge;

use crate::traits::PlatformRuntime;

/// 创建当前平台最优运行时实例。
#[must_use]
pub(crate) fn create_default_runtime() -> Box<dyn PlatformRuntime> {
    #[cfg(target_vendor = "apple")]
    {
        Box::new(apple::ApplePlatformRuntime::new())
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        Box::new(generic::GenericPlatformRuntime::new())
    }
}
