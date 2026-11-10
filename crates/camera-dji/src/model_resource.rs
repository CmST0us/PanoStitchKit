// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio 1.2.11 dInfer 的 Core ML 资源解码。
//!
//! 这些字节是**模型的图与权重，不是可执行的 DJI 库**。固定的 16 字节 key 与被锁定
//! 版本里 `CoremlExecutorWrapper::LoadEncryptModel` 的那把一致，并且在 1.2.11 八个
//! `HighPrecision` 模型包的全部 40 个文件（解出 33,646,611 字节）上核对过。
//!
//! 它住在 DJI 这个插件里而不是平台层：资源的封装格式属于产出它的那个产品，而
//! "用 Core ML 跑模型"不该认识任何一家的格式。也不住在某一个配方里：两条链都要它，
//! 放在其中一个里，另一个就得链它或者抄一份。

use pano_core::{Error, ErrorCode, Result, domain};

const KEY: [u8; 16] = [
    0x63, 0x24, 0x32, 0x42, 0x21, 0x36, 0x44, 0x3f, 0x56, 0x4a, 0x70, 0x36, 0x48, 0x61, 0x63, 0x75,
];

/// 解码一份 dInfer 资源。
///
/// # Errors
///
/// 输入为空时返回 [`ErrorCode::InvalidArgument`]。
pub fn decode_dinfer_resource(encoded: &[u8]) -> Result<Vec<u8>> {
    if encoded.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "dInfer 资源不能为空",
        ));
    }
    // 原生实现用 NEON 的 sub.16b，标量尾巴也一样——两者都是模 256 相减。
    Ok(encoded
        .iter()
        .zip(KEY.iter().cycle())
        .map(|(byte, key)| byte.wrapping_sub(*key))
        .collect())
}
