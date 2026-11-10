// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把 .rknn 文件整个读进内存。`RknnInference` 与 `RknnTensorSession` 共用。

use std::io::Read;
use std::path::Path;

use pano_core::{Error, ErrorCode, Result, domain};

/// 读一个模型文件。
///
/// 上限**不是随手定的**：没有上限的话一个被换成几百 MB 的文件会让进程在读取时就 OOM，
/// 而那看起来像是"模型太大"，不像是"文件不对"。`too_large` 是超过上限时的说明。
///
/// 读完之后还要确认真的到了文件尾：读的过程中文件被换掉时，只检查读成功会拿到一个前半
/// 段正确、后半段是旧内容的模型。
pub(crate) fn read_model_file(path: &Path, max_bytes: u64, too_large: &str) -> Result<Vec<u8>> {
    let shown = path.display();
    let not_regular = || {
        Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("模型必须是一个可读的普通文件：{shown}"),
        )
    };
    let metadata = std::fs::metadata(path).map_err(|_| not_regular())?;
    if !metadata.is_file() {
        return Err(not_regular());
    }
    let size = metadata.len();
    if size == 0 || size > max_bytes {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            format!("{too_large}{shown}"),
        ));
    }
    let Ok(size) = usize::try_from(size) else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            format!("{too_large}{shown}"),
        ));
    };
    let incomplete = || {
        Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "模型文件没有被完整读出，或读取期间发生了变化",
        )
    };
    let mut file = std::fs::File::open(path).map_err(|_| incomplete())?;
    let mut model = vec![0u8; size];
    file.read_exact(&mut model).map_err(|_| incomplete())?;
    let mut probe = [0u8; 1];
    match file.read(&mut probe) {
        Ok(0) => Ok(model),
        _ => Err(incomplete()),
    }
}
