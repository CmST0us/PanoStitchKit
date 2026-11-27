// SPDX-License-Identifier: LicenseRef-Proprietary

//! 版本锁定的算法资源包布局，以及从它读出两张 `PanoRect` 遮罩。
//!
//! 这里只描述**可安全重定位的数据文件**。framework、dylib、metallib 不属于这个资源包
//! ——它们是 DJI 的编译产物，而这条链只依赖被提取出来的**素材**。
//!
//! ## 没有默认根
//!
//! 资源根为空时**不回退**到任何构建期常量：`Oq101Requirements::resource_root` 已经强制
//! 非空，而回退会让"这次用哪份素材"悄悄变成一个构建选项——同一台机器可以跑不同版本的
//! 资源，同一份资源也可以在不同机器上跑，把两者绑在一起就是把配置藏进编译。
//!
//! ## Studio 遮罩约定
//!
//! 这里直接采用 Studio 遮罩约定：`..._r...` 绑 master、`..._l...` 绑 slave、两路都按 UNORM
//! 采样（不过 sRGB EOTF）。旧实现里"先按早期旧版读、再交换两路并清掉 sRGB 采样"的中间
//! 一步没有消费者，不再保留。
//!
//! 路径以 UTF-8 字符串交出；解析出的实际路径不是 UTF-8 时报错，而不是交出一个有损转换
//! 后打不开的路径。

use std::path::{Path, PathBuf};

use pano_core::{Error, ErrorCode, Result, domain};

use crate::pano_rect::{PanoRectMaskPair, load_pano_rect_srgb_mask_gzip};

// OQ101 的两张遮罩是 3840×3840，OQ102 的是 1920×1920。**不是同一个常量**：用错一个
// 不会报错，解压长度校验会先失败，但失败信息会指向"文件坏了"而不是"机型选错了"。
const OQ101_MASK_DIMENSION: usize = 3840;
const OQ102_MASK_DIMENSION: usize = 1920;

const OQ101_MASTER_MASK: &str = "101_mask_fisheye_91_8_r.mtk-bgra8-srgb-r.bin.gz";
const OQ101_SLAVE_MASK: &str = "101_mask_fisheye_91_8_l.mtk-bgra8-srgb-r.bin.gz";
const OQ102_MASTER_MASK: &str = "102_mask_00.mtk-r8.bin.gz";
const OQ102_SLAVE_MASK: &str = "102_mask_01.mtk-r8.bin.gz";

/// 资源包内各对象的路径。
///
/// 以下全部是**已存在对象的 canonical 绝对路径**。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StudioResourcePaths {
    /// 资源根。
    pub root: String,
    /// `Stitcher-Mac.bundle/case_00`。
    pub stitcher_case_root: String,
    /// `case_00/ai_stitcher_model`。
    pub ai_model_root: String,
    /// `case_00/remap_0.bin`。
    pub remap0: String,
    /// `case_00/remap_1.bin`。
    pub remap1: String,
    /// `case_00/model_v1.0.1_96x960.bin`。
    pub legacy_mnn_model: String,
    /// `ml_fis.framework/Resources/model`。
    pub high_precision_model_root: String,
    /// `ml_fis.framework/Resources/cfg`。
    pub high_precision_config_root: String,
}

fn display(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn canonical(path: &Path, label: &str) -> Result<PathBuf> {
    std::fs::canonicalize(path).map_err(|error| {
        Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            format!("无法解析 {label} 的实际路径"),
        )
        .with("path", display(path))
        .with("reason", error)
    })
}

fn into_string(path: PathBuf, label: &str) -> Result<String> {
    path.into_os_string().into_string().map_err(|path| {
        Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            format!("{label} 的实际路径不是 UTF-8"),
        )
        .with("path", display(Path::new(&path)))
    })
}

/// 解析实际路径并核对类型；元数据读取失败报 I/O 错误，存在但类型不符报参数错误。
fn checked_kind(
    path: &Path,
    label: &str,
    want_directory: bool,
    kind_message: &str,
) -> Result<String> {
    let canonical = canonical(path, label)?;
    let matches = std::fs::metadata(&canonical).map(|metadata| {
        if want_directory {
            metadata.is_dir()
        } else {
            metadata.is_file()
        }
    });
    match matches {
        Ok(true) => into_string(canonical, label),
        Ok(false) => Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            format!("{label} {kind_message}"),
        )
        .with("path", display(&canonical))),
        Err(_) => Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            format!("{label} {kind_message}"),
        )
        .with("path", display(&canonical))),
    }
}

fn canonical_directory(path: &Path, label: &str) -> Result<String> {
    if path.as_os_str().is_empty() || !path.is_absolute() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            format!("{label} 必须是非空绝对路径"),
        )
        .with("path", display(path)));
    }
    checked_kind(path, label, true, "不存在或不是目录")
}

fn canonical_file(path: &Path, label: &str) -> Result<String> {
    checked_kind(path, label, false, "不存在或不是普通文件")
}

fn load_mask_pair(
    resource_root: &str,
    master_name: &str,
    slave_name: &str,
    dimension: usize,
) -> Result<PanoRectMaskPair> {
    let resources = resolve_studio_resources(resource_root)?;
    let case_root = Path::new(&resources.stitcher_case_root);
    let master = load_pano_rect_srgb_mask_gzip(
        &display(&case_root.join(master_name)),
        dimension,
        dimension,
    )?;
    let slave =
        load_pano_rect_srgb_mask_gzip(&display(&case_root.join(slave_name)), dimension, dimension)?;
    let mut pair = PanoRectMaskPair {
        camera_0_master: master,
        camera_1_slave: slave,
    };
    // Studio 的两路都按 UNORM 采样：**不过 sRGB EOTF**。派生文件里存的是
    // MTKTextureLoader 实际上传的码值，再过一次 EOTF 会让遮罩整体变亮。
    pair.camera_0_master.srgb_sampling = false;
    pair.camera_1_slave.srgb_sampling = false;
    Ok(pair)
}

/// 普通 Apple Core ML 模型的目录；仅在选择该后端时校验，不影响其他平台资源包。
///
/// # Errors
///
/// 资源包布局不成立、模型目录不存在或不是目录时失败。
pub fn resolve_studio_ordinary_model(resource_root: &str) -> Result<String> {
    let paths = resolve_studio_resources(resource_root)?;
    canonical_directory(
        &Path::new(&paths.ai_model_root).join("abc023476389def0.mlmodelc"),
        "普通 Core ML 模型",
    )
}

/// 解析并校验资源包的固定目录布局。
///
/// 只校验固定目录布局与文件类型，**不把"同名文件存在"冒充版本指纹校验**——指纹由
/// 构建期的 SHA256SUMS 校验负责。校验完成到使用结束之间，调用方不得替换或修改资源树。
///
/// 不搜索 /Applications、当前工作目录或环境变量，也不把其他版本当作回退。
///
/// # Errors
///
/// 资源根为空、不是绝对路径或任一固定对象缺失、类型不符时返回
/// [`ErrorCode::InvalidArgument`]；路径解析或元数据读取失败返回 [`ErrorCode::IoError`]。
pub fn resolve_studio_resources(resource_root: &str) -> Result<StudioResourcePaths> {
    if resource_root.is_empty() {
        // **不回退到构建期常量。** 见模块文档：回退会把"用哪份素材"藏进编译。
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "算法资源根必须显式给出，没有默认搜索路径",
        ));
    }
    let root = canonical_directory(Path::new(resource_root), "算法资源根")?;
    let canonical_root = PathBuf::from(&root);
    let case_root = canonical_root.join("Stitcher-Mac.bundle/case_00");
    let high_precision_root = canonical_root.join("ml_fis.framework/Resources");

    let stitcher_case_root = canonical_directory(&case_root, "Stitcher case_00")?;
    let ai_model_root = canonical_directory(&case_root.join("ai_stitcher_model"), "AI 模型根目录")?;
    let _mask_manifest = canonical_file(&case_root.join("mask_list.json"), "mask_list.json")?;
    // DJI Studio >= 1.2.30 已移除旧版未使用的 118 MB `remap_{0,1}.bin`；存在时解析 canonical 路径，缺失时留空兼容。
    let remap0 = if case_root.join("remap_0.bin").exists() {
        canonical_file(&case_root.join("remap_0.bin"), "remap_0.bin")?
    } else {
        String::new()
    };
    let remap1 = if case_root.join("remap_1.bin").exists() {
        canonical_file(&case_root.join("remap_1.bin"), "remap_1.bin")?
    } else {
        String::new()
    };
    let legacy_mnn_model = canonical_file(
        &case_root.join("model_v1.0.1_96x960.bin"),
        "model_v1.0.1_96x960.bin",
    )?;
    let high_precision_model_root = canonical_directory(
        &high_precision_root.join("model"),
        "HighPrecision 模型根目录",
    )?;
    let high_precision_config_root =
        canonical_directory(&high_precision_root.join("cfg"), "HighPrecision 配置根目录")?;
    Ok(StudioResourcePaths {
        root,
        stitcher_case_root,
        ai_model_root,
        remap0,
        remap1,
        legacy_mnn_model,
        high_precision_model_root,
        high_precision_config_root,
    })
}

/// OQ101 的两张 `PanoRect` 遮罩。
///
/// `101_mask_fisheye_91_8_r` 绑 master、`..._l` 绑 slave，两路都不过 sRGB EOTF。**两路
/// 绑反不会报错**，画面上下两半会互换遮罩。
///
/// # Errors
///
/// 资源包布局不成立或遮罩文件读取、解压失败时透传对应错误。
pub fn load_oq101_pano_rect_masks(resource_root: &str) -> Result<PanoRectMaskPair> {
    load_mask_pair(
        resource_root,
        OQ101_MASTER_MASK,
        OQ101_SLAVE_MASK,
        OQ101_MASK_DIMENSION,
    )
}

/// OQ102 的两张 `PanoRect` 遮罩。
///
/// `102_mask_00` 绑 master、`102_mask_01` 绑 slave，尺寸是 **1920×1920**（不是 OQ101 的
/// 3840），两路都不过 sRGB EOTF。
///
/// 与 OQ101 的绑定方向相反：生产侧按 01/00 命名，而 `PanoPipeline` 在绑定纹理时又换了
/// 一次——两次相反的换向抵消之后，这一路的文件名顺序与相机顺序是一致的，OQ101 那一路
/// 则不是。
///
/// # Errors
///
/// 同 [`load_oq101_pano_rect_masks`]。
pub fn load_oq102_pano_rect_masks(resource_root: &str) -> Result<PanoRectMaskPair> {
    load_mask_pair(
        resource_root,
        OQ102_MASTER_MASK,
        OQ102_SLAVE_MASK,
        OQ102_MASK_DIMENSION,
    )
}
