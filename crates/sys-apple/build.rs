// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 bindgen 从 Apple SDK 头文件生成绑定。
//!
//! 只在 Apple 目标上生成；其他目标上 crate 为空。每个 feature 只追加它那组框架的
//! 头文件、允许列表与链接指令，所以一个只用 Objective-C 运行时的 provider 不会
//! 被顺带链接上 `VideoToolbox`。

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// 一组框架的绑定配置。
struct Group {
    /// 启用它的 cargo feature；`None` 表示始终启用。
    feature: Option<&'static str>,
    /// 包装头文件。
    header: &'static str,
    /// 允许生成的函数。
    functions: &'static [&'static str],
    /// 允许生成的类型。
    types: &'static [&'static str],
    /// 允许生成的变量与常量。
    vars: &'static [&'static str],
    /// 链接指令（`cargo:rustc-link-lib=` 之后的部分）。
    links: &'static [&'static str],
}

/// Objective-C 运行时。Metal 与 Core ML 都通过它发送消息。
const OBJC: Group = Group {
    feature: None,
    header: "wrapper_objc.h",
    functions: &["objc_getClass", "sel_registerName", "objc_msgSend"],
    types: &["id", "SEL", "Class", "BOOL"],
    vars: &[],
    links: &["dylib=objc"],
};

/// Foundation 只提供 Objective-C 类，没有 C 符号；Core ML provider 链接它。
const FOUNDATION: Group = Group {
    feature: Some("foundation"),
    header: "",
    functions: &[],
    types: &[],
    vars: &[],
    links: &["framework=Foundation"],
};

/// Core ML 同样只有 Objective-C 类。
const COREML: Group = Group {
    feature: Some("coreml"),
    header: "",
    functions: &[],
    types: &[],
    vars: &[],
    links: &["framework=CoreML"],
};

const CORE_FOUNDATION: Group = Group {
    feature: Some("core-foundation"),
    header: "wrapper_core_foundation.h",
    functions: &[
        "CFRetain",
        "CFRelease",
        "CFGetTypeID",
        "CFArrayGetCount",
        "CFArrayGetValueAtIndex",
        "CFBooleanGetValue",
        "CFDataGetTypeID",
        "CFDataGetLength",
        "CFDataGetBytes",
        "CFDictionaryGetTypeID",
        "CFDictionaryCreateMutable",
        "CFDictionaryGetValue",
        "CFDictionaryGetValueIfPresent",
        "CFDictionarySetValue",
        "CFNumberCreate",
        // C++ 的 `CFSTR("...")` 是编译期常量字符串，Rust 侧改用运行期创建。
        "CFStringCreateWithCString",
    ],
    types: &["CFRange", "CFNumberType", "CFStringEncoding"],
    vars: &[
        "kCFAllocatorDefault",
        "kCFBooleanTrue",
        "kCFBooleanFalse",
        "kCFTypeDictionaryKeyCallBacks",
        "kCFTypeDictionaryValueCallBacks",
        "kCFNumberSInt64Type",
        "kCFNumberDoubleType",
        "kCFStringEncodingUTF8",
    ],
    links: &["framework=CoreFoundation"],
};

const CORE_VIDEO: Group = Group {
    feature: Some("core-video"),
    header: "wrapper_core_video.h",
    functions: &[
        "CVBufferSetAttachment",
        "CVBufferRemoveAttachment",
        "CVPixelBufferGetWidth",
        "CVPixelBufferGetHeight",
        "CVPixelBufferGetPixelFormatType",
        "CVPixelBufferGetPlaneCount",
        "CVPixelBufferGetDataSize",
        "CVPixelBufferGetBaseAddress",
        "CVPixelBufferGetBytesPerRow",
        "CVPixelBufferGetBaseAddressOfPlane",
        "CVPixelBufferGetBytesPerRowOfPlane",
        "CVPixelBufferLockBaseAddress",
        "CVPixelBufferUnlockBaseAddress",
        "CVPixelBufferPoolCreate",
        "CVPixelBufferPoolCreatePixelBuffer",
        "CVMetalTextureCacheCreate",
        "CVMetalTextureCacheCreateTextureFromImage",
        "CVMetalTextureGetTexture",
    ],
    types: &[
        "CVReturn",
        "CVImageBufferRef",
        "CVPixelBufferRef",
        "CVPixelBufferPoolRef",
        "CVMetalTextureRef",
        "CVMetalTextureCacheRef",
    ],
    vars: &[
        "kCVReturnSuccess",
        "kCVPixelFormatType_64RGBAHalf",
        "kCVPixelFormatType_ARGB2101010LEPacked",
        "kCVAttachmentMode_ShouldPropagate",
        "kCVPixelBufferLock_ReadOnly",
        "kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange",
        "kCVPixelFormatType_420YpCbCr10BiPlanarFullRange",
        "kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange",
        "kCVPixelFormatType_420YpCbCr8BiPlanarFullRange",
        "kCVPixelBufferPixelFormatTypeKey",
        "kCVPixelBufferWidthKey",
        "kCVPixelBufferHeightKey",
        "kCVPixelBufferIOSurfacePropertiesKey",
        "kCVPixelBufferMetalCompatibilityKey",
        "kCVImageBufferColorPrimariesKey",
        "kCVImageBufferTransferFunctionKey",
        "kCVImageBufferYCbCrMatrixKey",
        "kCVImageBufferChromaLocationTopFieldKey",
        "kCVImageBufferChromaLocation_Left",
        "kCVImageBufferChromaLocation_Center",
        "kCVImageBufferChromaLocation_TopLeft",
        "kCVImageBufferChromaLocation_Top",
        "kCVImageBufferChromaLocation_BottomLeft",
        "kCVImageBufferChromaLocation_Bottom",
        "kCVMetalTextureUsage",
    ],
    links: &["framework=CoreVideo"],
};

const CORE_MEDIA: Group = Group {
    feature: Some("core-media"),
    header: "wrapper_core_media.h",
    functions: &[
        "CMTimeMake",
        "CMBlockBufferCreateWithMemoryBlock",
        "CMBlockBufferReplaceDataBytes",
        "CMBlockBufferCopyDataBytes",
        "CMBlockBufferGetDataLength",
        "CMFormatDescriptionGetExtension",
        "CMVideoFormatDescriptionCreateFromHEVCParameterSets",
        "CMVideoFormatDescriptionGetDimensions",
        "CMSampleBufferCreateReady",
        "CMSampleBufferDataIsReady",
        "CMSampleBufferGetDataBuffer",
        "CMSampleBufferGetFormatDescription",
        "CMSampleBufferGetPresentationTimeStamp",
        "CMSampleBufferGetDecodeTimeStamp",
        "CMSampleBufferGetDuration",
        "CMSampleBufferGetSampleAttachmentsArray",
    ],
    types: &[
        "CMTime",
        "CMTimeFlags",
        "CMSampleTimingInfo",
        "CMVideoDimensions",
        "CMVideoFormatDescriptionRef",
    ],
    vars: &[
        "kCMTimeInvalid",
        // `CMTIME_IS_NUMERIC` 是宏，Rust 侧用这些标志位展开。
        "kCMTimeFlags_Valid",
        "kCMTimeFlags_ImpliedValueFlagsMask",
        "kCMVideoCodecType_HEVC",
        "kCMSampleAttachmentKey_NotSync",
        "kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms",
        "kCMFormatDescriptionColorPrimaries_ITU_R_709_2",
        "kCMFormatDescriptionColorPrimaries_ITU_R_2020",
        "kCMFormatDescriptionColorPrimaries_P3_D65",
        "kCMFormatDescriptionTransferFunction_ITU_R_709_2",
        "kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ",
        "kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG",
        "kCMFormatDescriptionTransferFunction_sRGB",
        "kCMFormatDescriptionTransferFunction_Linear",
        "kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2",
        "kCMFormatDescriptionYCbCrMatrix_ITU_R_2020",
        "kCMFormatDescriptionYCbCrMatrix_ITU_R_601_4",
    ],
    links: &["framework=CoreMedia"],
};

const VIDEO_TOOLBOX: Group = Group {
    feature: Some("video-toolbox"),
    header: "wrapper_video_toolbox.h",
    functions: &[
        "VTPixelTransferSessionCreate",
        "VTPixelTransferSessionTransferImage",
        "VTSessionSetProperty",
        "VTSessionCopyProperty",
        "VTCompressionSessionCreate",
        "VTCompressionSessionPrepareToEncodeFrames",
        "VTCompressionSessionGetPixelBufferPool",
        "VTCompressionSessionEncodeFrame",
        "VTCompressionSessionCompleteFrames",
        "VTCompressionSessionInvalidate",
        "VTDecompressionSessionCreate",
        "VTDecompressionSessionDecodeFrame",
        "VTDecompressionSessionFinishDelayedFrames",
        "VTDecompressionSessionWaitForAsynchronousFrames",
        "VTDecompressionSessionInvalidate",
    ],
    types: &[
        "VTEncodeInfoFlags",
        "VTDecodeInfoFlags",
        "VTDecodeFrameFlags",
        "VTCompressionOutputCallback",
        "VTDecompressionOutputCallbackRecord",
    ],
    vars: &[
        "kVTPixelTransferPropertyKey_DestinationColorPrimaries",
        "kVTPixelTransferPropertyKey_DestinationTransferFunction",
        "kVTPixelTransferPropertyKey_DestinationYCbCrMatrix",
        "kVTEncodeInfo_FrameDropped",
        "kVTDecodeInfo_FrameDropped",
        "kVTDecodeFrame_EnableAsynchronousDecompression",
        "kVTDecodeFrame_DoNotOutputFrame",
        "kVTProfileLevel_HEVC_Main_AutoLevel",
        "kVTProfileLevel_HEVC_Main10_AutoLevel",
        "kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder",
        "kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder",
        "kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder",
        "kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder",
        "kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder",
        "kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder",
        "kVTCompressionPropertyKey_RealTime",
        "kVTCompressionPropertyKey_Quality",
        "kVTCompressionPropertyKey_ProfileLevel",
        "kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality",
        "kVTCompressionPropertyKey_MaxKeyFrameInterval",
        "kVTCompressionPropertyKey_ExpectedFrameRate",
        "kVTCompressionPropertyKey_AverageBitRate",
        "kVTCompressionPropertyKey_AllowFrameReordering",
        "kVTCompressionPropertyKey_ColorPrimaries",
        "kVTCompressionPropertyKey_TransferFunction",
        "kVTCompressionPropertyKey_YCbCrMatrix",
    ],
    links: &["framework=VideoToolbox"],
};

/// libdispatch 属于 libSystem，无需额外链接。
const DISPATCH: Group = Group {
    feature: Some("dispatch"),
    header: "wrapper_dispatch.h",
    functions: &["dispatch_data_create", "dispatch_release"],
    types: &["dispatch_data_t", "dispatch_queue_t"],
    vars: &[],
    links: &[],
};

const GROUPS: &[&Group] = &[
    &OBJC,
    &FOUNDATION,
    &COREML,
    &CORE_FOUNDATION,
    &CORE_VIDEO,
    &CORE_MEDIA,
    &VIDEO_TOOLBOX,
    &DISPATCH,
];

fn feature_enabled(feature: &str) -> bool {
    let name = format!(
        "CARGO_FEATURE_{}",
        feature.to_ascii_uppercase().replace('-', "_")
    );
    env::var_os(name).is_some()
}

/// SDK 根目录。优先 `SDKROOT`，否则问 `xcrun`。
fn sdk_root() -> Option<String> {
    if let Some(root) = env::var_os("SDKROOT") {
        return root.into_string().ok();
    }
    let output = Command::new("xcrun")
        .args(["--show-sdk-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn base_builder(sdk: Option<&str>) -> bindgen::Builder {
    let mut builder = bindgen::Builder::default()
        .use_core()
        .layout_tests(false)
        .generate_comments(false)
        .default_enum_style(bindgen::EnumVariation::Consts)
        // libdispatch 的析构参数是 block 指针；bindgen 把它们当作不透明指针。
        .clang_arg("-fblocks");
    if let Some(sdk) = sdk {
        builder = builder.clang_arg(format!("-isysroot{sdk}"));
    }
    builder
}

fn write(bindings: &bindgen::Bindings, out: &Path, name: &str) -> bool {
    if bindings.write_to_file(out.join(name)).is_err() {
        println!("cargo:warning=无法写出 {name}");
        return false;
    }
    true
}

fn main() {
    for group in GROUPS {
        if !group.header.is_empty() {
            println!("cargo:rerun-if-changed={}", group.header);
        }
    }
    println!("cargo:rerun-if-changed=wrapper_metal.h");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    if env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default() != "apple" {
        return;
    }
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };
    let sdk = sdk_root();

    let mut builder = base_builder(sdk.as_deref());
    for group in GROUPS {
        if group
            .feature
            .is_some_and(|feature| !feature_enabled(feature))
        {
            continue;
        }
        if !group.header.is_empty() {
            builder = builder.header(group.header);
        }
        for function in group.functions {
            builder = builder.allowlist_function(function);
        }
        for ty in group.types {
            builder = builder.allowlist_type(ty);
        }
        for var in group.vars {
            builder = builder.allowlist_var(var);
        }
        for link in group.links {
            println!("cargo:rustc-link-lib={link}");
        }
    }
    let Ok(bindings) = builder.generate() else {
        println!("cargo:warning=bindgen 无法解析 Apple SDK 头文件");
        std::process::exit(1);
    };
    if !write(&bindings, &out, "bindings.rs") {
        std::process::exit(1);
    }

    // Metal 与 C++ 一样在运行时按路径加载，不参与链接。
    if feature_enabled("metal") {
        let Ok(bindings) = base_builder(sdk.as_deref())
            .header("wrapper_metal.h")
            .allowlist_function("MTLCreateSystemDefaultDevice")
            .dynamic_library_name("MetalLibrary")
            .dynamic_link_require_all(true)
            .generate()
        else {
            println!("cargo:warning=bindgen 无法解析 wrapper_metal.h");
            std::process::exit(1);
        };
        if !write(&bindings, &out, "metal.rs") {
            std::process::exit(1);
        }
    }
}
