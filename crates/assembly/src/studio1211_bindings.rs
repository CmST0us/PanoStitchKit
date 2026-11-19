// SPDX-License-Identifier: LicenseRef-Proprietary

//! 装配 OQ101 绑定的片段级与逐帧资源。
//!
//! 负责从算法资源根加载两眼遮罩，将遮罩、网格及七张补偿表通过跨域上传器导入设备域中，
//! 并挂接至会话的 `Oq101BindingResources`。

use std::sync::Arc;

use pano_contracts::{
    ChannelOrder, ColorSpec, ColumnCompensationView, ComputeProviding, ImageDescriptor,
    ImageSurface, Rect, SampleType, TransferFunction,
};
use pano_core::{CameraId, Error, ErrorCode, Result, domain};
use pano_kit::session::PanoramaSession;
use pano_platform::{BackendDeviceId, DomainUploader};
use pano_recipe_studio1211::{
    ai_compute::{AI_COMPOSE_KERNEL, Studio1211AiCompute},
    compensation_tables::{COMPENSATION_TABLE_COUNT, pack_compensation_tables},
    oq101_bindings::{Oq101BindingResources, upload_pano_mesh_side},
    pano_mesh::EisDualCameraCpuMesh,
    pano_rect::PanoRectSrgbMask,
    resources::{load_oq101_pano_rect_masks, load_oq102_pano_rect_masks},
};

use crate::machine::Machine;
use crate::studio1211::K_STUDIO1211_HOST_AI;

fn mask_descriptor(mask: &PanoRectSrgbMask) -> ImageDescriptor {
    let width = mask.width as u32;
    let height = mask.height as u32;
    ImageDescriptor {
        width,
        height,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Rgba,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width,
            height,
        },
        color: ColorSpec {
            transfer: if mask.srgb_sampling {
                TransferFunction::SRgb
            } else {
                TransferFunction::Linear
            },
            ..ColorSpec::default()
        },
    }
}

fn upload_mask(uploader: &DomainUploader, mask: &PanoRectSrgbMask) -> Result<ImageSurface> {
    let descriptor = mask_descriptor(mask);
    let pixels = mask.width * mask.height;
    if mask.encoded_red.len() != pixels {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "遮罩的码值数量与尺寸不符",
        )
        .with("expected", pixels.to_string())
        .with("actual", mask.encoded_red.len().to_string()));
    }

    let mut rgba = vec![0u8; pixels * 4];
    for (index, &code) in mask.encoded_red.iter().enumerate() {
        rgba[index * 4] = code;
        rgba[index * 4 + 1] = code;
        rgba[index * 4 + 2] = code;
        rgba[index * 4 + 3] = 255;
    }

    uploader.image(&descriptor, &rgba, (descriptor.width as usize) * 4)
}

/// 片段级：从资源根加载两张遮罩并上传到目标设备域。
///
/// # Errors
///
/// 当相机号冲突、不支持的产品 Schema、遮罩文件读取损坏或上传失败时返回错误。
pub fn upload_oq101_clip_resources(
    machine: &Machine,
    device: BackendDeviceId,
    resource_root: &str,
    product_schema: &str,
    master_camera: CameraId,
    slave_camera: CameraId,
) -> Result<Oq101BindingResources> {
    if master_camera == slave_camera {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "两只眼不能用同一个相机号",
        ));
    }

    let masks = match product_schema {
        "oq101" => load_oq101_pano_rect_masks(resource_root)?,
        "oq102" => load_oq102_pano_rect_masks(resource_root)?,
        _ => {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "这条配方只认 oq101 与 oq102 两种 schema",
            )
            .with("schema", product_schema));
        }
    };

    let uploader = machine.uploader_for(device)?;
    let master = upload_mask(&uploader, &masks.camera_0_master)?;
    let slave = upload_mask(&uploader, &masks.camera_1_slave)?;

    let resources = Oq101BindingResources {
        master_camera,
        slave_camera,
        master_mask: master,
        slave_mask: slave,
        ..Default::default()
    };
    Ok(resources)
}

/// 逐帧：将 CPU 生成的每帧网格与（可选的）七张补偿表填进绑定资源。
///
/// # Errors
///
/// 当网格数据为空、长度不符合宽高声明或上传失败时返回错误。
pub fn upload_oq101_frame_resources(
    machine: &Machine,
    device: BackendDeviceId,
    mesh: &EisDualCameraCpuMesh,
    compensation: Option<&ColumnCompensationView<'_>>,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    if mesh.master.is_empty() || mesh.master.len() != mesh.slave.len() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "两路网格为空或长度不等",
        ));
    }
    if mesh.master.len() != (mesh.width * mesh.height) {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "网格点数与声明的宽高不符",
        )
        .with("expected", (mesh.width * mesh.height).to_string())
        .with("actual", mesh.master.len().to_string()));
    }

    let uploader = machine.uploader_for(device)?;
    let master = upload_pano_mesh_side(&uploader, &mesh.master)?;
    let slave = upload_pano_mesh_side(&uploader, &mesh.slave)?;

    let mut tables = Vec::new();
    if let Some(comp) = compensation {
        let packed = pack_compensation_tables(comp)?;
        tables.reserve(COMPENSATION_TABLE_COUNT);
        for slot in 0..COMPENSATION_TABLE_COUNT {
            let values = &packed.values[slot];
            let raw_bytes: &[u8] = bytemuck_slice(values);
            let surface = uploader
                .image(&packed.descriptors[slot], raw_bytes, 0)
                .map_err(|e| e.with("table", packed.specs[slot].name))?;
            tables.push(surface);
        }
    }

    resources.master_mesh = master.clone();
    resources.slave_mesh = slave.clone();
    resources.master_texcoord = master;
    resources.slave_texcoord = slave;
    resources.compensation_tables = tables;
    Ok(())
}

fn bytemuck_slice(floats: &[f32]) -> &[u8] {
    // SAFETY: f32 满足 POD 内存布局，切片大小精确等于 core::mem::size_of_val(floats)。
    unsafe {
        core::slice::from_raw_parts(floats.as_ptr().cast::<u8>(), core::mem::size_of_val(floats))
    }
}

/// 将会话内部的 AI 光度补偿表交接口挂接到绑定资源中。
///
/// # Errors
///
/// 当会话中找不到 AI 计算提供者或其具体实现类型不匹配时返回错误。
pub fn attach_oq101_compensation(
    machine: &Machine,
    device: BackendDeviceId,
    session: &PanoramaSession,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    let mut provider_name = K_STUDIO1211_HOST_AI.to_string();
    for stage in session.plan().stages() {
        if let Some(probe) = &stage.compute_probe {
            if probe.kernel == AI_COMPOSE_KERNEL
                || probe.kernel == pano_recipe_studio1211::ai_compute::AI_TEXTURE_COMPOSE_KERNEL
            {
                provider_name.clone_from(&stage.provider);
            }
        }
    }

    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(&provider_name)?;

    let any_ref = provider.as_any().ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "提供者未实现 Any 反射",
        )
    })?;
    let ai = any_ref
        .downcast_ref::<Studio1211AiCompute>()
        .ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "会话里的 AI provider 不是 studio1211 的实现",
            )
            .with("provider", &provider_name)
        })?;

    let uploader = machine.uploader_for(device)?;

    resources.compensation_exchange = Some(ai.compensation_tables().clone());
    resources.compensation_uploader = Some(Arc::new(uploader));
    resources.compensation_tables.clear();
    Ok(())
}
