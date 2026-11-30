// SPDX-License-Identifier: LicenseRef-Proprietary

use pano_core::Result;
use pano_provider_apple_coreml::{CoreMlModel, CoreMlModelRequest, CoreMlResource, CoreMlTensor};
use std::path::Path;

pub(crate) fn open(
    root: &Path,
    relative: &str,
    name: &str,
    inputs: Vec<CoreMlTensor>,
    outputs: Vec<CoreMlTensor>,
) -> Result<CoreMlModel> {
    let root = root.canonicalize().map_err(|e| {
        pano_core::Error::new(
            pano_core::domain::PLATFORM,
            pano_core::ErrorCode::IoError,
            format!("模型资源目录 {}: {e}", root.display()),
        )
    })?;
    let prefix = format!("./{relative}/");
    let resources = include_str!("../../../resources/studio/SHA256SUMS")
        .lines()
        .filter_map(|line| {
            let (sha, path) = line.split_once("  ")?;
            Some(CoreMlResource {
                path: path
                    .strip_prefix(&prefix)?
                    .strip_suffix(".eng.enc")?
                    .to_owned(),
                sha256: sha.to_owned(),
            })
        })
        .collect();
    let request = CoreMlModelRequest {
        directory: root.join(relative).to_string_lossy().into_owned(),
        package_name: name.into(),
        resources,
        inputs,
        outputs,
        ..Default::default()
    };
    CoreMlModel::open(&request, &pano_camera_dji::decode_dinfer_resource)
}
