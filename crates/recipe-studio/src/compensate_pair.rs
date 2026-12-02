// SPDX-License-Identifier: LicenseRef-Proprietary

//! 已对齐双眼的光度分析与柱面补偿表交接。
//!
//! Studio 1.2.41 的高精度分支在缩小的 DSP 图上统计和校正，再将逐列增益交给柱面。
//! 原始全尺寸 warp 对直接进入模型融合。`ANALYZE_PAIR_KERNEL` 保留其输入租约；
//! 显式请求 `COMPENSATE_PAIR_KERNEL` 的调用者仍获得两张逐路校正的图。
//!
//! ## 它带跨帧状态
//!
//! 补偿的两条历史（ordinary 与边缘）住在 [`AiCompensationSession`] 里，所以
//! [`ComputeProviding::requires_per_session_instance`] 为真——注册表会拒绝把它当共享实例注册，而那
//! 正是要的：两条流共用一份会让两段历史混在一起，不报错，只在某几帧上表现成亮度跳一下。
//!
//! ## 七张表的交接与 ordinary 那条链共用同一个口
//!
//! [`CompensationTableExchange`]：绑定 `expect(frame)`、这一步 `publish(tables)`、柱面
//! `take(frame)`。三步的顺序就是执行器本来的顺序。**这一步不认识柱面**。

use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface,
    ResourceAccess, ResourceDomainId, ResourceLease, SampleType, SeamColumnRoi, WritableLease,
    bytes_per_pixel, immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{
    AiCompensation, CompensationDevice, ImageBuffer, ImageSpan, correct_compensation, view_as_span,
};

use crate::ai_compensation::{
    AiCompensationAnalyzing, AiCompensationSession, CompensationTableExchange,
    SharedAiCompensationStatistics,
};
use crate::oq101_bindings::SharedCompensationTableExchange;

/// kernel 名。两张带 alpha 的 8 位图进、两张同规格的图出，没有参数字节。
///
/// **没有参数字节**是刻意的：采样策略在这条路上是参考实现写死的 2，而输出尺寸就在输出描述里。再传
/// 一遍就是给同一件事留两份可以分叉的事实。
pub const COMPENSATE_PAIR_KERNEL: &str = "studio.compensate_pair";
/// 发布柱面增益，同时将原始两路图像交给高精度融合。
pub const ANALYZE_PAIR_KERNEL: &str = "studio.analyze_pair";

/// 两路校正回调（返回各自拥有存储的两张输出缓冲）。
pub type PairCorrection = Arc<
    dyn Fn(&ImageSpan<'_>, &ImageSpan<'_>, &AiCompensation) -> Result<[ImageBuffer; 2]>
        + Send
        + Sync,
>;

/// 两路就地校正回调（直接写入已映射的两块目标平面字节与行跨度）。
pub type PairCorrectionInto = Arc<
    dyn Fn(
            &ImageSpan<'_>,
            &ImageSpan<'_>,
            &AiCompensation,
            &mut [&mut [u8]; 2],
            &[usize; 2],
        ) -> Status
        + Send
        + Sync,
>;

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

/// 与 `ai_compose` 那一步同一条判据：带 alpha 的 8 位图。
fn is_seam(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.has_alpha
        && descriptor.bits_per_sample == 8
        && (descriptor.channels == ChannelOrder::Bgra || descriptor.channels == ChannelOrder::Rgba)
}

fn publish_image(
    access: &dyn ResourceAccess,
    lease: WritableLease,
    descriptor: &ImageDescriptor,
    source: &ImageSpan<'_>,
) -> Result<ResourceLease> {
    {
        let view = access.map_output(&lease, descriptor)?;
        let plane = view.plane(0)?;
        let row_bytes =
            (descriptor.width as usize) * bytes_per_pixel(descriptor.sample, descriptor.channels);
        if plane.data.is_null() || plane.row_stride < row_bytes || plane.height < descriptor.height
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "映射出的输出平面容不下图像",
            ));
        }
        for row in 0..descriptor.height as usize {
            let start = plane.data.wrapping_add(row * plane.row_stride);
            // SAFETY: 映射视图 `view` 在本块内一直存活；写租约保证独占可写，第 `row` 行的
            // `row_bytes` 字节落在映射范围内。
            let dst = unsafe { core::slice::from_raw_parts_mut(start, row_bytes) };
            dst.copy_from_slice(&source.row(row)[..row_bytes]);
        }
        // 映射视图在块尾先销毁：发布之后这块内存就是只读的了。
    }
    lease.publish(immediate_completion())
}

/// 对已对齐的一对 seam 图做光度补偿的 `ComputeProviding` 实现（每会话一个实例）。
pub struct StudioPairCompensation {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    compensation: Mutex<AiCompensationSession>,
    correction: Option<PairCorrection>,
    correction_into: Option<PairCorrectionInto>,
    #[cfg(feature = "metal")]
    metal_compensation: Option<crate::metal_compensation::MetalCompensation>,
    tables: SharedCompensationTableExchange,
}

impl core::fmt::Debug for StudioPairCompensation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioPairCompensation")
            .field("domain", &self.domain)
            .field("has_correction", &self.correction.is_some())
            .field("has_correction_into", &self.correction_into.is_some())
            .finish_non_exhaustive()
    }
}

impl StudioPairCompensation {
    /// 构造一个 [`StudioPairCompensation`]。
    ///
    /// `use_lsc` 与 `statistics` 的含义与 [`crate::ai_compute::StudioAiCompute`] 完全一致：
    /// 前者只改边缘求解器的一个开关，后者是补偿统计量前置的口（为空时用主机那一份，逐位对齐 MPS；
    /// 板子上要注入 GLES 那一份，因为那次 σ=1.5 模糊是平台事实）。`correction` 为空时使用主机
    /// 校正；注入实现须保持 `KeepTranslucent` 数值契约。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        use_lsc: bool,
        statistics: Option<SharedAiCompensationStatistics>,
        correction: Option<PairCorrection>,
        correction_into: Option<PairCorrectionInto>,
    ) -> Self {
        Self {
            access,
            domain,
            compensation: Mutex::new(AiCompensationSession::new(use_lsc, 0, statistics)),
            correction,
            correction_into,
            #[cfg(feature = "metal")]
            metal_compensation: None,
            tables: Arc::new(Mutex::new(CompensationTableExchange::default())),
        }
    }

    /// 绑定对应的原生 Metal 光度补偿句柄（供融合阶段直连或局部列 ROI 配置）。
    #[cfg(feature = "metal")]
    #[must_use]
    pub fn with_metal_compensation(
        mut self,
        metal: crate::metal_compensation::MetalCompensation,
    ) -> Self {
        self.metal_compensation = Some(metal);
        self
    }

    /// 获取绑定的原生 Metal 光度补偿句柄（若存在）。
    #[cfg(feature = "metal")]
    #[must_use]
    pub fn metal_compensation(&self) -> Option<&crate::metal_compensation::MetalCompensation> {
        self.metal_compensation.as_ref()
    }

    /// 设置下一次逐路校正的高分辨局部列窗口（非 Metal 后端为空操作）。
    pub fn set_column_roi(&self, roi: SeamColumnRoi) {
        #[cfg(feature = "metal")]
        if let Some(metal) = &self.metal_compensation {
            metal.set_column_roi(roi);
        }
        #[cfg(not(feature = "metal"))]
        let _ = roi;
    }

    /// 绑定的资源域。
    #[must_use]
    pub fn domain(&self) -> ResourceDomainId {
        self.domain
    }

    /// 七张表的交接口。柱面那一步的绑定要拿到**同一个**对象。
    #[must_use]
    pub fn compensation_tables(&self) -> &SharedCompensationTableExchange {
        &self.tables
    }

    /// 已完成的补偿分析帧数。
    #[must_use]
    pub fn compensation_frame_count(&self) -> usize {
        self.compensation
            .lock()
            .map_or(0, |guard| guard.frame_count())
    }

    /// seek 或几何变化之后必须调用。
    pub fn reset(&self) {
        if let Ok(mut guard) = self.compensation.lock() {
            guard.reset();
        }
    }

    /// 与 [`Self::submit`] 使用同一套分析、跨帧历史与七张表交接。
    ///
    /// 组装层可以在融合的校正+混合阶段直接消费增益，而不必发布两张校正后的中间面。调用方必须先为
    /// 当前帧调用 `expect`。
    ///
    /// # Errors
    ///
    /// 输入视图不合法、不是同规格的 8 位带 alpha 图、补偿分析失败或七张表交接失败时返回错误。
    pub fn analyze_pair(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
    ) -> Result<AiCompensation> {
        first.validate()?;
        second.validate()?;
        if !is_seam(&first.descriptor) || first.descriptor != second.descriptor {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Invalid compensation analysis pair",
            ));
        }
        let mut session = self.lock_session()?;
        let analyzed = session.analyze(first, second)?;
        // 七张表先交出去：柱面在这一帧的后面取。交接失败说明没人声明过本帧，那是绑定与 provider
        // 的顺序问题，必须当场说出来。
        self.tables
            .lock()
            .map_err(|_| {
                platform_error(
                    ErrorCode::InternalError,
                    "CompensationTableExchange 互斥量已中毒",
                )
            })?
            .publish(analyzed.tables)?;
        Ok(analyzed.parameters)
    }

    fn lock_session(&self) -> Result<MutexGuard<'_, AiCompensationSession>> {
        self.compensation.lock().map_err(|_| {
            platform_error(
                ErrorCode::InternalError,
                "AiCompensationSession 互斥量已中毒",
            )
        })
    }
}

impl ComputeProviding for StudioPairCompensation {
    fn supports(&self, request: &ComputeRequest) -> bool {
        if !matches!(
            request.kernel.as_str(),
            COMPENSATE_PAIR_KERNEL | ANALYZE_PAIR_KERNEL
        ) {
            return false;
        }
        // 两进两出。少一张不会"只补偿一路"——那一对是同一次分析的两侧。
        if request.image_input_count != 2 || request.output_count != 2 {
            return false;
        }
        if request.buffer_input_count != 0 {
            return false;
        }
        if request.parameter_bytes != 0 {
            return false;
        }
        is_seam(&request.output)
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn as_any(&self) -> Option<&dyn core::any::Any> {
        Some(self)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "这个 provider 不做这个 kernel",
            ));
        }
        // 数量自己核对，不相信调用方。
        if images.len() != 2 || outputs.len() != 2 || !buffers.is_empty() || !parameters.is_empty()
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "补偿这一步要两张输入、两张输出、没有缓冲与参数",
            ));
        }
        if !is_seam(images[0].descriptor()) || !is_seam(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "补偿的两张输入必须是带 alpha 的 8 位图",
            ));
        }

        if images[0].descriptor() != &request.output
            || images[1].descriptor() != &request.output
            || !outputs[0].valid()
            || !outputs[1].valid()
            || outputs[0].descriptor().allocation == outputs[1].descriptor().allocation
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "补偿要求同规格输入与不同的输出分配",
            ));
        }

        let first_view = self.access.map_read(&images[0])?;
        let second_view = self.access.map_read(&images[1])?;
        let first = view_as_span(&*first_view, images[0].descriptor())?;
        let second = view_as_span(&*second_view, images[1].descriptor())?;

        let analyze_start = std::time::Instant::now();
        let analyzed = self.analyze_pair(&first, &second)?;
        if pano_core::profile::profile_enabled() {
            eprintln!(
                "PAIR_COMP\tanalyze\t{:.3}",
                analyze_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        if request.kernel == ANALYZE_PAIR_KERNEL {
            return Ok(images.iter().map(|image| image.lease().clone()).collect());
        }
        // **采样策略是参考实现写死的 2**（`KeepTranslucent`）：旧实现那一行是
        // `correctDjiAiSeamImages(..., 2)`。见模块文档。
        if let Some(correction_into) = &self.correction_into {
            {
                let view0 = self.access.map_output(&outputs[0], &request.output)?;
                let view1 = self.access.map_output(&outputs[1], &request.output)?;
                let plane0 = view0.plane(0)?;
                let plane1 = view1.plane(0)?;
                let height = request.output.height as usize;
                let row_bytes = (request.output.width as usize)
                    * bytes_per_pixel(request.output.sample, request.output.channels);
                if plane0.data.is_null()
                    || plane1.data.is_null()
                    || plane0.row_stride < row_bytes
                    || plane1.row_stride < row_bytes
                    || (plane0.height as usize) < height
                    || (plane1.height as usize) < height
                {
                    return Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "映射出的输出平面容不下图像",
                    ));
                }
                let strides = [plane0.row_stride, plane1.row_stride];
                let len0 = strides[0] * height;
                let len1 = strides[1] * height;
                // SAFETY: `view0` 在本作用域内一直存活，且 `outputs[0]` 与 `outputs[1]` 已在前面
                // 核对过具有不同的 `allocation`，两块写平面互不重叠。
                let slice0 = unsafe { core::slice::from_raw_parts_mut(plane0.data, len0) };
                // SAFETY: `view1` 在本作用域内一直存活，且与 `slice0` 来自不同的输出分配。
                let slice1 = unsafe { core::slice::from_raw_parts_mut(plane1.data, len1) };
                let mut destinations = [slice0, slice1];
                correction_into(&first, &second, &analyzed, &mut destinations, &strides)?;
            }
            let mut published = Vec::with_capacity(outputs.len());
            for output in outputs.iter_mut() {
                let lease = core::mem::take(output).publish(immediate_completion())?;
                published.push(lease);
            }
            return Ok(published);
        }

        let corrected = match &self.correction {
            Some(correction) => correction(&first, &second, &analyzed)?,
            None => correct_compensation(
                &first,
                &second,
                &analyzed,
                CompensationDevice::KeepTranslucent,
            )?,
        };
        if pano_core::profile::profile_enabled() {
            eprintln!(
                "PAIR_COMP\tcorrect\t{:.3}",
                analyze_start.elapsed().as_secs_f64() * 1000.0
            );
        }

        let mut published = Vec::with_capacity(outputs.len());
        for (index, output) in outputs.iter_mut().enumerate() {
            let lease = publish_image(
                &*self.access,
                core::mem::take(output),
                &request.output,
                &corrected[index].span(),
            )?;
            published.push(lease);
        }
        Ok(published)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::domains;
    use pano_core::ident::FrameId;
    use pano_provider_host::{HostResourceAccess, HostResourcePool};

    #[test]
    fn high_precision_analysis_publishes_tables_and_preserves_warped_inputs() -> Status {
        let descriptor = ImageDescriptor {
            width: 1920,
            height: 192,
            has_alpha: true,
            channels: ChannelOrder::Bgra,
            ..ImageDescriptor::default()
        };
        let pool = HostResourcePool::create();
        let access = Arc::new(HostResourceAccess::new(pool.clone()));
        let provider =
            StudioPairCompensation::new(access.clone(), domains::HOST, false, None, None, None);
        let mut images = Vec::new();
        for luma in [67, 149] {
            let mut image = ImageBuffer::allocate(descriptor)?;
            for pixel in image.pixels.chunks_exact_mut(4) {
                pixel.copy_from_slice(&[luma, luma, luma, 255]);
            }
            let lease = publish_image(
                &*access,
                pool.acquire_image(&descriptor)?,
                &descriptor,
                &image.span(),
            )?;
            images.push(ImageSurface::new(descriptor, lease));
        }
        let request = ComputeRequest {
            kernel: ANALYZE_PAIR_KERNEL.into(),
            image_input_count: 2,
            output_count: 2,
            output: descriptor,
            ..ComputeRequest::default()
        };
        let frame = FrameId::default();
        provider
            .compensation_tables()
            .lock()
            .unwrap()
            .expect(&frame);
        let mut targets = [
            pool.acquire_image(&descriptor)?,
            pool.acquire_image(&descriptor)?,
        ];
        let outputs = provider.submit(&request, &images, &[], &[], &mut targets)?;
        for (output, image) in outputs.iter().zip(&images) {
            assert_eq!(output.descriptor(), image.lease().descriptor());
        }
        assert!(
            provider
                .compensation_tables()
                .lock()
                .unwrap()
                .take(&frame)
                .is_some()
        );
        Ok(())
    }
}
