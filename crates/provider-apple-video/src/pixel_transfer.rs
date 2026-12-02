// SPDX-License-Identifier: LicenseRef-Proprietary

//! Color conversion on the original 4:2:0 signal before stitching or grading.

use crate::cf_support::{
    CfRef, attach_color_spec, create_pixel_buffer_pool, default_allocator, matrix_value,
    os_status_error, primaries_value, sdk_constant, semi_planar_pixel_format, transfer_value,
};
use crate::native::{NativePixelBuffer, PixelBufferLock};
use core::ptr;
use pano_contracts::{ChromaLocation, ColorSpec, P010Buffer};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_apple as sys;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidFormat, message)
}

fn pool(width: u32, height: u32, format: sys::OSType) -> Result<CfRef<sys::CVPixelBufferPoolRef>> {
    let raw = create_pixel_buffer_pool(width, height, format)?;
    // SAFETY: create returns a retained pool.
    unsafe { CfRef::from_create(raw) }.ok_or_else(|| invalid("missing pixel buffer pool"))
}

fn allocate(pool: &CfRef<sys::CVPixelBufferPoolRef>) -> Result<NativePixelBuffer> {
    let mut raw = ptr::null_mut();
    // SAFETY: pool is live and raw receives a retained CVPixelBuffer.
    let status = unsafe {
        sys::CVPixelBufferPoolCreatePixelBuffer(default_allocator(), pool.get(), &raw mut raw)
    };
    // SAFETY: a successful Create call transfers ownership of raw.
    let buffer = unsafe { NativePixelBuffer::from_retained(raw.cast()) };
    buffer.filter(|_| status == 0).ok_or_else(|| {
        os_status_error("allocate color transfer buffer", status, ErrorCode::IoError)
    })
}

/// Reusable `VideoToolbox` transfer session with a pool of independently owned output frames.
pub struct PixelTransfer {
    session: CfRef<sys::VTPixelTransferSessionRef>,
    output: CfRef<sys::CVPixelBufferPoolRef>,
    source: ColorSpec,
    target: ColorSpec,
    width: u32,
    height: u32,
    upload: Option<NativePixelBuffer>,
    working: Option<NativePixelBuffer>,
}

// SAFETY: sessions and buffers are CF objects without thread affinity. Transfer calls require
// exclusive access, including in the asynchronous decoder where a mutex serializes them.
unsafe impl Send for PixelTransfer {}

impl PixelTransfer {
    /// Create a session for one source size and color conversion.
    ///
    /// # Errors
    /// Returns the `VideoToolbox` setup error for an unsupported size or destination signal.
    pub fn new(width: u32, height: u32, source: ColorSpec, target: ColorSpec) -> Result<Self> {
        Self::with_format(
            width,
            height,
            source,
            target,
            semi_planar_pixel_format(10, target.range),
        )
    }

    /// Render to P010 through the target signal's RGBA-half working surface.
    ///
    /// # Errors
    /// Returns the transfer session or working-buffer allocation error.
    pub fn through_rgb_half(
        width: u32,
        height: u32,
        source: ColorSpec,
        target: ColorSpec,
    ) -> Result<Self> {
        let mut transfer = Self::new(width, height, source, target)?;
        transfer.working = Some(allocate(&pool(
            width,
            height,
            sys::kCVPixelFormatType_64RGBAHalf,
        )?)?);
        Ok(transfer)
    }

    /// Decode to the RGB-half working values consumed by Studio's compositor.
    ///
    /// # Errors
    /// Returns the session or buffer-pool creation error.
    pub fn to_rgb_half(
        width: u32,
        height: u32,
        source: ColorSpec,
        target: ColorSpec,
    ) -> Result<Self> {
        Self::with_format(
            width,
            height,
            source,
            target,
            sys::kCVPixelFormatType_64RGBAHalf,
        )
    }

    fn with_format(
        width: u32,
        height: u32,
        source: ColorSpec,
        target: ColorSpec,
        format: sys::OSType,
    ) -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: raw receives the retained session. CFRelease tears it down.
        let status =
            unsafe { sys::VTPixelTransferSessionCreate(default_allocator(), &raw mut raw) };
        // SAFETY: the return value follows the CF Create rule.
        let session = unsafe { CfRef::from_create(raw) }
            .filter(|_| status == 0)
            .ok_or_else(|| {
                os_status_error(
                    "create color transfer session",
                    status,
                    ErrorCode::Unsupported,
                )
            })?;
        for (key, value) in [
            (
                sdk_constant!(kVTPixelTransferPropertyKey_DestinationColorPrimaries),
                primaries_value(target.primaries),
            ),
            (
                sdk_constant!(kVTPixelTransferPropertyKey_DestinationTransferFunction),
                transfer_value(target.transfer),
            ),
            (
                sdk_constant!(kVTPixelTransferPropertyKey_DestinationYCbCrMatrix),
                matrix_value(target.matrix),
            ),
        ] {
            let value = value.ok_or_else(|| invalid("unspecified color transfer destination"))?;
            // SAFETY: the session and both SDK constants are live.
            let status =
                unsafe { sys::VTSessionSetProperty(session.get().cast(), key, value.cast()) };
            if status != 0 {
                return Err(os_status_error(
                    "set color transfer destination",
                    status,
                    ErrorCode::Unsupported,
                ));
            }
        }
        Ok(Self {
            session,
            output: pool(width, height, format)?,
            source,
            target,
            width,
            height,
            upload: None,
            working: None,
        })
    }

    pub(crate) fn convert(&mut self, input: &NativePixelBuffer) -> Result<NativePixelBuffer> {
        if (input.width(), input.height()) != (self.width as usize, self.height as usize) {
            return Err(invalid("color transfer input dimensions changed"));
        }
        let out = allocate(&self.output)?;
        if let Some(rgb) = &self.working {
            self.transfer_image(input, rgb, self.source)?;
            self.transfer_image(rgb, &out, self.target)?;
        } else {
            self.transfer_image(input, &out, self.source)?;
        }
        Ok(out)
    }

    /// Convert one native image into a caller-owned output buffer of the configured dimensions.
    ///
    /// # Errors
    /// Returns the VideoToolbox transfer error or a size mismatch.
    pub fn transfer_image(
        &self,
        input: &NativePixelBuffer,
        out: &NativePixelBuffer,
        source: ColorSpec,
    ) -> Result<()> {
        if input.as_ptr() == out.as_ptr()
            || input.width() != self.width as usize
            || input.height() != self.height as usize
            || out.width() != input.width()
            || out.height() != input.height()
        {
            return Err(invalid(
                "native color transfer requires distinct, matching buffers",
            ));
        }
        // SAFETY: the two retained buffers have matching dimensions and distinct storage.
        unsafe { attach_color_spec(input.raw(), &source) };
        // SAFETY: out owns the destination buffer.
        unsafe { attach_color_spec(out.raw(), &self.target) };
        // SAFETY: both buffers and the transfer session are live throughout this call.
        let status = unsafe {
            sys::VTPixelTransferSessionTransferImage(self.session.get(), input.raw(), out.raw())
        };
        if status != 0 {
            return Err(os_status_error(
                "convert video color",
                status,
                ErrorCode::IoError,
            ));
        }
        Ok(())
    }

    /// Convert tightly packed, high-bit-aligned P010 from a host decoder.
    ///
    /// # Errors
    /// Returns an error for mismatched dimensions, invalid planes, or a failed transfer.
    pub fn convert_host(
        &mut self,
        frame: &P010Buffer,
        location: ChromaLocation,
    ) -> Result<P010Buffer> {
        let input = self.upload_p010(frame, location)?;
        crate::hevc_decoder::copy_to_host(&self.convert(&input)?)
    }

    fn upload(&mut self, format: sys::OSType) -> Result<NativePixelBuffer> {
        if self
            .upload
            .as_ref()
            .is_none_or(|buffer| buffer.pixel_format() != format)
        {
            self.upload = Some(allocate(&pool(self.width, self.height, format)?)?);
        }
        self.upload
            .clone()
            .ok_or_else(|| invalid("missing color transfer input"))
    }

    fn upload_p010(
        &mut self,
        frame: &P010Buffer,
        location: ChromaLocation,
    ) -> Result<NativePixelBuffer> {
        if (frame.width, frame.height) != (self.width, self.height) {
            return Err(invalid("color transfer input dimensions changed"));
        }
        frame.view().validate()?;
        let input = self.upload(semi_planar_pixel_format(10, self.source.range))?;
        let siting = match location {
            ChromaLocation::Left => Some(sdk_constant!(kCVImageBufferChromaLocation_Left)),
            ChromaLocation::Center => Some(sdk_constant!(kCVImageBufferChromaLocation_Center)),
            ChromaLocation::TopLeft => Some(sdk_constant!(kCVImageBufferChromaLocation_TopLeft)),
            ChromaLocation::Top => Some(sdk_constant!(kCVImageBufferChromaLocation_Top)),
            ChromaLocation::BottomLeft => {
                Some(sdk_constant!(kCVImageBufferChromaLocation_BottomLeft))
            }
            ChromaLocation::Bottom => Some(sdk_constant!(kCVImageBufferChromaLocation_Bottom)),
            ChromaLocation::Unspecified => None,
        };
        let key = sdk_constant!(kCVImageBufferChromaLocationTopFieldKey);
        if let Some(value) = siting {
            // SAFETY: the upload buffer is retained, and both strings are SDK constants.
            unsafe {
                sys::CVBufferSetAttachment(
                    input.raw(),
                    key,
                    value.cast(),
                    sys::kCVAttachmentMode_ShouldPropagate,
                );
            };
        } else {
            // SAFETY: clear any previous frame's location on this reusable buffer.
            unsafe { sys::CVBufferRemoveAttachment(input.raw(), key) };
        }
        {
            let lock = PixelBufferLock::new(&input, false)
                .map_err(|s| os_status_error("lock color transfer input", s, ErrorCode::IoError))?;
            let width = self.width as usize;
            for (plane, rows) in [&frame.luma, &frame.chroma].into_iter().enumerate() {
                let dst = lock.base_address(plane);
                let stride = lock.bytes_per_row(plane);
                if dst.is_null() || stride < width * 2 {
                    return Err(invalid("invalid color transfer plane"));
                }
                for (y, row) in rows
                    .chunks_exact(width)
                    .take(self.height as usize >> plane)
                    .enumerate()
                {
                    // SAFETY: the validated host row and locked plane row both span width*2 bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            row.as_ptr().cast::<u8>(),
                            dst.wrapping_add(y * stride),
                            width * 2,
                        );
                    }
                }
            }
        }
        Ok(input)
    }

    /// Decode P010 to the half-precision RGB values consumed by the filter.
    ///
    /// # Errors
    /// Requires an RGB-half destination and a valid source of the configured size.
    pub fn decode_rgb(
        &mut self,
        frame: &P010Buffer,
        location: ChromaLocation,
    ) -> Result<Vec<[f32; 3]>> {
        let input = self.upload_p010(frame, location)?;
        let output = self.convert(&input)?;
        let lock = PixelBufferLock::new(&output, true)
            .map_err(|s| os_status_error("lock RGB output", s, ErrorCode::IoError))?;
        let (base, stride) = lock.packed_half_layout();
        let width = self.width as usize;
        if output.pixel_format() != sys::kCVPixelFormatType_64RGBAHalf
            || base.is_null()
            || stride < width * 4
        {
            return Err(invalid("invalid RGB half output layout"));
        }
        let mut rgb = Vec::with_capacity(width * self.height as usize);
        for y in 0..self.height as usize {
            // SAFETY: the locked packed RGBA-half row has width*4 aligned u16 values.
            let row =
                unsafe { core::slice::from_raw_parts(base.wrapping_add(y * stride), width * 4) };
            rgb.extend(
                row.chunks_exact(4)
                    .map(|v| [v[0], v[1], v[2]].map(pano_core::half::decode_binary16)),
            );
        }
        Ok(rgb)
    }

    /// Encode working RGB through the same half-precision boundary as the Studio renderer.
    ///
    /// # Errors
    /// Returns an error for a mismatched pixel count or a failed transfer to P010.
    pub fn encode_rgb(&mut self, rgb: &[[f32; 3]]) -> Result<P010Buffer> {
        let width = self.width as usize;
        if rgb.len() != width * self.height as usize {
            return Err(invalid("RGB input dimensions changed"));
        }
        let input = self.upload(sys::kCVPixelFormatType_64RGBAHalf)?;
        {
            let lock = PixelBufferLock::new(&input, false)
                .map_err(|s| os_status_error("lock RGB input", s, ErrorCode::IoError))?;
            let (base, stride) = lock.packed_half_layout();
            if base.is_null() || stride < width * 4 {
                return Err(invalid("invalid RGB half input layout"));
            }
            for (y, source) in rgb.chunks_exact(width).enumerate() {
                // SAFETY: the exclusively locked row spans width*4 aligned u16 values.
                let row = unsafe {
                    core::slice::from_raw_parts_mut(base.wrapping_add(y * stride), width * 4)
                };
                for (dst, &[r, g, b]) in row.chunks_exact_mut(4).zip(source) {
                    dst.copy_from_slice(&[r, g, b, 1.].map(pano_core::half::encode_binary16));
                }
            }
        }
        crate::hevc_decoder::copy_to_host(&self.convert(&input)?)
    }
}
