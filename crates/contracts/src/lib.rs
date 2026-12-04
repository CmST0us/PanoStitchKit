// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoStitchKit` 的契约层：时间、空间、图像、资源与完成语义的约定。
//!
//! 只依赖 `pano-core`。不包含线程池、驱动对象和任何原生类型。

pub mod access;
pub mod bt709;
pub mod buffer;
pub mod camera;
pub mod capability;
pub mod column_compensation;
pub mod completion;
pub mod device_services;
pub mod geometry;
pub mod global_rotation;
pub mod image;
pub mod image16;
pub mod interop;
pub mod media;
pub mod native_layout;
pub mod p010;
pub mod reframe;
pub mod resource;
pub mod resource_domain;
pub mod warp_mesh;

pub use access::Access;
pub use bt709::{
    BT709_LIMITED_PARAMETERS, Bt709LimitedParameters, bt709_limited_parameters, ycbcr_parameters,
};
pub use buffer::{BufferDescriptor, BufferSurface, MappedBufferView};
pub use camera::{
    CameraDescriptor, CameraIntrinsics, CameraRig, CaptureDescriptor, LensModel, ReadoutDirection,
};
pub use capability::{
    CapabilityId, ExcludedCandidate, MissingCapability, MissingCapabilityReport, capabilities,
};
pub use column_compensation::{ColumnAlphas, ColumnCompensationView, ColumnFactors};
pub use completion::immediate_completion;
pub use completion::{
    CommandQueueId, Completion, CompletionSignal, CompletionSource, CompletionState,
};
pub use device_services::{DeviceResourceServices, Executor, ExecutorWork, ResourceAllocator};
pub use geometry::{
    CameraOpticalFrame, ImuFrame, PIXEL_CENTER_OFFSET, RigFrame, Transform, WorldFrame,
    pixel_center, rig_to_camera_optical_convention,
};
pub use global_rotation::{
    GlobalRotation3, finite_non_degenerate_rotation, validate_global_rotation,
};
pub use image::{
    ChannelOrder, ChromaLocation, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ImageDescriptor,
    ImageSurface, MappedImageView, MappedPlane, Rect, SampleType, TransferFunction,
    bytes_per_pixel, image_byte_size,
};
pub use image16::{Rgba16Buffer, Rgba16FloatBuffer, Rgba16FloatSpan, Rgba16Span, Rgba16WarpedPair};
pub use interop::{InteropEdge, InteropKind, InteropRequest, ResourceAccess, ResourceInterop};
pub use media::{
    ComputePreparation, ComputeProviding, ComputeRequest, DecodedPicture, EncodedOutputReader,
    EncodedSample, ImageOperation, ImageOperationRequest, ImageProcessing, InferencePreparation,
    InferenceProviding, InferenceRequest, ReceiveOutcome, SubmitOutcome, TimedPicture,
    VideoDecoderFactory, VideoDecoderRequest, VideoDecoding, VideoEncoderFactory,
    VideoEncoderRequest, VideoEncoding,
};
pub use native_layout::NativeLayoutToken;
pub use p010::{ConstP010Image, ConstPlaneView, P010Buffer, P010Image, PlaneView};
pub use reframe::{
    EyeRole, FrameStitchDirective, FrustumVisibilityPlanner, GopDecodeEntry, RawFrameVisibility,
    ReframeCamera, ReframeInterpolation, ReframeKeyframe, ReframeProjection, ReframeTrack,
    RequiredEyes, SeamArc, SeamColumnRoi, VisibilityPlanOptions, VisibilitySummary,
    auto_eyez_for_fov, optimal_eyez, optimal_linear_eyez, sphere_direction_to_cylinder_uv,
};
pub use resource::{
    AllocationId, Generation, ResourceDescriptor, ResourceLease, ResourceOwner, WritableLease,
};
pub use resource_domain::{ResourceDomainId, domains};
pub use warp_mesh::{CoverageMaskView, WarpMaskPair, WarpMeshView};
