// SPDX-License-Identifier: LicenseRef-Proprietary

//! Composition Root 显式装配，不是全局服务定位器。
//!
//! [`ProviderRegistry`] 是局部对象：应用创建它、往里注册自己选定的 provider、把它交给
//! Context。两个 Registry 互不可见。运行前完成依赖解析，执行时不再按字符串找服务——
//! 这条约束的意义是，一个算法实例拿到的是一组已绑定的最小句柄，而不是整个宿主上下文。

use core::fmt;
use std::sync::Arc;

use pano_contracts::{
    CapabilityId, ComputeProviding, ImageProcessing, InferenceProviding, ResourceAccess,
    ResourceInterop, VideoDecoderFactory, VideoEncoderFactory, capabilities,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::device::BackendDeviceId;

/// 一个已注册的实例。协议类型由变体决定。
#[derive(Clone)]
pub enum ProviderInstance {
    /// 固定功能 2D。
    ImageProcessing(Arc<dyn ImageProcessing>),
    /// kernel 派发。
    ComputeProviding(Arc<dyn ComputeProviding>),
    /// 推理。
    InferenceProviding(Arc<dyn InferenceProviding>),
    /// 解码器工厂。注册的是**工厂**，不是解码器本身——解码器每条流一个。
    VideoDecoderFactory(Arc<dyn VideoDecoderFactory>),
    /// 编码器工厂。理由与解码侧相同。
    VideoEncoderFactory(Arc<dyn VideoEncoderFactory>),
    /// 跨域协商。
    ResourceInterop(Arc<dyn ResourceInterop>),
    /// 映射与传输。
    ResourceAccess(Arc<dyn ResourceAccess>),
}

impl ProviderInstance {
    /// 实例数据的地址，用于判断两次注册是否同一个实例。
    fn address(&self) -> *const () {
        match self {
            Self::ImageProcessing(instance) => Arc::as_ptr(instance).cast(),
            Self::ComputeProviding(instance) => Arc::as_ptr(instance).cast(),
            Self::InferenceProviding(instance) => Arc::as_ptr(instance).cast(),
            Self::VideoDecoderFactory(instance) => Arc::as_ptr(instance).cast(),
            Self::VideoEncoderFactory(instance) => Arc::as_ptr(instance).cast(),
            Self::ResourceInterop(instance) => Arc::as_ptr(instance).cast(),
            Self::ResourceAccess(instance) => Arc::as_ptr(instance).cast(),
        }
    }

    /// 是否同一个实例。
    #[must_use]
    pub fn same_instance(&self, other: &Self) -> bool {
        core::ptr::eq(self.address(), other.address())
    }

    /// 变体对应的能力。
    #[must_use]
    pub fn capability(&self) -> CapabilityId {
        match self {
            Self::ImageProcessing(_) => capabilities::IMAGE_PROCESSING,
            Self::ComputeProviding(_) => capabilities::COMPUTE_PROVIDING,
            Self::InferenceProviding(_) => capabilities::INFERENCE_PROVIDING,
            Self::VideoDecoderFactory(_) => capabilities::VIDEO_DECODING,
            Self::VideoEncoderFactory(_) => capabilities::VIDEO_ENCODING,
            Self::ResourceInterop(_) => capabilities::RESOURCE_INTEROP,
            Self::ResourceAccess(_) => capabilities::RESOURCE_ACCESS,
        }
    }
}

impl fmt::Debug for ProviderInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderInstance")
            .field("capability", &self.capability())
            .field("address", &self.address())
            .finish()
    }
}

/// 协议类型到能力标识的映射。
///
/// 注册与取用两侧共用它，因此不可能把一个 `ImageProcessing` 注册成 `VideoDecoding`
/// 还通过检查。
pub trait Protocol: 'static {
    /// 该协议对应的能力。
    const CAPABILITY: CapabilityId;

    /// 包装成注册实例。
    fn into_instance(instance: Arc<Self>) -> ProviderInstance;

    /// 从注册实例取回协议对象。变体不符时为 `None`。
    fn from_instance(instance: &ProviderInstance) -> Option<Arc<Self>>;

    /// 实例自己说不说它要每会话一个。只有**真的**可能带跨帧状态的那两个协议（kernel
    /// 派发与推理）会返回 true。
    fn per_session_required(&self) -> bool {
        false
    }
}

macro_rules! protocol {
    ($trait:ident, $variant:ident, $capability:path) => {
        protocol!($trait, $variant, $capability, |_instance| false);
    };
    ($trait:ident, $variant:ident, $capability:path, |$this:ident| $per_session:expr) => {
        impl Protocol for dyn $trait {
            const CAPABILITY: CapabilityId = $capability;

            fn into_instance(instance: Arc<Self>) -> ProviderInstance {
                ProviderInstance::$variant(instance)
            }

            fn from_instance(instance: &ProviderInstance) -> Option<Arc<Self>> {
                match instance {
                    ProviderInstance::$variant(inner) => Some(Arc::clone(inner)),
                    _ => None,
                }
            }

            fn per_session_required(&self) -> bool {
                let $this = self;
                $per_session
            }
        }
    };
}

protocol!(
    ImageProcessing,
    ImageProcessing,
    capabilities::IMAGE_PROCESSING
);
protocol!(
    ComputeProviding,
    ComputeProviding,
    capabilities::COMPUTE_PROVIDING,
    |instance| ComputeProviding::requires_per_session_instance(instance)
);
protocol!(
    InferenceProviding,
    InferenceProviding,
    capabilities::INFERENCE_PROVIDING,
    |instance| InferenceProviding::requires_per_session_instance(instance)
);
protocol!(
    VideoDecoderFactory,
    VideoDecoderFactory,
    capabilities::VIDEO_DECODING
);
protocol!(
    VideoEncoderFactory,
    VideoEncoderFactory,
    capabilities::VIDEO_ENCODING
);
protocol!(
    ResourceInterop,
    ResourceInterop,
    capabilities::RESOURCE_INTEROP
);
protocol!(
    ResourceAccess,
    ResourceAccess,
    capabilities::RESOURCE_ACCESS
);

/// 一个 provider 实例能被几条流共用。
///
/// 注册表发的是共享指针，而**有些实现带跨帧状态**：AI 合成的时序历史与动态接缝约束、
/// 传统链的时序状态、HighPrecision 的遮罩与三帧特征历史。两条流共用一个这样的实例会
/// 把两段历史混在一起——**不报错**，只会让某几帧的接缝跳一下。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProviderLifetime {
    /// 一个实例被所有会话共用。无状态的实现（kernel 派发、固定功能 2D）用它。
    #[default]
    Shared,
    /// 每个会话一个新实例。由 [`ProviderRegistry::instantiate_for_session`] 现造。
    PerSession,
}

/// 造一个新实例的工厂。可重复调用，每次给出**独立**的实例；造不出时为 `None`。
pub type ProviderFactory = Arc<dyn Fn() -> Option<ProviderInstance> + Send + Sync>;

/// 一次注册。工厂在 prepare 阶段被调用，不在帧处理过程中。
#[derive(Clone)]
pub struct ProviderRegistration {
    /// 形如 `"panostitch.imageprocessing.host"`。用于诊断与排除原因。
    pub id: String,
    /// 能力。
    pub capability: CapabilityId,
    /// 所在设备。
    pub device: BackendDeviceId,
    /// 实例。perSession 时是计划编译用的"样板"实例（`supports()` 是无状态的判断）。
    pub instance: ProviderInstance,
    /// 生命周期。
    pub lifetime: ProviderLifetime,
    /// 仅 perSession：造一个新实例。
    pub factory: Option<ProviderFactory>,
}

impl ProviderRegistration {
    /// id、能力齐全；perSession 必须带工厂。
    #[must_use]
    pub fn valid(&self) -> bool {
        if self.id.is_empty() || !self.capability.valid() {
            return false;
        }
        // perSession 没有工厂就没法给下一个会话造实例——那会静默退化成共享。
        self.lifetime == ProviderLifetime::Shared || self.factory.is_some()
    }
}

impl fmt::Debug for ProviderRegistration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderRegistration")
            .field("id", &self.id)
            .field("capability", &self.capability)
            .field("device", &self.device)
            .field("instance", &self.instance)
            .field("lifetime", &self.lifetime)
            .field("factory", &self.factory.is_some())
            .finish()
    }
}

/// provider 注册表。
#[derive(Clone, Debug, Default)]
pub struct ProviderRegistry {
    registrations: Vec<ProviderRegistration>,
}

impl ProviderRegistry {
    /// 空注册表。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册一个**共享**实例。能力由类型决定，注册方无法声明成别的。
    ///
    /// 实例自己说它要每会话一个时，这里**拒绝**——错法在注册那一刻就失败，而不是在
    /// 第二条流的某几帧上表现成接缝跳动。
    ///
    /// # Errors
    ///
    /// 实例要求每会话一份、id 为空或重复注册时返回 [`ErrorCode::InvalidArgument`]。
    pub fn add<P: Protocol + ?Sized>(
        &mut self,
        id: impl Into<String>,
        device: BackendDeviceId,
        instance: Arc<P>,
    ) -> Status {
        let id = id.into();
        if instance.per_session_required() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "这个实现有跨帧状态，必须用 addPerSession 注册",
            )
            .with("provider", &id));
        }
        self.add_erased(ProviderRegistration {
            id,
            capability: P::CAPABILITY,
            device,
            instance: P::into_instance(instance),
            lifetime: ProviderLifetime::Shared,
            factory: None,
        })
    }

    /// 注册一个**每会话一个**的 provider。
    ///
    /// 工厂会被调用两次以上：一次现在（造计划编译要问 `supports()` 的样板），之后每个
    /// 会话一次。所以它必须是可重复调用的，且每次给出**独立**的实例。
    ///
    /// # Errors
    ///
    /// 工厂造不出实例、id 为空或重复注册时返回 [`ErrorCode::InvalidArgument`]。
    pub fn add_per_session<P, F>(
        &mut self,
        id: impl Into<String>,
        device: BackendDeviceId,
        factory: F,
    ) -> Status
    where
        P: Protocol + ?Sized,
        F: Fn() -> Option<Arc<P>> + Send + Sync + 'static,
    {
        let id = id.into();
        let erased: ProviderFactory = Arc::new(move || factory().map(P::into_instance));
        let Some(prototype) = erased() else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "per-session 工厂造不出实例",
            )
            .with("provider", &id));
        };
        self.add_erased(ProviderRegistration {
            id,
            capability: P::CAPABILITY,
            device,
            instance: prototype,
            lifetime: ProviderLifetime::PerSession,
            factory: Some(erased),
        })
    }

    /// 造一份**会话专用**的注册表：共享的照抄，每会话的现造一个新实例。
    ///
    /// # Errors
    ///
    /// 工厂这次造不出实例返回 [`ErrorCode::InternalError`]；工厂返回同一个实例返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn instantiate_for_session(&self) -> Result<Self> {
        let mut registrations = Vec::with_capacity(self.registrations.len());
        for registration in &self.registrations {
            if registration.lifetime == ProviderLifetime::Shared {
                registrations.push(registration.clone());
                continue;
            }
            let fresh = registration.factory.as_ref().and_then(|factory| factory());
            let Some(fresh) = fresh else {
                // 工厂第一次（注册时）成功过，这次失败说明它不是可重复调用的。退化成
                // 共享那个样板实例就会把两个会话的状态混在一起。
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    "per-session 工厂第二次调用没造出实例",
                )
                .with("provider", &registration.id));
            };
            if fresh.same_instance(&registration.instance) {
                // 工厂每次返回同一个实例——那它根本不是工厂。这种写法只有画面会出错，
                // 所以必须在这里拦住。
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "per-session 工厂返回的是同一个实例",
                )
                .with("provider", &registration.id));
            }
            let mut copy = registration.clone();
            copy.instance = fresh;
            registrations.push(copy);
        }
        Ok(Self { registrations })
    }

    /// 隔离指定的生产者 provider：为它们各造一个独立实例。
    ///
    /// # Errors
    ///
    /// 名字未注册返回 [`ErrorCode::InvalidArgument`]；共享 provider 或没有工厂返回
    /// [`ErrorCode::Unsupported`]；工厂没造出独立实例返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn isolate(&self, ids: &[String]) -> Result<Self> {
        let mut result = self.clone();
        let mut visited: Vec<&str> = Vec::new();
        for id in ids {
            if visited.contains(&id.as_str()) {
                continue;
            }
            visited.push(id);
            let Some(registration) = result
                .registrations
                .iter_mut()
                .find(|registration| &registration.id == id)
            else {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "Unknown producer provider",
                )
                .with("provider", id));
            };
            let factory = match (&registration.lifetime, &registration.factory) {
                (ProviderLifetime::PerSession, Some(factory)) => Arc::clone(factory),
                _ => {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::Unsupported,
                        "Producer requires an independent provider factory",
                    )
                    .with("provider", id));
                }
            };
            match factory() {
                Some(fresh) if !fresh.same_instance(&registration.instance) => {
                    registration.instance = fresh;
                }
                _ => {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::InvalidArgument,
                        "Producer factory did not isolate state",
                    )
                    .with("provider", id));
                }
            }
        }
        Ok(result)
    }

    /// 取用某设备上的某项能力。同一设备上有多个时返回先注册的那个。
    ///
    /// # Errors
    ///
    /// 找不到时返回 [`ErrorCode::Unsupported`]。
    pub fn acquire<P: Protocol + ?Sized>(&self, device: BackendDeviceId) -> Result<Arc<P>> {
        let found = self.find(P::CAPABILITY, device)?;
        P::from_instance(&found.instance).ok_or_else(|| mismatch(&found.id, P::CAPABILITY, found))
    }

    /// 按**注册名**取用。执行计划记的是名字——它是编译阶段在诸多候选里选定的那一个。
    ///
    /// # Errors
    ///
    /// 名字未注册返回 [`ErrorCode::Unsupported`]；名字对上但能力不符返回
    /// [`ErrorCode::IncompatibleSurface`]。
    pub fn acquire_named<P: Protocol + ?Sized>(&self, id: &str) -> Result<Arc<P>> {
        let found = self.find_named(P::CAPABILITY, id)?;
        P::from_instance(&found.instance).ok_or_else(|| mismatch(id, P::CAPABILITY, found))
    }

    /// 该能力的全部候选，按注册顺序。计划编译据此逐个硬过滤。
    #[must_use]
    pub fn candidates(&self, capability: CapabilityId) -> Vec<ProviderRegistration> {
        self.registrations
            .iter()
            .filter(|registration| registration.capability == capability)
            .cloned()
            .collect()
    }

    /// 全部注册。
    #[must_use]
    pub fn registrations(&self) -> &[ProviderRegistration] {
        &self.registrations
    }

    /// 注册数。
    #[must_use]
    pub fn size(&self) -> usize {
        self.registrations.len()
    }

    fn add_erased(&mut self, registration: ProviderRegistration) -> Status {
        if !registration.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "provider 注册缺少 id、能力或实例",
            ));
        }
        let duplicate = self.registrations.iter().any(|existing| {
            existing.capability == registration.capability
                && existing.device == registration.device
                && existing.id == registration.id
        });
        if duplicate {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "同一设备上重复注册了同一个 provider",
            )
            .with("provider", &registration.id)
            .with("capability", registration.capability));
        }
        self.registrations.push(registration);
        Ok(())
    }

    fn find(
        &self,
        capability: CapabilityId,
        device: BackendDeviceId,
    ) -> Result<&ProviderRegistration> {
        self.registrations
            .iter()
            .find(|registration| {
                registration.capability == capability && registration.device == device
            })
            .ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "该设备上没有注册所需能力",
                )
                .with("capability", capability)
                .with("device", device.value())
            })
    }

    fn find_named(&self, capability: CapabilityId, id: &str) -> Result<&ProviderRegistration> {
        let Some(registration) = self
            .registrations
            .iter()
            .find(|registration| registration.id == id)
        else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "没有注册这个名字的 provider",
            )
            .with("provider", id)
            .with("capability", capability));
        };
        // 名字对上了但能力对不上，是**另一种错误**：调用方拿错了协议，不是"没注册"。
        if registration.capability != capability {
            return Err(mismatch(id, capability, registration));
        }
        Ok(registration)
    }
}

fn mismatch(id: &str, capability: CapabilityId, actual: &ProviderRegistration) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::IncompatibleSurface,
        "该 provider 提供的不是所需能力",
    )
    .with("provider", id)
    .with("capability", capability)
    .with("actual", actual.capability)
}
