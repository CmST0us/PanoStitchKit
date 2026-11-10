// SPDX-License-Identifier: LicenseRef-Proprietary

//! 资源的身份不是指针，也不是宽高。
//!
//! 池会复用同一块 allocation：地址相同、尺寸相同，但内容属于另一帧。因此身份必须包含
//! generation，缓存键必须包含资源域、allocation、generation、拥有者和描述符身份。只按
//! fd、地址或宽高缓存，迟早会把上一帧的像素当成这一帧的。

use core::fmt;
use std::sync::Arc;

use pano_core::{Error, ErrorCode, Identifier, Result, domain};

use crate::access::Access;
use crate::completion::Completion;
use crate::native_layout::NativeLayoutToken;
use crate::resource_domain::ResourceDomainId;

/// [`AllocationId`] 的标签。
pub enum AllocationTag {}

/// 一次分配。池复用同一个 `AllocationId`，但每次复用推进 generation。
pub type AllocationId = Identifier<AllocationTag>;

/// 同一 allocation 的复用世代。持有旧 generation 的句柄必须被判定为过期，而不是读到
/// 别人的数据。
pub type Generation = u64;

/// 资源的完整描述。
///
/// 这里没有任何原生类型：没有 fd、没有指针、没有 `MTLTexture`。原生布局封在 token
/// 里，只有 adapter 能解释。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceDescriptor {
    /// 所在资源域。
    pub domain: ResourceDomainId,
    /// 分配身份。
    pub allocation: AllocationId,
    /// 复用世代。
    pub generation: Generation,
    /// 字节大小。对纹理而言是分配大小，不足以推导 stride。
    pub size_in_bytes: u64,
    /// 访问能力。
    pub access: Access,
    /// 原生布局。
    pub layout: NativeLayoutToken,
}

impl ResourceDescriptor {
    /// 无效描述。
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            domain: ResourceDomainId::new(""),
            allocation: AllocationId::new(0),
            generation: 0,
            size_in_bytes: 0,
            access: Access::NONE,
            layout: NativeLayoutToken::linear_layout(),
        }
    }

    /// 域、allocation 与 generation 都已指定。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.domain.valid() && self.allocation.valid() && self.generation != 0
    }

    /// 人类可读的描述。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ResourceDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}#{} bytes={} access={} layout={}",
            self.domain.name(),
            self.allocation.value(),
            self.generation,
            self.size_in_bytes,
            self.access,
            self.layout
        )
    }
}

/// allocation 的拥有者。
///
/// 释放条件由它判定：没有借用者、读写任务真正完成、decoder/encoder 已经归还。CPU
/// 引用计数归零不能代替这些条件。
pub trait ResourceOwner: Send + Sync {
    /// 最后一个租约销毁时调用。实现方在这里做池回收或真正释放。
    fn on_lease_released(&self, descriptor: &ResourceDescriptor);

    /// 设备丢失后资源被隔离，不再回池。
    fn alive(&self) -> bool;
}

struct LeaseState {
    descriptor: ResourceDescriptor,
    owner: Arc<dyn ResourceOwner>,
    ready: Completion,
}

impl Drop for LeaseState {
    fn drop(&mut self) {
        // 拥有者已经因设备丢失被隔离时不回池：那块内存的状态未知，复用它只会把故障
        // 扩散到下一帧。
        if self.owner.alive() {
            self.owner.on_lease_released(&self.descriptor);
        }
    }
}

static INVALID_DESCRIPTOR: ResourceDescriptor = ResourceDescriptor::invalid();
static IMMEDIATE: Completion = Completion::immediate();

/// 只读租约。可复制：多个消费者可以同时持有同一份已发布的资源。
///
/// 持有租约只保证资源不会被回收，不保证像素已经可读——那要等 [`ResourceLease::ready`]。
#[derive(Clone, Default)]
pub struct ResourceLease {
    state: Option<Arc<LeaseState>>,
}

impl ResourceLease {
    /// 以描述、拥有者与就绪信号构造。最后一份副本销毁时通知拥有者。
    #[must_use]
    pub fn new(
        descriptor: ResourceDescriptor,
        owner: Arc<dyn ResourceOwner>,
        ready: Completion,
    ) -> Self {
        Self {
            state: Some(Arc::new(LeaseState {
                descriptor,
                owner,
                ready,
            })),
        }
    }

    /// 描述有效且拥有者仍然存活。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.descriptor.valid() && state.owner.alive())
    }

    /// 资源描述。空租约返回无效描述。
    #[must_use]
    pub fn descriptor(&self) -> &ResourceDescriptor {
        self.state
            .as_ref()
            .map_or(&INVALID_DESCRIPTOR, |state| &state.descriptor)
    }

    /// 所在资源域。
    #[must_use]
    pub fn domain(&self) -> ResourceDomainId {
        self.descriptor().domain
    }

    /// 复用世代。
    #[must_use]
    pub fn generation(&self) -> Generation {
        self.descriptor().generation
    }

    /// 访问能力。
    #[must_use]
    pub fn access(&self) -> Access {
        self.descriptor().access
    }

    /// 像素何时可读。消费者可以先持有句柄，依赖满足后才能读。
    #[must_use]
    pub fn ready(&self) -> &Completion {
        self.state.as_ref().map_or(&IMMEDIATE, |state| &state.ready)
    }

    /// 该租约描述的仍是当初那一代内容吗。池复用后旧租约必须为 false。
    #[must_use]
    pub fn matches(&self, expected: &ResourceDescriptor) -> bool {
        let Some(state) = &self.state else {
            return false;
        };
        let actual = &state.descriptor;
        // generation 是关键的一项：池复用后 allocation 与 domain 都相同，只有
        // generation 能区分"还是那份内容"和"已经是别人的了"。
        actual.domain == expected.domain
            && actual.allocation == expected.allocation
            && actual.generation == expected.generation
    }

    /// 同一次不可变发布的副本共享身份。不同拥有者的相同 allocation 号、或分别发布
    /// 的视图都不算。
    #[must_use]
    pub fn same_publication(&self, other: &Self) -> bool {
        match (&self.state, &other.state) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }

    /// 拥有者。空租约返回 `None`。
    #[must_use]
    pub fn owner(&self) -> Option<&Arc<dyn ResourceOwner>> {
        self.state.as_ref().map(|state| &state.owner)
    }
}

impl fmt::Debug for ResourceLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceLease")
            .field("descriptor", self.descriptor())
            .field("ready", self.ready())
            .finish()
    }
}

/// 独占写租约。
///
/// stage 申请它来写入，提交时把写权限交给在途任务，之后发布只读租约。只可移动，保证
/// 同一时刻只有一个写者。没发布就丢弃 → 照样回池：失败路径比成功路径多得多。
#[derive(Default)]
pub struct WritableLease {
    descriptor: ResourceDescriptor,
    owner: Option<Arc<dyn ResourceOwner>>,
}

impl WritableLease {
    /// 以描述与拥有者构造。
    #[must_use]
    pub fn new(descriptor: ResourceDescriptor, owner: Arc<dyn ResourceOwner>) -> Self {
        Self {
            descriptor,
            owner: Some(owner),
        }
    }

    /// 持有拥有者且描述有效。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.owner.is_some() && self.descriptor.valid()
    }

    /// 资源描述。
    #[must_use]
    pub fn descriptor(&self) -> &ResourceDescriptor {
        &self.descriptor
    }

    /// 拥有者。
    #[must_use]
    pub fn owner(&self) -> Option<&Arc<dyn ResourceOwner>> {
        self.owner.as_ref()
    }

    /// 写入完成后发布为只读租约，并附上"何时可读"的 Completion。
    ///
    /// 消费本对象：写权限不能同时属于两个人。发布后资源只读。
    ///
    /// # Errors
    ///
    /// 无效的写租约返回 [`ErrorCode::NotReady`]。
    pub fn publish(mut self, ready: Completion) -> Result<ResourceLease> {
        if !self.valid() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::NotReady,
                "无效的写租约不能发布",
            ));
        }
        let mut published = core::mem::take(&mut self.descriptor);
        let Some(owner) = self.owner.take() else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::NotReady,
                "无效的写租约不能发布",
            ));
        };
        published.access = published.access & !Access::DEVICE_WRITE;
        Ok(ResourceLease::new(published, owner, ready))
    }

    /// 回池并置空。
    fn release(&mut self) {
        // 与只读租约同一条规则：拥有者因设备丢失被隔离时不回池。
        if let Some(owner) = self.owner.take() {
            if self.descriptor.valid() && owner.alive() {
                owner.on_lease_released(&self.descriptor);
            }
        }
        self.descriptor = ResourceDescriptor::default();
    }
}

impl Drop for WritableLease {
    fn drop(&mut self) {
        self.release();
    }
}

impl fmt::Debug for WritableLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WritableLease")
            .field("descriptor", &self.descriptor)
            .field("owned", &self.owner.is_some())
            .finish()
    }
}
