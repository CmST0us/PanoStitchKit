// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 设备上下文：设备、命令队列、着色器库与管线缓存。
//!
//! 它是所有 kernel 包共用的那一份状态。拆出来的理由是**每个 kernel 包都需要它，但没有
//! 一个 kernel 包应该拥有它**——原实现把设备、队列、缓存和十几个渲染操作放在同一个类
//! 里，结果是加一个 operation 就要动那个类。
//!
//! 框架用 dlopen 打开而不是链接：这样"系统上没有 Metal"是一个可以返回的结果，而不是
//! 启动时的动态链接失败。
//!
//! 生存期有一条硬性顺序：Metal 对象必须在 dlclose 之前释放。释放路径按这个顺序做，调用
//! 方不需要知道。
//!
//! 与 C++ 的一处形式差别：C++ 的 `MetalContext` 不可复制，资源池、纹理池与命令批以引用
//! 持有它并要求它活得更久。这里 [`MetalContext`] 是一个**共享句柄**，`Clone` 得到的是
//! 同一份设备状态，于是"上下文活得比使用者久"由引用计数保证，而不是由调用方记住。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_core::{ErrorCode, Result, Status};

use crate::objc_runtime::{
    AutoreleasePool, MetalObject, Retained, class, error_description, ns_string, platform_error,
    sel, send, unavailable,
};

/// 上下文的状态。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContextState {
    /// 还没尝试初始化。
    #[default]
    Idle,
    /// 就绪。
    Ready,
    /// 初始化失败，且失败原因已记录。再次 [`MetalContext::initialize`] 会重试。
    Failed,
}

/// 渲染管线请求。
///
/// `library_name` 为空时用默认库；否则用 [`MetalContext::add_library_from_data`] 注册的
/// 那个。`color_formats` 是各个 color attachment 的 `MTLPixelFormat`。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderPipelineRequest {
    /// 缓存键。
    pub cache_name: String,
    /// 顶点函数名。
    pub vertex_function: String,
    /// 片元函数名。
    pub fragment_function: String,
    /// 各 color attachment 的像素格式。
    pub color_formats: Vec<usize>,
    /// 着色器库名。空串表示默认库。
    pub library_name: String,
}

/// 名字 → (库对象, AIR 字节的指纹)。指纹用来挡住"同名不同数据"。
#[derive(Debug)]
struct Library {
    object: Retained,
    fingerprint: u64,
}

#[derive(Default)]
struct State {
    #[cfg(target_vendor = "apple")]
    foundation: Option<libloading::os::unix::Library>,
    #[cfg(target_vendor = "apple")]
    metal: Option<pano_sys_apple::MetalLibrary>,
    device: Option<Retained>,
    command_queue: Option<Retained>,
    library: Option<Retained>,
    device_name: String,
    libraries: BTreeMap<String, Library>,
    pipelines: BTreeMap<String, Retained>,
    status: ContextState,
}

// SAFETY: 这里持有的 Metal 对象（MTLDevice、MTLCommandQueue、MTLLibrary 与管线状态）都是
// Apple 文档声明的线程安全对象；框架句柄只在持锁时打开与关闭。整个状态总在
// `MetalContext` 的互斥锁之内访问。
unsafe impl Send for State {}

impl core::fmt::Debug for State {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("State")
            .field("device", &self.device)
            .field("device_name", &self.device_name)
            .field("libraries", &self.libraries.keys().collect::<Vec<_>>())
            .field("pipelines", &self.pipelines.len())
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

impl State {
    fn object(slot: Option<&Retained>) -> MetalObject {
        slot.map_or(core::ptr::null_mut(), Retained::get)
    }

    fn release_unlocked(&mut self) {
        // 顺序是硬性的：Metal 对象必须在 dlclose 之前释放，否则它们的 release 会调进
        // 已经卸载的镜像。
        self.pipelines.clear();
        self.libraries.clear();
        self.library = None;
        self.command_queue = None;
        self.device = None;
        self.device_name.clear();
        #[cfg(target_vendor = "apple")]
        {
            self.metal = None;
            self.foundation = None;
        }
        self.status = ContextState::Idle;
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.release_unlocked();
    }
}

#[derive(Debug, Default)]
struct Inner {
    state: Mutex<State>,
}

/// Metal 设备上下文。共享句柄：`Clone` 得到同一份状态。
#[derive(Clone, Debug, Default)]
pub struct MetalContext {
    inner: Arc<Inner>,
}

fn not_ready() -> pano_core::Error {
    platform_error(ErrorCode::NotReady, "Metal 上下文尚未就绪")
}

impl MetalContext {
    /// 一个尚未初始化的上下文。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// 打开框架、创建设备与队列、编译着色器库。已就绪时是空操作。
    ///
    /// `fast_math = false` 用于要求显式舍入顺序的 kernel；只影响这次初始化的库。
    ///
    /// # Errors
    ///
    /// 框架无法加载、没有设备或着色器编译失败时返回错误，状态变为
    /// [`ContextState::Failed`]。非 Apple 平台上总是返回 unsupported。
    pub fn initialize(&self, shader_source: &str, fast_math: bool) -> Status {
        let mut state = self.lock();
        initialize_locked(&mut state, shader_source, fast_math)
    }

    /// 释放全部 Metal 对象并关闭框架。之后可以重新 [`MetalContext::initialize`]。
    pub fn reset(&self) {
        self.lock().release_unlocked();
    }

    /// 当前状态。
    #[must_use]
    pub fn state(&self) -> ContextState {
        self.lock().status
    }

    /// 设备名。未就绪时为空串。
    #[must_use]
    pub fn device_name(&self) -> String {
        self.lock().device_name.clone()
    }

    /// `id<MTLDevice>`。未就绪时为 nil。所有权仍归上下文。
    #[must_use]
    pub fn device(&self) -> MetalObject {
        State::object(self.lock().device.as_ref())
    }

    /// `id<MTLCommandQueue>`。未就绪时为 nil。
    #[must_use]
    pub fn command_queue(&self) -> MetalObject {
        State::object(self.lock().command_queue.as_ref())
    }

    /// [`MetalContext::initialize`] 编译出的默认库。没有时为 nil。
    #[must_use]
    pub fn library(&self) -> MetalObject {
        State::object(self.lock().library.as_ref())
    }

    /// 追加一个由**预编译 AIR 数据**构成的着色器库。
    ///
    /// AIR 是数据，不是代码：provider 只接受字节，不去依赖某个构建目标生成的产物。同名
    /// 重复注册不同数据会被拒绝——那多半是名字撞了，而不是有意替换。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、数据为空、名字被另一份数据占用或 Metal 拒绝这份数据时失败。
    pub fn add_library_from_data(&self, name: &str, air: &[u8]) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let mut state = self.lock();
        if state.status != ContextState::Ready {
            return Err(not_ready());
        }
        if air.is_empty() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("着色器库 {name} 的 AIR 数据为空"),
            ));
        }
        let fingerprint = fingerprint_of(air);
        if let Some(existing) = state.libraries.get(name) {
            // 同名但数据不同：静默返回旧的那个会让调用方拿到完全不相干的函数。
            if existing.fingerprint != fingerprint {
                return Err(platform_error(
                    ErrorCode::ResourceMismatch,
                    format!("着色器库名字 {name} 已被另一份 AIR 占用"),
                ));
            }
            return Ok(());
        }

        let _pool = AutoreleasePool::new();
        let device = State::object(state.device.as_ref());
        let (library, error) = library_with_data(device, air)?;
        if library.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InvalidFormat,
                format!("无法从 AIR 数据创建着色器库 {name}：{description}"),
            ));
        }
        state.libraries.insert(
            name.to_owned(),
            Library {
                // SAFETY: `newLibraryWithData:error:` 返回 +1 引用。
                object: unsafe { Retained::adopt(library) },
                fingerprint,
            },
        );
        Ok(())
    }

    /// 已注册的库名（不含 [`MetalContext::initialize`] 编译出的默认库）。
    #[must_use]
    pub fn library_names(&self) -> Vec<String> {
        self.lock().libraries.keys().cloned().collect()
    }

    /// 运行时从 MSL 源码编译并按名称注册一个着色器库（同名同源码幂等复用）。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、源码为空、同名已被不同源码占用或 Metal 编译失败时返回错误。
    pub fn add_library_from_source(
        &self,
        name: &str,
        shader_source: &str,
        fast_math: bool,
    ) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let mut state = self.lock();
        if state.status != ContextState::Ready {
            return Err(not_ready());
        }
        if shader_source.is_empty() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("着色器库 {name} 的 MSL 源码为空"),
            ));
        }
        let fingerprint = fingerprint_of(shader_source.as_bytes());
        if let Some(existing) = state.libraries.get(name) {
            if existing.fingerprint != fingerprint {
                return Err(platform_error(
                    ErrorCode::ResourceMismatch,
                    format!("着色器库名字 {name} 已被另一份源码占用"),
                ));
            }
            return Ok(());
        }

        let _pool = AutoreleasePool::new();
        let string_class = class(c"NSString");
        let options_class = class(c"MTLCompileOptions");
        if string_class.is_null() || options_class.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Metal 运行期缺少 NSString 或 MTLCompileOptions",
            ));
        }
        let source = ns_string(shader_source);
        // SAFETY: `MTLCompileOptions` 响应 `+alloc`。
        let allocated: MetalObject = unsafe { send(options_class, sel!("alloc"), ()) };
        let mut options = Retained::null();
        // SAFETY: `init` 消耗 `alloc` 的引用并返回 +1 引用。
        let initialized: MetalObject = unsafe { send(allocated, sel!("init"), ()) };
        // SAFETY: `initialized` 是 +1 引用，转交给 `options`。
        unsafe { options.reset(initialized) };
        if !fast_math {
            // SAFETY: `options` 是存活的 MTLCompileOptions；`setFastMathEnabled:` 接受 BOOL。
            unsafe {
                send::<(), _>(
                    options.get(),
                    sel!("setFastMathEnabled:"),
                    (crate::objc_runtime::no(),),
                );
            };
        }
        let device = State::object(state.device.as_ref());
        let mut error: MetalObject = core::ptr::null_mut();
        // SAFETY: `device` 存活；参数依次是 NSString、MTLCompileOptions 与 NSError** 出参。
        let library: MetalObject = unsafe {
            send(
                device,
                sel!("newLibraryWithSource:options:error:"),
                (source, options.get(), &raw mut error),
            )
        };
        if library.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("编译着色器库 {name} 失败：{description}"),
            ));
        }
        state.libraries.insert(
            name.to_owned(),
            Library {
                // SAFETY: `newLibraryWithSource:options:error:` 返回 +1 引用。
                object: unsafe { Retained::adopt(library) },
                fingerprint,
            },
        );
        Ok(())
    }

    /// 按指定着色器库名与函数名获取计算管线（`library_name` 为空时走默认库），自动缓存。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、指定库不存在、函数缺失或管线创建失败时返回错误。
    pub fn compute_pipeline_in_library(
        &self,
        library_name: &str,
        function_name: &str,
    ) -> Result<MetalObject> {
        if library_name.is_empty() {
            return self.compute_pipeline(function_name);
        }
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let mut state = self.lock();
        if state.status != ContextState::Ready {
            return Err(not_ready());
        }
        let cache_key = format!("{library_name}::{function_name}");
        if let Some(cached) = state.pipelines.get(&cache_key) {
            return Ok(cached.get());
        }
        let Some(found) = state.libraries.get(library_name) else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("没有名为 {library_name} 的着色器库"),
            ));
        };
        let library = found.object.get();
        if library.is_null() {
            return Err(platform_error(
                ErrorCode::NotReady,
                format!("着色器库 {library_name} 句柄为空"),
            ));
        }

        let _pool = AutoreleasePool::new();
        let name = ns_string(function_name);
        let mut function = Retained::null();
        // SAFETY: `library` 为存活的 MTLLibrary；`newFunctionWithName:` 返回 +1 引用或 nil。
        let created: MetalObject = unsafe { send(library, sel!("newFunctionWithName:"), (name,)) };
        // SAFETY: `created` 是 `new…` 方法返回的 +1 引用。
        unsafe { function.reset(created) };
        if function.get().is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("着色器库 {library_name} 里没有函数 {function_name}"),
            ));
        }
        let mut error: MetalObject = core::ptr::null_mut();
        let device = State::object(state.device.as_ref());
        // SAFETY: `device` 是存活的 MTLDevice；参数是存活的 MTLFunction 与 NSError** 出参。
        let pipeline: MetalObject = unsafe {
            send(
                device,
                sel!("newComputePipelineStateWithFunction:error:"),
                (function.get(), &raw mut error),
            )
        };
        if pipeline.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("创建计算管线 {cache_key} 失败：{description}"),
            ));
        }
        // SAFETY: `new…` 方法返回的 +1 引用转交给缓存。
        let retained = unsafe { Retained::adopt(pipeline) };
        state.pipelines.insert(cache_key, retained);
        Ok(pipeline)
    }

    /// 按函数名取计算管线，缓存命中时不重新编译。用默认库。返回的对象归上下文所有。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、库里没有这个函数或管线创建失败时返回错误。
    pub fn compute_pipeline(&self, function_name: &str) -> Result<MetalObject> {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let mut state = self.lock();
        if state.status != ContextState::Ready {
            return Err(not_ready());
        }
        if let Some(cached) = state.pipelines.get(function_name) {
            return Ok(cached.get());
        }

        let _pool = AutoreleasePool::new();
        let name = ns_string(function_name);
        let mut function = Retained::null();
        let library = State::object(state.library.as_ref());
        // SAFETY: `library` 为 nil 或 MTLLibrary；`newFunctionWithName:` 返回 +1 的
        // `id<MTLFunction>` 或 nil。
        let created: MetalObject = unsafe { send(library, sel!("newFunctionWithName:"), (name,)) };
        // SAFETY: `created` 是 `new…` 方法返回的 +1 引用。
        unsafe { function.reset(created) };
        if function.get().is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("着色器库里没有函数 {function_name}"),
            ));
        }
        let mut error: MetalObject = core::ptr::null_mut();
        let device = State::object(state.device.as_ref());
        // SAFETY: `device` 是存活的 MTLDevice；参数是存活的 MTLFunction 与一个 NSError**
        // 出参，返回 +1 的管线状态或 nil。
        let pipeline: MetalObject = unsafe {
            send(
                device,
                sel!("newComputePipelineStateWithFunction:error:"),
                (function.get(), &raw mut error),
            )
        };
        if pipeline.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("创建计算管线失败：{description}"),
            ));
        }
        // SAFETY: `new…` 方法返回的 +1 引用转交给缓存。
        let retained = unsafe { Retained::adopt(pipeline) };
        state.pipelines.insert(function_name.to_owned(), retained);
        Ok(pipeline)
    }

    /// 渲染管线。缓存命中时不重新编译。返回的对象归上下文所有。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、没有 color attachment、库或函数不存在、管线创建失败时返回错误。
    pub fn render_pipeline(&self, request: &RenderPipelineRequest) -> Result<MetalObject> {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let mut state = self.lock();
        if state.status != ContextState::Ready {
            return Err(not_ready());
        }
        if request.color_formats.is_empty() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("渲染管线 {} 没有 color attachment", request.cache_name),
            ));
        }
        if let Some(cached) = state.pipelines.get(&request.cache_name) {
            return Ok(cached.get());
        }

        let mut library = State::object(state.library.as_ref());
        if !request.library_name.is_empty() {
            let Some(found) = state.libraries.get(&request.library_name) else {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    format!("没有名为 {} 的着色器库", request.library_name),
                ));
            };
            library = found.object.get();
        }
        if library.is_null() {
            return Err(platform_error(
                ErrorCode::NotReady,
                format!("渲染管线 {} 没有可用的着色器库", request.cache_name),
            ));
        }

        let _pool = AutoreleasePool::new();
        let string_class = class(c"NSString");
        let descriptor_class = class(c"MTLRenderPipelineDescriptor");
        if string_class.is_null() || descriptor_class.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Metal 运行期缺少 NSString 或 MTLRenderPipelineDescriptor",
            ));
        }
        let function_for = |name: &str| -> MetalObject {
            let name = ns_string(name);
            // SAFETY: `library` 是存活的 MTLLibrary；`newFunctionWithName:` 返回 +1 引用
            // 或 nil。
            unsafe { send(library, sel!("newFunctionWithName:"), (name,)) }
        };
        let mut vertex = Retained::null();
        let mut fragment = Retained::null();
        let mut descriptor = Retained::null();
        // SAFETY: `new…` 方法返回 +1 引用，转交给 `vertex`。
        unsafe { vertex.reset(function_for(&request.vertex_function)) };
        // SAFETY: 同上，转交给 `fragment`。
        unsafe { fragment.reset(function_for(&request.fragment_function)) };
        // SAFETY: `MTLRenderPipelineDescriptor` 响应 `+alloc`，返回 `id`。
        let allocated: MetalObject = unsafe { send(descriptor_class, sel!("alloc"), ()) };
        // SAFETY: `allocated` 是刚分配的实例；`init` 消耗它并返回 +1 引用。
        let initialized: MetalObject = unsafe { send(allocated, sel!("init"), ()) };
        // SAFETY: `initialized` 是 +1 引用，转交给 `descriptor`。
        unsafe { descriptor.reset(initialized) };
        if vertex.get().is_null() || fragment.get().is_null() || descriptor.get().is_null() {
            return Err(platform_error(
                ErrorCode::InvalidFormat,
                format!(
                    "着色器库里没有 {} 或 {}",
                    request.vertex_function, request.fragment_function
                ),
            ));
        }
        // SAFETY: 描述符与函数都存活；setter 无返回值。
        unsafe {
            send::<(), _>(
                descriptor.get(),
                sel!("setVertexFunction:"),
                (vertex.get(),),
            );
        };
        // SAFETY: 同上。
        unsafe {
            send::<(), _>(
                descriptor.get(),
                sel!("setFragmentFunction:"),
                (fragment.get(),),
            );
        };
        // SAFETY: 描述符存活；`colorAttachments` 返回不归调用方所有的数组对象。
        let attachments: MetalObject =
            unsafe { send(descriptor.get(), sel!("colorAttachments"), ()) };
        for (index, &format) in request.color_formats.iter().enumerate() {
            // SAFETY: `attachments` 是 MTLRenderPipelineColorAttachmentDescriptorArray；
            // 下标参数是 NSUInteger。
            let attachment: MetalObject =
                unsafe { send(attachments, sel!("objectAtIndexedSubscript:"), (index,)) };
            if attachment.is_null() {
                return Err(platform_error(
                    ErrorCode::InternalError,
                    format!("取不到 color attachment {index}"),
                ));
            }
            // SAFETY: `attachment` 存活；`setPixelFormat:` 接受 NSUInteger。
            unsafe { send::<(), _>(attachment, sel!("setPixelFormat:"), (format,)) };
        }
        let mut error: MetalObject = core::ptr::null_mut();
        let device = State::object(state.device.as_ref());
        // SAFETY: `device` 是存活的 MTLDevice；参数是存活的描述符与 NSError** 出参，返回
        // +1 的管线状态或 nil。
        let pipeline: MetalObject = unsafe {
            send(
                device,
                sel!("newRenderPipelineStateWithDescriptor:error:"),
                (descriptor.get(), &raw mut error),
            )
        };
        if pipeline.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("创建渲染管线 {} 失败：{description}", request.cache_name),
            ));
        }
        // SAFETY: `new…` 方法返回的 +1 引用转交给缓存。
        let retained = unsafe { Retained::adopt(pipeline) };
        state.pipelines.insert(request.cache_name.clone(), retained);
        Ok(pipeline)
    }

    /// 已缓存的管线数。
    #[must_use]
    pub fn cached_pipeline_count(&self) -> usize {
        self.lock().pipelines.len()
    }
}

/// FNV-1a，与 C++ 的 `fingerprintOf` 逐字一致（按 64 位无符号环绕）。
fn fingerprint_of(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for &value in bytes {
        hash = (hash ^ u64::from(value)).wrapping_mul(1_099_511_628_211);
    }
    hash
}

#[cfg(target_vendor = "apple")]
fn initialize_locked(state: &mut State, shader_source: &str, fast_math: bool) -> Status {
    use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    use pano_sys_apple::{FOUNDATION_FRAMEWORK_PATH, METAL_FRAMEWORK_PATH, MetalLibrary};

    use crate::objc_runtime::{dynamic_library_error, objective_c_string};

    if state.status == ContextState::Ready {
        return Ok(());
    }
    state.release_unlocked();

    // SAFETY: Foundation 是系统框架，加载它只运行系统自己的初始化代码。
    match unsafe { Library::open(Some(FOUNDATION_FRAMEWORK_PATH), RTLD_NOW | RTLD_LOCAL) } {
        Ok(library) => state.foundation = Some(library),
        Err(error) => {
            state.status = ContextState::Failed;
            return Err(dynamic_library_error(
                "Foundation.framework",
                Some(&error.to_string()),
            ));
        }
    }
    // SAFETY: 同上，Metal 是系统框架。
    let metal = match unsafe { Library::open(Some(METAL_FRAMEWORK_PATH), RTLD_NOW | RTLD_LOCAL) } {
        Ok(library) => library,
        Err(error) => {
            state.status = ContextState::Failed;
            return Err(dynamic_library_error(
                "Metal.framework",
                Some(&error.to_string()),
            ));
        }
    };
    // SAFETY: 只解析 `MTLCreateSystemDefaultDevice`，其签名由 Metal 的 C ABI 固定。
    let Ok(library) = (unsafe { MetalLibrary::from_library(metal) }) else {
        state.status = ContextState::Failed;
        return Err(platform_error(
            ErrorCode::Unsupported,
            "当前进程无法解析 Objective-C / Metal 的运行期 ABI",
        ));
    };
    state.metal = Some(library);

    // Metal 对象都在这个闭包里创建，让 autorelease pool 与局部对象在下面的错误清理之前
    // 析构——先 dlclose 会让它们的 release 失去 ABI。
    let setup = (|| -> Status {
        let _pool = AutoreleasePool::new();
        let device = match &state.metal {
            // SAFETY: 函数指针由 `from_library` 解析；返回 +1 的 `id<MTLDevice>` 或 nil。
            Some(metal) => unsafe { metal.MTLCreateSystemDefaultDevice() },
            None => core::ptr::null_mut(),
        };
        if device.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "系统没有可用的 Metal 设备",
            ));
        }
        // SAFETY: `MTLCreateSystemDefaultDevice` 返回 +1 引用。
        state.device = Some(unsafe { Retained::adopt(device) });
        // SAFETY: `device` 存活；`newCommandQueue` 返回 +1 引用或 nil。
        let queue: MetalObject = unsafe { send(device, sel!("newCommandQueue"), ()) };
        if queue.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Metal 设备无法创建 command queue",
            ));
        }
        // SAFETY: `new…` 方法返回 +1 引用。
        state.command_queue = Some(unsafe { Retained::adopt(queue) });
        // SAFETY: `device` 存活；`name` 返回不归调用方所有的 NSString。
        let name: MetalObject = unsafe { send(device, sel!("name"), ()) };
        // SAFETY: `name` 为 nil 或 NSString。
        state.device_name = unsafe { objective_c_string(name) };

        if shader_source.is_empty() {
            return Ok(());
        }

        let string_class = class(c"NSString");
        let options_class = class(c"MTLCompileOptions");
        if string_class.is_null() || options_class.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Metal 运行期缺少 NSString 或 MTLCompileOptions",
            ));
        }
        let source = ns_string(shader_source);
        // SAFETY: `MTLCompileOptions` 响应 `+alloc`。
        let allocated: MetalObject = unsafe { send(options_class, sel!("alloc"), ()) };
        let mut options = Retained::null();
        // SAFETY: `init` 消耗 `alloc` 的引用并返回 +1 引用。
        let initialized: MetalObject = unsafe { send(allocated, sel!("init"), ()) };
        // SAFETY: `initialized` 是 +1 引用，转交给 `options`。
        unsafe { options.reset(initialized) };
        if !fast_math {
            // SAFETY: `options` 是 MTLCompileOptions；`setFastMathEnabled:` 接受 BOOL。
            unsafe {
                send::<(), _>(
                    options.get(),
                    sel!("setFastMathEnabled:"),
                    (crate::objc_runtime::no(),),
                );
            };
        }
        let mut error: MetalObject = core::ptr::null_mut();
        // SAFETY: `device` 存活；参数是 NSString、MTLCompileOptions 与 NSError** 出参，返回
        // +1 的 MTLLibrary 或 nil。
        let library: MetalObject = unsafe {
            send(
                device,
                sel!("newLibraryWithSource:options:error:"),
                (source, options.get(), &raw mut error),
            )
        };
        if library.is_null() {
            // SAFETY: `error` 是 Metal 写回的 NSError 或 nil。
            let description = unsafe { error_description(error) };
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("Metal 着色器编译失败：{description}"),
            ));
        }
        // SAFETY: `new…` 方法返回 +1 引用。
        state.library = Some(unsafe { Retained::adopt(library) });
        Ok(())
    })();

    if let Err(error) = setup {
        state.release_unlocked();
        state.status = ContextState::Failed;
        return Err(error);
    }
    state.status = ContextState::Ready;
    Ok(())
}

#[cfg(not(target_vendor = "apple"))]
fn initialize_locked(state: &mut State, _shader_source: &str, _fast_math: bool) -> Status {
    state.status = ContextState::Failed;
    Err(unavailable())
}

/// `newLibraryWithData:error:`。返回 (库, 错误)。
///
/// `dispatch_data_create` 是 C 接口，不是 Objective-C——可以直接调用，不必再走一次
/// `objc_msgSend`。
#[cfg(target_vendor = "apple")]
fn library_with_data(device: MetalObject, air: &[u8]) -> Result<(MetalObject, MetalObject)> {
    use pano_sys_apple as sys;

    // SAFETY: `air` 在调用期间有效；默认析构器（NULL）让 libdispatch 复制这些字节。
    let data = unsafe {
        sys::dispatch_data_create(
            air.as_ptr().cast(),
            air.len(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        )
    };
    if data.is_null() {
        return Err(platform_error(
            ErrorCode::InternalError,
            "无法为 AIR 数据创建 dispatch_data",
        ));
    }
    let mut error: MetalObject = core::ptr::null_mut();
    // SAFETY: `device` 是存活的 MTLDevice；dispatch_data_t 在运行时是 Objective-C 对象；
    // 返回 +1 的 MTLLibrary 或 nil。
    let library: MetalObject = unsafe {
        send(
            device,
            sel!("newLibraryWithData:error:"),
            (data.cast::<core::ffi::c_void>(), &raw mut error),
        )
    };
    // SAFETY: `data` 是 `dispatch_data_create` 返回的 +1 对象，这里归还。
    unsafe { sys::dispatch_release(sys::dispatch_object_t { _ddata: data }) };
    Ok((library, error))
}

#[cfg(not(target_vendor = "apple"))]
fn library_with_data(_device: MetalObject, _air: &[u8]) -> Result<(MetalObject, MetalObject)> {
    Err(unavailable())
}
