// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple 平台上的实现：经由 Objective-C 运行时调用 Core ML。

use core::cell::Cell;
use core::ffi::c_void;
use core::ptr;
use std::fs;
use std::hash::{BuildHasher, RandomState};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use pano_core::digest::{sha256, to_hex};
use pano_core::profile::{ProfileScope, profile_enabled};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_objc::foundation::{
    self, NSInteger, OperatingSystemVersion, array_count, array_object_at, arrays_equal,
    dictionary_count, dictionary_get, dictionary_set, localized_description, long_long_value,
};
use pano_objc::{Class, Id, RawId, autoreleasepool, msg_send, sel};
// Core ML 与 Foundation 框架由 `pano-sys-apple` 的 `coreml` feature 链接，与 C++ 的
// `-framework CoreML -framework Foundation` 一致；这一行确保它参与链接。
use pano_sys_apple as _;

use crate::tensor_read::{all_finite, all_finite_f16};
use crate::{
    CoreMlDataType, CoreMlModelRequest, CoreMlOutputReader, CoreMlOutputView,
    CoreMlResourceDecoder, CoreMlTensor,
};

/// 单个资源文件的上限。没有上限的话一个被换成几百 MB 的文件会让进程在读取时就
/// OOM，而那看起来像是"模型太大"而不是"文件不对"。
const MAX_RESOURCE_BYTES: u64 = 64 * 1024 * 1024;

/// `MLFeatureTypeMultiArray`。
const ML_FEATURE_TYPE_MULTI_ARRAY: NSInteger = 5;
/// `MLMultiArrayDataTypeFloat32`。
const ML_MULTI_ARRAY_DATA_TYPE_FLOAT32: NSInteger = 0x10000 | 32;
/// `MLMultiArrayDataTypeFloat16`。
const ML_MULTI_ARRAY_DATA_TYPE_FLOAT16: NSInteger = 0x10000 | 16;

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn failure(message: impl Into<String>) -> Error {
    error(ErrorCode::InvalidFormat, message)
}

/// 带上 `NSError` 描述的失败。
///
/// # Safety
///
/// `detail` 为 nil，或指向一个在当前自动释放池中存活的 `NSError`。
unsafe fn failure_with(message: impl Into<String>, detail: RawId) -> Error {
    let mut message = message.into();
    // SAFETY: 调用方保证 `detail` 为 nil 或存活的 NSError。
    if let Some(description) = unsafe { localized_description(detail) } {
        message.push_str(": ");
        message.push_str(&description);
    }
    failure(message)
}

fn hex_digest(data: &[u8]) -> String {
    to_hex(&sha256(data))
}

/// 以动态名字计时的作用域，输出格式与 [`ProfileScope`] 相同。
struct NamedProfileScope {
    active: Option<(String, Instant)>,
}

impl NamedProfileScope {
    fn new(name: &str) -> Self {
        Self {
            active: profile_enabled().then(|| (name.to_owned(), Instant::now())),
        }
    }
}

impl Drop for NamedProfileScope {
    fn drop(&mut self) {
        if let Some((name, began)) = self.active.take() {
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            // 诊断输出失败不影响处理结果，忽略写入错误。
            let _ = writeln!(std::io::stderr(), "PANO_PROFILE\t{name}\t{ms:.6}");
        }
    }
}

/// 读一个资源文件并核对指纹。**先验证再解码**：一个被换掉的文件在进解码器之前就被
/// 拦住，而不是让解码器去处理它不认识的字节。
fn read_verified(path: &Path, expected: &str, decoder: &CoreMlResourceDecoder) -> Result<Vec<u8>> {
    let shown = path.display();
    let Ok(mut file) = fs::File::open(path) else {
        return Err(error(
            ErrorCode::IoError,
            format!("读不到模型资源：{shown}"),
        ));
    };
    let length = file.metadata().map_or(0, |metadata| metadata.len());
    if length == 0 || length > MAX_RESOURCE_BYTES {
        return Err(failure(format!("模型资源的大小不合理：{shown}")));
    }
    let Ok(length) = usize::try_from(length) else {
        return Err(failure(format!("模型资源的大小不合理：{shown}")));
    };
    let mut bytes = vec![0_u8; length];
    if file.read_exact(&mut bytes).is_err() {
        return Err(error(
            ErrorCode::IoError,
            format!("模型资源没有被完整读出：{shown}"),
        ));
    }
    if !expected.is_empty() && hex_digest(&bytes) != expected {
        return Err(failure(format!("模型资源的指纹不认识：{shown}")));
    }
    decoder(&bytes)
}

/// 收集 `directory` 下的普通文件（相对 `root`）。遇到符号链接返回 `None`。
fn collect_files(root: &Path, directory: &Path, files: &mut Vec<PathBuf>) -> Option<()> {
    for entry in fs::read_dir(directory).ok()? {
        let entry = entry.ok()?;
        let kind = entry.file_type().ok()?;
        if kind.is_symlink() {
            return None;
        }
        let path = entry.path();
        if kind.is_dir() {
            collect_files(root, &path, files)?;
        } else if kind.is_file() {
            files.push(path.strip_prefix(root).ok()?.to_path_buf());
        }
    }
    Some(())
}

/// 一棵已解出来的模型目录的内容指纹。
///
/// 它是缓存键：同一份内容不必每次进程启动都重新解一遍。**符号链接一律拒绝**——缓存
/// 目录在临时目录下，一个指向别处的链接会让"内容指纹"描述的不是这棵树。
fn tree_digest(root: &Path) -> Option<String> {
    if !fs::symlink_metadata(root).ok()?.is_dir() {
        return None;
    }
    let mut files = Vec::new();
    collect_files(root, root, &mut files)?;
    if files.is_empty() {
        return None;
    }
    files.sort();
    let mut manifest = Vec::new();
    for path in &files {
        let full = root.join(path);
        let length = fs::metadata(&full).ok()?.len();
        if length > MAX_RESOURCE_BYTES {
            return None;
        }
        let bytes = fs::read(&full).ok()?;
        manifest.extend_from_slice(path.as_os_str().as_bytes());
        manifest.push(0);
        manifest.extend_from_slice(hex_digest(&bytes).as_bytes());
    }
    Some(hex_digest(&manifest))
}

/// 把解出来的树搬进按内容指纹命名的缓存位置。
///
/// **缓存失败绝不妨碍加载**：拿不到缓存就用刚解出来的那一份。缓存里已经有一份但内容
/// 指纹对不上时同样不用它——那说明有人动过缓存目录。
fn cache_verified(decoded: &Path) -> PathBuf {
    let Some(digest) = tree_digest(decoded) else {
        return decoded.to_path_buf();
    };
    let cached = std::env::temp_dir().join(format!("panostitchkit-coreml-{digest}"));
    match cached.try_exists() {
        Ok(true) => {
            return if tree_digest(&cached).as_deref() == Some(digest.as_str()) {
                cached
            } else {
                decoded.to_path_buf()
            };
        }
        Ok(false) => {}
        Err(_) => return decoded.to_path_buf(),
    }
    if fs::rename(decoded, &cached).is_ok() {
        cached
    } else {
        decoded.to_path_buf()
    }
}

/// 解模型用的私有临时目录，析构时整棵删除。
///
/// 等价于 C++ 的 `mkdtemp("<tmp>/panostitchkit-coreml-XXXXXX")`：名字随机，以 0700 权限
/// 原子地创建，已存在时换一个名字重试。
#[derive(Debug)]
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn create() -> Result<Self> {
        const ALPHABET: &[u8; 62] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        const ATTEMPTS: u32 = 100;
        let base = std::env::temp_dir();
        let hasher = RandomState::new();
        for attempt in 0..ATTEMPTS {
            let mut seed = hasher.hash_one((attempt, SystemTime::now(), std::process::id()));
            let mut name = String::from("panostitchkit-coreml-");
            for _ in 0..6 {
                name.push(char::from(ALPHABET[(seed % 62) as usize]));
                seed /= 62;
            }
            let path = base.join(name);
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(_) => break,
            }
        }
        Err(error(ErrorCode::IoError, "建不出解模型用的临时目录"))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // 删除失败只留下临时文件，不影响结果。
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn io_error(error: &std::io::Error) -> Error {
    self::error(ErrorCode::IoError, error.to_string())
}

/// `@[@(d0), @(d1), …]`。
fn shape_array(shape: &[usize]) -> Option<Id> {
    let array = foundation::mutable_array()?;
    for &size in shape {
        let number = foundation::number_with_unsigned_long(size)?;
        // SAFETY: `array` 是存活的 NSMutableArray，`number` 是存活的非 nil 对象。
        unsafe { foundation::array_add(array.as_ptr(), number.as_ptr()) };
    }
    Some(array)
}

/// 密集行主序的跨度（以元素计）。
fn dense_strides(shape: &[usize]) -> Option<Id> {
    let array = foundation::mutable_array()?;
    let mut stride = 1_usize;
    for &size in shape.iter().rev() {
        let number = foundation::number_with_unsigned_long(stride)?;
        // SAFETY: `array` 是存活的 NSMutableArray，`number` 是存活的非 nil 对象，下标 0
        // 总是合法。
        unsafe { foundation::array_insert(array.as_ptr(), number.as_ptr(), 0) };
        stride = stride.checked_mul(size)?;
    }
    Some(array)
}

fn core_ml_type(data_type: CoreMlDataType) -> NSInteger {
    match data_type {
        CoreMlDataType::Float16 => ML_MULTI_ARRAY_DATA_TYPE_FLOAT16,
        CoreMlDataType::Float32 => ML_MULTI_ARRAY_DATA_TYPE_FLOAT32,
    }
}

/// 模型描述（`NSDictionary<NSString *, MLFeatureDescription *>`）与声明的契约是否一致。
///
/// # Safety
///
/// `descriptions` 为 nil，或指向一个在当前自动释放池中存活的上述字典。
unsafe fn descriptions_match(descriptions: RawId, expected: &[CoreMlTensor]) -> bool {
    // SAFETY: 调用方保证 `descriptions` 为 nil 或存活的 NSDictionary。
    if unsafe { dictionary_count(descriptions) } != expected.len() {
        return false;
    }
    for tensor in expected {
        let Some(key) = foundation::string(&tensor.name) else {
            return false;
        };
        // SAFETY: 字典同上；`key` 是存活的 NSString。
        let description = unsafe { dictionary_get(descriptions, key.as_ptr()) };
        if description.is_null() {
            return false;
        }
        // SAFETY: 值是 MLFeatureDescription；`-type` 的签名是 `() -> MLFeatureType`
        // （`NSInteger`）。
        let feature_type: NSInteger = unsafe { msg_send(description, sel!("type"), ()) };
        if feature_type != ML_FEATURE_TYPE_MULTI_ARRAY {
            return false;
        }
        // SAFETY: `-multiArrayConstraint` 的签名是 `() -> MLMultiArrayConstraint *`。
        let constraint: RawId = unsafe { msg_send(description, sel!("multiArrayConstraint"), ()) };
        // SAFETY: `constraint` 为 nil 或 MLMultiArrayConstraint；`-dataType` 的签名是
        // `() -> MLMultiArrayDataType`（`NSInteger`）。
        let data_type: NSInteger = unsafe { msg_send(constraint, sel!("dataType"), ()) };
        if data_type != core_ml_type(tensor.data_type) {
            return false;
        }
        // SAFETY: `-shape` 的签名是 `() -> NSArray<NSNumber *> *`。
        let shape: RawId = unsafe { msg_send(constraint, sel!("shape"), ()) };
        let Some(declared) = shape_array(&tensor.shape) else {
            return false;
        };
        // SAFETY: `shape` 为 nil 或 NSArray，`declared` 是存活的 NSArray。
        if !unsafe { arrays_equal(shape, declared.as_ptr()) } {
            return false;
        }
    }
    true
}

/// 已装载的模型与它的临时文件。
///
/// 字段按声明顺序析构：先删 scratch 目录，再释放模型，与 C++ 一致。
#[derive(Debug)]
pub(crate) struct State {
    /// 只为析构时删除临时目录而持有；直接加载已编译 `.mlmodelc` 目录时为 `None`。
    _scratch: Option<Scratch>,
    model: Id,
    inputs: Vec<CoreMlTensor>,
    outputs: Vec<CoreMlTensor>,
    predictions: Cell<usize>,
}

// SAFETY: `MLModel` 不绑定线程，可以在任意线程上使用与释放（retain/release 线程安全）；
// 其余字段都是普通数据。`Cell` 使本类型不是 `Sync`，这正是"调用必须串行"的契约。
unsafe impl Send for State {}

pub(crate) fn available() -> bool {
    #[cfg(target_os = "macos")]
    {
        foundation::operating_system_at_least(OperatingSystemVersion {
            major: 13,
            minor: 0,
            patch: 0,
        })
    }
    // `@available(macOS 13.0, *)` 在其他 Apple 平台上总是成立。
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub(crate) fn open(request: &CoreMlModelRequest, decoder: &CoreMlResourceDecoder) -> Result<State> {
    if request.directory.is_empty() || !Path::new(&request.directory).is_absolute() {
        return Err(error(ErrorCode::InvalidArgument, "模型目录必须是绝对路径"));
    }
    if request.package_name.is_empty()
        || request.resources.is_empty()
        || request.inputs.is_empty()
        || request.outputs.is_empty()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "模型请求缺少包名、资源列表或张量契约",
        ));
    }
    if !available() {
        return Err(error(
            ErrorCode::Unsupported,
            "Core ML 需要 macOS 13 或更新的系统",
        ));
    }
    autoreleasepool(|| open_in_pool(request, decoder))
}

pub(crate) fn open_compiled_dir(
    model_dir: &Path,
    inputs: &[CoreMlTensor],
    outputs: &[CoreMlTensor],
    units: crate::CoreMlComputeUnits,
) -> Result<State> {
    if !model_dir.is_absolute() || !model_dir.is_dir() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "Core ML 模型目录必须是存在的绝对路径",
        ));
    }
    if inputs.is_empty() || outputs.is_empty() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "Core ML 模型必须声明输入与输出张量契约",
        ));
    }
    if !available() {
        return Err(error(
            ErrorCode::Unsupported,
            "Core ML 需要 macOS 13 或更新的系统",
        ));
    }
    autoreleasepool(|| load_compiled_in_pool(model_dir, inputs, outputs, units, None))
}

fn open_in_pool(request: &CoreMlModelRequest, decoder: &CoreMlResourceDecoder) -> Result<State> {
    let scratch = Scratch::create()?;
    let decoded = scratch.path.join(&request.package_name);
    for resource in &request.resources {
        let source = Path::new(&request.directory).join(format!("{}.eng.enc", resource.path));
        let bytes = read_verified(&source, &resource.sha256, decoder)?;
        let target = decoded.join(&resource.path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|error| io_error(&error))?;
        }
        if fs::write(&target, &bytes).is_err() {
            return Err(error(ErrorCode::IoError, "写不出解出来的模型数据"));
        }
    }

    let root = cache_verified(&decoded);
    load_compiled_in_pool(
        &root,
        &request.inputs,
        &request.outputs,
        request.units,
        Some(scratch),
    )
}

fn load_compiled_in_pool(
    root: &Path,
    expected_inputs: &[CoreMlTensor],
    expected_outputs: &[CoreMlTensor],
    compute_units: crate::CoreMlComputeUnits,
    scratch: Option<Scratch>,
) -> Result<State> {
    let load_failed = || failure("Core ML 装不起来这个模型");
    let Some(configuration_class) = Class::get(c"MLModelConfiguration") else {
        return Err(load_failed());
    };
    // SAFETY: `-[MLModelConfiguration init]` 的签名是 `() -> instancetype`。
    let Some(configuration) = (unsafe { configuration_class.alloc_init(sel!("init"), ()) }) else {
        return Err(load_failed());
    };
    let units = compute_units as NSInteger;
    // SAFETY: `-setComputeUnits:` 的签名是 `(MLComputeUnits) -> void`，`MLComputeUnits` 是
    // `NSInteger`，取值 0…3 与枚举一致。
    unsafe { configuration.send::<(), _>(sel!("setComputeUnits:"), (units,)) };
    let Some(url) = root.to_str().and_then(foundation::file_url) else {
        return Err(load_failed());
    };
    let Some(model_class) = Class::get(c"MLModel") else {
        return Err(load_failed());
    };
    let mut detail: RawId = ptr::null_mut();
    // SAFETY: `+[MLModel modelWithContentsOfURL:configuration:error:]` 的签名是
    // `(NSURL *, MLModelConfiguration *, NSError **) -> MLModel *`；两个对象参数存活，
    // `detail` 是可写的出参。
    let model: RawId = unsafe {
        model_class.send(
            sel!("modelWithContentsOfURL:configuration:error:"),
            (url.as_ptr(), configuration.as_ptr(), &raw mut detail),
        )
    };
    // SAFETY: `model` 为 nil 或 autorelease 的 MLModel，在当前池内存活；这里持有一份引用。
    let Some(model) = (unsafe { Id::retain(model) }) else {
        // SAFETY: `detail` 为 nil 或 Core ML 写回的 NSError，在当前池内存活。
        return Err(unsafe { failure_with("Core ML 装不起来这个模型", detail) });
    };

    // **描述必须与声明的契约一致。** 形状不符时 Core ML 不一定报错，它可能按自己的形状
    // 解释那块内存，给出一张几何错位的输出而不崩。
    // SAFETY: `-modelDescription` 的签名是 `() -> MLModelDescription *`。
    let description: RawId = unsafe { model.send(sel!("modelDescription"), ()) };
    // SAFETY: `-inputDescriptionsByName` 的签名是 `() -> NSDictionary *`；向 nil 发送返回 nil。
    let inputs: RawId = unsafe { msg_send(description, sel!("inputDescriptionsByName"), ()) };
    // SAFETY: `inputs` 为 nil 或在当前池内存活的描述字典。
    if !unsafe { descriptions_match(inputs, expected_inputs) } {
        return Err(failure("模型的输入契约与声明的不符"));
    }
    // SAFETY: `-outputDescriptionsByName` 的签名是 `() -> NSDictionary *`。
    let outputs: RawId = unsafe { msg_send(description, sel!("outputDescriptionsByName"), ()) };
    // SAFETY: `outputs` 为 nil 或在当前池内存活的描述字典。
    if !unsafe { descriptions_match(outputs, expected_outputs) } {
        return Err(failure("模型的输出契约与声明的不符"));
    }
    Ok(State {
        _scratch: scratch,
        model,
        inputs: expected_inputs.to_vec(),
        outputs: expected_outputs.to_vec(),
        predictions: Cell::new(0),
    })
}

pub(crate) fn prediction_count(state: &State) -> usize {
    state.predictions.get()
}

pub(crate) fn predict(
    state: &State,
    inputs: &[&[f32]],
    reader: Option<&CoreMlOutputReader>,
) -> Result<Vec<Vec<f32>>> {
    let _total = NamedProfileScope::new(state.outputs.first().map_or("", |tensor| &tensor.name));
    let mut input_profile = ProfileScope::new("coreml.inputs");
    if inputs.len() != state.inputs.len() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "提交的输入路数与模型声明的不一致",
        ));
    }
    for (tensor, input) in state.inputs.iter().zip(inputs) {
        if tensor.data_type != CoreMlDataType::Float32 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("输入只接 float32 的模型张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(input.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("输入张量的元素数与声明不符：{}", tensor.name),
            ));
        }
        // **非有限值在进模型之前就拦住。** 让它进去的话输出会是一片 NaN，而那看起来
        // 像是模型坏了。u8 派生输入（trusted_finite）由构造保证有限，跳过全量扫描。
        if !tensor.trusted_finite && !all_finite(input) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("输入张量里有非有限值：{}", tensor.name),
            ));
        }
    }

    autoreleasepool(|| {
        let mut detail: RawId = ptr::null_mut();
        let Some(features) = foundation::mutable_dictionary() else {
            return Err(failure("建不出模型输入"));
        };
        let Some(multi_array_class) = Class::get(c"MLMultiArray") else {
            return Err(failure("建不出模型输入"));
        };
        let Some(feature_value_class) = Class::get(c"MLFeatureValue") else {
            return Err(failure("建不出模型输入"));
        };
        // 数组在预测返回之前一直被持有。
        let mut arrays = Vec::with_capacity(inputs.len());
        for (tensor, input) in state.inputs.iter().zip(inputs) {
            let input_failed = || failure(format!("包不出输入张量：{}", tensor.name));
            let (Some(shape), Some(strides), Some(key)) = (
                shape_array(&tensor.shape),
                dense_strides(&tensor.shape),
                foundation::string(&tensor.name),
            ) else {
                return Err(input_failed());
            };
            // 同步预测持有调用方的存储，所以 deallocator 为空是对的：这块内存的生存期由
            // 调用方保证，返回之后 Core ML 不再引用它。
            // SAFETY: `-initWithDataPointer:shape:dataType:strides:deallocator:error:` 的签名是
            // `(void *, NSArray *, MLMultiArrayDataType, NSArray *, void (^)(void *), NSError **)
            // -> instancetype`；`input` 在本次预测返回前一直有效，元素数已核对，Core ML 不写
            // 输入；deallocator 为空 block；`detail` 是可写的出参。
            let array = unsafe {
                multi_array_class.alloc_init(
                    sel!("initWithDataPointer:shape:dataType:strides:deallocator:error:"),
                    (
                        input.as_ptr().cast_mut().cast::<c_void>(),
                        shape.as_ptr(),
                        ML_MULTI_ARRAY_DATA_TYPE_FLOAT32,
                        strides.as_ptr(),
                        ptr::null_mut::<c_void>(),
                        &raw mut detail,
                    ),
                )
            };
            let Some(array) = array else {
                // SAFETY: `detail` 为 nil 或 Core ML 写回的 NSError，在当前池内存活。
                return Err(unsafe {
                    failure_with(format!("包不出输入张量：{}", tensor.name), detail)
                });
            };
            // SAFETY: `+featureValueWithMultiArray:` 的签名是 `(MLMultiArray *) ->
            // MLFeatureValue *`，参数存活。
            let value: RawId = unsafe {
                feature_value_class.send(sel!("featureValueWithMultiArray:"), (array.as_ptr(),))
            };
            if value.is_null() {
                return Err(input_failed());
            }
            // SAFETY: `features` 是存活的 NSMutableDictionary，`key` 与 `value` 非 nil 且存活。
            unsafe { dictionary_set(features.as_ptr(), key.as_ptr(), value) };
            arrays.push(array);
        }
        let Some(provider_class) = Class::get(c"MLDictionaryFeatureProvider") else {
            return Err(failure("建不出模型输入"));
        };
        // SAFETY: `-initWithDictionary:error:` 的签名是 `(NSDictionary *, NSError **) ->
        // instancetype`；字典存活，`detail` 是可写的出参。
        let provider = unsafe {
            provider_class.alloc_init(
                sel!("initWithDictionary:error:"),
                (features.as_ptr(), &raw mut detail),
            )
        };
        let Some(provider) = provider else {
            // SAFETY: `detail` 为 nil 或 Core ML 写回的 NSError，在当前池内存活。
            return Err(unsafe { failure_with("建不出模型输入", detail) });
        };

        input_profile.finish();
        let mut prediction_profile = ProfileScope::new("coreml.prediction");
        // SAFETY: `-predictionFromFeatures:error:` 的签名是 `(id<MLFeatureProvider>,
        // NSError **) -> id<MLFeatureProvider>`；参数存活，`detail` 是可写的出参。输入数组
        // 引用的调用方存储在同步调用期间有效。
        let predicted: RawId = unsafe {
            state.model.send(
                sel!("predictionFromFeatures:error:"),
                (provider.as_ptr(), &raw mut detail),
            )
        };
        if predicted.is_null() {
            // SAFETY: `detail` 为 nil 或 Core ML 写回的 NSError，在当前池内存活。
            return Err(unsafe { failure_with("Core ML 预测失败", detail) });
        }

        prediction_profile.finish();
        let _output_profile = ProfileScope::new("coreml.outputs");
        let mut results = Vec::with_capacity(state.outputs.len());
        for tensor in &state.outputs {
            // SAFETY: `predicted` 在当前池内存活。
            let values = unsafe { read_output(predicted, tensor, reader) }?;
            results.push(values);
        }
        state.predictions.set(state.predictions.get() + 1);
        Ok(results)
    })
}

/// 取出一路输出并交给读取方。
///
/// # Safety
///
/// `predicted` 指向一个在当前自动释放池中存活的 `MLFeatureProvider`。
unsafe fn read_output(
    predicted: RawId,
    tensor: &CoreMlTensor,
    reader: Option<&CoreMlOutputReader>,
) -> Result<Vec<f32>> {
    let mismatch = || failure(format!("输出张量的形状与声明不符：{}", tensor.name));
    let Some(key) = foundation::string(&tensor.name) else {
        return Err(mismatch());
    };
    // SAFETY: `-featureValueForName:` 的签名是 `(NSString *) -> MLFeatureValue *`。
    let value: RawId =
        unsafe { msg_send(predicted, sel!("featureValueForName:"), (key.as_ptr(),)) };
    // SAFETY: `value` 为 nil 或 MLFeatureValue；`-multiArrayValue` 的签名是
    // `() -> MLMultiArray *`。
    let array: RawId = unsafe { msg_send(value, sel!("multiArrayValue"), ()) };
    if array.is_null() {
        return Err(mismatch());
    }
    // SAFETY: `array` 是存活的 MLMultiArray；`-dataType` 的签名是 `() -> MLMultiArrayDataType`。
    let data_type: NSInteger = unsafe { msg_send(array, sel!("dataType"), ()) };
    // SAFETY: `-shape` 的签名是 `() -> NSArray<NSNumber *> *`。
    let shape: RawId = unsafe { msg_send(array, sel!("shape"), ()) };
    // SAFETY: `-strides` 的签名是 `() -> NSArray<NSNumber *> *`。
    let strides_array: RawId = unsafe { msg_send(array, sel!("strides"), ()) };
    let Some(declared) = shape_array(&tensor.shape) else {
        return Err(mismatch());
    };
    // SAFETY: `shape` 为 nil 或 NSArray，`declared` 是存活的 NSArray。
    let same_shape = unsafe { arrays_equal(shape, declared.as_ptr()) };
    // SAFETY: `strides_array` 为 nil 或 NSArray。
    let stride_count = unsafe { array_count(strides_array) };
    if data_type != core_ml_type(tensor.data_type)
        || !same_shape
        || stride_count != tensor.shape.len()
    {
        return Err(mismatch());
    }
    // **按 stride 读，不按密集布局读。** Core ML 返回的数组可能是 padded 的；按密集布局
    // 读会整幅错位，而那不会报错。
    let mut strides = Vec::with_capacity(tensor.shape.len());
    for axis in 0..tensor.shape.len() {
        // SAFETY: `axis` 小于数组长度（上面已核对）。
        let number = unsafe { array_object_at(strides_array, axis) };
        // SAFETY: 元素是 NSNumber。
        let stride = unsafe { long_long_value(number) };
        let Some(stride) = usize::try_from(stride).ok().filter(|&stride| stride > 0) else {
            return Err(failure(format!("输出张量的跨度不合法：{}", tensor.name)));
        };
        strides.push(stride);
    }
    // SAFETY: `-dataPointer` 的签名是 `() -> void *`，返回数组内部存储。
    let raw: *mut c_void = unsafe { msg_send(array, sel!("dataPointer"), ()) };
    if raw.is_null() {
        return Err(failure(format!("输出张量没有数据：{}", tensor.name)));
    }
    // SAFETY: `raw` 是 MLMultiArray 的内部存储，按其声明的数据类型对齐，覆盖它报告的
    // strided 布局（数据类型、形状与跨度已与 `tensor` 核对）；数组由 `predicted` 持有，
    // 在当前池内、本函数返回前一直存活且不被修改。
    let view = unsafe { CoreMlOutputView::from_raw_parts(raw.cast_const(), tensor, &strides) };
    match reader {
        Some(reader) => reader(&view),
        None => view.copy(),
    }
}

pub(crate) fn predict_f16(
    state: &State,
    inputs: &[&[u16]],
    outputs: &mut [&mut [u16]],
) -> Result<()> {
    let _total = NamedProfileScope::new(state.outputs.first().map_or("", |tensor| &tensor.name));
    let mut input_profile = ProfileScope::new("coreml.inputs_f16");
    if inputs.len() != state.inputs.len() || outputs.len() != state.outputs.len() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "提交的 Float16 输入或输出路数与模型声明的不一致",
        ));
    }
    for (tensor, input) in state.inputs.iter().zip(inputs) {
        if tensor.data_type != CoreMlDataType::Float16 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("predict_f16 仅支持声明为 Float16 的输入张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(input.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输入张量的元素数与声明不符：{}", tensor.name),
            ));
        }
        if !tensor.trusted_finite && !all_finite_f16(input) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输入张量里有非有限值：{}", tensor.name),
            ));
        }
    }
    for (tensor, output) in state.outputs.iter().zip(outputs.iter()) {
        if tensor.data_type != CoreMlDataType::Float16 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("predict_f16 仅支持声明为 Float16 的输出张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(output.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输出缓冲长度与声明不符：{}", tensor.name),
            ));
        }
    }

    autoreleasepool(|| {
        let mut detail: RawId = ptr::null_mut();
        let Some(features) = foundation::mutable_dictionary() else {
            return Err(failure("建不出模型输入"));
        };
        let Some(multi_array_class) = Class::get(c"MLMultiArray") else {
            return Err(failure("建不出模型输入"));
        };
        let Some(feature_value_class) = Class::get(c"MLFeatureValue") else {
            return Err(failure("建不出模型输入"));
        };
        let mut arrays = Vec::with_capacity(inputs.len());
        for (tensor, input) in state.inputs.iter().zip(inputs) {
            let input_failed = || failure(format!("包不出 Float16 输入张量：{}", tensor.name));
            let (Some(shape), Some(strides), Some(key)) = (
                shape_array(&tensor.shape),
                dense_strides(&tensor.shape),
                foundation::string(&tensor.name),
            ) else {
                return Err(input_failed());
            };
            // SAFETY: `input` 为同步调用期间存活且对齐的 `u16`（IEEE 754 binary16）切片，
            // 元素数已与 `tensor.shape` 核对；Core ML 不修改输入缓冲；deallocator 为空。
            let array = unsafe {
                multi_array_class.alloc_init(
                    sel!("initWithDataPointer:shape:dataType:strides:deallocator:error:"),
                    (
                        input.as_ptr().cast_mut().cast::<c_void>(),
                        shape.as_ptr(),
                        ML_MULTI_ARRAY_DATA_TYPE_FLOAT16,
                        strides.as_ptr(),
                        ptr::null_mut::<c_void>(),
                        &raw mut detail,
                    ),
                )
            };
            let Some(array) = array else {
                // SAFETY: `detail` 为 nil 或当前池内存活的 NSError。
                return Err(unsafe {
                    failure_with(format!("包不出 Float16 输入张量：{}", tensor.name), detail)
                });
            };
            // SAFETY: `array` 存活。
            let value: RawId = unsafe {
                feature_value_class.send(sel!("featureValueWithMultiArray:"), (array.as_ptr(),))
            };
            if value.is_null() {
                return Err(input_failed());
            }
            // SAFETY: `features`、`key`、`value` 均非 nil 且存活。
            unsafe { dictionary_set(features.as_ptr(), key.as_ptr(), value) };
            arrays.push(array);
        }
        let Some(provider_class) = Class::get(c"MLDictionaryFeatureProvider") else {
            return Err(failure("建不出模型输入"));
        };
        // SAFETY: `features` 存活，`detail` 可写出参。
        let provider = unsafe {
            provider_class.alloc_init(
                sel!("initWithDictionary:error:"),
                (features.as_ptr(), &raw mut detail),
            )
        };
        let Some(provider) = provider else {
            // SAFETY: `detail` 为 nil 或当前池内存活的 NSError。
            return Err(unsafe { failure_with("建不出模型输入", detail) });
        };

        input_profile.finish();
        let mut prediction_profile = ProfileScope::new("coreml.prediction_f16");
        // SAFETY: `provider` 与各输入存储切片在同步调用期间有效。
        let predicted: RawId = unsafe {
            state.model.send(
                sel!("predictionFromFeatures:error:"),
                (provider.as_ptr(), &raw mut detail),
            )
        };
        if predicted.is_null() {
            // SAFETY: `detail` 为 nil 或当前池内存活的 NSError。
            return Err(unsafe { failure_with("Core ML Float16 预测失败", detail) });
        }

        prediction_profile.finish();
        let _output_profile = ProfileScope::new("coreml.outputs_f16");
        for (tensor, dst) in state.outputs.iter().zip(outputs.iter_mut()) {
            // SAFETY: `predicted` 在当前池内存活。
            unsafe { read_output_f16(predicted, tensor, dst) }?;
        }
        state.predictions.set(state.predictions.get() + 1);
        Ok(())
    })
}

/// 取出一路 `Float16` 输出并按 stride 拷入 `dst`。
///
/// # Safety
///
/// `predicted` 指向当前自动释放池中存活的 `MLFeatureProvider`。
unsafe fn read_output_f16(predicted: RawId, tensor: &CoreMlTensor, dst: &mut [u16]) -> Result<()> {
    let mismatch = || failure(format!("输出张量的形状与声明不符：{}", tensor.name));
    let Some(key) = foundation::string(&tensor.name) else {
        return Err(mismatch());
    };
    // SAFETY: `-featureValueForName:` 返回 MLFeatureValue 或 nil。
    let value: RawId =
        unsafe { msg_send(predicted, sel!("featureValueForName:"), (key.as_ptr(),)) };
    // SAFETY: `-multiArrayValue` 返回 MLMultiArray 或 nil。
    let array: RawId = unsafe { msg_send(value, sel!("multiArrayValue"), ()) };
    if array.is_null() {
        return Err(mismatch());
    }
    // SAFETY: `array` 为存活的 MLMultiArray。
    let data_type: NSInteger = unsafe { msg_send(array, sel!("dataType"), ()) };
    // SAFETY: 同上。
    let shape: RawId = unsafe { msg_send(array, sel!("shape"), ()) };
    // SAFETY: 同上。
    let strides_array: RawId = unsafe { msg_send(array, sel!("strides"), ()) };
    let Some(declared) = shape_array(&tensor.shape) else {
        return Err(mismatch());
    };
    // SAFETY: `shape` 与 `declared` 为 NSArray 或 nil。
    let same_shape = unsafe { arrays_equal(shape, declared.as_ptr()) };
    // SAFETY: `strides_array` 为 NSArray 或 nil。
    let stride_count = unsafe { array_count(strides_array) };
    if data_type != ML_MULTI_ARRAY_DATA_TYPE_FLOAT16
        || !same_shape
        || stride_count != tensor.shape.len()
    {
        return Err(mismatch());
    }
    let mut strides = Vec::with_capacity(tensor.shape.len());
    for axis in 0..tensor.shape.len() {
        // SAFETY: `axis < stride_count`。
        let number = unsafe { array_object_at(strides_array, axis) };
        // SAFETY: 元素是 NSNumber。
        let stride = unsafe { long_long_value(number) };
        let Some(stride) = usize::try_from(stride).ok().filter(|&s| s > 0) else {
            return Err(failure(format!("输出张量的跨度不合法：{}", tensor.name)));
        };
        strides.push(stride);
    }
    // SAFETY: `-dataPointer` 返回内部存储。
    let raw: *mut c_void = unsafe { msg_send(array, sel!("dataPointer"), ()) };
    if raw.is_null() {
        return Err(failure(format!("输出张量没有数据：{}", tensor.name)));
    }
    // SAFETY: `raw` 在当前池内、函数返回前存活且按 `u16` 对齐，覆盖 `strides` 布局。
    let view = unsafe { CoreMlOutputView::from_raw_parts(raw.cast_const(), tensor, &strides) };
    view.copy_f16_into(dst)
}
