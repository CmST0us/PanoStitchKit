// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 bindgen 从系统头文件生成绑定。

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .use_core()
        .layout_tests(false)
        .generate_comments(false)
        .default_enum_style(bindgen::EnumVariation::ModuleConsts)
        .allowlist_function("dlopen|dlsym|dlclose|dlerror")
        .allowlist_function("sysconf|close|read|write")
        .allowlist_function("mmap|munmap|ioctl|open")
        .allowlist_var("RTLD_.*|_SC_.*|PROT_.*|MAP_.*|O_RDWR|O_CLOEXEC|O_RDONLY")
        // DMA-BUF 分配身份与 fd 复制（pano-interop-dmabuf）。
        .allowlist_function("fstat|fcntl")
        .allowlist_type("stat")
        .allowlist_var("F_DUPFD_CLOEXEC")
        // 原生 fence 的 sync_file fd 只能 poll（pano-provider-gles）。
        .allowlist_function("poll")
        .allowlist_type("pollfd|nfds_t")
        .allowlist_var("POLLIN|POLLERR|POLLHUP|POLLNVAL");
    if target_os == "macos" || target_os == "ios" {
        // worker 线程的 QoS 意图声明（pano-provider-host 的行并行池）。
        builder = builder
            .allowlist_function("pthread_set_qos_class_self_np")
            .allowlist_type("qos_class_t")
            .allowlist_var("QOS_CLASS_.*")
            // 头文件里是匿名枚举：展开成顶层常量，免得落进 `_bindgen_ty_N` 这种不稳定的名字。
            .constified_enum("QOS_CLASS_.*");
    }
    if target_os == "linux" {
        builder = builder
            .allowlist_function("sched_getaffinity|sched_setaffinity")
            .allowlist_type("cpu_set_t")
            .allowlist_var("CPU_SETSIZE|__CPU_SETSIZE")
            // DMA heap 分配与 DMA-BUF 的 CPU 访问同步（pano-interop-dmabuf）。
            .allowlist_type("dma_heap_allocation_data|dma_buf_sync")
            .allowlist_var("DMA_BUF_SYNC_.*");
    }
    let Ok(bindings) = builder.generate() else {
        println!("cargo:warning=bindgen 无法解析 wrapper.h");
        std::process::exit(1);
    };
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };
    if bindings.write_to_file(out.join("bindings.rs")).is_err() {
        std::process::exit(1);
    }
}
