// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把当前线程限制在容量最大的一组 CPU 上。
//!
//! 大小核机器（RK3588 的 A76/A55）上，一条延迟敏感的串行工作被调度到小核，会让整帧
//! 的时间由那条路决定。这个作用域是一个偏好：
//!
//! - 只在调用方已有的亲和掩码之内选择；
//! - 拓扑读不到、机器是同构的、或者设置失败，就原样不动；
//! - 析构时恢复，恢复失败写一条 stderr。
//!
//! 非 Linux 上它什么都不做：macOS 不提供线程到核的硬绑定。

/// 线程亲和作用域。
#[derive(Debug)]
pub struct HighCapacityCpuScope {
    #[cfg(target_os = "linux")]
    previous: Option<linux::CpuSet>,
}

impl HighCapacityCpuScope {
    /// 进入作用域。`enabled` 为假时什么都不做。
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            Self {
                previous: if enabled { linux::narrow() } else { None },
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = enabled;
            Self {}
        }
    }

    /// 掩码是否真的被收窄了。同构机器、读不到拓扑或设置失败时为假。
    #[must_use]
    pub fn narrowed(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.previous.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

impl Drop for HighCapacityCpuScope {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(previous) = self.previous.take() {
            if !linux::set(&previous) {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "无法恢复线程的 CPU 亲和掩码");
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use pano_sys_libc as sys;
    use std::sync::OnceLock;

    pub(super) type CpuSet = sys::cpu_set_t;

    const BITS_PER_WORD: usize = 64;

    fn word_count(set: &CpuSet) -> usize {
        set.__bits.len()
    }

    fn contains(set: &CpuSet, cpu: usize) -> bool {
        set.__bits
            .get(cpu / BITS_PER_WORD)
            .is_some_and(|word| (word >> (cpu % BITS_PER_WORD)) & 1 == 1)
    }

    fn insert(set: &mut CpuSet, cpu: usize) {
        if let Some(word) = set.__bits.get_mut(cpu / BITS_PER_WORD) {
            *word |= 1 << (cpu % BITS_PER_WORD);
        }
    }

    fn count(set: &CpuSet) -> u32 {
        set.__bits.iter().map(|word| word.count_ones()).sum()
    }

    /// 每个 CPU 的 `cpu_capacity`。拓扑不随频率变化，进程内只读一次。
    fn capacities() -> &'static [u32] {
        static CAPACITIES: OnceLock<Vec<u32>> = OnceLock::new();
        CAPACITIES.get_or_init(|| {
            (0..1024)
                .map(|cpu| {
                    std::fs::read_to_string(format!(
                        "/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"
                    ))
                    .ok()
                    .and_then(|text| text.trim().parse().ok())
                    .unwrap_or(0)
                })
                .collect()
        })
    }

    fn get() -> Option<CpuSet> {
        // SAFETY: `cpu_set_t` 是纯整数数组，全零是合法值。
        let mut set: CpuSet = unsafe { core::mem::zeroed() };
        // SAFETY: 传入的大小与缓冲一致，内核只写入这块栈内存。
        let status = unsafe { sys::sched_getaffinity(0, size_of::<CpuSet>(), &raw mut set) };
        (status == 0).then_some(set)
    }

    pub(super) fn set(mask: &CpuSet) -> bool {
        // SAFETY: 传入的大小与缓冲一致，内核只读取这块内存。
        unsafe { sys::sched_setaffinity(0, size_of::<CpuSet>(), mask) == 0 }
    }

    /// 收窄到容量最大的 CPU。成功时返回原掩码。
    pub(super) fn narrow() -> Option<CpuSet> {
        let previous = get()?;
        let capacities = capacities();
        let cpus = word_count(&previous) * BITS_PER_WORD;
        let mut maximum = 0;
        for cpu in (0..cpus).filter(|&cpu| contains(&previous, cpu)) {
            // 任何一个允许的 CPU 容量未知，就整体不动。
            let capacity = capacities.get(cpu).copied().unwrap_or(0);
            if capacity == 0 {
                return None;
            }
            maximum = maximum.max(capacity);
        }
        // SAFETY: `cpu_set_t` 是纯整数数组，全零是合法值。
        let mut selected: CpuSet = unsafe { core::mem::zeroed() };
        for cpu in (0..cpus).filter(|&cpu| contains(&previous, cpu)) {
            if capacities.get(cpu).copied() == Some(maximum) {
                insert(&mut selected, cpu);
            }
        }
        // 同构机器上 selected == previous，这时不调用 setaffinity。
        let selected_count = count(&selected);
        if selected_count > 0 && selected_count < count(&previous) && set(&selected) {
            Some(previous)
        } else {
            None
        }
    }
}
