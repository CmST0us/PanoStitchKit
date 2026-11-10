// SPDX-License-Identifier: LicenseRef-Proprietary

//! 传感器温度的时间轴。
//!
//! 温度记录**自己不带时间戳**——时间轴来自曝光记录，两者按序号配对。这是参考实现
//! 的做法，不是简化：温度消息里确实没有时间字段。
//!
//! 因此数量必须严格相等。少一条就说明配对关系已经错位，而错位的温度会让温度补偿
//! 把镜头参数往错误的方向修——比没有温度更糟。所以数量不符时整条时间轴作废，而
//! 不是截断到较短的那个。

use pano_core::{Error, ErrorCode, Result, domain};

use crate::metadata_frames::{ExposureFrame, SensorTemperatureFrame};

/// 一条元数据轨道上的温度时间轴。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemperatureTimeline {
    valid: bool,
    offsets: Vec<i64>,
    values: Vec<f32>,
}

impl TemperatureTimeline {
    /// 只取指定轨道的记录。双 djmd 轨的素材里两条轨道各有自己的时间轴。
    ///
    /// # Errors
    ///
    /// 曝光记录的时间戳不单调时返回 [`ErrorCode::InvalidFormat`]。
    pub fn build(
        exposures: &[ExposureFrame],
        temperatures: &[SensorTemperatureFrame],
        metadata_track: usize,
    ) -> Result<Self> {
        let mut result = Self::default();
        let mut first: Option<u64> = None;
        let mut previous = 0_u64;
        for exposure in exposures
            .iter()
            .filter(|exposure| exposure.metadata_track == metadata_track)
        {
            let start = *first.get_or_insert(exposure.frame_timestamp);
            // 时间轴必须单调。乱序说明样本被重排过，二分查找会给出错误结果。
            if exposure.frame_timestamp < previous {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "温度时间轴的曝光记录不是单调递增的",
                ));
            }
            previous = exposure.frame_timestamp;
            // 时间戳是微秒，时间轴用毫秒。单调保证了差值非负。
            result
                .offsets
                .push((exposure.frame_timestamp.saturating_sub(start) / 1000) as i64);
        }
        result.values.extend(
            temperatures
                .iter()
                .filter(|temperature| temperature.metadata_track == metadata_track)
                .map(|temperature| temperature.value),
        );

        result.valid = !result.offsets.is_empty() && result.offsets.len() == result.values.len();
        // 数量不符时清空而不是截断：错位的温度比没有温度更糟。
        if !result.valid {
            result.values.clear();
        }
        Ok(result)
    }

    /// 时间轴是否可用。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.valid
    }

    /// 按序号取温度。越界返回 -1：调用方据此判断"这一帧没有温度"。
    #[must_use]
    pub fn at_index(&self, index: i64) -> f32 {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.values.get(index))
            .copied()
            .unwrap_or(-1.0)
    }

    /// 按时间取温度。时间以毫秒计，相对第一条曝光记录。恰好落在两条记录中点时取
    /// **后**一条，与参考实现一致。
    #[must_use]
    pub fn at_time_milliseconds(&self, time: i64) -> f32 {
        if !self.valid {
            return -1.0;
        }
        let found = self.offsets.partition_point(|offset| *offset < time);
        if found == 0 {
            return self.values.first().copied().unwrap_or(-1.0);
        }
        if found == self.offsets.len() {
            return self.values.last().copied().unwrap_or(-1.0);
        }
        let (Some(before), Some(after)) = (self.offsets.get(found - 1), self.offsets.get(found))
        else {
            return -1.0;
        };
        // 内部查询夹在两个非负偏移之间，减法不会溢出。严格小于保留了"中点取后一条"
        // 的规则。
        let index = if time - before < after - time {
            found - 1
        } else {
            found
        };
        self.values.get(index).copied().unwrap_or(-1.0)
    }
}
