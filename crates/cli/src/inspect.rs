// SPDX-License-Identifier: LicenseRef-Proprietary

//! `pano-inspect`: 将 OSV/MP4 片段中的 DJI 视频元数据解析并输出为格式化 JSON。
//!
//! 输出遵循标准 DJI 视频元数据顶层结构：
//! `type` / `productSchema` / `clipHeader` / `timing` / `calibration` / `tracks` / `samples` / `frameCounts` / `firstImuFrame`。

#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::env;
use std::fmt::Write as FmtWrite;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use pano_camera_dji::factory_calibration::FactoryLensCalibration;
use pano_camera_dji::metadata_frames::TimedAttitude;
use pano_camera_dji::read_video_metadata;
use pano_camera_dji::video_metadata::VideoMetadata;
use pano_core::math::Quaternion;

fn print_json_string<W: Write>(out: &mut W, value: &str) -> io::Result<()> {
    out.write_all(b"\"")?;
    for b in value.bytes() {
        match b {
            b'"' => out.write_all(b"\\\"")?,
            b'\\' => out.write_all(b"\\\\")?,
            0x08 => out.write_all(b"\\b")?,
            0x0C => out.write_all(b"\\f")?,
            b'\n' => out.write_all(b"\\n")?,
            b'\r' => out.write_all(b"\\r")?,
            b'\t' => out.write_all(b"\\t")?,
            0..=0x1F => {
                let mut buf = String::new();
                let _ = write!(&mut buf, "\\u{b:04x}");
                out.write_all(buf.as_bytes())?;
            }
            _ => out.write_all(&[b])?,
        }
    }
    out.write_all(b"\"")
}

fn print_optional<W: Write, T: std::fmt::Display>(out: &mut W, value: Option<T>) -> io::Result<()> {
    if let Some(v) = value {
        write!(out, "{v}")
    } else {
        out.write_all(b"null")
    }
}

fn print_quaternion<W: Write>(out: &mut W, q: &Quaternion) -> io::Result<()> {
    write!(out, "[{}, {}, {}, {}]", q.x, q.y, q.z, q.w)
}

fn print_lens<W: Write>(
    out: &mut W,
    lens: &FactoryLensCalibration,
    indent: &str,
) -> io::Result<()> {
    writeln!(out, "{indent}{{")?;
    writeln!(
        out,
        "{indent}  \"imageSize\": [{}, {}],",
        lens.image_width, lens.image_height
    )?;
    writeln!(
        out,
        "{indent}  \"intrinsic\": {{\"fx\": {}, \"fy\": {}, \"cx\": {}, \"cy\": {}, \"xi\": {}}},",
        lens.fx, lens.fy, lens.cx, lens.cy, lens.xi
    )?;
    writeln!(
        out,
        "{indent}  \"distortionCounts\": {{\"radial\": {}, \"tangential\": {}}},",
        lens.radial_count, lens.tangential_count
    )?;
    writeln!(
        out,
        "{indent}  \"ypr\": [{}, {}, {}],",
        lens.yaw, lens.pitch, lens.roll
    )?;
    write!(out, "{indent}  \"cameraExtrinsicXyzw\": ")?;
    print_quaternion(out, &lens.camera_extrinsic)?;
    writeln!(out, ",")?;
    write!(out, "{indent}  \"cameraImuExtrinsicXyzw\": ")?;
    print_quaternion(out, &lens.camera_imu_extrinsic)?;
    writeln!(out, ",")?;
    writeln!(
        out,
        "{indent}  \"cameraImuCalibrationEnabled\": {},",
        if lens.camera_imu_calibration_enabled {
            "true"
        } else {
            "false"
        }
    )?;
    write!(
        out,
        "{indent}  \"temperatureCompensation\": {{\"enabled\": {}, \"k\": {}, \"kOrder\": [",
        if lens.temperature_compensation_enabled {
            "true"
        } else {
            "false"
        },
        lens.temperature_compensation_k
    )?;
    let k_count = usize::from(lens.temperature_compensation_k_order_count)
        .min(lens.temperature_compensation_k_order.len());
    for (idx, &k_val) in lens.temperature_compensation_k_order[..k_count]
        .iter()
        .enumerate()
    {
        if idx != 0 {
            write!(out, ", ")?;
        }
        write!(out, "{k_val}")?;
    }
    writeln!(out, "]}}")?;
    write!(out, "{indent}}}")
}

fn print_attitude<W: Write>(
    out: &mut W,
    name: &str,
    attitude: Option<&TimedAttitude>,
) -> io::Result<()> {
    write!(out, "    \"{name}\": ")?;
    if let Some(att) = attitude {
        write!(
            out,
            "{{\"timestamp\": {}, \"vsync\": {}, \"offset\": {}, \"imuToWorld\": [",
            att.timestamp, att.vsync, att.offset
        )?;
        for (i, q) in att.imu_to_world.iter().enumerate() {
            if i != 0 {
                write!(out, ", ")?;
            }
            print_quaternion(out, q)?;
        }
        write!(out, "]}}")
    } else {
        write!(out, "null")
    }
}

fn dump_json<W: Write>(out: &mut W, value: &VideoMetadata) -> io::Result<()> {
    writeln!(out, "{{")?;
    write!(
        out,
        "  \"type\": \"djiVideoMetadata\",\n  \"productSchema\": "
    )?;
    print_json_string(out, &value.product_schema)?;
    writeln!(out, ",")?;

    writeln!(out, "  \"clipHeader\": {{")?;
    write!(out, "    \"protoFileName\": ")?;
    print_json_string(out, &value.clip.proto_file_name)?;
    writeln!(out, ",")?;
    write!(out, "    \"libraryProtoVersion\": ")?;
    print_json_string(out, &value.clip.library_proto_version)?;
    writeln!(out, ",")?;
    write!(out, "    \"productProtoVersion\": ")?;
    print_json_string(out, &value.clip.product_proto_version)?;
    writeln!(out, ",")?;
    write!(out, "    \"productName\": ")?;
    print_json_string(out, &value.clip.product_name)?;
    writeln!(out, ",")?;
    write!(out, "    \"yltmEnable\": ")?;
    if let Some(yltm) = value.clip.yltm_enable {
        write!(out, "{}", if yltm { "true" } else { "false" })?;
    } else {
        out.write_all(b"null")?;
    }
    writeln!(out, "\n  }},")?;

    writeln!(out, "  \"streamMeta\": {{")?;
    write!(out, "    \"colorMode\": ")?;
    if let Some(cm) = value.color_mode() {
        print_json_string(out, cm.display_name())?;
    } else {
        out.write_all(b"null")?;
    }
    writeln!(out, ",")?;
    write!(out, "    \"extriLensMode\": ")?;
    if let Some(lm) = value.extri_lens_mode() {
        print_json_string(out, lm.as_str())?;
    } else {
        out.write_all(b"null")?;
    }
    writeln!(out, ",")?;
    write!(out, "    \"shadingCalibModeNum\": ")?;
    print_optional(out, value.stream.shading_calib_mode_num)?;
    writeln!(out, ",")?;
    writeln!(
        out,
        "    \"lscCalibrated\": {},",
        if value.lsc_calibrated() { "true" } else { "false" }
    )?;
    writeln!(
        out,
        "    \"inWaterDetected\": {},",
        if value.in_water_detected || value.max_underwater_confidence.is_some_and(|c| c >= 50) {
            "true"
        } else {
            "false"
        }
    )?;
    write!(out, "    \"maxUnderwaterConfidence\": ")?;
    print_optional(out, value.max_underwater_confidence)?;
    writeln!(out, "\n  }},")?;

    writeln!(out, "  \"timing\": {{")?;
    write!(out, "    \"readoutTime\": ")?;
    print_optional(out, value.clip.readout_time)?;
    writeln!(out, ",")?;
    write!(out, "    \"sensorDirection\": ")?;
    print_optional(out, value.clip.sensor_direction)?;
    writeln!(out, ",")?;
    write!(out, "    \"imuSamplingRate\": ")?;
    print_optional(out, value.clip.imu_sampling_rate)?;
    writeln!(out, ",")?;
    write!(out, "    \"sensorFrameRate\": ")?;
    print_optional(out, value.clip.sensor_frame_rate)?;
    writeln!(out, ",")?;
    write!(out, "    \"itdValue\": ")?;
    print_optional(out, value.clip.itd_value)?;
    writeln!(out, ",")?;
    write!(out, "    \"eisItdValue\": ")?;
    print_optional(out, value.eis_itd_value)?;
    writeln!(out, ",")?;
    write!(out, "    \"lroValue\": ")?;
    print_optional(out, value.clip.lro_value)?;
    writeln!(out, ",")?;
    write!(out, "    \"sensorWidth\": ")?;
    print_optional(out, value.clip.sensor_width)?;
    writeln!(out, ",")?;
    write!(out, "    \"sensorHeight\": ")?;
    print_optional(out, value.clip.sensor_height)?;
    writeln!(out, "\n  }},")?;

    write!(out, "  \"calibration\": ")?;
    if let Some(calib) = &value.calibration {
        writeln!(out, "{{\n    \"master\":")?;
        print_lens(out, &calib.master, "    ")?;
        writeln!(out, ",\n    \"slave\":")?;
        print_lens(out, &calib.slave, "    ")?;
        write!(out, ",\n    \"lensModel\": ")?;
        print_optional(out, value.calibration_lens_model)?;
        write!(out, ",\n    \"activeSlot\": ")?;
        if let Some(slot) = value.active_calibration_slot {
            print_json_string(out, slot.as_str())?;
        } else {
            out.write_all(b"null")?;
        }
        write!(out, ",\n    \"availableSlots\": [")?;
        if let Some(set) = &value.calibration_set {
            for (idx, slot) in set.available_slots().iter().enumerate() {
                if idx != 0 {
                    write!(out, ", ")?;
                }
                print_json_string(out, slot.as_str())?;
            }
        }
        write!(out, "]")?;
        writeln!(out, "\n  }},")?;
    } else {
        writeln!(out, "null,")?;
    }

    write!(
        out,
        "  \"tracks\": {{\"count\": {}, \"indices\": [",
        value.track_count
    )?;
    for (i, idx) in value.track_indices.iter().enumerate() {
        if i != 0 {
            write!(out, ", ")?;
        }
        write!(out, "{idx}")?;
    }
    writeln!(out, "]}},")?;

    writeln!(out, "  \"samples\": {},", value.sample_count)?;
    write!(
        out,
        "  \"frameCounts\": {{\"imu\": {}, \"temperature\": {}, \"exposure\": {}}}",
        value.imu_frames.len(),
        value.temperature_frames.len(),
        value.exposure_frames.len()
    )?;

    if let Some(frame) = value.imu_frames.first() {
        writeln!(out, ",")?;
        writeln!(out, "  \"firstImuFrame\": {{")?;
        writeln!(out, "    \"frameSequence\": {},", frame.frame_sequence)?;
        writeln!(out, "    \"frameTimestamp\": {},", frame.frame_timestamp)?;
        writeln!(out, "    \"streamId\": {},", frame.stream_id)?;
        write!(out, "    \"deviceTimestamp\": ")?;
        print_optional(out, frame.device_timestamp)?;
        writeln!(out, ",")?;
        write!(out, "    \"deviceFrequency\": ")?;
        print_optional(out, frame.device_frequency)?;
        writeln!(out, ",")?;
        write!(out, "    \"vsyncPosition\": ")?;
        print_optional(out, frame.vsync_position)?;
        writeln!(out, ",")?;
        write!(out, "    \"sensorTemperature\": ")?;
        print_optional(out, frame.sensor_temperature)?;
        writeln!(out, ",")?;
        print_attitude(
            out,
            "attitudeAfterFusion",
            frame.attitude_after_fusion.as_ref(),
        )?;
        writeln!(out, ",")?;
        print_attitude(out, "multiCurrent", frame.multi_current.as_ref())?;
        writeln!(out, "\n  }}")?;
    } else {
        writeln!(out)?;
    }

    writeln!(out, "}}")
}

fn run() -> Result<(), (i32, String)> {
    let args: Vec<String> = env::args().collect();
    if args.len() == 2 && (args[1] == "-h" || args[1] == "--help") {
        println!("用法：pano-inspect <输入.osv>\n\n转储 OSV 容器中的 DJI 视频元数据为 JSON");
        return Ok(());
    }
    if args.len() != 2 {
        return Err((2, "用法：pano-inspect <输入.osv>".to_string()));
    }
    let input_path = Path::new(&args[1]);
    let metadata = read_video_metadata(input_path)
        .map_err(|e| (1, format!("读不出元数据：{}", e.message())))?;

    let stdout = io::stdout();
    let mut handle = stdout.lock();
    dump_json(&mut handle, &metadata).map_err(|e| (1, format!("输出失败：{e}")))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("{msg}");
            ExitCode::from(code as u8)
        }
    }
}
