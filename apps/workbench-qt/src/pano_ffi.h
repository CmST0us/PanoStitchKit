// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PANO_IMU_CURVE_SAMPLES 96
#define PANO_HISTOGRAM_BINS 64

typedef struct PanoWorkbench PanoWorkbench;
typedef void (*PanoNotifyFn)(void *user_data);

typedef struct PanoPlaybackSnapshot {
    uint64_t frame_generation;
    uint32_t frame_width;
    uint32_t frame_height;
    uint32_t source_kind;
    uint32_t frame_index;
    uint32_t total_frames;
    float content_fps;
    float playback_fps;
    float frame_age_secs;
    uint8_t is_playing;
    uint8_t is_loading;
    uint8_t has_real_source;
    uint8_t gpu_backend;
    uint8_t _pad[4];
} PanoPlaybackSnapshot;

typedef struct PanoMetadataC {
    char product_name[128];
    char dimensions[64];
    char color_space[64];
    char bit_depth[64];
    uint32_t total_frames;
    float fps;
    double duration_secs;
    uint32_t imu_samples;
    uint8_t has_calibration;
    uint8_t has_imu_track;
    float default_yaw_deg;
    float default_pitch_deg;
    float imu_curve[PANO_IMU_CURVE_SAMPLES];
    char error_message[256];
} PanoMetadataC;

typedef struct PanoImuKeyframeC {
    uint32_t frame;
    double pos;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float fov_deg;
} PanoImuKeyframeC;

typedef struct PanoStitchOptionsC {
    int32_t stitch_mode; // 0 = 光流, 1 = AI 光流, 2 = 高精度
    uint8_t stabilize;
    uint8_t horizon_correct;
    uint8_t achromatization;
    int32_t inspect_mode; // 0 = 实时, 1 = 接缝, 2 = 双鱼眼, 3 = 视锥, 4 = 成片
} PanoStitchOptionsC;

typedef struct PanoExportRequestC {
    const char *input_path;
    const char *output_path;
    const char *resource_root;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t bitrate_bps;
    uint32_t max_frames;
    uint8_t high_precision;
    uint8_t ai_flow;
    uint8_t stabilize;
    uint8_t horizon_correct;
    uint8_t achromatization;
    uint8_t overwrite;
    uint8_t reframe;
    float reframe_yaw_deg;
    float reframe_pitch_deg;
    float reframe_roll_deg;
    float reframe_fov_deg;
    uint32_t reframe_projection; // 0 = perspective, 1 = equidistant, 2 = stereographic
    const char *reframe_keyframes;
    uint8_t no_gop_skip;
    const char *encoder_policy;
} PanoExportRequestC;

typedef struct PanoExportStateC {
    uint8_t is_exporting;
    uint8_t is_finished;
    uint8_t has_error;
    float progress_ratio;
    uint32_t current_frame;
    uint32_t total_frames;
    float fps;
    char status[256];
    char detail[256];
} PanoExportStateC;

PanoWorkbench *pano_wb_create(PanoNotifyFn notify_cb, void *user_data);
void pano_wb_destroy(PanoWorkbench *wb);

int32_t pano_wb_probe_clip(
    const char *path,
    PanoMetadataC *out_meta,
    uint8_t *out_thumb_rgba,
    uint32_t thumb_w,
    uint32_t thumb_h,
    uint8_t *out_has_thumb);
int32_t pano_wb_activate_source(PanoWorkbench *wb, const char *path, PanoMetadataC *out_meta);
void pano_wb_clear_source(PanoWorkbench *wb);
int32_t pano_wb_resolve_resources(const char *configured, char *out_path, size_t out_cap);
void pano_wb_set_resource_root(PanoWorkbench *wb, const char *root);

void pano_wb_set_playing(PanoWorkbench *wb, uint8_t playing);
void pano_wb_toggle_play(PanoWorkbench *wb);
void pano_wb_seek_frame(PanoWorkbench *wb, uint32_t frame_index);
void pano_wb_set_stitch_options(PanoWorkbench *wb, const PanoStitchOptionsC *opts);

void pano_wb_get_snapshot(const PanoWorkbench *wb, PanoPlaybackSnapshot *out_snap);
void pano_wb_get_histogram(
    const PanoWorkbench *wb,
    uint32_t *out_r,
    uint32_t *out_g,
    uint32_t *out_b);
void pano_wb_get_error(const PanoWorkbench *wb, char *out_buf, size_t out_cap);

uint64_t pano_wb_copy_frame_rgba(
    const PanoWorkbench *wb,
    uint64_t last_generation,
    uint8_t *dst_rgba,
    size_t dst_capacity,
    uint32_t *out_w,
    uint32_t *out_h,
    uint32_t *out_source_kind,
    uint32_t *out_frame_index);

int32_t pano_wb_start_export(PanoWorkbench *wb, const PanoExportRequestC *req);
void pano_wb_cancel_export(PanoWorkbench *wb);
void pano_wb_get_export_state(const PanoWorkbench *wb, PanoExportStateC *out_state);

uint8_t pano_wb_eval_imu_track_frame(
    const PanoWorkbench *wb,
    uint32_t frame_index,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg);
uint8_t pano_wb_eval_imu_track_subframe(
    const PanoWorkbench *wb,
    double frame_pos,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg);
void pano_wb_start_velocity_analysis(PanoWorkbench *wb);
void pano_wb_get_velocity_analysis_state(
    const PanoWorkbench *wb,
    uint8_t *out_status,
    float *out_progress,
    uint64_t *out_revision);

uint8_t pano_wb_eval_imu_track(
    const PanoWorkbench *wb,
    double normalized_pos,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg);
uint32_t pano_wb_get_imu_track_curve(
    const PanoWorkbench *wb,
    float smoothness,
    float offset_yaw_deg,
    uint8_t reverse,
    float *out_curve_y,
    uint32_t count);
uint32_t pano_wb_bake_imu_keyframes(
    const PanoWorkbench *wb,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float fov_deg,
    float max_error_deg,
    uint32_t max_count,
    PanoImuKeyframeC *out_kfs);
int32_t pano_wb_format_imu_keyframes(
    const PanoWorkbench *wb,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float fov_deg,
    char *out_buf,
    size_t out_cap);

#ifdef __cplusplus
}
#endif
