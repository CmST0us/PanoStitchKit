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
    uint8_t avata;
    uint8_t software_sdr;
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
    int32_t stitch_mode; // 0 = 光流, 1 = AI 光流, 2 = 高精度, 3 = 智能增强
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
    uint32_t reframe_projection; // 0 = perspective, 1 = equidistant, 2 = stereographic, 3 = natural, 4 = linear
    const char *reframe_keyframes;
    uint8_t no_gop_skip;
    const char *encoder_policy;
    uint8_t dlog_lut;
    uint8_t denoise; // 0 = off, 1 = light, 2 = basic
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
int32_t pano_wb_canonical_clip_path(const char *path, char *out_path, size_t out_cap);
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
uint64_t pano_wb_copy_frame_rgba_timed(
    const PanoWorkbench *wb,
    uint64_t last_generation,
    uint8_t *dst_rgba,
    size_t dst_capacity,
    uint32_t *out_w,
    uint32_t *out_h,
    uint32_t *out_source_kind,
    uint32_t *out_frame_index,
    float *out_frame_age_secs);

int32_t pano_wb_start_export(PanoWorkbench *wb, const PanoExportRequestC *req);
typedef struct { float exposure, contrast, saturation, temperature; } PanoColorGrade;
int32_t pano_wb_start_color_export(PanoWorkbench *wb, const PanoExportRequestC *req, int32_t mode, PanoColorGrade grade, uint32_t output_mode);
typedef struct PanoHdrPreview PanoHdrPreview;
PanoHdrPreview *pano_wb_hdr_monitor_new(const char *root, uint32_t recovery, bool avata, PanoColorGrade grade, uint32_t output_mode);
bool pano_wb_hdr_monitor_render(PanoHdrPreview *handle, uint32_t w, uint32_t h, uint64_t frame, uint8_t *rgba, size_t count);
void pano_wb_hdr_monitor_free(PanoHdrPreview *handle);
uint32_t pano_wb_color_atlas(uint32_t recovery, bool avata, PanoColorGrade grade, uint32_t output_mode, float *dst, size_t count, uint32_t *size);
uint32_t pano_wb_color_table(uint32_t recovery, bool avata, PanoColorGrade grade, uint32_t output_mode, float *dst, size_t count);
int32_t pano_wb_start_export_with_mode(PanoWorkbench *wb, const PanoExportRequestC *req, int32_t stitch_mode);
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

uint8_t pano_wb_eval_imu_track_frame_3axis(
    const PanoWorkbench *wb,
    uint32_t frame_index,
    float yaw_smoothness,
    float pitch_smoothness,
    float roll_smoothness,
    uint8_t follow_pitch,
    uint8_t follow_roll,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg,
    float *out_roll_deg);
uint8_t pano_wb_eval_imu_track_subframe_3axis(
    const PanoWorkbench *wb,
    double frame_pos,
    float yaw_smoothness,
    float pitch_smoothness,
    float roll_smoothness,
    uint8_t follow_pitch,
    uint8_t follow_roll,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg,
    float *out_roll_deg);
uint32_t pano_wb_bake_imu_keyframes_3axis(
    const PanoWorkbench *wb,
    float yaw_smoothness,
    float pitch_smoothness,
    float roll_smoothness,
    uint8_t follow_pitch,
    uint8_t follow_roll,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float offset_roll_deg,
    float fov_deg,
    float max_error_deg,
    uint32_t max_count,
    PanoImuKeyframeC *out_kfs);
int32_t pano_wb_format_imu_keyframes_3axis(
    const PanoWorkbench *wb,
    float yaw_smoothness,
    float pitch_smoothness,
    float roll_smoothness,
    uint8_t follow_pitch,
    uint8_t follow_roll,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float offset_roll_deg,
    float fov_deg,
    char *out_buf,
    size_t out_cap);

typedef struct PanoSubjectTrackRequestC {
    uint32_t anchor_frame;
    uint32_t start_frame;
    uint32_t end_frame;
    float box_u0;
    float box_v0;
    float box_u1;
    float box_v1;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float fov_deg;
    float aspect;
    int32_t render_mode;
    float eyez;
    int16_t target_class_id; // -1=自动/自定义, 0..79=COCO 类别
    uint8_t _pad_cls[2];
} PanoSubjectTrackRequestC;

typedef struct PanoSubjectTrackStateC {
    uint8_t status; // 0=空闲, 1=跟踪中, 2=已就绪, 3=失败
    uint8_t used_coreml_reid;
    int16_t target_class_id;
    float progress;
    uint64_t revision;
    uint32_t anchor_frame;
    uint32_t tracked_frames;
    uint32_t total_frames;
    float lock_ratio;
    char target_label[32];
} PanoSubjectTrackStateC;

typedef struct PanoSubjectBoxC {
    uint8_t visible;
    uint8_t _pad[3];
    float x;
    float y;
    float width;
    float height;
    float confidence;
} PanoSubjectBoxC;

typedef struct PanoDetectedSubjectC {
    float x;
    float y;
    float width;
    float height;
    float confidence;
    uint8_t class_id;
    uint8_t _pad[3];
    char label[32];
} PanoDetectedSubjectC;

uint8_t pano_wb_coreml_tracking_available(const PanoWorkbench *wb);
uint32_t pano_wb_detect_viewport_subjects(
    const PanoWorkbench *wb,
    float yaw_deg,
    float pitch_deg,
    float roll_deg,
    float fov_deg,
    float aspect,
    int32_t render_mode,
    float eyez,
    float conf_thresh,
    PanoDetectedSubjectC *out_subjects,
    uint32_t max_count);

uint8_t pano_wb_start_subject_tracking(
    PanoWorkbench *wb,
    const PanoSubjectTrackRequestC *req);
void pano_wb_stop_subject_tracking(PanoWorkbench *wb);
void pano_wb_clear_subject_track(PanoWorkbench *wb);
void pano_wb_get_subject_track_state(
    const PanoWorkbench *wb,
    PanoSubjectTrackStateC *out_state);
uint8_t pano_wb_eval_subject_track_subframe(
    const PanoWorkbench *wb,
    double frame_pos,
    float smoothness,
    uint8_t framing_mode,
    uint8_t follow_pitch,
    uint8_t auto_zoom,
    float base_fov_deg,
    float aspect,
    int32_t render_mode,
    float eyez_mode,
    float *out_yaw_deg,
    float *out_pitch_deg,
    float *out_fov_deg);
uint8_t pano_wb_project_subject_box(
    const PanoWorkbench *wb,
    double frame_pos,
    float smoothness,
    float yaw_deg,
    float pitch_deg,
    float roll_deg,
    float fov_deg,
    float aspect,
    int32_t render_mode,
    float eyez,
    PanoSubjectBoxC *out_box);
uint32_t pano_wb_get_subject_track_curve(
    const PanoWorkbench *wb,
    float smoothness,
    float offset_yaw_deg,
    float *out_curve_y,
    uint32_t count);
uint32_t pano_wb_bake_subject_keyframes(
    const PanoWorkbench *wb,
    float smoothness,
    uint8_t framing_mode,
    uint8_t follow_pitch,
    uint8_t auto_zoom,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float base_fov_deg,
    float aspect,
    int32_t render_mode,
    float eyez_mode,
    float max_error_deg,
    uint32_t max_count,
    PanoImuKeyframeC *out_kfs);
int32_t pano_wb_format_subject_keyframes(
    const PanoWorkbench *wb,
    float smoothness,
    uint8_t framing_mode,
    uint8_t follow_pitch,
    uint8_t auto_zoom,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float base_fov_deg,
    float aspect,
    int32_t render_mode,
    float eyez_mode,
    char *out_buf,
    size_t out_cap);

#ifdef __cplusplus
}
#endif
