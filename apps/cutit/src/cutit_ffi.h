// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CutitEngine CutitEngine;
typedef void (*CutitNotifyFn)(void *user_data);

typedef struct CutitCapabilitiesC {
    uint8_t gpu_api;
    uint8_t video_accel;
    uint8_t ai_accel;
    uint8_t audio_api;
    uint8_t zero_copy_gpu;
    uint8_t ai_tracking_ready;
    uint8_t pad[2];
    char platform_name[64];
    char gpu_device_name[128];
    char summary_badge[96];
} CutitCapabilitiesC;

typedef struct CutitMediaProbeC {
    uint8_t kind;
    uint8_t has_audio;
    uint8_t is_pano_360;
    uint8_t has_calibration;
    uint8_t has_imu_track;
    uint8_t pad[3];
    uint32_t width;
    uint32_t height;
    uint32_t total_frames;
    float fps;
    double duration_secs;
    uint64_t file_size_bytes;
    uint32_t imu_samples;
    float default_yaw_deg;
    float default_pitch_deg;
    uint32_t waveform_count;
    float waveform_peaks[128];
    float imu_curve[140];
    char display_name[128];
    char product_name[128];
    char dimensions_text[64];
    char color_space[64];
    char bit_depth[64];
    char error_message[256];
} CutitMediaProbeC;

typedef struct CutitPlaybackSnapshotC {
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
    uint8_t pad[5];
} CutitPlaybackSnapshotC;

typedef struct CutitPanoStitchConfigC {
    int32_t stitch_mode;
    uint8_t stabilize;
    uint8_t horizon_correct;
    uint8_t achromatization;
    uint8_t pad;
    int32_t inspect_mode;
} CutitPanoStitchConfigC;

typedef struct CutitKeyframeC {
    uint32_t frame;
    double pos;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float fov_deg;
} CutitKeyframeC;

typedef struct CutitDetectedSubjectC {
    float x;
    float y;
    float width;
    float height;
    float confidence;
    uint8_t class_id;
    uint8_t pad[3];
    char label[32];
} CutitDetectedSubjectC;

typedef struct CutitSubjectRequestC {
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
    int16_t target_class_id;
    uint8_t pad[2];
} CutitSubjectRequestC;

typedef struct CutitSubjectStateC {
    uint8_t status;
    uint8_t used_ai_reid;
    int16_t target_class_id;
    float progress;
    uint64_t revision;
    uint32_t anchor_frame;
    uint32_t tracked_frames;
    uint32_t total_frames;
    float lock_ratio;
    char target_label[32];
} CutitSubjectStateC;

typedef struct CutitSubjectBoxC {
    uint8_t visible;
    uint8_t pad[3];
    float x;
    float y;
    float width;
    float height;
    float confidence;
} CutitSubjectBoxC;

typedef struct CutitExportRequestC {
    const char *input_path;
    const char *output_path;
    const char *resource_root;
    const char *container_format;
    const char *video_codec;
    const char *encoder_policy;
    const char *reframe_keyframes;
    uint32_t output_width;
    uint32_t output_height;
    float fps;
    uint32_t bitrate_bps;
    uint32_t max_frames;
    float reframe_yaw_deg;
    float reframe_pitch_deg;
    float reframe_roll_deg;
    float reframe_fov_deg;
    uint32_t reframe_projection;
    double trim_start_secs;
    double trim_duration_secs;
    uint8_t is_pano_360;
    uint8_t include_audio;
    uint8_t high_precision;
    uint8_t ai_flow;
    uint8_t stabilize;
    uint8_t horizon_correct;
    uint8_t achromatization;
    uint8_t overwrite;
    uint8_t reframe;
    uint8_t no_gop_skip;
    uint8_t pad[6];
} CutitExportRequestC;

typedef struct CutitExportStateC {
    uint8_t is_exporting;
    uint8_t is_finished;
    uint8_t has_error;
    uint8_t pad;
    float progress_ratio;
    uint32_t current_frame;
    uint32_t total_frames;
    float fps;
    char status[256];
    char detail[256];
} CutitExportStateC;

typedef struct CutitSubtitleCueC {
    double start_secs;
    double end_secs;
    char text[256];
} CutitSubtitleCueC;

// Lifecycle & Capabilities
CutitEngine *cutit_create(CutitNotifyFn notify_cb, void *user_data);
void cutit_destroy(CutitEngine *eng);
void cutit_get_capabilities(const CutitEngine *eng, CutitCapabilitiesC *out_caps);
int32_t cutit_resolve_resources(const CutitEngine *eng, const char *configured, char *out_path, size_t out_cap);
void cutit_set_resource_root(CutitEngine *eng, const char *root);

// Media Probe & Standard Decode
int32_t cutit_probe_media(
    const CutitEngine *eng,
    const char *path,
    CutitMediaProbeC *out_probe,
    uint8_t *out_thumb_rgba,
    uint32_t thumb_w,
    uint32_t thumb_h,
    uint8_t *out_has_thumb);

uint8_t cutit_decode_media_frame_rgba(
    const CutitEngine *eng,
    const char *path,
    double time_secs,
    uint8_t *dst_rgba,
    size_t dst_capacity,
    uint32_t *out_w,
    uint32_t *out_h);

// 360° Panoramic Live Pipeline
int32_t cutit_activate_pano_source(CutitEngine *eng, const char *path, CutitMediaProbeC *out_probe);
void cutit_clear_pano_source(CutitEngine *eng);
void cutit_set_pano_playing(CutitEngine *eng, uint8_t playing);
void cutit_toggle_pano_play(CutitEngine *eng);
void cutit_seek_pano_frame(CutitEngine *eng, uint32_t frame_index);
void cutit_set_pano_stitch_config(CutitEngine *eng, const CutitPanoStitchConfigC *cfg);
void cutit_get_playback_snapshot(const CutitEngine *eng, CutitPlaybackSnapshotC *out_snap);
void cutit_get_histogram(const CutitEngine *eng, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b);
void cutit_get_last_error(const CutitEngine *eng, char *out_buf, size_t out_cap);

uint64_t cutit_copy_pano_frame_rgba(
    const CutitEngine *eng,
    uint64_t last_generation,
    uint8_t *dst_rgba,
    size_t dst_capacity,
    uint32_t *out_w,
    uint32_t *out_h,
    uint32_t *out_source_kind,
    uint32_t *out_frame_index);

// 360° Movement Follow (IMU + Visual FOE)
void cutit_start_velocity_analysis(CutitEngine *eng);
void cutit_get_velocity_state(const CutitEngine *eng, uint8_t *out_status, float *out_progress, uint64_t *out_revision);
uint8_t cutit_eval_imu_track_frame(
    const CutitEngine *eng,
    uint32_t frame_index,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg);
uint8_t cutit_eval_imu_track_subframe(
    const CutitEngine *eng,
    double frame_pos,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float *out_yaw_deg,
    float *out_pitch_deg);
uint32_t cutit_get_imu_track_curve(
    const CutitEngine *eng,
    float smoothness,
    float offset_yaw_deg,
    uint8_t reverse,
    float *out_curve_y,
    uint32_t count);
uint32_t cutit_bake_imu_keyframes(
    const CutitEngine *eng,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float fov_deg,
    float max_error_deg,
    uint32_t max_count,
    CutitKeyframeC *out_kfs);
int32_t cutit_format_imu_keyframes(
    const CutitEngine *eng,
    float smoothness,
    uint8_t follow_pitch,
    uint8_t reverse,
    float offset_yaw_deg,
    float offset_pitch_deg,
    float roll_deg,
    float fov_deg,
    char *out_buf,
    size_t out_cap);

// 360° Subject Tracking (AI 80-Class + Re-ID + Spherical DCF)
uint32_t cutit_detect_viewport_subjects(
    const CutitEngine *eng,
    float yaw_deg,
    float pitch_deg,
    float roll_deg,
    float fov_deg,
    float aspect,
    int32_t render_mode,
    float conf_thresh,
    CutitDetectedSubjectC *out_subjects,
    uint32_t max_count);
uint8_t cutit_start_subject_tracking(CutitEngine *eng, const CutitSubjectRequestC *req);
void cutit_stop_subject_tracking(CutitEngine *eng);
void cutit_clear_subject_track(CutitEngine *eng);
void cutit_get_subject_track_state(const CutitEngine *eng, CutitSubjectStateC *out_state);
uint8_t cutit_eval_subject_track_subframe(
    const CutitEngine *eng,
    double frame_pos,
    float smoothness,
    uint8_t framing_mode,
    uint8_t follow_pitch,
    uint8_t auto_zoom,
    float base_fov_deg,
    float aspect,
    int32_t render_mode,
    float *out_yaw_deg,
    float *out_pitch_deg,
    float *out_fov_deg);
uint8_t cutit_project_subject_box(
    const CutitEngine *eng,
    double frame_pos,
    float smoothness,
    float yaw_deg,
    float pitch_deg,
    float roll_deg,
    float fov_deg,
    float aspect,
    int32_t render_mode,
    CutitSubjectBoxC *out_box);
uint32_t cutit_get_subject_track_curve(
    const CutitEngine *eng,
    float smoothness,
    float offset_yaw_deg,
    float *out_curve_y,
    uint32_t count);
uint32_t cutit_bake_subject_keyframes(
    const CutitEngine *eng,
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
    float max_error_deg,
    uint32_t max_count,
    CutitKeyframeC *out_kfs);
int32_t cutit_format_subject_keyframes(
    const CutitEngine *eng,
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
    char *out_buf,
    size_t out_cap);

// Unified Hardware Export
int32_t cutit_start_export(CutitEngine *eng, const CutitExportRequestC *req);
void cutit_cancel_export(CutitEngine *eng);
void cutit_get_export_state(const CutitEngine *eng, CutitExportStateC *out_state);

// NLE Utilities (Cubic Bezier, SRT/ASS Subtitles, Dual-Edge Magnetic Snapping)
double cutit_eval_cubic_bezier(double x1, double y1, double x2, double y2, double t);
uint32_t cutit_parse_subtitle_file(const char *path, CutitSubtitleCueC *out_cues, uint32_t max_count);
uint8_t cutit_snap_time(
    double target_start_secs,
    double duration_secs,
    const double *candidate_times,
    const uint8_t *candidate_kinds,
    uint32_t candidate_count,
    double threshold_secs,
    double *out_snapped_start,
    double *out_indicator_secs);

#ifdef __cplusplus
}
#endif
