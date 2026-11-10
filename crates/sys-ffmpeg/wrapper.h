#include <stdint.h>

#include <libavcodec/avcodec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/packet.h>
#include <libavcodec/version_major.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
#include <libavutil/pixfmt.h>

/*
 * AVERROR_EOF 与 AV_NOPTS_VALUE 是带函数式宏或类型转换的宏，bindgen 无法直接
 * 求值。用带初始化器的 const 变量让 clang 算出数值，再在 lib.rs 里以原名导出。
 */
static const int PANO_AVERROR_EOF = AVERROR_EOF;
static const int64_t PANO_AV_NOPTS_VALUE = AV_NOPTS_VALUE;
