#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 8, local_size_y = 8) in;

// PISFlowAi 固定图的一步。
//
// 张量以**通道分块**存放：每 4 个通道装进一张 RGBA32F 纹理，第 b 块横向拼在第 b 个
// tile 上（纹理宽 = width * blocks）。一次 imageLoad 取到 4 个通道，1×1 卷积的内层
// 循环因此按 vec4 走，而不是逐通道各读一次。
//
// 四个 mode 与 host 那份逐条对应（`ai_flow.rs` 的 convolve_pointwise /
// convolve_spatial / resize_align_corners / add / multiply / concatenate）：
//   0：卷积（含 depthwise）。kernel 1×1 且无 pad 时走点积分支。
//   1：align_corners 双线性放大。
//   2：逐元素。is_add == 0 时乘常量 factor，否则加第二张张量。
//   3：通道拼接。把 src 整块写到 dst 的第 prior_blocks 块之后。
//
// **累加顺序与 host 一致**：先 bias，再按 (输入通道, kernel 行, kernel 列) 递增累加。
// 浮点加法不满足结合律，换序就换了结果，而那是这条链上唯一的产品定义。

layout(rgba32f, binding = 0) readonly uniform highp image2D src;
layout(rgba32f, binding = 1) readonly uniform highp image2D src2;
layout(rgba32f, binding = 2) writeonly uniform highp image2D dst;

layout(std430, binding = 3) readonly buffer Weights { float weights[]; };
layout(std430, binding = 4) readonly buffer Biases { float biases[]; };

uniform int mode;
uniform int is_add;
uniform ivec2 src_size;
uniform ivec2 dst_size;
uniform int src_channels;
uniform int dst_channels;
uniform int input_per_group;
uniform int output_per_group;
uniform ivec2 kernel;
uniform ivec2 stride;
uniform ivec2 pad;
uniform ivec2 dilate;
uniform int activation;
uniform float factor;
uniform int prior_blocks;
uniform int weight_base;
uniform int bias_base;

vec4 load_block(ivec2 at, int block_index) {
    return imageLoad(src, ivec2(at.x + block_index * src_size.x, at.y));
}

float lane_of(vec4 value, int lane) {
    if (lane == 0) { return value.x; }
    if (lane == 1) { return value.y; }
    if (lane == 2) { return value.z; }
    return value.w;
}

float load_channel(ivec2 at, int channel) {
    return lane_of(load_block(at, channel / 4), channel - (channel / 4) * 4);
}

void store_block(ivec2 at, int block_index, vec4 value) {
    imageStore(dst, ivec2(at.x + block_index * dst_size.x, at.y), value);
}

vec4 activate(vec4 value) {
    if (activation == 2) { return clamp(value, vec4(0.0), vec4(6.0)); }
    if (activation == 1) { return max(value, vec4(0.0)); }
    return value;
}

void convolve(ivec2 at, int output_block) {
    int base_channel = output_block * 4;
    vec4 sum = vec4(0.0);
    for (int lane = 0; lane < 4; ++lane) {
        int output_channel = base_channel + lane;
        if (output_channel < dst_channels) {
            sum[lane] = biases[bias_base + output_channel];
        }
    }
    if (kernel.x == 1 && kernel.y == 1 && pad.x == 0 && pad.y == 0) {
        // 点积分支：输入通道按 vec4 取，权重按标量取。分组在这一支同样生效——
        // 与 host 的 convolve_pointwise 一样按 output_channel 定 group。
        ivec2 source_at = at * stride;
        for (int lane = 0; lane < 4; ++lane) {
            int output_channel = base_channel + lane;
            if (output_channel >= dst_channels) { break; }
            int group = output_channel / output_per_group;
            int input_begin = group * input_per_group;
            float accumulator = sum[lane];
            int row = output_channel * input_per_group;
            for (int local = 0; local < input_per_group; local += 4) {
                vec4 input_value = load_block(source_at, (input_begin + local) / 4);
                for (int sub = 0; sub < 4; ++sub) {
                    if (local + sub >= input_per_group) { break; }
                    accumulator += lane_of(input_value, sub) * weights[weight_base + row + local + sub];
                }
            }
            sum[lane] = accumulator;
        }
    } else {
        for (int lane = 0; lane < 4; ++lane) {
            int output_channel = base_channel + lane;
            if (output_channel >= dst_channels) { break; }
            int group = output_channel / output_per_group;
            int input_begin = group * input_per_group;
            float accumulator = sum[lane];
            for (int local = 0; local < input_per_group; ++local) {
                int input_channel = input_begin + local;
                for (int ky = 0; ky < kernel.y; ++ky) {
                    int source_y = at.y * stride.y + ky * dilate.y - pad.y;
                    if (source_y < 0 || source_y >= src_size.y) { continue; }
                    for (int kx = 0; kx < kernel.x; ++kx) {
                        int source_x = at.x * stride.x + kx * dilate.x - pad.x;
                        if (source_x < 0 || source_x >= src_size.x) { continue; }
                        float input_value = load_channel(ivec2(source_x, source_y), input_channel);
                        int weight_index =
                            ((output_channel * input_per_group + local) * kernel.y + ky) * kernel.x + kx;
                        accumulator += input_value * weights[weight_base + weight_index];
                    }
                }
            }
            sum[lane] = accumulator;
        }
    }
    store_block(at, output_block, activate(sum));
}

void resize(ivec2 at, int output_block) {
    // align_corners：scale = (src - 1) / (dst - 1)，与 host 的 resize_align_corners 逐字
    // 相同，包括 min 夹取与两次一维插值的求值顺序。
    float scale_y = dst_size.y > 1 ? float(src_size.y - 1) / float(dst_size.y - 1) : 0.0;
    float scale_x = dst_size.x > 1 ? float(src_size.x - 1) / float(dst_size.x - 1) : 0.0;
    float source_y = min(float(at.y) * scale_y, float(src_size.y - 1));
    float source_x = min(float(at.x) * scale_x, float(src_size.x - 1));
    int y0 = min(int(source_y), src_size.y - 1);
    int y1 = min(y0 + 1, src_size.y - 1);
    int x0 = min(int(source_x), src_size.x - 1);
    int x1 = min(x0 + 1, src_size.x - 1);
    float ty = source_y - float(y0);
    float tx = source_x - float(x0);
    vec4 tl = load_block(ivec2(x0, y0), output_block);
    vec4 tr = load_block(ivec2(x1, y0), output_block);
    vec4 bl = load_block(ivec2(x0, y1), output_block);
    vec4 br = load_block(ivec2(x1, y1), output_block);
    vec4 top = tl + (tr - tl) * tx;
    vec4 bottom = bl + (br - bl) * tx;
    store_block(at, output_block, top + (bottom - top) * ty);
}

void elementwise(ivec2 at, int output_block) {
    vec4 value = load_block(at, output_block);
    if (is_add == 0) {
        store_block(at, output_block, value * factor);
    } else {
        vec4 other = imageLoad(src2, ivec2(at.x + output_block * dst_size.x, at.y));
        store_block(at, output_block, value + other);
    }
}

void concat_block(ivec2 at, int output_block) {
    store_block(at, output_block + prior_blocks, load_block(at, output_block));
}

void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(at, dst_size))) { return; }
    int channels = mode == 3 ? src_channels : dst_channels;
    int blocks = (channels + 3) / 4;
    for (int block_index = 0; block_index < blocks; ++block_index) {
        if (mode == 0) { convolve(at, block_index); }
        else if (mode == 1) { resize(at, block_index); }
        else if (mode == 2) { elementwise(at, block_index); }
        else { concat_block(at, block_index); }
    }
}
