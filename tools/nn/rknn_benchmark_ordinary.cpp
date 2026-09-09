// Standalone synthetic RK3588 benchmark. Reads only a board-local RKNN model.
#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(int result, const char* operation) {
    if (result != RKNN_SUCC)
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(result));
}
struct Context {
    rknn_context value = 0;
    std::array<rknn_tensor_mem*,2> input_memory{};
    ~Context() { if (value) {
        for(auto* memory:input_memory)if(memory)rknn_destroy_mem(value,memory);
        rknn_destroy(value);
    } }
};
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 6)
            throw std::runtime_error("Usage: rknn_benchmark_ordinary model.rknn [iterations=10] [core_mask=7] [profile=0] [input=fp32|uint8|native_int8]");
        const int count = argc > 2 ? std::stoi(argv[2]) : 10;
        const int core_mask = argc > 3 ? std::stoi(argv[3]) : 7;
        const bool profile = argc > 4 && std::stoi(argv[4]) != 0;
        const std::string input_mode=argc>5?argv[5]:"fp32";
        if(input_mode!="fp32" && input_mode!="uint8" && input_mode!="native_int8")
            throw std::runtime_error("Invalid benchmark input mode");
        if (count < 1 || count > 1000 || (core_mask != 0 && core_mask != 1 && core_mask != 3 && core_mask != 7))
            throw std::runtime_error("Invalid benchmark iteration/core configuration");
        std::ifstream input(argv[1], std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open model");
        const std::vector<char> model((std::istreambuf_iterator<char>(input)), {});
        if (model.empty() || model.size() > 1024ull * 1024 * 1024)
            throw std::runtime_error("Invalid model size");
        Context context;
        check(rknn_init(&context.value, const_cast<char*>(model.data()), model.size(),
                        profile ? RKNN_FLAG_COLLECT_PERF_MASK : 0, nullptr), "rknn_init");
        check(rknn_set_core_mask(context.value, static_cast<rknn_core_mask>(core_mask)), "rknn_set_core_mask");
        rknn_sdk_version version{};
        check(rknn_query(context.value, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)), "SDK version");
        std::printf("runtime=%s driver=%s core_mask=%d profile=%d input_mode=%s\n",
                    version.api_version, version.drv_version, core_mask, profile,input_mode.c_str());
        rknn_input_output_num io{};
        check(rknn_query(context.value, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "IO count");
        if (io.n_input != 2 || io.n_output != 2) throw std::runtime_error("Expected two inputs and two outputs");
        for (unsigned side = 0; side < 2; ++side) {
            for (unsigned index = 0; index < 2; ++index) {
                rknn_tensor_attr attr{};
                attr.index = index;
                check(rknn_query(context.value, side ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR,
                                 &attr, sizeof(attr)), "tensor attribute");
                if (attr.n_elems != (side ? 2u * 48 * 480 : 3u * 96 * 960))
                    throw std::runtime_error("Unexpected ordinary model tensor size");
                std::printf("%s=%u name=%s format=%s type=%s elements=%u size=%u size_with_stride=%u quantization=%s zp=%d scale=%.8g\n",
                            side ? "output" : "input", index, attr.name, get_format_string(attr.fmt),
                            get_type_string(attr.type), attr.n_elems, attr.size, attr.size_with_stride,
                            get_qnt_type_string(attr.qnt_type), attr.zp, attr.scale);
                std::printf("tensor_dims=");
                for (unsigned d = 0; d < attr.n_dims; ++d) std::printf("%s%u", d ? "," : "", attr.dims[d]);
                std::printf("\n");
            }
        }
        std::vector<float> pixels[2];
        std::array<std::vector<std::uint8_t>,2> byte_pixels;
        std::array<rknn_tensor_attr,2> native_attributes{};
        rknn_input inputs[2]{};
        std::vector<float> outputs[2];
        rknn_output result[2]{};
        for (unsigned side = 0; side < 2; ++side) {
            pixels[side].resize(3 * 96 * 960);
            for (size_t p = 0; p < 96 * 960; ++p)
                for (size_t c = 0; c < 3; ++c)
                    pixels[side][p * 3 + c] = static_cast<float>(
                        ((c * 96 * 960 + p) * 17 + side * 43) % 256);
            inputs[side].index = side;
            inputs[side].buf = pixels[side].data();
            inputs[side].size = pixels[side].size() * sizeof(float);
            inputs[side].type = RKNN_TENSOR_FLOAT32;
            // RKNN fuses the source normalization into the input transform.
            // Its runtime requires NHWC here even when importing NCHW ONNX.
            inputs[side].fmt = RKNN_TENSOR_NHWC;
            outputs[side].resize(2 * 48 * 480);
            result[side].index = side;
            result[side].want_float = 1;
            result[side].is_prealloc = 1;
            result[side].buf = outputs[side].data();
            result[side].size = outputs[side].size() * sizeof(float);
        }
        // Compare alternative input transport with this model's own FP32 API,
        // not with a different quantization or reference network.
        check(rknn_inputs_set(context.value,2,inputs),"reference inputs_set");
        check(rknn_run(context.value,nullptr),"reference run");
        check(rknn_outputs_get(context.value,2,result,nullptr),"reference outputs_get");
        const std::array<std::vector<float>,2> expected{outputs[0],outputs[1]};
        check(rknn_outputs_release(context.value,2,result),"reference outputs_release");
        for(unsigned side=0;side<2;++side){
            if(input_mode=="uint8"){
                byte_pixels[side].assign(pixels[side].begin(),pixels[side].end());
                inputs[side].type=RKNN_TENSOR_UINT8;
                inputs[side].buf=byte_pixels[side].data();inputs[side].size=byte_pixels[side].size();
            }else if(input_mode=="native_int8"){
                auto& attr=native_attributes[side];attr.index=side;
                check(rknn_query(context.value,RKNN_QUERY_NATIVE_INPUT_ATTR,&attr,sizeof(attr)),"native input query");
                const std::array<unsigned,4> shape{1,96,960,3};
                if(attr.type!=RKNN_TENSOR_INT8 || attr.fmt!=RKNN_TENSOR_NHWC || attr.n_dims!=4 ||
                   !std::equal(shape.begin(),shape.end(),attr.dims) || attr.n_elems!=pixels[side].size() ||
                   attr.size!=pixels[side].size() || attr.size_with_stride!=attr.size ||
                   (attr.w_stride && attr.w_stride!=960) || (attr.h_stride && attr.h_stride!=96) ||
                   attr.qnt_type!=RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC || !std::isfinite(attr.scale) || attr.scale<=0 ||
                   attr.zp < -128 || attr.zp>127)
                    throw std::runtime_error("Native probe requires dense NHWC affine INT8 inputs");
                auto*& memory=context.input_memory[side];memory=rknn_create_mem(context.value,attr.size_with_stride);
                if(!memory || !memory->virt_addr || memory->size<attr.size_with_stride)
                    throw std::runtime_error("Cannot allocate native INT8 input");
                auto* target=static_cast<std::int8_t*>(memory->virt_addr);
                for(std::size_t at=0;at<pixels[side].size();++at){
                    const double quantized=std::round(double(pixels[side][at])/attr.scale)+attr.zp;
                    target[at]=static_cast<std::int8_t>(std::clamp(quantized,-128.,127.));
                }
                attr.pass_through=1;
            }
        }
        double total = 0.0;
        for (int iteration = -3; iteration < count; ++iteration) {
            const auto begin = std::chrono::steady_clock::now();
            if(input_mode=="native_int8"){
                for(unsigned side=0;side<2;++side){
                    check(rknn_set_io_mem(context.value,context.input_memory[side],&native_attributes[side]),"bind native input");
                    check(rknn_mem_sync(context.value,context.input_memory[side],RKNN_MEMORY_SYNC_TO_DEVICE),"sync native input");
                }
            }else check(rknn_inputs_set(context.value, 2, inputs), "rknn_inputs_set");
            check(rknn_run(context.value, nullptr), "rknn_run");
            check(rknn_outputs_get(context.value, 2, result, nullptr), "rknn_outputs_get");
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            for (const auto& output : outputs)
                for (float value : output)
                    if (!std::isfinite(value) || std::abs(value) > 65504.0f)
                        throw std::runtime_error("Nonfinite or out-of-half-range synthetic output");
            if (iteration >= 0) total += ms;
            std::printf("iteration=%d milliseconds=%.3f\n", iteration, ms);
            check(rknn_outputs_release(context.value, 2, result), "rknn_outputs_release");
            for(unsigned side=0;side<2;++side)if(outputs[side]!=expected[side])
                throw std::runtime_error("Input transport changed outputs relative to this model's FP32 API");
        }
        std::printf("mean_milliseconds=%.3f iterations=%d includes_input_and_output=1 includes_initial_pack=0 fp32_api_equal=1\n", total/count, count);
        for (unsigned side = 0; side < 2; ++side) {
            double sum_abs = 0.0;
            float maximum = 0.0f;
            for (float v : outputs[side]) {
                sum_abs += std::abs(v);
                maximum = std::max(maximum, std::abs(v));
            }
            std::printf("output=%u mean_absolute=%.8f maximum_absolute=%.8f\n",
                        side, sum_abs/outputs[side].size(), maximum);
        }
        if (profile) {
            rknn_perf_detail detail{};
            check(rknn_query(context.value, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail)), "perf detail");
            std::fwrite(detail.perf_data, 1, detail.data_len, stdout);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
