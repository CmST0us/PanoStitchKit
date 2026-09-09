// Probe regular RKNN FP16 outputs without assuming their size or packing.
// Inputs are generated here; the model remains on the machine running the tool.
#include "panostitchkit/image16.hpp"
#include <rknn_api.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t input_elements=3*96*960, output_elements=2*48*480;
using HalfOutputs=std::array<std::vector<std::uint16_t>,2>;
void check(int code,const char* operation){
    if(code!=RKNN_SUCC)throw std::runtime_error(std::string(operation)+": "+std::to_string(code));
}
struct Context {rknn_context value=0;~Context(){if(value)rknn_destroy(value);}};
struct OutputLease {
    rknn_context context;std::array<rknn_output,2>& output;
    ~OutputLease(){rknn_outputs_release(context,2,output.data());}
};
}
int main(int argc,char** argv){
    try {
        if(argc!=2)throw std::runtime_error("Usage: rknn_probe_half_output model.rknn");
        std::ifstream stream(argv[1],std::ios::binary);
        if(!stream)throw std::runtime_error("Cannot open model");
        std::vector<char> bytes((std::istreambuf_iterator<char>(stream)),{});
        if(bytes.empty()||bytes.size()>256U*1024*1024)throw std::runtime_error("Invalid model size");
        Context context;
        check(rknn_init(&context.value,bytes.data(),bytes.size(),0,nullptr),"init");
        check(rknn_set_core_mask(context.value,RKNN_NPU_CORE_0_1_2),"core mask");
        rknn_input_output_num count{};
        check(rknn_query(context.value,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count)),"IO count");
        if(count.n_input!=2||count.n_output!=2)throw std::runtime_error("Expected two inputs and outputs");
        for(unsigned index=0;index<2;++index){
            rknn_tensor_attr attr{};attr.index=index;
            check(rknn_query(context.value,RKNN_QUERY_OUTPUT_ATTR,&attr,sizeof(attr)),"output attr");
            if(attr.type!=RKNN_TENSOR_FLOAT16||attr.fmt!=RKNN_TENSOR_NCHW||attr.n_elems!=output_elements||attr.size!=output_elements*2)
                throw std::runtime_error("Unexpected model output contract");
            std::printf("output=%u name=%s logical_size=%u stride_size=%u type=%s format=%s\n",index,attr.name,
                        attr.size,attr.size_with_stride,get_type_string(attr.type),get_format_string(attr.fmt));
        }
        std::array<std::vector<float>,2> pixels,float_output;
        std::array<rknn_input,2> inputs{};
        for(unsigned eye=0;eye<2;++eye){
            pixels[eye].resize(input_elements);float_output[eye].resize(output_elements);
            inputs[eye].index=eye;inputs[eye].buf=pixels[eye].data();inputs[eye].size=input_elements*4;
            inputs[eye].type=RKNN_TENSOR_FLOAT32;inputs[eye].fmt=RKNN_TENSOR_NHWC;inputs[eye].pass_through=0;
        }
        auto fill=[&](unsigned trial){
            std::uint32_t random=0x9e3779b9U+trial;
            for(unsigned eye=0;eye<2;++eye)for(std::size_t i=0;i<input_elements;++i){
                random=random*1664525U+1013904223U;
                pixels[eye][i]=trial==0?0.f:trial==1?float(eye*255):trial==2?float((i*17+eye*43)%256):
                    trial==3?float((i/3+eye*7)%960)*(255.f/959.f):float((random>>16)%4081)/16.f;
            }
        };
        auto run=[&](bool raw,bool preallocated,double& elapsed){
            auto start=std::chrono::steady_clock::now();
            HalfOutputs half;for(auto& output:half)output.resize(output_elements);
            std::array<rknn_output,2> outputs{};
            for(unsigned eye=0;eye<2;++eye){
                outputs[eye].index=eye;outputs[eye].want_float=raw?0:1;outputs[eye].is_prealloc=preallocated;
                if(preallocated){outputs[eye].buf=raw?static_cast<void*>(half[eye].data()):static_cast<void*>(float_output[eye].data());
                    outputs[eye].size=output_elements*(raw?2:4);}
            }
            check(rknn_inputs_set(context.value,2,inputs.data()),"inputs_set");
            check(rknn_run(context.value,nullptr),"run");
            check(rknn_outputs_get(context.value,2,outputs.data(),nullptr),"outputs_get");
            OutputLease lease{context.value,outputs};
            for(unsigned eye=0;eye<2;++eye){
                const std::size_t required=output_elements*(raw?2:4);
                if(!outputs[eye].buf||outputs[eye].size!=required)
                    throw std::runtime_error("Output size differs: "+std::to_string(outputs[eye].size)+" expected "+std::to_string(required));
                if(!preallocated)std::printf("nonpreallocated_output=%u returned_size=%u\n",eye,outputs[eye].size);
                if(raw){
                    const auto* bits=static_cast<const std::uint16_t*>(outputs[eye].buf);
                    for(std::size_t n=0;n<output_elements;++n){
                        if((bits[n]&0x7c00U)==0x7c00U)throw std::runtime_error("Nonfinite half output");
                        if(!preallocated)half[eye][n]=bits[n];
                    }
                }else{
                    const auto* values=static_cast<const float*>(outputs[eye].buf);
                    for(std::size_t n=0;n<output_elements;++n){
                        if(!std::isfinite(values[n])||std::abs(values[n])>65504.f)throw std::runtime_error("Invalid float output");
                        half[eye][n]=panostitchkit::encodeIeee754Binary16(values[n]);
                    }
                }
            }
            elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            return half;
        };
        double ignored=0;
        for(unsigned trial=0;trial<5;++trial){
            fill(trial);
            const auto baseline=run(false,true,ignored);
            const auto probe=run(true,false,ignored);
            const auto direct=run(true,true,ignored);
            for(unsigned eye=0;eye<2;++eye)
                if(baseline[eye]!=probe[eye]||baseline[eye]!=direct[eye])throw std::runtime_error("FP16 output bits differ on trial "+std::to_string(trial));
            std::printf("trial=%u equal_half_elements=%zu\n",trial,output_elements*2);
        }
        fill(4);
        double totals[2]{};
        for(unsigned iteration=0;iteration<24;++iteration){
            // Alternate order to avoid assigning all warm/cold runs to one API.
            for(unsigned pass=0;pass<2;++pass){
                const unsigned raw=(iteration+pass)%2;double ms=0;
                run(raw,true,ms);if(iteration>=4)totals[raw]+=ms;
            }
        }
        std::printf("hot_iterations=20 fp32_roundtrip_ms=%.4f direct_fp16_ms=%.4f includes_io_and_half_result=1\n",totals[0]/20,totals[1]/20);
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
