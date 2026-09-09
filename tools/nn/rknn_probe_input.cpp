// Synthetic host-input probe. Uses only an existing board-local ordinary model.
#include "panostitchkit/image16.hpp"
#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned width=960,height=96,plane=width*height,in_count=plane*3,out_count=480*48*2;
using Clock=std::chrono::steady_clock;
using Output=std::array<std::vector<std::uint16_t>,2>;
void check(int code,const char* stage){if(code!=RKNN_SUCC)throw std::runtime_error(std::string(stage)+": "+std::to_string(code));}
struct Samples {
    std::array<std::vector<std::uint8_t>,2> bytes;
    unsigned stride=width*4+13;bool bgra=false;
    explicit Samples(unsigned trial):bgra(trial%2) {
        for(unsigned eye=0;eye<2;++eye){
            auto& data=bytes[eye];data.assign(stride*height,0x9d);
            std::uint32_t random=0x9e3779b9U+trial*31+eye;
            for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x){
                auto* p=data.data()+y*stride+x*4;
                for(unsigned channel=0;channel<3;++channel){
                    random=random*1664525U+1013904223U;
                    const auto value=trial==0?0:trial==1?255:trial==2?(x+y+channel*37+eye*91)%256:(random>>16)%256;
                    p[bgra?2-channel:channel]=std::uint8_t(value);
                }
                const std::uint8_t alpha[]={0,127,128,255};
                p[3]=trial<4?255:trial==6?127:alpha[(x+y+eye)%4];
            }
        }
    }
};
struct Timing {double pack=0,input=0,run=0,output=0,total=0;};
struct Runner {
    rknn_context context=0;bool initialized=false;
    unsigned mode; // Regular fp32/u8/fp16 or bound u8/fp32; retain normalization.
    std::array<unsigned,2> in_index{},out_index{};
    std::array<rknn_tensor_format,2> format{};
    std::array<rknn_tensor_attr,2> input_attr{};
    std::array<rknn_tensor_mem*,2> bound{};
    std::array<std::vector<float>,2> floats;
    std::array<std::vector<std::uint8_t>,2> bytes;
    std::array<std::vector<std::uint16_t>,2> halves;
    Output result;
    explicit Runner(const std::vector<char>& model,unsigned kind):mode(kind) {
        check(rknn_init(&context,const_cast<char*>(model.data()),model.size(),0,nullptr),"init");initialized=true;
        try {
            check(rknn_set_core_mask(context,RKNN_NPU_CORE_0_1_2),"core mask");
            rknn_input_output_num counts{};check(rknn_query(context,RKNN_QUERY_IN_OUT_NUM,&counts,sizeof(counts)),"count");
            if(counts.n_input!=2 || counts.n_output!=2)throw std::runtime_error("Expected two input/output tensors");
            for(unsigned output=0;output<2;++output){
                std::array<bool,2> found{};
                for(unsigned index=0;index<2;++index){
                    rknn_tensor_attr attr{};attr.index=index;
                    check(rknn_query(context,output?RKNN_QUERY_OUTPUT_ATTR:RKNN_QUERY_INPUT_ATTR,&attr,sizeof(attr)),"tensor");
                    if(attr.index!=index || !std::memchr(attr.name,0,sizeof(attr.name)))throw std::runtime_error("Invalid tensor identity");
                    int slot=!std::strcmp(attr.name,output?"out0":"in0")?0:!std::strcmp(attr.name,output?"out1":"in1")?1:-1;
                    if(slot<0 || found[slot])throw std::runtime_error("Unexpected tensor names");
                    const bool identity=attr.qnt_type==RKNN_TENSOR_QNT_NONE ||
                        (attr.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && attr.zp==0 && attr.scale==1.f);
                    const std::array<unsigned,4> shape=output?std::array<unsigned,4>{1,2,48,480}:
                        attr.fmt==RKNN_TENSOR_NHWC?std::array<unsigned,4>{1,96,960,3}:std::array<unsigned,4>{1,3,96,960};
                    if(attr.type!=RKNN_TENSOR_FLOAT16 || !identity || attr.n_dims!=4 ||
                       !std::equal(shape.begin(),shape.end(),attr.dims) || attr.n_elems!=(output?out_count:in_count) ||
                       attr.size!=(output?out_count:in_count)*2 ||
                       (attr.fmt!=RKNN_TENSOR_NCHW && (output || attr.fmt!=RKNN_TENSOR_NHWC)))
                        throw std::runtime_error("Model must use the ordinary unquantized FP16 layout");
                    found[slot]=true;
                    if(output)out_index[slot]=index;else {in_index[slot]=index;format[slot]=attr.fmt;input_attr[slot]=attr;}
                    if(!mode && !output){
                        rknn_tensor_attr native{};native.index=index;
                        check(rknn_query(context,RKNN_QUERY_NATIVE_INPUT_ATTR,&native,sizeof(native)),"native input");
                        std::printf("native_input=%u format=%s type=%s elements=%u size=%u stride_size=%u w_stride=%u shape=",index,
                            get_format_string(native.fmt),get_type_string(native.type),native.n_elems,native.size,native.size_with_stride,native.w_stride);
                        for(unsigned dim=0;dim<native.n_dims;++dim)std::printf("%u,",native.dims[dim]);
                        std::printf("\n");
                    }
                }
            }
            for(unsigned eye=0;eye<2;++eye){
                if(mode>=3) {
                    auto attr=input_attr[eye];
                    if(mode>=5){
                        attr={};attr.index=in_index[eye];
                        check(rknn_query(context,RKNN_QUERY_NATIVE_INPUT_ATTR,&attr,sizeof(attr)),"native binding layout");
                        const std::array<unsigned,4> shape={1,height,width,3};
                        if(attr.type!=RKNN_TENSOR_FLOAT16 || attr.n_dims!=4 || !std::equal(shape.begin(),shape.end(),attr.dims) ||
                           attr.size!=in_count*2 || attr.size_with_stride!=in_count*2)
                            throw std::runtime_error("Native input geometry/type differs");
                    }
                    if(attr.fmt!=RKNN_TENSOR_NHWC || (attr.w_stride && attr.w_stride!=width))
                        throw std::runtime_error("Bound probe requires dense NHWC inputs");
                    attr.type=mode>=5?RKNN_TENSOR_FLOAT16:mode==3?RKNN_TENSOR_UINT8:RKNN_TENSOR_FLOAT32;
                    attr.pass_through=mode>=5;
                    attr.size=in_count*(mode>=5?2:mode==3?1:4);
                    bound[eye]=rknn_create_mem(context,std::max(attr.size,attr.size_with_stride));
                    if(!bound[eye] || !bound[eye]->virt_addr)throw std::runtime_error("Input memory allocation failed");
                    check(rknn_set_io_mem(context,bound[eye],&attr),"bind input memory");
                } else if(mode==0)floats[eye].resize(in_count);else if(mode==1)bytes[eye].resize(in_count);else halves[eye].resize(in_count);
                result[eye].resize(out_count);
            }
        } catch(...) {for(auto* mem:bound)if(mem)rknn_destroy_mem(context,mem);rknn_destroy(context);initialized=false;throw;}
    }
    ~Runner(){if(initialized){for(auto* mem:bound)if(mem)rknn_destroy_mem(context,mem);rknn_destroy(context);}}
    const char* name()const{const char* names[]={"fp32","uint8","fp16","bound_uint8","bound_fp32","native_linear","native_staged_half","native_raw_half"};return names[mode];}
    unsigned kind()const{return mode>=5?2:mode==3?1:mode==4?0:mode;}
    template<unsigned kind> void pack(const Samples& source) {
        static const auto lut=[] {std::array<float,256> a{};for(unsigned i=0;i<256;++i)a[i]=(float(i)/255.f)*255.f;return a;}();
        static const auto half=[] {std::array<std::uint16_t,256> a{};for(unsigned i=0;i<256;++i)a[i]=panostitchkit::encodeIeee754Binary16(float(i));return a;}();
        // The board-local ordinary graph starts with Mul(0.007843017578125)
        // then Sub(1). Compare fused float normalization and staged half.
        static const auto linear=[] {std::array<std::uint16_t,256> a{};for(unsigned i=0;i<256;++i)a[i]=panostitchkit::encodeIeee754Binary16(float(i)*0.007843017578125f-1.f);return a;}();
        static const auto staged=[] {std::array<std::uint16_t,256> a{};for(unsigned i=0;i<256;++i)a[i]=panostitchkit::encodeIeee754Binary16(panostitchkit::decodeIeee754Binary16(panostitchkit::encodeIeee754Binary16(float(i)*0.007843017578125f))-1.f);return a;}();
        for(unsigned eye=0;eye<2;++eye){
            auto* target=[&](){if constexpr(kind==0)return bound[eye]?static_cast<float*>(bound[eye]->virt_addr):floats[eye].data();else if constexpr(kind==1)return bound[eye]?static_cast<std::uint8_t*>(bound[eye]->virt_addr):bytes[eye].data();else return bound[eye]?static_cast<std::uint16_t*>(bound[eye]->virt_addr):halves[eye].data();}();
            const auto& half_lut=mode==5?linear:mode==6?staged:half;
            const auto convert=[&](unsigned value){if constexpr(kind==0)return lut[value];else if constexpr(kind==1)return std::uint8_t(value);else return half_lut[value];};
            const bool nhwc=format[eye]==RKNN_TENSOR_NHWC;
            const unsigned pixel_stride=nhwc?3:1,channel_stride=nhwc?1:plane,red=source.bgra?2:0;
            for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x){
                const auto* p=source.bytes[eye].data()+y*source.stride+x*4;
                auto* output=target+(y*width+x)*pixel_stride;
                const bool valid=p[3]>127;
                output[0]=convert(valid?p[red]:0);
                output[channel_stride]=convert(valid?p[1]:0);
                output[channel_stride*2]=convert(valid?p[2-red]:0);
            }
        }
    }
    Timing run(const Samples& source) {
        auto start=Clock::now(),previous=start;Timing timing;
        const auto mark=[&](){const auto now=Clock::now();const double ms=std::chrono::duration<double,std::milli>(now-previous).count();previous=now;return ms;};
        if(kind()==0)pack<0>(source);else if(kind()==1)pack<1>(source);else pack<2>(source);
        std::array<rknn_input,2> inputs{};
        for(unsigned eye=0;eye<2;++eye){
            auto& input=inputs[in_index[eye]];input.index=in_index[eye];input.fmt=format[eye];input.pass_through=0;
            input.type=mode==0?RKNN_TENSOR_FLOAT32:mode==1?RKNN_TENSOR_UINT8:RKNN_TENSOR_FLOAT16;
            input.size=in_count*(mode==0?4:mode==1?1:2);
            input.buf=mode==0?static_cast<void*>(floats[eye].data()):mode==1?static_cast<void*>(bytes[eye].data()):static_cast<void*>(halves[eye].data());
        }
        timing.pack=mark();
        if(mode>=3)for(auto* mem:bound)check(rknn_mem_sync(context,mem,RKNN_MEMORY_SYNC_TO_DEVICE),"sync input");
        else check(rknn_inputs_set(context,2,inputs.data()),"inputs_set");
        timing.input=mark();
        check(rknn_run(context,nullptr),"run");timing.run=mark();
        std::array<rknn_output,2> outputs{};
        for(unsigned eye=0;eye<2;++eye){auto& output=outputs[out_index[eye]];output.index=out_index[eye];
            output.want_float=0;output.is_prealloc=1;output.buf=result[eye].data();output.size=out_count*2;}
        check(rknn_outputs_get(context,2,outputs.data(),nullptr),"outputs_get");
        struct Lease {rknn_context c;std::array<rknn_output,2>& out;~Lease(){rknn_outputs_release(c,2,out.data());}} lease{context,outputs};
        for(unsigned eye=0;eye<2;++eye){
            const auto& output=outputs[out_index[eye]];
            if(output.buf!=result[eye].data() || output.size!=out_count*2)throw std::runtime_error("Unexpected output storage");
            for(auto bits:result[eye])if((bits&0x7c00U)==0x7c00U)throw std::runtime_error("Nonfinite FP16 output");
        }
        timing.output=mark();timing.total=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return timing;
    }
};
}
int main(int argc,char** argv)try {
    if(argc!=2)throw std::runtime_error("Usage: rknn_probe_input model.rknn");
    std::ifstream stream(argv[1],std::ios::binary);if(!stream)throw std::runtime_error("Cannot open model");
    const std::vector<char> model((std::istreambuf_iterator<char>(stream)),{});
    if(model.empty() || model.size()>256U*1024*1024)throw std::runtime_error("Invalid model size");
    for(unsigned byte=0;byte<256;++byte)if((float(byte)/255.f)*255.f!=float(byte))throw std::runtime_error("UNORM LUT differs from integer bytes");
    std::array<std::unique_ptr<Runner>,8> modes;
    std::array<bool,8> supported{true,true,true,true,true,true,true,true},equal{true,true,true,true,true,true,true,true};
    for(unsigned i=0;i<modes.size();++i){
        try {modes[i]=std::make_unique<Runner>(model,i);}
        catch(const std::exception& e){if(!i)throw;supported[i]=false;std::printf("mode_index=%u init_supported=0 error=%s\n",i,e.what());}
    }
    for(unsigned trial=0;trial<8;++trial){
        const Samples source(trial);modes[0]->run(source);const auto expected=modes[0]->result;
        for(unsigned mode=1;mode<modes.size();++mode)if(supported[mode]){
            try {modes[mode]->run(source);}catch(const std::exception& e){supported[mode]=false;std::printf("mode=%s supported=0 error=%s\n",modes[mode]->name(),e.what());continue;}
            std::size_t different=0;
            for(unsigned eye=0;eye<2;++eye)for(unsigned i=0;i<out_count;++i)different+=expected[eye][i]!=modes[mode]->result[eye][i];
            equal[mode]=equal[mode] && !different;
            std::printf("trial=%u mode=%s different_half=%zu compared_half=%u bgra=%d alpha_mask=%d\n",trial,modes[mode]->name(),different,out_count*2,source.bgra,trial>=4);
        }
    }
    const Samples source(7);std::array<Timing,8> totals{};
    for(unsigned iteration=0;iteration<24;++iteration)for(unsigned pass=0;pass<modes.size();++pass){
        const auto mode=(iteration+pass)%modes.size();if(!supported[mode])continue;
        const auto t=modes[mode]->run(source);if(iteration<4)continue;
        auto& total=totals[mode];total.pack+=t.pack;total.input+=t.input;total.run+=t.run;total.output+=t.output;total.total+=t.total;
    }
    for(unsigned mode=0;mode<modes.size();++mode)if(supported[mode]){
        const auto& t=totals[mode];std::printf("mode=%s exact=%d iterations=20 pack_ms=%.4f inputs_ms=%.4f run_ms=%.4f outputs_ms=%.4f total_ms=%.4f host_bytes=%u\n",
            modes[mode]->name(),equal[mode],t.pack/20,t.input/20,t.run/20,t.output/20,t.total/20,in_count*2*(modes[mode]->kind()==0?4:modes[mode]->kind()==1?1:2));
    }
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
