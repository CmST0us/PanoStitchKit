#pragma once
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/image16.hpp"
#include "ai_model_dma_input.hpp"
#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <mutex>

namespace panostitchkit::internal {
// Explicit RK3588 model runtime. Callers serialize initialize/predict/reset.
// RKNN converts float32 host inputs to FP16, or consumes explicit GPU-written
// DMA tensors. Both paths return logical NCHW FP16 outputs directly. Native
// input acquisition alone may overlap inference; it makes no RKNN API calls.
// Explicit INT8 mode instead packs image bytes and dequantizes output to half.
class OrdinaryRknnModel {
    static constexpr std::size_t input_elements=3U*96U*960U;
    static constexpr std::size_t output_elements=2U*48U*480U;
    static constexpr std::uintmax_t max_model_bytes=256U*1024U*1024U;
    struct Context {
        rknn_context handle=0;
        bool initialized=false;
        // Keep the model buffer alive until its context is destroyed.
        std::vector<unsigned char> model;
        std::array<std::uint32_t,2> input_index{},output_index{};
        std::array<rknn_tensor_format,2> input_format{};
        std::array<std::vector<float>,2> input_host;
        std::array<std::vector<std::uint8_t>,2> input_bytes;
        std::array<std::vector<float>,2> output_host;
        std::array<rknn_tensor_attr,2> native_attr{};
        std::array<rknn_tensor_mem*,2> native_input{};
        std::array<std::array<rknn_tensor_mem*,2>,3> gpu_input{};
        std::array<std::weak_ptr<void>,3> reservations;
        std::mutex reservation_mutex;
        bool gpu_images=false;
        bool native_images=false;
        bool quantized=false;
        ~Context(){if(initialized){
            for(auto* input:native_input)if(input)rknn_destroy_mem(handle,input);
            for(auto& pair:gpu_input)for(auto* input:pair)if(input)rknn_destroy_mem(handle,input);
            rknn_destroy(handle);
        }}
    };
    std::shared_ptr<Context> context_;
    struct Reservation { std::shared_ptr<Context> context; };
    static Status failure(const char* operation,int code){
        return Status::error(ErrorCode::io_error,std::string("RKNN ")+operation+" failed: "+std::to_string(code));
    }
    static Status validateTensors(Context& context,bool output){
        const char* names[2]={output?"out0":"in0",output?"out1":"in1"};
        std::array<bool,2> found{};
        auto& mapping=output?context.output_index:context.input_index;
        const auto elements=output?output_elements:input_elements;
        for(std::uint32_t index=0;index<2;++index){
            rknn_tensor_attr attr{};attr.index=index;
            int code=rknn_query(context.handle,output?RKNN_QUERY_OUTPUT_ATTR:RKNN_QUERY_INPUT_ATTR,&attr,sizeof(attr));
            if(code!=RKNN_SUCC)return failure("tensor query",code);
            if(attr.index!=index||!std::memchr(attr.name,'\0',sizeof(attr.name)))
                return Status::error(ErrorCode::invalid_format,"RKNN tensor index/name is invalid");
            int slot=std::strcmp(attr.name,names[0])==0?0:std::strcmp(attr.name,names[1])==0?1:-1;
            if(slot<0||found[slot])
                return Status::error(ErrorCode::invalid_format,"Ordinary RKNN tensor names differ or repeat");
            const auto shape=output?std::array<std::uint32_t,4>{1,2,48,480}:
                attr.fmt==RKNN_TENSOR_NHWC?std::array<std::uint32_t,4>{1,96,960,3}:
                std::array<std::uint32_t,4>{1,3,96,960};
            const bool supportedFormat=attr.fmt==RKNN_TENSOR_NCHW||(!output&&attr.fmt==RKNN_TENSOR_NHWC);
            if(!supportedFormat||attr.n_dims!=shape.size()||
               !std::equal(shape.begin(),shape.end(),attr.dims)||attr.n_elems!=elements)
                return Status::error(ErrorCode::invalid_format,std::string("Ordinary RKNN tensor layout/geometry differs for ")+names[slot]);
            // RKNN 2.3.2 can report identity AFFINE metadata even for a model
            // built with do_quantization=False. Accept only that exact FP16
            // identity in FP16 mode; a quantizer or integer tensor is rejected
            // unless the caller explicitly selects the separate INT8 mode.
            const bool unquantized=attr.qnt_type==RKNN_TENSOR_QNT_NONE||
                (attr.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC&&attr.zp==0&&attr.scale==1.f);
            const bool affine_int8=attr.type==RKNN_TENSOR_INT8 && attr.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                std::isfinite(attr.scale) && attr.scale>0 && attr.zp>=-128 && attr.zp<=127 && attr.size==elements;
            if(context.quantized?!affine_int8:(attr.type!=RKNN_TENSOR_FLOAT16||!unquantized||attr.size!=elements*sizeof(std::uint16_t)))
                return Status::error(ErrorCode::unsupported,std::string(context.quantized?
                    "Experimental RKNN requires affine INT8 tensor ":"Ordinary RKNN requires unquantized FP16 tensor ")+names[slot]);
            found[slot]=true;mapping[slot]=index;
            if(!output)context.input_format[slot]=attr.fmt;
        }
        return Status::success();
    }
    static Status initializeNativeInputs(Context& context,bool gpu=false){
        for(unsigned slot=0;slot<2;++slot){
            auto& attr=context.native_attr[slot];attr.index=context.input_index[slot];
            int code=rknn_query(context.handle,RKNN_QUERY_NATIVE_INPUT_ATTR,&attr,sizeof(attr));
            if(code!=RKNN_SUCC)return failure("native input query",code);
            const std::array<std::uint32_t,4> shape{1,96,960,3};
            const bool identity=attr.qnt_type==RKNN_TENSOR_QNT_NONE ||
                (attr.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && attr.zp==0 && attr.scale==1.f);
            if(attr.index!=context.input_index[slot] || !std::memchr(attr.name,0,sizeof(attr.name)) ||
               std::strcmp(attr.name,slot?"in1":"in0") || attr.fmt!=RKNN_TENSOR_NHWC || attr.type!=RKNN_TENSOR_FLOAT16 ||
               !identity || attr.n_dims!=4 || !std::equal(shape.begin(),shape.end(),attr.dims) || attr.n_elems!=input_elements ||
               attr.size!=input_elements*2 || attr.size_with_stride!=input_elements*2 ||
               (attr.w_stride && attr.w_stride!=960) || (attr.h_stride && attr.h_stride!=96))
                return Status::error(ErrorCode::unsupported,"Native ordinary input requires dense, unquantized NHWC FP16 tensors");
            attr.pass_through=1;
            if(gpu){
                for(auto& pair:context.gpu_input){
                    auto*& memory=pair[slot];memory=rknn_create_mem(context.handle,attr.size_with_stride);
                    if(!memory || memory->fd<0 || memory->offset!=0 || memory->size<attr.size_with_stride)
                        return Status::error(ErrorCode::unsupported,"GPU RKNN input requires dense DMA allocations with offset zero");
                }
                continue;
            }
            auto*& memory=context.native_input[slot];
            memory=rknn_create_mem(context.handle,attr.size_with_stride);
            if(!memory || !memory->virt_addr || memory->size<attr.size_with_stride)
                return Status::error(ErrorCode::io_error,"Cannot allocate native RKNN input memory");
        }
        context.native_images=!gpu;context.gpu_images=gpu;
        return Status::success();
    }
public:
    bool ready() const noexcept{return bool(context_);}
    void reset() noexcept{context_.reset();}
    Status initialize(const std::string& file,bool quantized=false){
        try {
            auto core_mask=RKNN_NPU_CORE_0_1_2;const char* core_name="0_1_2";
            if(const auto* value=std::getenv("PSK_RKNN_CORE_MASK")){
                if(!std::strcmp(value,"1")){core_mask=RKNN_NPU_CORE_0;core_name="0";}
                else if(!std::strcmp(value,"3")){core_mask=RKNN_NPU_CORE_0_1;core_name="0_1";}
                else if(std::strcmp(value,"7"))return Status::error(ErrorCode::invalid_argument,"PSK_RKNN_CORE_MASK must be 1, 3 or 7");
            }
            std::error_code error;
            if(!std::filesystem::is_regular_file(file,error)||error)
                return Status::error(ErrorCode::io_error,"RKNN model must be a readable regular file");
            const auto size=std::filesystem::file_size(file,error);
            if(error)return Status::error(ErrorCode::io_error,"Cannot inspect RKNN model size");
            if(size==0||size>max_model_bytes)
                return Status::error(ErrorCode::invalid_format,"RKNN model must contain 1..268435456 bytes");
            auto candidate=std::make_shared<Context>();
            candidate->quantized=quantized;
            candidate->model.resize(static_cast<std::size_t>(size));
            std::ifstream stream(file,std::ios::binary);
            if(!stream.read(reinterpret_cast<char*>(candidate->model.data()),static_cast<std::streamsize>(size))||
               stream.peek()!=std::ifstream::traits_type::eof())
                return Status::error(ErrorCode::io_error,"RKNN model could not be read completely or changed size");
            // No asynchronous/previous-frame flag: every predict returns its
            // own frame. Do not infer absence of CPU fallback from this flag.
            int code=rknn_init(&candidate->handle,candidate->model.data(),static_cast<std::uint32_t>(size),0,nullptr);
            if(code!=RKNN_SUCC)return failure("initialization",code);
            candidate->initialized=true;
            code=rknn_set_core_mask(candidate->handle,core_mask);
            if(code!=RKNN_SUCC)return failure("core selection",code);
            rknn_sdk_version version{};
            code=rknn_query(candidate->handle,RKNN_QUERY_SDK_VERSION,&version,sizeof(version));
            if(code!=RKNN_SUCC)return failure("SDK/driver version query",code);
            rknn_input_output_num count{};
            code=rknn_query(candidate->handle,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count));
            if(code!=RKNN_SUCC)return failure("input/output count query",code);
            if(count.n_input!=2||count.n_output!=2)
                return Status::error(ErrorCode::invalid_format,"Ordinary RKNN model must have two inputs and two outputs");
            for(bool output:{false,true}){auto status=validateTensors(*candidate,output);if(!status)return status;}
            if(quantized){
                for(auto& host:candidate->input_bytes)host.resize(input_elements);
                for(auto& host:candidate->output_host)host.resize(output_elements);
            }
            const char* native=std::getenv("PSK_RKNN_NATIVE_INPUT");
            const char* gpu=std::getenv("PSK_RKNN_GPU_INPUT");
            if(gpu && std::strcmp(gpu,"0") && std::strcmp(gpu,"1"))
                return Status::error(ErrorCode::invalid_argument,"PSK_RKNN_GPU_INPUT must be 0 or 1");
            if(gpu && !std::strcmp(gpu,"1")){
                if(quantized || (native && !std::strcmp(native,"1")))
                    return Status::error(ErrorCode::unsupported,"GPU RKNN input requires FP16 and PSK_RKNN_NATIVE_INPUT=0");
                auto status=initializeNativeInputs(*candidate,true);if(!status)return status;
            }else if(native && !std::strcmp(native,"1")){
                if(quantized)return Status::error(ErrorCode::unsupported,"PSK_RKNN_NATIVE_INPUT selects FP16 only; INT8 images use UINT8 input conversion");
                auto status=initializeNativeInputs(*candidate);if(!status)return status;
            }
            if(!candidate->gpu_images)for(auto& host:candidate->input_host)host.resize(input_elements);
            std::fprintf(stderr,"nn_runtime=RKNN api=%.*s driver=%.*s core_mask=%s model_io=%s image_input=%s generic_input=%s host_output=%s input_format=%s/%s\n",
                         int(sizeof(version.api_version)),version.api_version,int(sizeof(version.drv_version)),version.drv_version,
                         core_name,
                         quantized?"int8_experimental":"fp16",
                         quantized?"uint8":candidate->gpu_images?"gpu_dma_fp16_pool3":candidate->native_images?"native_fp16_bound":"fp32",
                         candidate->gpu_images?"unsupported":"fp32",
                         quantized?"fp32_to_half":"fp16",
                         get_format_string(candidate->input_format[0]),get_format_string(candidate->input_format[1]));
            context_=std::move(candidate);
            return Status::success();
        }catch(const std::bad_alloc&){
            return Status::error(ErrorCode::io_error,"Cannot allocate RKNN model/tensor buffers");
        }
    }
    Result<DjiPisFlowAiCoreMlOutput> predict(const std::vector<float>& first,const std::vector<float>& second){
        if(!ready())return Status::error(ErrorCode::invalid_argument,"Ordinary RKNN model is not initialized");
        if(context_->gpu_images)return Status::error(ErrorCode::unsupported,"GPU input mode requires predictDmaInput");
        const std::vector<float>* data[2]={&first,&second};
        for(auto* pixels:data){
            if(pixels->size()!=input_elements)return Status::error(ErrorCode::invalid_argument,"RKNN input geometry mismatch");
            for(float value:*pixels)if(!std::isfinite(value)||value<0||value>255)
                return Status::error(ErrorCode::invalid_argument,"RKNN requires finite pixels in [0,255]");
        }
        auto& context=*context_;
        std::array<rknn_input,2> inputs{};
        for(unsigned slot=0;slot<2;++slot){
            const auto index=context.input_index[slot];auto& input=inputs[index];
            input.index=index;input.buf=const_cast<float*>(data[slot]->data());
            input.size=static_cast<std::uint32_t>(input_elements*sizeof(float));
            input.pass_through=0;input.type=RKNN_TENSOR_FLOAT32;input.fmt=context.input_format[slot];
            if(input.fmt==RKNN_TENSOR_NHWC){
                // A model with fused input normalization can reject NCHW
                // conversion while RKNN inputs_set still returns success.
                // Supply its declared layout explicitly using reusable memory.
                constexpr auto plane=input_elements/3;
                auto* target=context.input_host[slot].data();const auto* source=data[slot]->data();
                for(std::size_t pixel=0;pixel<plane;++pixel){
                    target[pixel*3]=source[pixel];target[pixel*3+1]=source[plane+pixel];target[pixel*3+2]=source[plane*2+pixel];
                }
                input.buf=target;
            }
        }
        return infer(&inputs);
    }
    Result<DjiPisFlowAiCoreMlOutput> predictImages(ConstImageView first,ConstImageView second){
        if(!ready())return Status::error(ErrorCode::invalid_argument,"Ordinary RKNN model is not initialized");
        if(context_->gpu_images)return Status::error(ErrorCode::unsupported,"GPU input mode requires predictDmaInput");
        if(first.format!=second.format)
            return Status::error(ErrorCode::invalid_argument,"Model images must have matching formats");
        const std::array<ConstImageView,2> images{first,second};
        for(const auto& image:images){
            if(!image.validate()||image.width!=960||image.height!=96||
               (image.format!=PixelFormat::rgba8&&image.format!=PixelFormat::bgra8))
                return Status::error(ErrorCode::invalid_argument,"Model packing requires a 960x96 RGBA8/BGRA8 image");
        }
        if(context_->native_images)return predictNativeImages(images);
        if(context_->quantized)return predictByteImages(images);
        // Preserve the existing UNORM8 read followed by scaling, including
        // each float rounding boundary. Cache the 256 possible results rather
        // than recomputing them for every pixel in every frame.
        static const std::array<float,256> unorm=[] {
            std::array<float,256> values{};
            for(unsigned byte=0;byte<values.size();++byte)
                values[byte]=(float(byte)/255.f)*255.f;
            return values;
        }();
        auto& context=*context_;
        std::array<rknn_input,2> inputs{};
        for(unsigned slot=0;slot<images.size();++slot){
            const auto& image=images[slot];
            const unsigned red=image.format==PixelFormat::bgra8?2:0;
            const bool nhwc=context.input_format[slot]==RKNN_TENSOR_NHWC;
            const std::size_t pixel_stride=nhwc?3:1;
            const std::size_t channel_stride=nhwc?1:input_elements/3;
            auto* target=context.input_host[slot].data();
            for(std::size_t y=0;y<96;++y){
                const auto* row=image.data+y*image.row_stride;
                for(std::size_t x=0;x<960;++x){
                    const auto* pixel=row+x*4;
                    auto* packed=target+(y*960+x)*pixel_stride;
                    const bool valid=pixel[3]>127;
                    packed[0]=valid?unorm[pixel[red]]:0.f;
                    packed[channel_stride]=valid?unorm[pixel[1]]:0.f;
                    packed[channel_stride*2]=valid?unorm[pixel[2-red]]:0.f;
                }
            }
            const auto index=context.input_index[slot];auto& input=inputs[index];
            input.index=index;input.buf=target;
            input.size=static_cast<std::uint32_t>(input_elements*sizeof(float));
            // Keep the compiled model's fused input normalization enabled.
            input.pass_through=0;input.type=RKNN_TENSOR_FLOAT32;input.fmt=context.input_format[slot];
        }
        return infer(&inputs);
    }
    Result<DjiAiModelDmaInput> acquireDmaInput(){
        if(!context_ || !context_->gpu_images)
            return Status::error(ErrorCode::unsupported,"Initialize RKNN with PSK_RKNN_GPU_INPUT=1 before acquiring DMA input");
        // No RKNN calls here: preparation of N+1 may overlap inference of N.
        std::lock_guard<std::mutex> lock(context_->reservation_mutex);
        for(std::size_t slot=0;slot<context_->reservations.size();++slot){
            if(!context_->reservations[slot].expired())continue;
            auto owner=std::make_shared<Reservation>();owner->context=context_;
            auto storage=std::make_shared<AiModelDmaInputStorage>();storage->model=context_;storage->slot=slot;
            for(unsigned eye=0;eye<2;++eye){
                const auto* memory=context_->gpu_input[slot][eye];auto& buffer=storage->buffers[eye];
                buffer.fd=memory->fd;buffer.width=1440;buffer.height=buffer.storage_height=96;
                buffer.stride_bytes=5760;buffer.size_bytes=memory->size;buffer.format=DmaBufPixelFormat::rgba8;
                buffer.lease=owner;
            }
            context_->reservations[slot]=owner;
            return AiModelDmaInputAccess::make(std::move(storage));
        }
        return Status::error(ErrorCode::out_of_bounds,"All three RKNN DMA input pairs are still leased");
    }
    Result<DjiPisFlowAiCoreMlOutput> predictDmaInput(const DjiAiModelDmaInput& input){
        const auto& storage=AiModelDmaInputAccess::storage(input);
        if(!context_ || !context_->gpu_images || !storage || storage->model.get()!=context_.get() ||
           storage->slot>=context_->gpu_input.size())
            return Status::error(ErrorCode::invalid_argument,"DMA input belongs to another or reset RKNN model");
        using Phase=AiModelDmaInputStorage::Phase;
        auto expected=Phase::ready;
        if(!storage->phase.compare_exchange_strong(expected,Phase::consuming))
            return Status::error(ErrorCode::invalid_argument,"DMA input is not prepared or has already been consumed");
        struct Consumed {AiModelDmaInputStorage& input;~Consumed(){input.phase.store(Phase::consumed);}} consumed{*storage};
        if(!storage->completion)return Status::error(ErrorCode::invalid_argument,"DMA input has no GPU completion");
        auto status=storage->completion->wait();if(!status)return status;
        auto& context=*context_;
        for(unsigned eye=0;eye<2;++eye){
            const int code=rknn_set_io_mem(context.handle,context.gpu_input[storage->slot][eye],&context.native_attr[eye]);
            if(code!=RKNN_SUCC)return failure("GPU input binding",code);
        }
        // GPU wrote raw [0,255] FP16 values. No CPU mapping, cache writeback or
        // host input conversion; the native fence orders GPU stores before NPU.
        return infer(nullptr);
    }
private:
    Result<DjiPisFlowAiCoreMlOutput> predictByteImages(const std::array<ConstImageView,2>& images){
        auto& context=*context_;std::array<rknn_input,2> inputs{};
        for(unsigned slot=0;slot<2;++slot){
            const auto& image=images[slot];const unsigned red=image.format==PixelFormat::bgra8?2:0;
            const bool nhwc=context.input_format[slot]==RKNN_TENSOR_NHWC;
            const auto pixel_stride=nhwc?3u:1u,channel_stride=nhwc?1u:unsigned(input_elements/3);
            auto* target=context.input_bytes[slot].data();
            for(std::size_t y=0;y<96;++y)for(std::size_t x=0;x<960;++x){
                const auto* pixel=image.data+y*image.row_stride+x*4;auto* packed=target+(y*960+x)*pixel_stride;
                const bool valid=pixel[3]>127;
                packed[0]=valid?pixel[red]:0;packed[channel_stride]=valid?pixel[1]:0;packed[channel_stride*2]=valid?pixel[2-red]:0;
            }
            const auto index=context.input_index[slot];auto& input=inputs[index];
            input.index=index;input.buf=target;input.size=input_elements;
            input.type=RKNN_TENSOR_UINT8;input.fmt=context.input_format[slot];input.pass_through=0;
        }
        return infer(&inputs);
    }
    Result<DjiPisFlowAiCoreMlOutput> predictNativeImages(const std::array<ConstImageView,2>& images){
        static const auto unorm_half=[] {
            std::array<std::uint16_t,256> table{};
            for(unsigned byte=0;byte<table.size();++byte)
                table[byte]=encodeIeee754Binary16((float(byte)/255.f)*255.f);
            return table;
        }();
        auto& context=*context_;
        for(unsigned slot=0;slot<2;++slot){
            const auto& image=images[slot];const unsigned red=image.format==PixelFormat::bgra8?2:0;
            auto* target=static_cast<std::uint16_t*>(context.native_input[slot]->virt_addr);
            for(std::size_t y=0;y<96;++y){
                const auto* row=image.data+y*image.row_stride;
                for(std::size_t x=0;x<960;++x){
                    const auto* pixel=row+x*4;auto* packed=target+(y*960+x)*3;
                    const bool valid=pixel[3]>127;
                    packed[0]=unorm_half[valid?pixel[red]:0];
                    packed[1]=unorm_half[valid?pixel[1]:0];
                    packed[2]=unorm_half[valid?pixel[2-red]:0];
                }
            }
            // Bind on every native image call so alternating the generic
            // float API cannot leave this prediction using another buffer.
            int code=rknn_set_io_mem(context.handle,context.native_input[slot],&context.native_attr[slot]);
            if(code!=RKNN_SUCC)return failure("native input binding",code);
            code=rknn_mem_sync(context.handle,context.native_input[slot],RKNN_MEMORY_SYNC_TO_DEVICE);
            if(code!=RKNN_SUCC)return failure("native input cache sync",code);
        }
        // Raw [0,255] half values: keep the compiled graph's normalization.
        // This skips runtime input conversion, not the model's arithmetic.
        return infer(nullptr);
    }
    Result<DjiPisFlowAiCoreMlOutput> infer(std::array<rknn_input,2>* inputs){
        auto& context=*context_;
        if(inputs){
            int code=rknn_inputs_set(context.handle,inputs->size(),inputs->data());
            if(code!=RKNN_SUCC)return failure("input transfer",code);
        }
        int code=rknn_run(context.handle,nullptr);
        if(code!=RKNN_SUCC)return failure("synchronous execution",code);
        DjiPisFlowAiCoreMlOutput result;
        std::array<rknn_output,2> outputs{};
        for(unsigned slot=0;slot<2;++slot){
            auto& packed=result.half_bits[slot];packed.resize(output_elements);
            const auto index=context.output_index[slot];auto& output=outputs[index];
            // The regular output API returns logical NCHW, not the larger
            // native NC1HWC2/stride buffer. Keep the SDK's original half values
            // and avoid a FP16 -> FP32 -> FP16 round trip.
            output.index=index;output.want_float=0;output.is_prealloc=1;
            output.buf=packed.data();output.size=static_cast<std::uint32_t>(output_elements*sizeof(std::uint16_t));
            if(context.quantized){
                output.want_float=1;output.buf=context.output_host[slot].data();output.size=output_elements*sizeof(float);
            }
        }
        code=rknn_outputs_get(context.handle,outputs.size(),outputs.data(),nullptr);
        if(code!=RKNN_SUCC)return failure("output transfer",code);
        struct OutputsLease {
            rknn_context context;std::array<rknn_output,2>& outputs;bool acquired=true;
            ~OutputsLease(){if(acquired)rknn_outputs_release(context,outputs.size(),outputs.data());}
            int release(){acquired=false;return rknn_outputs_release(context,outputs.size(),outputs.data());}
        } lease{context.handle,outputs};
        for(unsigned slot=0;slot<2;++slot){
            const auto& output=outputs[context.output_index[slot]];
            auto& packed=result.half_bits[slot];
            const void* expected=context.quantized?static_cast<void*>(context.output_host[slot].data()):packed.data();
            if(output.buf!=expected||output.size!=output_elements*(context.quantized?sizeof(float):sizeof(std::uint16_t)))
                return Status::error(ErrorCode::invalid_format,"RKNN returned an unexpected preallocated output buffer");
            if(context.quantized)for(std::size_t at=0;at<output_elements;++at){
                const float value=context.output_host[slot][at];
                if(!std::isfinite(value)||std::abs(value)>65504.f)
                    return Status::error(ErrorCode::invalid_format,"RKNN dequantized output is nonfinite or exceeds half range");
                packed[at]=encodeIeee754Binary16(value);
            }
            for(std::uint16_t bits:packed)
                if((bits&0x7c00U)==0x7c00U)
                    return Status::error(ErrorCode::invalid_format,"RKNN output contains nonfinite half values");
        }
        code=lease.release();
        if(code!=RKNN_SUCC)return failure("output release",code);
        return result;
    }
};
}
