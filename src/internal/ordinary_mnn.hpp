#pragma once
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/image16.hpp"
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <cmath>
#include <cstring>
#include <cstdio>
namespace panostitchkit::internal {
class OrdinaryMnnModel {
    std::unique_ptr<MNN::Interpreter> model_;
    MNN::Session* session_=nullptr;
    std::array<MNN::Tensor*,2> inputs_{},outputs_{};
    std::array<std::unique_ptr<MNN::Tensor>,2> inputHost_,outputHost_;
public:
    Status initialize(const std::string& file,bool vulkan){
        model_.reset(MNN::Interpreter::createFromFile(file.c_str()));
        if(!model_)return Status::error(ErrorCode::invalid_format,"Cannot load explicit ordinary MNN model");
        MNN::ScheduleConfig config;config.type=vulkan?MNN_FORWARD_VULKAN:MNN_FORWARD_CPU;config.numThread=4;
        MNN::BackendConfig backend;backend.precision=MNN::BackendConfig::Precision_Low;
        backend.power=MNN::BackendConfig::Power_High;config.backendConfig=&backend;
        session_=model_->createSession(config);
        if(!session_)return Status::error(ErrorCode::io_error,"MNN session creation failed");
        int backends[2]={-1,-1};
        if(!model_->getSessionInfo(session_,MNN::Interpreter::BACKENDS,backends) ||
           (vulkan?backends[0]!=int(MNN_FORWARD_VULKAN):
            backends[0]!=int(MNN_FORWARD_CPU) && backends[0]!=int(MNN_FORWARD_CPU_EXTENSION)))
            return Status::error(ErrorCode::unsupported,"MNN requested backend unavailable; actual="+std::to_string(backends[0]));
        std::fprintf(stderr,"nn_runtime=MNN version=%s backend=%s precision=low\n",MNN::getVersion(),vulkan?"vulkan":"cpu");
        const auto& ins=model_->getSessionInputAll(session_);const auto& outs=model_->getSessionOutputAll(session_);
        if(ins.size()!=2 || outs.size()!=2)return Status::error(ErrorCode::invalid_format,"Ordinary MNN model must have two inputs and outputs");
        const char* names[]={"input0_to_fp16","input1_to_fp16"};
        const char* outputNames[]={"out0","out1"};
        for(unsigned i=0;i<2;++i){
            auto in=ins.find(names[i]),out=outs.find(outputNames[i]);
            if(in==ins.end() || out==outs.end())return Status::error(ErrorCode::invalid_format,"Ordinary MNN tensor names differ");
            inputs_[i]=in->second;outputs_[i]=out->second;
            if(inputs_[i]->shape()!=std::vector<int>({1,3,96,960}) || outputs_[i]->shape()!=std::vector<int>({1,2,48,480}))
                return Status::error(ErrorCode::invalid_format,"Ordinary MNN tensor shapes differ");
            inputHost_[i]=std::make_unique<MNN::Tensor>(inputs_[i],MNN::Tensor::CAFFE);
            outputHost_[i]=std::make_unique<MNN::Tensor>(outputs_[i],MNN::Tensor::CAFFE);
        }
        return Status::success();
    }
    Result<DjiPisFlowAiCoreMlOutput> predict(const std::vector<float>& a,const std::vector<float>& b){
        const std::vector<float>* data[]={&a,&b};
        for(unsigned i=0;i<2;++i){
            if(data[i]->size()!=3*96*960)return Status::error(ErrorCode::invalid_argument,"MNN input geometry mismatch");
            for(auto x:*data[i])if(!std::isfinite(x) || x<0 || x>255)return Status::error(ErrorCode::invalid_argument,"MNN requires finite pixels in [0,255]");
            std::memcpy(inputHost_[i]->host<float>(),data[i]->data(),data[i]->size()*4);
            if(!inputs_[i]->copyFromHostTensor(inputHost_[i].get()))return Status::error(ErrorCode::io_error,"MNN input copy failed");
        }
        if(model_->runSession(session_)!=MNN::NO_ERROR)return Status::error(ErrorCode::io_error,"MNN execution failed");
        DjiPisFlowAiCoreMlOutput result;
        for(unsigned i=0;i<2;++i){
            if(!outputs_[i]->copyToHostTensor(outputHost_[i].get()))return Status::error(ErrorCode::io_error,"MNN output copy failed");
            auto& output=result.half_bits[i];output.resize(2*48*480);const float* ptr=outputHost_[i]->host<float>();
            for(std::size_t n=0;n<output.size();++n){
                if(!std::isfinite(ptr[n]) || std::abs(ptr[n])>65504.f)return Status::error(ErrorCode::invalid_format,"MNN output is nonfinite/out of half range");
                output[n]=encodeIeee754Binary16(ptr[n]);
            }
        }
        return result;
    }
};
}
