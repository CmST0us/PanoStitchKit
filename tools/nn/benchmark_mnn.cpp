// Standalone runtime benchmark: generated inputs, no reference tensors.
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv)try{
    if(argc<2)throw std::runtime_error("benchmark_mnn model.mnn [threads=4] [iterations=20]");
    auto model=std::unique_ptr<MNN::Interpreter>(MNN::Interpreter::createFromFile(argv[1]));
    if(!model)throw std::runtime_error("Cannot load model");
    MNN::ScheduleConfig config;config.numThread=argc>2?std::stoi(argv[2]):4;
    const int count=argc>3?std::stoi(argv[3]):20;
    if(config.numThread<1 || config.numThread>8 || count<1 || count>1000)throw std::runtime_error("Invalid benchmark limits");
    MNN::BackendConfig backend;backend.precision=MNN::BackendConfig::Precision_Low;
    backend.power=MNN::BackendConfig::Power_High;config.backendConfig=&backend;
    auto session=model->createSession(config);if(!session)throw std::runtime_error("Cannot create session");
    for(const auto& input:model->getSessionInputAll(session)){
        MNN::Tensor host(input.second,MNN::Tensor::CAFFE);
        for(int i=0;i<host.elementSize();++i)host.host<float>()[i]=float((i*17)%256);
        if(!input.second->copyFromHostTensor(&host))throw std::runtime_error("Input transfer failed");
    }
    for(int i=0;i<3;++i)if(model->runSession(session)!=MNN::NO_ERROR)throw std::runtime_error("Warmup failed");
    auto started=Clock::now();
    for(int i=0;i<count;++i)if(model->runSession(session)!=MNN::NO_ERROR)throw std::runtime_error("Inference failed");
    std::cout<<"threads="<<config.numThread<<" iterations="<<count<<" mean_ms="
             <<std::chrono::duration<double,std::milli>(Clock::now()-started).count()/count<<'\n';
    std::map<std::string,double> times;
    Clock::time_point tick;
    auto before=[&](const std::vector<MNN::Tensor*>&,const MNN::OperatorInfo*){tick=Clock::now();return true;};
    auto after=[&](const std::vector<MNN::Tensor*>&,const MNN::OperatorInfo* op){
        times[op->type()]+=std::chrono::duration<double,std::milli>(Clock::now()-tick).count();return true;
    };
    for(int i=0;i<3;++i)if(model->runSessionWithCallBackInfo(session,before,after,true)!=MNN::NO_ERROR)
        throw std::runtime_error("Profile failed");
    for(const auto& item:times)std::cout<<"op="<<item.first<<" ms="<<item.second/3<<'\n';
    for(const auto& output:model->getSessionOutputAll(session)){
        MNN::Tensor host(output.second,MNN::Tensor::CAFFE);
        if(!output.second->copyToHostTensor(&host))throw std::runtime_error("Output transfer failed");
        for(int i=0;i<host.elementSize();++i)if(!std::isfinite(host.host<float>()[i]))throw std::runtime_error("Nonfinite output");
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
