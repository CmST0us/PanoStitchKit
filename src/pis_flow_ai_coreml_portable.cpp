#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "internal/ordinary_model.hpp"
#if defined(PANOSTITCHKIT_HAS_RKNN)
#include "internal/ordinary_rknn.hpp"
#endif
#if defined(PANOSTITCHKIT_HAS_MNN)
#include "internal/ordinary_mnn.hpp"
#endif
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
#include "internal/ordinary_gles_graph.hpp"
#include "internal/serial_worker.hpp"
#endif
namespace panostitchkit {
struct DjiPisFlowAiCoreMlModel::Impl {
    internal::OrdinaryModel model;
#if defined(PANOSTITCHKIT_HAS_RKNN)
    std::unique_ptr<internal::OrdinaryRknnModel> rknn;
#endif
#if defined(PANOSTITCHKIT_HAS_MNN)
    std::unique_ptr<internal::OrdinaryMnnModel> mnn;
#endif
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
    std::unique_ptr<internal::OrdinaryGlesGraph> gles;
    // Declared after gles so its finalizer releases gles before that member dies.
    std::unique_ptr<internal::SerialWorker> worker;
#endif
};
DjiPisFlowAiCoreMlModel::DjiPisFlowAiCoreMlModel() = default;
DjiPisFlowAiCoreMlModel::~DjiPisFlowAiCoreMlModel() = default;
void DjiPisFlowAiCoreMlModel::reset() noexcept {impl_.reset();}
bool DjiPisFlowAiCoreMlModel::ready() const noexcept {
    if(!impl_)return false;
#if defined(PANOSTITCHKIT_HAS_RKNN)
    if(impl_->rknn)return true;
#endif
#if defined(PANOSTITCHKIT_HAS_MNN)
    if(impl_->mnn)return true;
#endif
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
    if(impl_->gles)return impl_->gles->ready();
#endif
    return impl_->model.ready();
}
Status DjiPisFlowAiCoreMlModel::initializeOpenGlEs(const std::string& directory,bool native_float) {
    reset();
    if(directory.empty())return Status::error(ErrorCode::invalid_argument,"Model directory required");
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
    try {
        auto next=std::make_unique<Impl>();auto* state=next.get();
        next->worker=std::make_unique<internal::SerialWorker>([state]{state->gles.reset();});
        auto status=next->worker->submit([state,&directory,native_float]{
            // Only the separate diagnostic executable defines this macro.
#if defined(PANOSTITCHKIT_DIAGNOSTIC_NN_BINARY32)
            auto result=internal::OrdinaryGlesGraph::create(directory,true);
#else
            auto result=internal::OrdinaryGlesGraph::create(directory,false,native_float);
#endif
            if(!result)return result.status();
            state->gles=std::move(result.value());return Status::success();
        }).get();
        if(!status)return status;
        impl_=std::move(next);return Status::success();
    }catch(const std::exception& error){return Status::error(ErrorCode::io_error,error.what());}
#else
    return Status::error(ErrorCode::unsupported,"This build does not include GLES ordinary inference");
#endif
}
Status DjiPisFlowAiCoreMlModel::initializeMnn(const std::string& file,bool vulkan){
    reset();
#if defined(PANOSTITCHKIT_HAS_MNN)
    auto next=std::make_unique<Impl>();next->mnn=std::make_unique<internal::OrdinaryMnnModel>();
    auto status=next->mnn->initialize(file,vulkan);if(!status)return status;
    impl_=std::move(next);return Status::success();
#else
    (void)file;return Status::error(ErrorCode::unsupported,"MNN was not available at build time");
#endif
}
Status DjiPisFlowAiCoreMlModel::initializeRknn(const std::string& file){
    reset();
#if defined(PANOSTITCHKIT_HAS_RKNN)
    auto next=std::make_unique<Impl>();next->rknn=std::make_unique<internal::OrdinaryRknnModel>();
    auto status=next->rknn->initialize(file);if(!status)return status;
    impl_=std::move(next);return Status::success();
#else
    (void)file;return Status::error(ErrorCode::unsupported,"RKNN was not available at build time");
#endif
}
Status DjiPisFlowAiCoreMlModel::initializeRknnInt8(const std::string& file){
    reset();
#if defined(PANOSTITCHKIT_HAS_RKNN)
    auto next=std::make_unique<Impl>();next->rknn=std::make_unique<internal::OrdinaryRknnModel>();
    auto status=next->rknn->initialize(file,true);if(!status)return status;
    impl_=std::move(next);return Status::success();
#else
    (void)file;return Status::error(ErrorCode::unsupported,"RKNN was not available at build time");
#endif
}
Result<DjiAiModelDmaInput> DjiPisFlowAiCoreMlModel::acquireDmaInput() {
#if defined(PANOSTITCHKIT_HAS_RKNN)
    if(impl_ && impl_->rknn)return impl_->rknn->acquireDmaInput();
#endif
    return Status::error(ErrorCode::unsupported,"Native DMA input requires an initialized RKNN FP16 model");
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictDmaInput(const DjiAiModelDmaInput& input) {
#if defined(PANOSTITCHKIT_HAS_RKNN)
    if(impl_ && impl_->rknn)return impl_->rknn->predictDmaInput(input);
#endif
    return Status::error(ErrorCode::unsupported,"Native DMA input requires an initialized RKNN FP16 model");
}
Status DjiPisFlowAiCoreMlModel::initialize(const std::string& directory,DjiCoreMlComputeUnits units) {
    reset();
    const int policy=static_cast<int>(units);
    if(directory.empty() || policy<0 || policy>3)
        return Status::error(ErrorCode::invalid_argument,"Model directory and valid compute policy required");
    if(units!=DjiCoreMlComputeUnits::all)
        return Status::error(ErrorCode::unsupported,"Portable ordinary NN implements the locked all-policy arithmetic only");
    auto next=std::make_unique<Impl>();
    auto status=next->model.initialize(directory);if(!status)return status;
    impl_=std::move(next);return Status::success();
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predict(const std::vector<float>& first,const std::vector<float>& second) {
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Ordinary model is not initialized");
#if defined(PANOSTITCHKIT_HAS_RKNN)
    if(impl_->rknn)return impl_->rknn->predict(first,second);
#endif
#if defined(PANOSTITCHKIT_HAS_MNN)
    if(impl_->mnn)return impl_->mnn->predict(first,second);
#endif
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
    if(impl_->gles){
        try {return impl_->worker->submit([this,&first,&second]{return impl_->gles->predict(first,second);}).get();}
        catch(const std::exception& error){return Status::error(ErrorCode::io_error,error.what());}
    }
#endif
    return impl_->model.predict(first,second);
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictValidated(const std::vector<float>& first,const std::vector<float>& second) {
    return predict(first,second);
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictImages(ConstImageView first,ConstImageView second) {
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Core ML model is not initialized");
#if defined(PANOSTITCHKIT_HAS_RKNN)
    if(impl_->rknn)return impl_->rknn->predictImages(first,second);
#endif
    if(first.format!=second.format)return Status::error(ErrorCode::invalid_argument,"Model images must have matching formats");
    auto a=packDjiAiCoreMlInput(first);if(!a)return a.status();
    auto b=packDjiAiCoreMlInput(second);if(!b)return b.status();
    return predictValidated(a.value(),b.value());
}
}
