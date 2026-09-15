#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"
#include <cstdio>
using namespace pano;
using namespace pano::testing;
#define REQUIRE(x) do { if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;} }while(0)
struct Prepared : InferencePreparation {int* live; explicit Prepared(int* p):live(p){++*live;}~Prepared(){--*live;}};
struct Model : InferenceProviding {
 int live=0,prepares=0,submits=0;bool fail=false;
 bool supports(const InferenceRequest&)const override{return true;}
 bool supportsPreparation(const InferenceRequest&)const override{return true;}
 Result<std::unique_ptr<InferencePreparation>> prepare(const InferenceRequest&,std::span<const ImageSurface>)override{
  ++prepares;if(fail)return makeError(domain::runtime,ErrorCode::ioError,"injected prepare failure");
  return std::unique_ptr<InferencePreparation>(new Prepared(&live));
 }
 Result<std::vector<ResourceLease>> submit(const InferenceRequest&,std::span<const ImageSurface>,std::span<WritableLease>)override{
  return makeError(domain::runtime,ErrorCode::internalError,"preparation was bypassed");
 }
 Result<std::vector<ResourceLease>> submitPrepared(const InferenceRequest&,std::span<const ImageSurface>,std::span<WritableLease> out,std::unique_ptr<InferencePreparation> p)override{
  if(!dynamic_cast<Prepared*>(p.get()))return makeError(domain::runtime,ErrorCode::invalidArgument,"missing preparation");
  ++submits;std::vector<ResourceLease> result;for(auto& target:out){auto lease=std::move(target).publish(immediateCompletion());if(!lease)return lease.error();result.push_back(std::move(lease).value());}return result;
 }
};
struct ComputePacket : ComputePreparation {
 int* live; int id; ComputePacket(int* count,int frame):live(count),id(frame){++*live;}
 ~ComputePacket(){--*live;}
};
struct PreparedCompute : ComputeProviding {
 int* live; int serial=0,consumed=0; bool fail=false;
 std::unique_ptr<ComputePreparation> pending;
 explicit PreparedCompute(int* n):live(n){}
 bool supports(const ComputeRequest&)const override{return true;}
 Result<std::vector<ResourceLease>> submit(const ComputeRequest& r,std::span<const ImageSurface>,
     std::span<const BufferSurface>,std::span<const std::byte>,std::span<WritableLease>)override{
  if(r.kernel!="prefix")return makeError(domain::runtime,ErrorCode::internalError,"missing compute packet");
  pending=std::make_unique<ComputePacket>(live,++serial);return std::vector<ResourceLease>{};
 }
 std::unique_ptr<ComputePreparation> takeFramePreparation()override{return std::move(pending);}
 Result<std::vector<ResourceLease>> submitPrepared(const ComputeRequest& r,std::span<const ImageSurface> images,
     std::span<const BufferSurface> buffers,std::span<const std::byte> parameters,std::span<WritableLease> out,
     std::unique_ptr<ComputePreparation> packet)override{
  if(r.kernel=="prefix")return submit(r,images,buffers,parameters,out);
  auto* value=dynamic_cast<ComputePacket*>(packet.get());
  if(!value || fail)return makeError(domain::runtime,ErrorCode::invalidArgument,"bad compute packet");
  consumed=value->id;std::vector<ResourceLease> leases;
  for(auto& target:out){auto published=std::move(target).publish(immediateCompletion());if(!published)return published.error();leases.push_back(std::move(published).value());}return leases;
 }
};
struct Binding : StageBinding {
 int calls=0;
 Result<StageInputs> bind(const FrameSet&,const StageOutputs&)override{++calls;return StageInputs{};}
};
int main(){
 const BackendDeviceID device{10};const StageID stageId{1};
 auto pool=FakeResourcePool::make(domains::host,Access::deviceRead|Access::deviceWrite);
 auto services=std::make_shared<FakeDeviceServices>(pool,0U,4U);
 auto model=std::make_shared<Model>();ProviderRegistry registry;
 REQUIRE(registry.add<InferenceProviding>("model",device,model));
 PlannedStage stage;stage.stage=stageId;stage.name="model";stage.provider="model";stage.device=device;
 stage.domain=domains::host;stage.capability=capabilities::inferenceProviding;
 stage.output.width=8;stage.output.height=4;stage.output.sample=SampleType::unorm8;stage.output.channels=ChannelOrder::rgba;stage.output.bitsPerSample=8;stage.output.hasAlpha=true;
 InferenceRequest request;request.model="test";request.input=stage.output;request.output=stage.output;request.inputCount=0;stage.inferenceProbe=request;
 ExecutionPlan plan{{stage},{},0};StageExecutor consumer{plan,registry,device,services};auto binding=std::make_shared<Binding>();REQUIRE(consumer.bindStage(stageId,binding));auto producer=consumer.withRegistry(registry);
 FrameSet first{FrameID{ClipID{1},Epoch{1},0},{}};FrameSet second{FrameID{ClipID{1},Epoch{1},1},{}};
 REQUIRE(!producer->prepareUntil(first,1));
 auto one=producer->prepareUntil(first,0);REQUIRE(one&&model->live==1&&model->submits==0);
 auto two=producer->prepareUntil(second,0);REQUIRE(two&&model->live==2);
 auto result=consumer.resume(first,std::move(one).value());REQUIRE(result&&model->live==1&&model->submits==1&&binding->calls==2);
 REQUIRE(consumer.dispatchCount()==1);result.value().clear();
 two.value().reset();REQUIRE(model->live==0);
 auto wrong=producer->prepareUntil(first,0);REQUIRE(wrong);REQUIRE(!consumer.resume(second,std::move(wrong).value()));REQUIRE(model->live==0&&model->submits==1);
 model->fail=true;REQUIRE(!producer->prepareUntil(first,0));REQUIRE(model->live==0);
 const std::string names[]={"model"};REQUIRE(!registry.isolate(names));
 int created=0;ProviderRegistry isolatedRegistry;
 REQUIRE(isolatedRegistry.addPerSession<InferenceProviding>("independent",device,[&](){++created;return std::make_shared<Model>();}));
 const std::string duplicates[]={"independent","independent"};auto isolated=isolatedRegistry.isolate(duplicates);
 REQUIRE(isolated&&created==2);
 REQUIRE(isolated.value().acquireNamed<InferenceProviding>("independent").value()!=isolatedRegistry.acquireNamed<InferenceProviding>("independent").value());
 // Frame-owned compute packets cross distinct producer/consumer registries.
 int computeLive=0;
 auto pc=std::make_shared<PreparedCompute>(&computeLive),cc=std::make_shared<PreparedCompute>(&computeLive);
 auto preparedModel=std::make_shared<Model>();ProviderRegistry producerRegistry,consumerRegistry;
 REQUIRE(producerRegistry.add<ComputeProviding>("compute",device,pc));
 REQUIRE(consumerRegistry.add<ComputeProviding>("compute",device,cc));
 REQUIRE(producerRegistry.add<InferenceProviding>("model",device,preparedModel));
 REQUIRE(consumerRegistry.add<InferenceProviding>("model",device,preparedModel));
 PlannedStage prefix=stage;prefix.stage=StageID{2};prefix.name="prefix";prefix.provider="compute";
 prefix.capability=capabilities::computeProviding;prefix.inferenceProbe.reset();prefix.outputCount=0;
 ComputeRequest compute;compute.kernel="prefix";compute.imageInputCount=0;compute.outputCount=0;compute.output=stage.output;prefix.computeProbe=compute;
 PlannedStage suffix=prefix;suffix.stage=StageID{3};suffix.name="suffix";suffix.computeProbe->kernel="suffix";suffix.outputCount=1;suffix.computeProbe->outputCount=1;
 ExecutionPlan preparedPlan{{prefix,stage,suffix},{},0};
 StageExecutor preparedConsumer{preparedPlan,consumerRegistry,device,services};
 for(auto id:{StageID{2},stageId,StageID{3}})REQUIRE(preparedConsumer.bindStage(id,std::make_shared<Binding>()));
 auto preparedProducer=preparedConsumer.withRegistry(producerRegistry);
 auto packet1=preparedProducer->prepareUntil(first,1),packet2=preparedProducer->prepareUntil(second,1);
 REQUIRE(packet1&&packet2&&computeLive==2&&!pc->pending);
 {auto consumed=preparedConsumer.resume(first,std::move(packet1).value());REQUIRE(consumed&&cc->consumed==1&&computeLive==1);}
 packet2.value().reset();REQUIRE(computeLive==0&&preparedModel->live==0);
 auto rejected=preparedProducer->prepareUntil(first,1);REQUIRE(rejected&&computeLive==1);
 REQUIRE(!preparedConsumer.resume(second,std::move(rejected).value()));REQUIRE(computeLive==0);
 auto failure=preparedProducer->prepareUntil(first,1);REQUIRE(failure);cc->fail=true;
 REQUIRE(!preparedConsumer.resume(first,std::move(failure).value()));REQUIRE(computeLive==0&&preparedModel->live==0);
 preparedModel->fail=true;REQUIRE(!preparedProducer->prepareUntil(first,1));REQUIRE(computeLive==0&&!pc->pending);
 StageOutputs a,b;int key=0;auto value=std::make_shared<int>(7);std::weak_ptr<int> weak=value;a.attach(&key,value);value.reset();REQUIRE(!weak.expired()&&!b.attachment(&key));a=StageOutputs{};REQUIRE(weak.expired());
 return 0;
}
