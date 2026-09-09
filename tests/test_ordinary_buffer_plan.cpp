#include "../src/internal/ordinary_buffer_plan.hpp"
#include <iostream>
int main()try{
 using namespace panostitchkit::internal;
 const auto p=ordinaryBufferPlan();
 const int end=std::size(ordinaryNodes);
 std::vector<int> first(ordinaryTensorCount,-2),last(ordinaryTensorCount,-2);
 std::vector<std::size_t> bytes(ordinaryTensorCount);
 first[0]=first[1]=-1;bytes[0]=bytes[1]=3*96*960*4;
 for(int step=0;step<end;++step){auto n=ordinaryNodes[step];first[n.id]=step;bytes[n.id]=((n.count+1)/2)*4;
  for(int id:{n.a,n.b,n.c})if(id>=0)last[id]=step;
  if(n.op==Op::upsample_bilinear && p.upsample_bytes<((n.count/2+1)/2)*4)throw std::runtime_error("Scratch buffer too small");
 }
 for(int id:ordinaryOutputs)last[id]=end;
 std::size_t pairs=0;
 for(std::size_t i=0;i<ordinaryTensorCount;++i){
  if(first[i]==-2){if(p.tensor_slots[i]!=-1)throw std::runtime_error("Constant assigned intermediate storage");continue;}
  int slot=p.tensor_slots[i];if(slot<0 || std::size_t(slot)>=p.slot_bytes.size() || p.slot_bytes[slot]<bytes[i])throw std::runtime_error("Invalid allocation capacity");
  for(std::size_t j=0;j<i;++j)if(first[j]!=-2 && slot==p.tensor_slots[j]){
   ++pairs;if(std::max(first[i],first[j])<=std::min(last[i],last[j]))throw std::runtime_error("Overlapping live tensors alias");
  }
 }
 if(!pairs)throw std::runtime_error("No storage reuse exercised");
 std::size_t total=p.upsample_bytes;for(auto bytes:p.slot_bytes)total+=bytes;
 std::cout<<"slots="<<p.slot_bytes.size()<<" scratch_bytes="<<p.upsample_bytes<<" total_bytes="<<total<<" reused_pairs="<<pairs<<'\n';
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
