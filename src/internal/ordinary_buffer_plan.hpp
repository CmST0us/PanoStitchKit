#pragma once
#include "ordinary_graph.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace panostitchkit::internal {
struct OrdinaryBufferPlan {
    std::vector<int> tensor_slots;
    std::vector<std::size_t> slot_bytes;
    std::size_t upsample_bytes=0;
};
// Plan the locked batch-one graph. Outputs stay live until both are read back.
// A destination cannot alias an input to its own dispatch, even at last use.
inline OrdinaryBufferPlan ordinaryBufferPlan() {
    OrdinaryBufferPlan plan;
    plan.tensor_slots.assign(ordinaryTensorCount,-1);
    std::vector<bool> constants(ordinaryTensorCount),available;
    std::vector<unsigned> uses(ordinaryTensorCount);
    for(auto c:ordinaryConstants)constants[c.id]=true;
    for(auto n:ordinaryNodes)for(int id:{n.a,n.b,n.c})if(id>=0)++uses[id];
    for(int id:ordinaryOutputs)++uses[id];
    auto allocate=[&](int id,std::size_t bytes){
        std::size_t selected=plan.slot_bytes.size();
        for(std::size_t i=0;i<available.size();++i)
            if(available[i] && plan.slot_bytes[i]>=bytes &&
               (selected==plan.slot_bytes.size() || plan.slot_bytes[i]<plan.slot_bytes[selected]))selected=i;
        if(selected==plan.slot_bytes.size()){plan.slot_bytes.push_back(bytes);available.push_back(false);}
        else available[selected]=false;
        plan.tensor_slots[id]=int(selected);
    };
    allocate(0,3*96*960*sizeof(float));allocate(1,3*96*960*sizeof(float));
    for(auto n:ordinaryNodes){
        for(int id:{n.a,n.b,n.c})if(id>=0 && !constants[id] && plan.tensor_slots[id]<0)
            throw std::logic_error("Ordinary graph reads an unallocated tensor");
        allocate(n.id,((n.count+1)/2)*4);
        if(n.op==Op::upsample_bilinear)
            plan.upsample_bytes=std::max(plan.upsample_bytes,((n.count/2+1)/2)*4);
        for(int id:{n.a,n.b,n.c})if(id>=0 && --uses[id]==0 && !constants[id])
            available[plan.tensor_slots[id]]=true;
    }
    return plan;
}
}
