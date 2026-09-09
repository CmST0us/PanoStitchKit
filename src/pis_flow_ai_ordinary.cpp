#include "internal/ordinary_model.hpp"
#include "internal/ordinary_graph.hpp"
#include "internal/nn_fixed16.hpp"
#include "internal/nn_sha256.hpp"
#include "panostitchkit/dji_model_resource.hpp"
#include <filesystem>
#include <fstream>
#include <cmath>
namespace panostitchkit::internal {
namespace {
Result<std::vector<std::uint8_t>> readModel(const std::filesystem::path& path,const char* expected) {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    if(!input)return Status::error(ErrorCode::io_error,"Cannot read ordinary model resource: "+path.string());
    const auto length=input.tellg();
    if(length<=0 || length>64*1024*1024)return Status::error(ErrorCode::invalid_format,"Invalid model resource size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));input.seekg(0);
    if(!input.read(reinterpret_cast<char*>(bytes.data()),length))return Status::error(ErrorCode::io_error,"Incomplete model resource");
    Sha256 hash;hash.update(bytes.data(),bytes.size());const auto digest=hash.finish();
    std::string actual;const char* hex="0123456789abcdef";
    for(auto b:digest){actual+=hex[b>>4];actual+=hex[b&15];}
    if(actual!=expected)return Status::error(ErrorCode::invalid_format,"Unknown ordinary model fingerprint: "+path.string());
    return decodeDjiDInferModelResource(bytes.data(),bytes.size());
}
std::vector<float> expand(const std::vector<std::uint16_t>& bits) {
    std::vector<float> output;output.reserve(bits.size());
    for(auto b:bits){const int e=(b>>10)&31;
        const float v=e?std::ldexp(float(1024+(b&1023)),e-25):std::ldexp(float(b&1023),-24);
        output.push_back(b&0x8000?-v:v);
    }
    return output;
}
}
Status OrdinaryModel::initialize(const std::string& directory) {
    reset();
    if(directory.empty())return Status::error(ErrorCode::invalid_argument,"Model directory required");
    auto graph=readModel(std::filesystem::path(directory)/"model.mil.eng.enc","c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c");
    if(!graph)return graph.status();
    auto weight=readModel(std::filesystem::path(directory)/"weights/weight.bin.eng.enc","d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652");
    if(!weight)return weight.status();
    std::vector<std::vector<std::uint16_t>> values(ordinaryTensorCount);
    for(const auto& c:ordinaryConstants){
        auto& dest=values[c.id];dest.resize(c.count);
        if(c.offset){
            if(c.offset>weight.value().size() || c.count>(weight.value().size()-c.offset)/2)
                return Status::error(ErrorCode::invalid_format,"Weight descriptor out of bounds");
            for(std::size_t i=0;i<c.count;++i)dest[i]=std::uint16_t(weight.value()[c.offset+2*i])|std::uint16_t(weight.value()[c.offset+2*i+1])<<8;
        }else {if(c.count>2)return Status::error(ErrorCode::invalid_format,"Literal descriptor out of bounds");
            std::copy(c.literal,c.literal+c.count,dest.begin());}
    }
    constants_=std::move(values);return Status::success();
}
Result<DjiPisFlowAiCoreMlOutput> OrdinaryModel::predict(const std::vector<float>& first,const std::vector<float>& second) const {
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Ordinary model is not initialized");
    for(const auto* v:{&first,&second})if(v->size()!=3*96*960 || std::any_of(v->begin(),v->end(),[](float x){return !std::isfinite(x)||x<0||x>255;}))
        return Status::error(ErrorCode::invalid_argument,"Expected finite NCHW pixels in [0,255]");
    std::vector<std::vector<std::uint16_t>> tensors(ordinaryTensorCount);
    std::vector<unsigned> uses(ordinaryTensorCount);
    for(const auto& n:ordinaryNodes)for(auto id:{n.a,n.b,n.c})if(id>=0)++uses[id];
    for(auto id:ordinaryOutputs)++uses[id];
    auto get=[&](int id)->const std::vector<std::uint16_t>& {return constants_[id].empty()?tensors[id]:constants_[id];};
    for(const auto& n:ordinaryNodes){
        Result<std::vector<std::uint16_t>> result=Status::error(ErrorCode::unsupported,"Unknown graph operation");
        if(n.op==Op::conv)result=ordinaryConvFixed16(get(n.a),get(n.b),get(n.c),n.geometry);
        else if(n.op==Op::upsample_bilinear)result=ordinaryUpsampleFixed16(get(n.a),n.geometry.width,n.geometry.height,n.geometry.channels);
        else {
            const auto x=n.a==0?first:n.a==1?second:expand(get(n.a));
            const auto y=n.b>=0?expand(get(n.b)):std::vector<float>{};
            OrdinaryElementwise op=OrdinaryElementwise::cast;
            switch(n.op){
                case Op::add:op=OrdinaryElementwise::add;break;
                case Op::sub:op=OrdinaryElementwise::subtract;break;
                case Op::mul:op=OrdinaryElementwise::multiply;break;
                case Op::relu:op=OrdinaryElementwise::relu;break;
                case Op::concat:op=OrdinaryElementwise::concatenate;break;
                default:break;
            }
            result=ordinaryElementwiseHalf(x,y,op);
        }
        if(!result)return Status::error(result.status().code,"Ordinary node "+std::to_string(n.id)+": "+result.status().message);
        if(result.value().size()!=n.count)return Status::error(ErrorCode::invalid_format,"Ordinary output shape differs");
        tensors[n.id]=std::move(result.value());
        for(auto id:{n.a,n.b,n.c})if(id>=0 && --uses[id]==0)std::vector<std::uint16_t>().swap(tensors[id]);
    }
    DjiPisFlowAiCoreMlOutput output;
    for(int eye=0;eye<2;++eye)output.half_bits[eye]=std::move(tensors[ordinaryOutputs[eye]]);
    return output;
}
}
