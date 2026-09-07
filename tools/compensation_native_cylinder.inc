// Research only: original dictionary getter with original-analysis buffers.
#include <map>
namespace {
panostitchkit::DjiPisFlowAiSepCpstPayload nativeCylinderCpst(id<MTLDevice> device,const panostitchkit::DjiCompensationSmoothedColumns& columns,const std::array<std::vector<float>,2>& caps,float extent,unsigned h){
 using namespace panostitchkit;
 alignas(16) unsigned char context[0x200]{},host[0x300]{};
 using Map=std::map<std::string,void*>;auto& ordinary=*new(host+0x250) Map;auto& edge=*new(host+0x268) Map;
 struct Cleanup {Map& a;Map& b;~Cleanup(){a.~Map();b.~Map();}} cleanup{ordinary,edge};
 auto bind=[&](auto& map,const char* key,const std::vector<float>& values){auto buffer=[[device newBufferWithBytes:values.data() length:values.size()*4 options:MTLResourceStorageModeShared]autorelease];require(buffer,"Getter buffer allocation failed");map[key]=(void*)buffer;};
 const char* keys[]={"y00","cr00","cb00","y01","cr01","cb01"};for(unsigned c=0;c<6;++c)bind(ordinary,keys[c],columns.gains[c]);bind(ordinary,"alpha00",caps[0]);bind(ordinary,"alpha01",caps[1]);bind(ordinary,"mean_gray00",columns.gray[0]);bind(ordinary,"mean_gray01",columns.gray[1]);bind(edge,"edge_y_00",columns.gains[0]);
 void* context_ptr=context;std::memcpy(host+8,&context_ptr,8);std::memcpy(context+0x40,&h,4);std::memcpy(host+0x148,&extent,4);
 static_assert(sizeof(ordinary)==24,"Native map layout changed");
 NSDictionary* dictionary=reinterpret_cast<id(*)(void*,void*)>(base+0x58794)(host,nullptr);
 require(dictionary&&[dictionary[@"edge_ext_alpha_h"] intValue]==0&&!dictionary[@"edge_y_00"],"Original AI getter exposed edge keys");
 DjiPisFlowAiSepCpstPayload out;out.factor_width=columns.gains[0].size();out.ext_alpha_h=[dictionary[@"ext_alpha_h"] intValue];out.edge_ext_alpha_h=[dictionary[@"edge_ext_alpha_h"] intValue];
 auto read=[&](const char* key,std::vector<float>& values,unsigned count){id<MTLBuffer> buffer=dictionary[[NSString stringWithUTF8String:key]];require(buffer&&buffer.length==count*4,"Original getter length differs");values.resize(count);std::memcpy(values.data(),buffer.contents,count*4);};
 std::vector<float>* gains[]={&out.y00,&out.cr00,&out.cb00,&out.y01,&out.cr01,&out.cb01};for(unsigned c=0;c<6;++c)read(keys[c],*gains[c],out.factor_width);read("alpha00",out.alpha00,out.ext_alpha_h);read("alpha01",out.alpha01,out.ext_alpha_h);read("mean_gray00",out.mean_gray00,out.factor_width);read("mean_gray01",out.mean_gray01,out.factor_width);out.valid=true;require(out.validate().ok(),"Invalid native Cylinder payload");return out;
}
}
