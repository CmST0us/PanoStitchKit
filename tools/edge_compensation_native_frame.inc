@interface CompensationCurveBuffer : NSObject
@property(nonatomic,assign) void* storage;
- (void*)contents;
@end
@implementation CompensationCurveBuffer
- (void*)contents {return self.storage;}
@end

namespace {
std::uintptr_t base;
panostitchkit::DjiEdgeCompensationFrame nativeFrame(edge_compensation_frame_fixture::Input input,const panostitchkit::DjiEdgeCompensationFrameState& state){
 using namespace panostitchkit;DjiEdgeCompensationFrame out;auto& options=input.options;auto& in=input.frame;const unsigned width=in.columns[0].size(),render=options.render_width;
 alignas(16) std::array<unsigned char,0x9500> host{};
 auto put=[&](unsigned off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};
 auto bindVector=[&](unsigned off,auto& v){auto begin=v.data(),end=begin+v.size();put(off,begin);put(off+8,end);put(off+16,end);};
 auto invoke=[&](unsigned va){reinterpret_cast<void(*)(void*)>(base+va)(host.data());};
 std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](unsigned off,auto& v){auto* b=[CompensationCurveBuffer new];b.storage=v.data();buffers.push_back(b);put(off,b);};
 auto gains=state.gains;auto history=state.history;history.similarity.resize(64);for(auto& v:history.y_gains)v.resize(64);for(auto& v:history.histogram)v.resize(1024);
 out.searched.curves=in.curves;out.searched.boundary.ends.resize(64);out.searched.boundary.centers=state.centers;out.searched.areas.mismatch.resize(64);
 for(unsigned off:{0x1a0,0x1e0,0x1f8,0x210,0x228})new(host.data()+off)std::vector<std::int32_t>();
 auto iv=[&](unsigned off)->std::vector<std::int32_t>&{return *reinterpret_cast<std::vector<std::int32_t>*>(host.data()+off);};
 put(0x10c,64);put(0x110,int(width));put(0x114,int(options.height));put(0x124,int(options.block_width));put(0x11c,int(render));put(0,options.extent);put(0xb8,options.curve_alpha);put(0x100,options.masked_threshold);put(0xfc,state.first_frame);
 put(0xf8,options.solver.interior_threshold);put(0x108,options.solver.difference_threshold);put(0xa2,options.solver.disable_brightness_boost);put(0xac,options.temporal_strength);put(0xa4,.8f);put(0xa8,.35f);
 float span=float(render)*.013020833022892475f;put(0xb0,std::exp(-2.5902671813964844f/std::fmax(span,20.f)));put(0xb4,std::exp(-2.995732307434082f/std::fmax(span,25.f)));
 bindVector(0x170,out.searched.boundary.ends);bindVector(0x188,out.searched.boundary.centers);bindVector(0x240,out.searched.areas.mismatch);bindVector(0xd8,history.similarity);
 for(unsigned c=0;c<6;++c)bindVector(0x2b8+c*0x30,gains[c]);for(unsigned eye=0;eye<2;++eye){bindVector(0x2d0+eye*0x30,history.y_gains[eye]);std::memcpy(host.data()+0x23d8+eye*0x1000,history.histogram[eye].data(),4096);bind(0x278+eye*8,in.histogram[eye]);bind(0x93d8+eye*8,in.light_infos[eye]);}
 for(unsigned c=0;c<4;++c)bind(0x258+c*8,out.searched.curves[c]);for(unsigned c=0;c<3;++c)bind(0x1c8+c*8,in.columns[c]);
 out.gray.similarity.resize(64);out.gray.peak_mass.resize(64);out.gray.spread.resize(64);bindVector(0xc0,out.gray.similarity);bindVector(0x2a0,out.gray.peak_mass);bindVector(0x288,out.gray.spread);
 for(unsigned c=0;c<4;++c){out.postprocessed.columns.filtered[c].resize(render*3);bind(0x48+c*8,out.postprocessed.columns.filtered[c]);}for(unsigned c=0;c<6;++c){out.postprocessed.columns.gains[c].resize(render);bind(0x18+c*8,out.postprocessed.columns.gains[c]);}
 invoke(0xc9594);out.searched.peaks=iv(0x1a0);out.searched.areas.overlap_valid=iv(0x1e0);out.searched.areas.classes=iv(0x1f8);out.searched.areas.previous_classes=iv(0x210);out.searched.boundary.groups=iv(0x228);
 invoke(0xc9af8);for(unsigned eye=0;eye<2;++eye){out.gray.histogram[eye].resize(1024);std::memcpy(out.gray.histogram[eye].data(),host.data()+0x3d8+eye*0x1000,4096);}
 invoke(0xc9f08);out.solved.blocks={gains,out.searched.boundary.ends,iv(0x1e0),iv(0x1f8)};
 for(unsigned eye=0;eye<2;++eye){for(unsigned c=0;c<3;++c){out.solved.regions.means[c*2+eye].resize(512);std::memcpy(out.solved.regions.means[c*2+eye].data(),host.data()+0x43d8+eye*0x2800+c*0x800,2048);}out.solved.regions.valid[eye].resize(512);std::memcpy(out.solved.regions.valid[eye].data(),host.data()+0x5bd8+eye*0x2800,2048);}
 // Preserve the real vector object and supply an explicit safe predecessor for
 // the native temporal routine's overlap[-1] access.
 std::array<unsigned char,24> overlapObject;std::memcpy(overlapObject.data(),host.data()+0x1e0,24);std::vector<int> padded{options.preceding_overlap};padded.insert(padded.end(),iv(0x1e0).begin(),iv(0x1e0).end());put(0x1e0,padded.data()+1);put(0x1e8,padded.data()+padded.size());put(0x1f0,padded.data()+padded.size());
 invoke(0xcc5c0);out.postprocessed.blocks=out.solved.blocks;out.postprocessed.blocks.gains=gains;history.classes=iv(0x210);out.postprocessed.history=history;
 auto grayBeforeRefresh=out.gray;
 invoke(0xc8958);for(unsigned eye=0;eye<2;++eye)std::memcpy(history.histogram[eye].data(),host.data()+0x23d8+eye*0x1000,4096);history.classes=iv(0x210);
 out.next={out.searched.boundary.centers,gains,history,false};out.gray=std::move(grayBeforeRefresh);
 for(const auto& v:in.histogram)for(auto n:v)require(n==0,"Native histogram not reset");for(const auto& v:in.columns)for(auto n:v)require(n==0,"Native columns not reset");for(auto n:iv(0x1f8))require(n==1,"Native classes not reset");for(unsigned i=1;i<padded.size();++i)require(padded[i]==0,"Native overlap not reset");
 std::memcpy(host.data()+0x1e0,overlapObject.data(),24);for(unsigned off:{0x1a0,0x1e0,0x1f8,0x210,0x228})iv(off).~vector();for(auto* b:buffers)[b release];return out;
}
}
