// Pinned research-only constructor probes, including original destruction.
namespace {
panostitchkit::DjiCompensationInitialization nativeOrdinaryInitialize(std::uintptr_t base,id<MTLDevice> device,id<MTLLibrary> metal,id<MTLCommandQueue> queue,unsigned width,unsigned height,unsigned extent_height,unsigned char fill,std::array<std::vector<float>,2>* alpha_out=nullptr,std::array<std::vector<float>,2>* caps_out=nullptr){
 alignas(16) std::array<unsigned char,0x200> context{};auto put=[&](unsigned o,auto v){std::memcpy(context.data()+o,&v,sizeof(v));};put(0,device);put(8,metal);put(0x10,2ULL);put(0x18,MTLPixelFormatRGBA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x6800> host;host.fill(fill);void* shared[]={context.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0x2c644)(host.data(),shared,width,height,extent_height);
 auto f=[&](unsigned o){float v;std::memcpy(&v,host.data()+o,4);return v;};auto i=[&](unsigned o){int v;std::memcpy(&v,host.data()+o,4);return v;};
 auto fv=[&](unsigned o){return *reinterpret_cast<std::vector<float>*>(host.data()+o);};auto iv=[&](unsigned o){return *reinterpret_cast<std::vector<int>*>(host.data()+o);};
 panostitchkit::DjiCompensationInitialization out;out.dsp_width=i(0x1cc);out.dsp_height=i(0x1d0);
 out.options={std::size_t(i(0x1e0)),std::size_t(i(0x1d8)),f(0xb4),f(0xb0),f(0x188),f(4),host[8]!=0};
 auto& s=out.state;s.centers=iv(0x360);s.first_frame=host[0x1c0]!=0;s.history.gains.classes=iv(0x3e8);s.history.similarity=fv(0x1a8);
 for(unsigned c=0;c<6;++c)s.history.gains.values[c]=fv(0x298+c*24);
 for(unsigned eye=0;eye<2;++eye){s.current_means[eye]=fv(0x498+eye*24);s.history.means[eye]=fv(0x4c8+eye*24);s.history.normalized_histogram[eye].resize(64*24);std::memcpy(s.history.normalized_histogram[eye].data(),host.data()+0x35d0+eye*0x1800,64*24*4);}
 if(alpha_out)for(unsigned eye=0;eye<2;++eye){id<MTLBuffer> buffer;std::memcpy(&buffer,host.data()+0x66c8+eye*8,8);require(buffer&&buffer.length==(extent_height?extent_height:height)*4,"Native vertical buffer length changed");(*alpha_out)[eye].resize(buffer.length/4);std::memcpy((*alpha_out)[eye].data(),buffer.contents,buffer.length);}
 if(caps_out)for(unsigned eye=0;eye<2;++eye){id<MTLBuffer> buffer;std::memcpy(&buffer,host.data()+(eye?0x6708:0x66e8),8);require(buffer&&buffer.length%4==0,"Native cap buffer invalid");(*caps_out)[eye].resize(buffer.length/4);std::memcpy((*caps_out)[eye].data(),buffer.contents,buffer.length);}
 require(context[0x190],"Native allocation failed");require(iv(0x348).back()==int(width),"Initial last block end changed");
 reinterpret_cast<void(*)(void*)>(base+0x5e49c)(host.data());id command;std::memcpy(&command,context.data()+0x30,8);[command release];return out;
}
panostitchkit::DjiEdgeCompensationInitialization nativeEdgeInitialize(id<MTLDevice> device,id<MTLLibrary> metal,id<MTLCommandQueue> queue,unsigned width,unsigned height,int type,unsigned char fill){
 alignas(16) std::array<unsigned char,0x200> context{};auto put=[&](unsigned o,auto v){std::memcpy(context.data()+o,&v,sizeof(v));};put(0,device);put(8,metal);put(0x18,MTLPixelFormatRGBA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x9500> host;host.fill(fill);void* shared[]={context.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0xc6bb0)(host.data(),shared,width,height,type);
 auto f=[&](unsigned o){float v;std::memcpy(&v,host.data()+o,4);return v;};auto i=[&](unsigned o){int v;std::memcpy(&v,host.data()+o,4);return v;};auto b=[&](unsigned o){return host[o]!=0;};
 auto fv=[&](unsigned o){return *reinterpret_cast<std::vector<float>*>(host.data()+o);};auto iv=[&](unsigned o){return *reinterpret_cast<std::vector<int>*>(host.data()+o);};
 panostitchkit::DjiEdgeCompensationInitialization out;auto& s=out.state;auto& o=out.options;
 out.dsp_width=i(0x110);out.image_difference_threshold=f(0x9400);o.height=i(0x114);o.block_width=i(0x124);o.render_width=i(0x11c);o.extent=f(0);o.curve_alpha=f(0xb8);o.masked_threshold=f(0x100);o.temporal_strength=f(0xac);o.solver.difference_threshold=f(0x108);o.solver.interior_threshold=f(0xf8);o.solver.disable_brightness_boost=b(0xa2);
 s.centers=iv(0x188);s.first_frame=b(0xfc);s.history.classes=iv(0x210);s.history.similarity=fv(0xd8);for(unsigned c=0;c<6;++c)s.gains[c]=fv(0x2b8+c*0x30);for(unsigned eye=0;eye<2;++eye){s.history.y_gains[eye]=fv(0x2d0+eye*0x30);s.history.histogram[eye].resize(1024);std::memcpy(s.history.histogram[eye].data(),host.data()+0x23d8+eye*0x1000,4096);}
 require(context[0x190],"Native allocation failure");require(iv(0x170).back()==int(width),"Initial last block end changed");
 reinterpret_cast<void(*)(void*)>(base+0x5eb00)(host.data());id command;std::memcpy(&command,context.data()+0x30,8);[command release];return out;
}
}
