// Research-only original GPU statistics and complete CPU phase.
panostitchkit::DjiCompensationAnalyzedImages nativeAnalyzedImages(
 const compensation_images_fixture::Input& images,std::uintptr_t base,const char* metallib){
 auto in=nativeImageStatistics(images,base,metallib);
  int n=int(in.blocks.ends.size()),width=int(in.summary.gray[0].size()),render_width=int(in.render_width);
  panostitchkit::DjiCompensationSolvedFrame result;result.history=in.history;result.gray=in.gray;result.summary=in.summary;auto& expected=result.output;expected.gains=in.history.gains;expected.means=in.gray.means;
  auto initial_flags=in.areas.initial_flags;
  for(auto& v:expected.columns.columns.render)v.assign(render_width*4,-999);if(in.include_dsp)for(auto& v:expected.columns.columns.dsp)v.assign(width*4,-999);
  for(auto& v:expected.columns.gains)v.assign(render_width,-999);for(auto& v:expected.columns.gray)v.assign(render_width,-999);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1cc,width);put(0x1d8,render_width);put(0x8,in.include_dsp);put(0x4,in.extent);put(0x348,in.blocks.ends.data());
  put(0x3b8,in.areas.overlap_valid.data());put(0x418,in.areas.coverage.data());put(0x3d0,expected.gains.classes.data());put(0x460,in.blocks.peak_groups.data());
  for(unsigned kind=0;kind<2;++kind){float w=float(kind?width:render_width)*0.0078125f;put(0x178+kind*8,std::exp(-1.8971199989318848f/std::fmax(w,20.0f)));put(0x17c+kind*8,std::exp(-1.6094379425048828f/std::fmax(w,25.0f)));}
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,auto& v){auto* b=[CompensationCurveBuffer new];b.storage=v.data();buffers.push_back(b);put(offset,b);};
  for(unsigned k=0;k<4;++k){bind(0x6738+k*8,expected.columns.columns.render[k]);if(in.include_dsp)bind(0x6768+k*8,expected.columns.columns.dsp[k]);}
  const std::vector<unsigned> offsets{0x66f0,0x66f8,0x6700,0x6710,0x6718,0x6720};for(unsigned k=0;k<6;++k)bind(offsets.at(k),expected.columns.gains[k]);bind(0x6728,expected.columns.gray[0]);bind(0x6730,expected.columns.gray[1]);
  put(0x1c0,in.first_frame);put(0x170,0.7f);put(0x174,0.4f);put(0x360,in.blocks.centers.data());put(0x3e8,initial_flags.data());put(0x400,in.areas.mismatch.data());put(0x65e8,in.gray.peak_mass.data());
  for(unsigned k=0;k<6;++k){put(0x208+k*24,expected.gains.values[k].data());put(0x298+k*24,result.history.gains.values[k].data());}
  for(unsigned eye=0;eye<2;++eye){put(0x498+eye*24,expected.means[eye].data());std::memcpy(host.data()+0x5d0+eye*0x1800,in.gray.normalized_histogram[eye].data(),n*24*4);std::memcpy(host.data()+0x35d0+eye*0x1800,in.history.normalized_histogram[eye].data(),n*24*4);}
  bind(0x478,in.summary.gray[0]);bind(0x488,in.summary.gray[1]);
  panostitchkit::DjiCompensationGainFactorOptions factors;panostitchkit::DjiCompensationGainOptions options;
  for(unsigned c=0;c<3;++c){const auto& p=factors.channels[c];put(0x60+c*16,p.baseline[0]);put(0x64+c*16,p.peak[0]);put(0x68+c*16,p.peak[1]);put(0x6c+c*16,p.baseline[1]);put(0x90+c*8,p.spread[0]);put(0x94+c*8,p.spread[1]);}
  put(0xa8,factors.peak_threshold);put(0xac,factors.spread_threshold);
  const std::array<float,2>* ranges[]={&options.invalid_y,&options.weak_valid_y,&options.invalid_chroma,&options.weak_valid_chroma};for(unsigned k=0;k<4;++k){put(0xb8+k*8,(*ranges[k])[1]);put(0xbc+k*8,(*ranges[k])[0]);}
  put(0x190,in.gray.similarity.data());put(0x1a8,result.history.similarity.data());put(0x65d0,in.gray.spread.data());bind(0x6630,in.gray.metadata);
  bind(0x328,in.color.counts);bind(0x330,in.color.y);bind(0x338,in.color.cr);bind(0x340,in.color.cb);
  for(unsigned eye=0;eye<2;++eye){bind(0x5b8+eye*8,result.summary.histogram[eye]);put(0x4c8+eye*24,result.history.means[eye].data());}
  for(unsigned k=0;k<6;++k){result.factors.values[k].resize(n);put(0xd8+k*24,result.factors.values[k].data());}
  auto call=[&](std::uintptr_t offset){reinterpret_cast<void(*)(void*)>(base+offset)(host.data());};
  call(0x31840);result.factors.classes=expected.gains.classes;call(0x31b64);call(0x3589c);call(0x2f550);
  for(auto* b:buffers)[b release];
  result.gray.means=expected.means;result.history.gains.classes=initial_flags;
  for(unsigned eye=0;eye<2;++eye){std::memcpy(result.gray.normalized_histogram[eye].data(),host.data()+0x5d0+eye*0x1800,n*24*4);std::memcpy(result.history.normalized_histogram[eye].data(),host.data()+0x35d0+eye*0x1800,n*24*4);}

 panostitchkit::DjiCompensationAnalyzedImages out;
 out.state.centers=in.blocks.centers;out.state.current_means=result.output.means;
 out.state.history=result.history;out.state.first_frame=false;
 out.boundary.blocks=in.blocks;out.boundary.areas=in.areas;out.boundary.filtered=in.summary;
 out.frame=std::move(result);return out;
}
