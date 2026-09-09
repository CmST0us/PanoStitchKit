// Included inside the GLES implementation namespace; no private runtime calls.
Result<AiGpuOverlap> GlesComputeBackend::aiOverlap(ConstImageView first,ConstImageView second,
    const FlowField& flow,const std::vector<std::int32_t>& seam,float sx,float sy,
    DjiAiCompensationAnalyzer& analyzer,std::int32_t device,bool useLsc) {
    const auto w=first.width,h=first.height;
    if(!first.validate()||!second.validate()||first.format!=PixelFormat::bgra8||second.format!=first.format||
       w!=second.width||h!=second.height||!analyzer.ready()||analyzer.roiHeight()>h||
       seam.size()!=w||(device!=1&&device!=2))
        return Status::error(ErrorCode::invalid_argument,"Invalid resident GLES overlap");
    for(auto row:seam)if(row<0||row>=int(h))return Status::error(ErrorCode::out_of_bounds,"Resident seam outside image");
    auto thresholds=calculateDjiAiWarpThresholds(first,second);if(!thresholds)return thresholds.status();
    auto warped=dispatchAiWarp(first,second,flow,thresholds.value(),w,h,sx,sy,false);if(!warped)return warped.status();
    auto output=textureForSlot("ai.overlap.blended",GL_RGBA8,w,h,false);if(!output)return output.status();
    auto candidate=analyzer;
    auto result=overlapWarpedTextures(warped.value(),w,h,seam,candidate,device,useLsc,output.value(),true);
    if(!result)return result.status();
    auto image=readAiTexture(result.value().image,w,h,first.format);if(!image)return image.status();
    analyzer=std::move(candidate);
    return AiGpuOverlap{std::move(result.value().boundaries),
        DjiAiCompensatedBlend{std::move(result.value().compensation),std::move(image).value()}};
}
Result<GpuAiOverlap> GlesComputeBackend::aiOverlapGpu(const DjiPanoRectGpuBgra8Pair& pair,
    const FlowField& flow,const std::vector<std::int32_t>& seam,float sx,float sy,
    DjiAiCompensationAnalyzer& analyzer,std::int32_t device,bool useLsc) {
    const auto w=pair.upper.width(),h=pair.upper.height();
    if(!analyzer.ready() || analyzer.roiHeight()>h || seam.size()!=w || (device!=1&&device!=2))
        return Status::error(ErrorCode::invalid_argument,"Invalid resident GLES overlap");
    for(auto row:seam)if(row<0||row>=int(h))return Status::error(ErrorCode::out_of_bounds,"Resident seam outside image");
    // Preserve the monolithic entry's fail-fast pool contract: no preparation
    // or compensation state work when its final output cannot be retained.
    if(std::all_of(seam_gpu_slots_.begin(),seam_gpu_slots_.end(),[](const auto& slot){return !slot.lease.expired();}))
        return Status::error(ErrorCode::invalid_argument,"Resident seam pool exhausted; release an earlier result");
    auto prepared=aiPrepareOverlapGpu(pair,flow,sx,sy,GpuAiStatisticsRequest::forAnalyzer(analyzer));
    if(!prepared)return prepared.status();
    StageProfile profile;
    auto candidate=analyzer;
    const auto& statistics=prepared.value().statistics;
    auto compensation=candidate.processStatisticsForRender(statistics[0].view(),statistics[1].view(),useLsc,
        prepared.value().edge_statistics?&*prepared.value().edge_statistics:nullptr,
        prepared.value().ordinary_statistics?&*prepared.value().ordinary_statistics:nullptr);
    if(!compensation)return compensation.status();
    profile.mark("resident_analysis");
    auto image=aiBlendOverlapGpu(prepared.value(),seam,compensation.value(),device);
    if(!image)return image.status();
    analyzer=std::move(candidate);
    return GpuAiOverlap{std::move(prepared.value().boundaries),std::move(compensation).value(),std::move(image).value()};
}
Result<GpuAiOverlapPreparation> GlesComputeBackend::aiPrepareOverlapGpu(
    const DjiPanoRectGpuBgra8Pair& pair,const FlowField& flow,float sx,float sy,
    const GpuAiStatisticsRequest& request) {
    const auto sw=request.width,sh=request.height,roi=request.roi_height;
    auto a=frameStorage(pair.upper);if(!a)return a.status();
    auto b=frameStorage(pair.lower);if(!b)return b.status();
    const auto w=pair.upper.width(),h=pair.upper.height();
    if(w!=pair.lower.width() || h!=pair.lower.height() || a.value()->flipped!=b.value()->flipped ||
       !flow.validate() || !std::isfinite(sx) || !std::isfinite(sy) ||
       !sw || !sh || sw>16384 || sh>16384 || !roi || roi>h)
        return Status::error(ErrorCode::invalid_argument,"Invalid split GLES overlap preparation");
    std::size_t slot=0;
    while(slot<overlap_gpu_slots_.size() && !overlap_gpu_slots_[slot].lease.expired())++slot;
    if(slot==overlap_gpu_slots_.size())
        return Status::error(ErrorCode::invalid_argument,"Resident overlap pool exhausted; release an earlier preparation");
    auto status=makeCurrent();if(!status)return status;
    const std::array<GLuint,2> inputs{a.value()->texture,b.value()->texture};
    auto thresholds=dispatchAiWarpThresholds(inputs,w,h,a.value()->flipped);if(!thresholds)return thresholds.status();
    // Both warp targets belong exclusively to this live preparation. PanoRect,
    // later prepares, and the public CPU warp's scratch outputs are disjoint.
    auto warped=dispatchAiWarpTextures(inputs,w,h,a.value()->flipped,flow,thresholds.value(),w,h,sx,sy,false,
        "resident.warp."+std::to_string(slot)+".");
    if(!warped)return warped.status();
    auto prepared=prepareOverlapWarpedTextures(warped.value(),w,h,request);
    if(!prepared)return prepared.status();
    auto lease=std::make_shared<int>(0);overlap_gpu_slots_[slot].lease=lease;
    GpuAiOverlapPreparation result;
    result.warped={makeFrame(warped.value()[0],w,h,true,lease,1),
        makeFrame(warped.value()[1],w,h,true,std::move(lease),2)};
    result.boundaries=std::move(prepared.value().boundaries);
    result.statistics=std::move(prepared.value().statistics);
    result.edge_statistics=std::move(prepared.value().edge_statistics);
    result.ordinary_statistics=std::move(prepared.value().ordinary_statistics);
    return result;
}
Result<GpuBgra8Frame> GlesComputeBackend::aiBlendOverlapGpu(const GpuAiOverlapPreparation& prepared,
    const std::vector<std::int32_t>& seam,const DjiAiCompensationRenderFrame& compensation,std::int32_t device) {
    auto a=frameStorage(prepared.warped[0]);if(!a)return a.status();
    auto b=frameStorage(prepared.warped[1]);if(!b)return b.status();
    const auto w=prepared.warped[0].width(),h=prepared.warped[0].height();
    if(w!=prepared.warped[1].width() || h!=prepared.warped[1].height() ||
       !a.value()->flipped || !b.value()->flipped || a.value()->overlap_eye!=1 || b.value()->overlap_eye!=2 ||
       a.value()->lease.owner_before(b.value()->lease) || b.value()->lease.owner_before(a.value()->lease))
        return Status::error(ErrorCode::invalid_argument,"Split overlap requires the original warped eye pair");
    auto status=validateOverlapBlend(w,h,prepared.boundaries,seam,compensation.parameters,device);
    if(!status)return status;
    std::size_t slot=0;while(slot<seam_gpu_slots_.size() && !seam_gpu_slots_[slot].lease.expired())++slot;
    if(slot==seam_gpu_slots_.size())
        return Status::error(ErrorCode::invalid_argument,"Resident seam pool exhausted; release an earlier result");
    status=makeCurrent();if(!status)return status;
    auto output=textureForSlot(("resident.seam."+std::to_string(slot)).c_str(),GL_RGBA8,w,h,false);
    if(!output)return output.status();
    // CPU statistics may already have moved to the analyzer's worker closure;
    // blending depends only on the leased warped pixels and boundary columns.
    status=blendOverlapWarpedTextures({a.value()->texture,b.value()->texture},w,h,prepared.boundaries,
        seam,compensation.parameters,device,output.value(),false);
    if(!status)return status;
    auto lease=std::make_shared<int>(0);seam_gpu_slots_[slot].lease=lease;
    return makeFrame(output.value(),w,h,false,std::move(lease));
}
Result<GlesComputeBackend::TextureOverlap> GlesComputeBackend::overlapWarpedTextures(
    const std::array<GLuint,2>& warped,std::size_t w,std::size_t h,const std::vector<std::int32_t>& seam,
    DjiAiCompensationAnalyzer& analyzer,std::int32_t device,bool useLsc,GLuint output,bool output_flipped) {
    auto prepared=prepareOverlapWarpedTextures(warped,w,h,GpuAiStatisticsRequest::forAnalyzer(analyzer));
    if(!prepared)return prepared.status();
    StageProfile profile;
    // The CPU entry supplies candidate history and commits only after both
    // this blend and its final image readback succeed.
    auto compensation=analyzer.processStatisticsForRender(prepared.value().statistics[0].view(),prepared.value().statistics[1].view(),useLsc,
        prepared.value().edge_statistics?&*prepared.value().edge_statistics:nullptr,
        prepared.value().ordinary_statistics?&*prepared.value().ordinary_statistics:nullptr);
    if(!compensation)return compensation.status();
    profile.mark("resident_analysis");
    auto status=validateOverlapBlend(w,h,prepared.value().boundaries,seam,compensation.value().parameters,device);
    if(!status)return status;
    status=blendOverlapWarpedTextures(warped,w,h,prepared.value().boundaries,seam,compensation.value().parameters,device,output,output_flipped);
    if(!status)return status;
    return TextureOverlap{std::move(prepared.value().boundaries),std::move(compensation).value(),output};
}
Result<GlesComputeBackend::TextureOverlapPreparation> GlesComputeBackend::prepareOverlapWarpedTextures(
    const std::array<GLuint,2>& warped,std::size_t w,std::size_t h,const GpuAiStatisticsRequest& request) {
    const auto sw=request.width,sh=request.height,roi=request.roi_height;
    const auto edge_threshold=request.edge_difference_threshold;
    if(!sw || !sh || sw>16384 || sh>16384 || !roi || roi>h)
        return Status::error(ErrorCode::invalid_argument,"Invalid overlap statistics geometry");
    StageProfile profile;
    auto compile=[&](GLuint& target,const char* source,const char* name)->Status {
        if(target)return Status::success();
        std::string parallel_source;
        if(gles_parallel_alpha_){
            auto generated=parallelAlphaShaderSource(source,false);if(!generated)return generated.status();
            parallel_source=std::move(generated).value();source=parallel_source.c_str();
        }
        auto shader=compileShader(GL_COMPUTE_SHADER,source,name);if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},name);if(!program)return program.status();target=program.value();return Status::success();
    };
    auto status=compile(ai_overlap_bounds_program_,R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D upper_image;
uniform highp sampler2D lower_image;
layout(std430,binding=0) writeonly buffer Bounds {int rows[];};
void main(){
    int x=int(gl_GlobalInvocationID.x);ivec2 size=textureSize(upper_image,0);
    if(x>=size.x)return;
    int last=size.y-1,first=0;
    for(int y=0;y<size.y;++y)if(texelFetch(upper_image,ivec2(x,size.y-1-y),0).a<0.99){last=max(y-1,0);break;}
    for(int y=size.y-1;y>=0;--y)if(texelFetch(lower_image,ivec2(x,size.y-1-y),0).a<0.99){first=y+1;break;}
    rows[x]=last;rows[size.x+x]=first;
}
)GLSL","ai.overlap.bounds");if(!status)return status;
    if(!ai_overlap_bounds_buffer_)api_.glGenBuffers(1,&ai_overlap_bounds_buffer_);
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_overlap_bounds_buffer_);
    api_.glBufferData(GL_SHADER_STORAGE_BUFFER,w*2*sizeof(std::int32_t),nullptr,GL_DYNAMIC_READ);
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,ai_overlap_bounds_buffer_);
    api_.glUseProgram(ai_overlap_bounds_program_);
    for(unsigned eye=0;eye<2;++eye){api_.glActiveTexture(GL_TEXTURE0+eye);api_.glBindTexture(GL_TEXTURE_2D,warped[eye]);}
    api_.glUniform1i(api_.glGetUniformLocation(ai_overlap_bounds_program_,"upper_image"),0);
    api_.glUniform1i(api_.glGetUniformLocation(ai_overlap_bounds_program_,"lower_image"),1);
    const std::size_t columns_per_group=gles_parallel_alpha_?8:64;
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"overlap_boundaries");
        api_.glDispatchCompute((w+columns_per_group-1)/columns_per_group,1,1);
        api_.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_BUFFER_UPDATE_BARRIER_BIT);
    }
    const auto top=(h-roi)/2;
    std::array<GLuint,2> blurred{};
    for(unsigned eye=0;eye<2;++eye){
        const auto prefix="ai.overlap.statistics."+std::to_string(eye);
        auto crop=dispatchAiResample(warped[eye],sw,sh,DjiAiImageResampling::linear_half,
            prefix+".crop",true,true,float(top)/float(h),float(roi)/float(h));if(!crop)return crop.status();
        auto blur=dispatchAiResample(crop.value(),sw,sh,DjiAiImageResampling::gaussian_sigma_1_5,
            prefix+".blur",true,true);if(!blur)return blur.status();blurred[eye]=blur.value();
    }
    // Reuse one bounded table/output allocation. Larger public shapes keep the
    // existing CPU collector; requesting statistics does not force GPU support.
    const bool collect_edge=ai_edge_statistics_enabled_ && edge_threshold && sw>=32 && sw<=1920 && sh<=384;
    const bool collect_ordinary=ai_ordinary_statistics_enabled_ && request.ordinary_thresholds && sw<=1920 && sh<=384;
    if(collect_edge){status=dispatchEdgeStatistics(blurred,sw,sh,*edge_threshold);if(!status)return status;}
    if(collect_ordinary){status=dispatchOrdinaryStatistics(blurred,sw,sh,*request.ordinary_thresholds);if(!status)return status;}
    const bool retain_images=request.retain_images || !collect_edge || !collect_ordinary;
    const auto attach_statistics=[&](TextureOverlapPreparation result)->Result<TextureOverlapPreparation> {
        if(collect_edge){auto edge=readEdgeStatistics(sw,sh,*edge_threshold);if(!edge)return edge.status();
            result.edge_statistics=std::move(edge).value();}
        if(collect_ordinary){auto ordinary=readOrdinaryStatistics(sw,sh,*request.ordinary_thresholds);if(!ordinary)return ordinary.status();
            result.ordinary_statistics=std::move(ordinary).value();}
        profile.mark("resident_statistics");
        return result;
    };
    const std::uint32_t endian=1;
    // Bound the reusable pack allocation to 2,964,480 bytes. Larger public
    // API shapes retain the framebuffer/SSBO readback path below.
    if(retain_images && ai_statistics_pack_enabled_ && *reinterpret_cast<const std::uint8_t*>(&endian)==1 && w<=1920 && sw<=1920 && sh<=192){
        auto packed=packOverlapReadback(blurred,w,sw,sh);
        if(!packed)return packed.status();
        return attach_statistics(std::move(packed).value());
    }
    std::array<Image,2> statistics;
    if(retain_images)for(unsigned eye=0;eye<2;++eye){auto read=readAiTexture(blurred[eye],sw,sh,PixelFormat::bgra8);
        if(!read)return read.status();statistics[eye]=std::move(read.value());}
    DjiWarpedMaskBoundaries bounds;
    bounds.imageL_last_valid_row.resize(w);bounds.imageR_first_valid_row.resize(w);
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_overlap_bounds_buffer_);
    auto* mapped=static_cast<const std::int32_t*>(api_.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,w*2*sizeof(std::int32_t),GL_MAP_READ_BIT));
    if(!mapped)return Status::error(ErrorCode::io_error,"Cannot map overlap boundary results");
    std::copy_n(mapped,w,bounds.imageL_last_valid_row.data());std::copy_n(mapped+w,w,bounds.imageR_first_valid_row.data());
    if(!api_.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER))return Status::error(ErrorCode::io_error,"Invalid overlap boundary storage");
    status=checkGl("Resident overlap statistics");if(!status)return status;
    return attach_statistics(TextureOverlapPreparation{std::move(bounds),std::move(statistics),std::nullopt,std::nullopt});
}
Status GlesComputeBackend::validateOverlapBlend(std::size_t w,std::size_t h,
    const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,
    const DjiAiCompensation& cp,std::int32_t device) {
    if(!w || !h || w>16384 || h>16384 || bounds.imageL_last_valid_row.size()!=w ||
       bounds.imageR_first_valid_row.size()!=w || seam.size()!=w || (device!=1&&device!=2))
        return Status::error(ErrorCode::invalid_argument,"Invalid split overlap blend geometry");
    for(std::size_t x=0;x<w;++x)
        if(bounds.imageL_last_valid_row[x]<0 || bounds.imageL_last_valid_row[x]>=int(h) ||
           bounds.imageR_first_valid_row[x]<0 || bounds.imageR_first_valid_row[x]>int(h) || seam[x]<0 || seam[x]>=int(h))
            return Status::error(ErrorCode::out_of_bounds,"Overlap blend row outside image");
    for(unsigned eye=0;eye<2;++eye) {
        if(cp.horizontal_factors[eye].size()!=w*4 || cp.edge_gains[eye].size()!=w*3 || cp.vertical_alpha[eye].size()!=h)
            return Status::error(ErrorCode::invalid_argument,"Overlap compensation array size mismatch");
        for(float value:cp.vertical_alpha[eye])if(!std::isfinite(value) || value<0.f || value>1.f)
            return Status::error(ErrorCode::invalid_argument,"Invalid overlap compensation alpha");
        for(const auto* values:{&cp.horizontal_factors[eye],&cp.edge_gains[eye]})
            for(float value:*values)if(!std::isfinite(value))
                return Status::error(ErrorCode::invalid_argument,"Nonfinite overlap compensation gain");
    }
    unsigned effective=h;if(float(w)*.038f<float(h))effective=unsigned(std::fma(float(w),.019f,float(h)*.5f));
    if(!effective)return Status::error(ErrorCode::invalid_argument,"Zero overlap compensation height");
    return Status::success();
}
Status GlesComputeBackend::blendOverlapWarpedTextures(const std::array<GLuint,2>& warped,
    std::size_t w,std::size_t h,const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,
    const DjiAiCompensation& cp,std::int32_t device,GLuint output,bool output_flipped) {
    StageProfile profile;
    auto compile=[&](GLuint& target,const char* source,const char* name)->Status {
        if(target)return Status::success();
        auto shader=compileShader(GL_COMPUTE_SHADER,source,name);if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},name);if(!program)return program.status();target=program.value();return Status::success();
    };
    std::vector<float> columns(w*3),parameters;
    parameters.reserve(w*14+h*2);
    for(const auto& values:cp.horizontal_factors)parameters.insert(parameters.end(),values.begin(),values.end());
    for(const auto& values:cp.edge_gains)parameters.insert(parameters.end(),values.begin(),values.end());
    for(const auto& values:cp.vertical_alpha)parameters.insert(parameters.end(),values.begin(),values.end());
    if(parameters.size()!=w*14+h*2)return Status::error(ErrorCode::invalid_format,"Resident compensation geometry mismatch");
    for(std::size_t x=0;x<w;++x){
        const int firstRow=bounds.imageR_first_valid_row[x],last=bounds.imageL_last_valid_row[x];
        const float margin=float(last-firstRow)*0.050000011920928955f,lo=float(firstRow)+margin,hi=float(last)-margin;
        const float start=std::max(std::min(float(seam[x]+55),hi)-110.f,lo);
        const int upper=std::clamp(int(start),0,int(h)-1);
        int lower=std::clamp(int(std::min(start+110.f,hi)),0,int(h)-1);lower=std::max(lower,upper+1);
        columns[x*3]=float(upper);columns[x*3+1]=float(lower);columns[x*3+2]=metalFastReciprocal(float(lower-upper));
    }
    auto status=compile(ai_overlap_blend_program_,R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D upper_image;
uniform highp sampler2D lower_image;
uniform int device_type;
uniform int output_flipped;
uniform float effective_height;
uniform float inverse_height;
layout(std430,binding=0) readonly buffer Columns {float columns[];};
layout(std430,binding=1) readonly buffer Parameters {float p[];};
layout(rgba8,binding=0) writeonly uniform highp image2D destination;
vec3 correct(vec4 source,int eye,ivec2 at,ivec2 size){
    if(device_type==1 && source.a<0.99)return vec3(0.0);
    float y=fma(source.b,0.114,fma(source.g,0.587,source.r*0.299));
    vec3 color=vec3(y,fma(source.r-y,0.713,0.5),fma(source.b-y,0.564,0.5));
    float alpha=p[14*size.x+eye*size.y+at.y];
    float offset=effective_height-float(size.y)+float(at.y);
    float edge=eye==0?clamp(float(at.y)*inverse_height,0.0,1.0):(offset<0.0?0.0:1.0-clamp(offset*inverse_height,0.0,1.0));
    for(int c=0;c<3;++c){
        float gain=p[eye*4*size.x+at.x*4+c];
        float product=eye==0?gain*(100.0*color[c]):(gain*100.0)*color[c];
        float adjusted=clamp(product,0.0,100.0)*0.01;
        float mixed=fma(adjusted,alpha,fma(-color[c],alpha,color[c]));
        color[c]=clamp(fma(edge,p[8*size.x+eye*3*size.x+at.x*3+c],mixed),0.0,1.0);
    }
    float blue=fma(color.z-0.5,1.7730495929718018,color.x),red=fma(color.y-0.5,1.4025245904922485,color.x);
    return vec3(red,fma(red,-0.299,fma(blue,-0.114,color.x))*1.7035775184631348,blue);
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(destination);if(any(greaterThanEqual(at,size)))return;
    ivec2 texel=ivec2(at.x,size.y-1-at.y);
    vec3 a=correct(texelFetch(upper_image,texel,0),0,at,size),b=correct(texelFetch(lower_image,texel,0),1,at,size);
    float top=columns[at.x*3],bottom=columns[at.x*3+1];
    float weight=float(at.y)<top?1.0:(float(at.y)>bottom?0.0:fma(-(float(at.y)-top),columns[at.x*3+2],1.0));
    vec3 color=clamp(fma(a,vec3(weight),fma(-b,vec3(weight),b)),0.0,1.0);
    imageStore(destination,output_flipped!=0?texel:at,vec4(color,1.0));
}
)GLSL","ai.overlap.blend");if(!status)return status;
    if(!ai_overlap_blend_buffer_)api_.glGenBuffers(1,&ai_overlap_blend_buffer_);
    if(!ai_overlap_params_buffer_)api_.glGenBuffers(1,&ai_overlap_params_buffer_);
    auto upload=[&](GLuint buffer,GLuint index,const std::vector<float>& data){
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);api_.glBufferData(GL_SHADER_STORAGE_BUFFER,data.size()*sizeof(float),data.data(),GL_DYNAMIC_DRAW);
        api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,index,buffer);
    };
    upload(ai_overlap_blend_buffer_,0,columns);upload(ai_overlap_params_buffer_,1,parameters);
    api_.glUseProgram(ai_overlap_blend_program_);
    for(unsigned eye=0;eye<2;++eye){api_.glActiveTexture(GL_TEXTURE0+eye);api_.glBindTexture(GL_TEXTURE_2D,warped[eye]);}
    auto location=[&](const char* name){return api_.glGetUniformLocation(ai_overlap_blend_program_,name);};
    api_.glUniform1i(location("upper_image"),0);api_.glUniform1i(location("lower_image"),1);api_.glUniform1i(location("device_type"),device);
    api_.glUniform1i(location("output_flipped"),output_flipped);
    unsigned effective=h;if(float(w)*.038f<float(h))effective=unsigned(std::fma(float(w),.019f,float(h)*.5f));
    api_.glUniform1f(location("effective_height"),float(effective));api_.glUniform1f(location("inverse_height"),metalFastReciprocal(float(effective)));
    api_.glBindImageTexture(0,output,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"overlap_blend");
        api_.glDispatchCompute((w+15)/16,(h+15)/16,1);
        api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    status=checkGl("Resident overlap blend dispatch");if(!status)return status;
    profile.mark("resident_blend");
    return Status::success();
}
