// Speed experiment: interpolate the rolling mesh directly in the global
// fragment shader, eliminating the full-resolution Cylinder image. This
// changes sampling/rounding order and is not a reference-equivalent path.
// Keep external NV15 sampling in the fragment stage: the compute experiment
// produced large color errors on the tested Panfrost stack, despite compiling.
Result<std::string> GlesComputeBackend::directMeshGlobalSource(std::string source,bool external){
    const std::string sample="texture(src, vec2(source_uv.x, 1.0-source_uv.y))";
    auto position=source.find(sample);
    if(position==std::string::npos)return Status::error(ErrorCode::io_error,"Direct mesh global sample anchor missing");
    source.replace(position,sample.size(),"shadeCylinder(source_uv)");
    std::string shade=kCpstCylinderFragment;
    position=shade.find("uniform highp sampler2D slave_texture;");
    if(position==std::string::npos)return Status::error(ErrorCode::io_error,"Direct mesh cylinder uniforms missing");
    shade.erase(0,position);
    const auto replace=[&](const std::string& from,const std::string& to)->bool {
        auto at=shade.find(from);if(at==std::string::npos)return false;
        while(at!=std::string::npos){shade.replace(at,from.size(),to);at=shade.find(from,at+to.size());}
        return true;
    };
    // The seam already has its projected pixels. Outside it, interpolate only
    // the eye selected by that branch, leaving the other UV pair dead.
    if(!replace("void main() {","vec4 shadeCylinder(vec2 v_model_uv) {\n") ||
       !replace("v_slave_uv","sampleMesh(v_model_uv).zw") || !replace("v_master_uv","sampleMesh(v_model_uv).xy") ||
       !replace("out_color = color;","return color;"))
        return Status::error(ErrorCode::io_error,"Direct mesh cylinder body anchor missing");
    if(external){
        source.insert(source.find('\n')+1,"#extension GL_OES_EGL_image_external_essl3 : require\n");
        for(const char* name:{"slave_texture","master_texture"})
            if(!replace(std::string("uniform highp sampler2D ")+name+";",std::string("uniform highp samplerExternalOES ")+name+";"))
                return Status::error(ErrorCode::io_error,"Direct mesh raw sampler anchor missing");
    }
    const char* interpolate=R"GLSL(
vec4 sampleMesh(vec2 uv){
    ivec2 size=textureSize(src,0);
    vec2 grid=uv*vec2(size-1);
    ivec2 cell=clamp(ivec2(floor(grid)),ivec2(0),size-2);
    vec2 f=grid-vec2(cell);
    vec4 b=texelFetch(src,cell+ivec2(1,0),0);
    vec4 c=texelFetch(src,cell+ivec2(0,1),0);
    if(f.x+f.y<=1.0){
        vec4 a=texelFetch(src,cell,0);
        return a+(b-a)*f.x+(c-a)*f.y;
    }
    vec4 d=texelFetch(src,cell+ivec2(1,1),0);
    return d+(c-d)*(1.0-f.x)+(b-d)*(1.0-f.y);
}
)GLSL";
    position=source.find("void main() {");
    if(position==std::string::npos)return Status::error(ErrorCode::io_error,"Direct mesh global main missing");
    source.insert(position,std::string(interpolate)+shade+"\n");
    const auto fragmentReplace=[&](const std::string& from,const std::string& to){
        auto at=source.find(from);if(at==std::string::npos)return false;
        do {source.replace(at,from.size(),to);at=source.find(from,at+to.size());}while(at!=std::string::npos);
        return true;
    };
    if(!fragmentReplace("layout(local_size_x = 8, local_size_y = 8) in;","") ||
       !fragmentReplace("layout(rgba8, binding = 0) writeonly uniform highp image2D dst;","layout(location=0) out vec4 projected_color;") ||
       !fragmentReplace("gl_GlobalInvocationID.xy","uvec2(gl_FragCoord.xy)") ||
       !fragmentReplace("imageStore(dst, ivec2(gid), ","projected_color = ("))
        return Status::error(ErrorCode::io_error,"Direct mesh fragment anchors missing");
    return source;
}
Status GlesComputeBackend::bindDirectMeshInputs(GLuint slave,GLuint master,GLuint seam,
    const DjiPisFlowAiSepCpstPayload& cpst,const DjiEisCpuCylinderOptions& options,float scale,float source_height,bool external){
    const auto location=[&](const char* name){return api_.glGetUniformLocation(dma_global_program_,name);};
    const auto bind=[&](GLuint texture,const char* name,unsigned unit,GLenum target){
        api_.glActiveTexture(GL_TEXTURE0+unit);api_.glBindTexture(target,texture);
        api_.glUniform1i(location(name),GLint(unit));
    };
    const GLenum raw_target=external?GL_TEXTURE_EXTERNAL_OES:GL_TEXTURE_2D;
    bind(slave,"slave_texture",0,raw_target);bind(master,"master_texture",1,raw_target);
    bind(seam,"seam_texture",2,GL_TEXTURE_2D);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    const char* slots[]={"cylinder.factor00","cylinder.factor01","cylinder.alpha","cylinder.edge_factor00","cylinder.edge_factor01","cylinder.edge_alpha"};
    const char* names[]={"factor00_texture","factor01_texture","alpha_texture","edge_factor00_texture","edge_factor01_texture","edge_alpha_texture"};
    for(unsigned i=0;i<6;++i){
        const auto found=texture_slots_.find(slots[i]);
        if(found==texture_slots_.end() || !found->second.id)return Status::error(ErrorCode::io_error,"Direct mesh compensation texture missing");
        bind(found->second.id,names[i],3+i,GL_TEXTURE_2D);
    }
    api_.glUniform1f(location("stitch_width"),options.stitch_width);
    api_.glUniform1f(location("texture_scale"),scale);
    api_.glUniform1f(location("ext_alpha_ratio"),float(cpst.ext_alpha_h)/source_height);
    api_.glUniform1f(location("edge_ext_alpha_ratio"),float(cpst.edge_ext_alpha_h)/source_height);
    api_.glUniform1i(location("factor_width"),GLint(cpst.factor_width));
    api_.glUniform1i(location("alpha_width"),std::max(1,cpst.ext_alpha_h));
    api_.glUniform1i(location("edge_factor_width"),cpst.edge_ext_alpha_h?GLint(cpst.factor_width):1);
    api_.glUniform1i(location("edge_alpha_width"),std::max(1,cpst.edge_ext_alpha_h));
    return checkGl("Direct mesh inputs");
}
