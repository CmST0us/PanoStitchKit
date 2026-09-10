// Optional approximation, not the reference rotation algorithm. Center/edge
// checks are a fallback heuristic, not an error bound for every interior pixel.
Result<std::string> GlesComputeBackend::rotationGridGlobalSource(std::string source){
    for(const char* anchor:{"void main() {","    // Exact constants","    vec2 source_uv = vec2(","    if (any(isinf(source_uv))"})
        if(source.find(anchor)==std::string::npos)
            return Status::error(ErrorCode::io_error,"Rotation grid fragment anchors missing");
    auto main=source.find("void main() {");
    source.insert(main,"uniform highp sampler2D rotation_grid;\nuniform float rotation_grid_step;\n");
    auto exact=source.find("    // Exact constants");
    source.insert(exact,"    vec2 grid_position=(vec2(gid)/rotation_grid_step+0.5)/vec2(textureSize(rotation_grid,0));\n"
        "    vec4 grid_value=texture(rotation_grid,grid_position);\n"
        "    vec2 source_uv;\n    if(grid_value.z==1.0){source_uv=grid_value.xy;}else{\n");
    auto uv=source.find("    vec2 source_uv = vec2(");
    source.replace(uv,std::strlen("    vec2 source_uv = vec2("),"    source_uv = vec2(");
    auto valid=source.find("    if (any(isinf(source_uv))");
    source.insert(valid,"    }\n");
    return source;
}
Result<GLuint> GlesComputeBackend::dmaRotationGrid(const DjiEisGlobalRotation3& rotation,
    std::size_t width,std::size_t height) {
    if(dma_rotation_grid_step_!=8 && dma_rotation_grid_step_!=16 && dma_rotation_grid_step_!=32)
        return Status::error(ErrorCode::invalid_argument,"Rotation grid step must be 8, 16 or 32");
    if(!dma_rotation_grid_program_){
        GLint count=0;api_.glGetIntegerv(GL_NUM_EXTENSIONS,&count);bool linear=false;
        for(GLint i=0;i<count;++i){
            const auto* name=api_.glGetStringi(GL_EXTENSIONS,GLuint(i));
            if(name && !std::strcmp(reinterpret_cast<const char*>(name),"GL_OES_texture_float_linear"))linear=true;
        }
        if(!linear)return Status::error(ErrorCode::unsupported,"Rotation grid requires float32 texture filtering");
        std::string original=kGlobalRotationCompute;
        const auto begin=original.find("    // Exact constants");
        const auto end=original.find("    imageStore(dst, ivec2(gid), texture(src, source_uv));",begin);
        if(begin==std::string::npos || end==std::string::npos)
            return Status::error(ErrorCode::io_error,"Rotation grid source anchors missing");
        auto body=original.substr(begin,end-begin);
        const std::string invalid="imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));\n        return;";
        unsigned exits=0;
        for(auto at=body.find(invalid);at!=std::string::npos;at=body.find(invalid,at+1)){
            body.replace(at,invalid.size(),"return vec4(0.0);");
            ++exits;
        }
        if(exits!=2)return Status::error(ErrorCode::io_error,"Rotation grid invalid-coordinate exits missing");
        std::string source=R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(rgba32f,binding=0) writeonly uniform highp image2D grid_output;
uniform vec3 row0,row1,row2;
uniform uvec2 output_size;
uniform float grid_step;
bool allFinite(vec3 v){return !any(isinf(v)) && !any(isnan(v));}
vec4 projectAt(vec2 gid){
)GLSL"+body+"return vec4(source_uv,1.0,0.0);\n}\n"+R"GLSL(
bool closeTo(vec4 exact,vec2 interpolated){
    return exact.z==1.0 && all(lessThanEqual(abs(exact.xy-interpolated)*vec2(output_size),vec2(0.1)));
}
void main(){
    ivec2 node=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(node,imageSize(grid_output))))return;
    vec2 p=vec2(node)*grid_step;
    vec4 a=projectAt(p),b=projectAt(p+vec2(grid_step,0.0));
    vec4 c=projectAt(p+vec2(0.0,grid_step)),d=projectAt(p+vec2(grid_step));
    vec2 low=min(min(a.xy,b.xy),min(c.xy,d.xy));
    vec2 high=max(max(a.xy,b.xy),max(c.xy,d.xy));
    bool safe=a.z==1.0 && b.z==1.0 && c.z==1.0 && d.z==1.0 && high.x-low.x<0.5;
    safe=safe && closeTo(projectAt(p+vec2(grid_step*0.5)),(a.xy+b.xy+c.xy+d.xy)*0.25);
    safe=safe && closeTo(projectAt(p+vec2(grid_step*0.5,0.0)),(a.xy+b.xy)*0.5);
    safe=safe && closeTo(projectAt(p+vec2(0.0,grid_step*0.5)),(a.xy+c.xy)*0.5);
    safe=safe && closeTo(projectAt(p+vec2(grid_step,grid_step*0.5)),(b.xy+d.xy)*0.5);
    safe=safe && closeTo(projectAt(p+vec2(grid_step*0.5,grid_step)),(c.xy+d.xy)*0.5);
    // Hardware interpolation of the flag must remain exactly one. Thus every
    // contributing node must be safe; cells near failed checks fall back too.
    imageStore(grid_output,node,vec4(a.xy,safe?1.0:0.0,0.0));
}
)GLSL";
        auto shader=compileShader(GL_COMPUTE_SHADER,source.c_str(),"dma.rotation.grid");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"dma.rotation.grid");if(!program)return program.status();
        dma_rotation_grid_program_=program.value();
    }
    const auto columns=(width+dma_rotation_grid_step_-1)/dma_rotation_grid_step_+1;
    const auto rows=(height+dma_rotation_grid_step_-1)/dma_rotation_grid_step_+1;
    auto table=textureForSlot("dma.rotation.grid",GL_RGBA32F,columns,rows,false);if(!table)return table.status();
    api_.glUseProgram(dma_rotation_grid_program_);
    auto location=[&](const char* name){return api_.glGetUniformLocation(dma_rotation_grid_program_,name);};
    const auto& r=rotation.values;
    api_.glUniform3f(location("row0"),r[0],r[1],r[2]);
    api_.glUniform3f(location("row1"),r[3],r[4],r[5]);
    api_.glUniform3f(location("row2"),r[6],r[7],r[8]);
    api_.glUniform2ui(location("output_size"),width,height);
    api_.glUniform1f(location("grid_step"),float(dma_rotation_grid_step_));
    api_.glBindImageTexture(0,table.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA32F);
    GlesTimerProfile::Scope timing(gpu_profile_,"rotation_grid");
    api_.glDispatchCompute((columns+7)/8,(rows+7)/8,1);
    api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    auto status=checkGl("Rotation grid generation");if(!status)return status;
    return table.value();
}
