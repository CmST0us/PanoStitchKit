// One GPU pack dispatch replaces six framebuffer readbacks. Only the small
// ordinary-model inputs use this buffer; returned Images own their bytes.
Result<DjiAiPreparedImages> GlesComputeBackend::packAiPreparation(
    const std::array<GLuint,2>& model,const std::array<GLuint,2>& seam,
    const std::array<GLuint,2>& motion,PixelFormat format,std::size_t mw,std::size_t mh) {
    if(!ai_pack_program_){
        const char* source=R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D image0;
uniform highp sampler2D image1;
uniform highp sampler2D image2;
uniform highp sampler2D image3;
uniform highp sampler2D image4;
uniform highp sampler2D image5;
uniform uvec2 motion_size;
layout(std430,binding=0) writeonly buffer Pixels { uint output_words[]; };
void main(){
    uvec2 pixel=gl_GlobalInvocationID.xy;uint plane=gl_GlobalInvocationID.z;
    uint kind=plane%3u;
    uvec2 size=kind==0u?uvec2(960,96):kind==1u?uvec2(480,48):motion_size;
    if(any(greaterThanEqual(pixel,size)))return;
    uint index=pixel.y*size.x+pixel.x;
    ivec2 at=ivec2(pixel.x,size.y-1u-pixel.y);
    vec4 value;
    switch(plane){
        case 0u:value=texelFetch(image0,at,0);break;
        case 1u:value=texelFetch(image1,at,0);break;
        case 2u:value=texelFetch(image2,at,0);break;
        case 3u:value=texelFetch(image3,at,0);break;
        case 4u:value=texelFetch(image4,at,0);break;
        default:value=texelFetch(image5,at,0);break;
    }
    uint eye_size=960u*96u+480u*48u+motion_size.x*motion_size.y;
    uint offset=(plane/3u)*eye_size+(kind==0u?0u:kind==1u?960u*96u:960u*96u+480u*48u);
    output_words[offset+index]=packUnorm4x8(value.bgra);
}
)GLSL";
        auto shader=compileShader(GL_COMPUTE_SHADER,source,"ai.prepare.pack");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.prepare.pack");if(!program)return program.status();
        ai_pack_program_=program.value();
        api_.glUseProgram(ai_pack_program_);
        for(unsigned i=0;i<6;++i)
            api_.glUniform1i(api_.glGetUniformLocation(ai_pack_program_,("image"+std::to_string(i)).c_str()),i);
        ai_pack_motion_size_=api_.glGetUniformLocation(ai_pack_program_,"motion_size");
    }
    DjiAiPreparedImages result;
    std::array<Image*,6> images{};
    std::array<GLuint,6> textures{};
    std::array<std::size_t,6> offsets{};
    std::size_t bytes=0;
    for(unsigned eye=0;eye<2;++eye){
        auto a=Image::allocate(960,96,format);if(!a)return a.status();result.model[eye]=std::move(a).value();
        a=Image::allocate(480,48,format);if(!a)return a.status();result.seam[eye]=std::move(a).value();
        a=Image::allocate(mw,mh,format);if(!a)return a.status();result.motion[eye]=std::move(a).value();
        images[eye*3]=&result.model[eye];images[eye*3+1]=&result.seam[eye];images[eye*3+2]=&result.motion[eye];
        textures[eye*3]=model[eye];textures[eye*3+1]=seam[eye];textures[eye*3+2]=motion[eye];
    }
    for(std::size_t i=0;i<images.size();++i){offsets[i]=bytes;bytes+=images[i]->width*images[i]->height*4;}
    if(!ai_pack_buffer_)api_.glGenBuffers(1,&ai_pack_buffer_);
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_pack_buffer_);
    struct Binding {
        GlApi& api;bool mapped=false;
        ~Binding(){
            if(mapped)api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
            api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        }
    } binding{api_};
    if(bytes!=ai_pack_bytes_){
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,static_cast<GLsizeiptr>(bytes),nullptr,GL_STREAM_READ);
        auto status=checkGl("AI pack allocation");if(!status)return status;
        ai_pack_bytes_=bytes;
    }
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,ai_pack_buffer_);
    api_.glUseProgram(ai_pack_program_);
    for(unsigned i=0;i<textures.size();++i){
        api_.glActiveTexture(GL_TEXTURE0+i);api_.glBindTexture(GL_TEXTURE_2D,textures[i]);
    }
    api_.glUniform2ui(ai_pack_motion_size_,mw,mh);
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"ai.prepare.pack");
        api_.glDispatchCompute(960/16,96/16,6);
        // BUFFER_UPDATE makes shader stores visible to the subsequent READ map.
        api_.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    }
    auto status=checkGl("AI pack dispatch");if(!status)return status;
    const auto* pixels=static_cast<const std::uint8_t*>(api_.glMapBufferRange(
        GL_SHADER_STORAGE_BUFFER,0,static_cast<GLsizeiptr>(bytes),GL_MAP_READ_BIT));
    binding.mapped=pixels!=nullptr;
    status=checkGl("AI pack mapping");if(!status)return status;
    if(!pixels)return Status::error(ErrorCode::io_error,"AI pack mapping returned null");
    for(std::size_t i=0;i<images.size();++i){
        auto& image=*images[i];
        for(std::size_t y=0;y<image.height;++y)
            std::memcpy(image.pixels.data()+y*image.row_stride,pixels+offsets[i]+y*image.width*4,image.width*4);
    }
    const auto intact=api_.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);binding.mapped=false;
    status=checkGl("AI pack unmapping");if(!status)return status;
    if(!intact)return Status::error(ErrorCode::io_error,"AI pack buffer contents invalidated");
    return result;
}
