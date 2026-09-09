// Included inside GlesComputeBackend's namespace. Model textures retain their
// existing RGBA8 rounding. RKNN owns dense NHWC FP16 DMA input allocations;
// importing them as RGBA8 transports two half values per four-byte texel.
Status GlesComputeBackend::writeAiModelDma(const std::array<GLuint,2>& model,
    const DjiAiModelDmaInput& input) {
    const auto& storage=AiModelDmaInputAccess::storage(input);
    if(!storage)return Status::error(ErrorCode::invalid_argument,"No native model input reservation");
    using Phase=AiModelDmaInputStorage::Phase;
    auto expected=Phase::acquired;
    if(!storage->phase.compare_exchange_strong(expected,Phase::writing))
        return Status::error(ErrorCode::invalid_argument,"Native model input has already been prepared");
    // Import/dispatch/fence errors must retire writes before the last input
    // reservation is released, even when the allocation cache is disabled.
    struct Submission {
        GlesComputeBackend& backend;AiModelDmaInputStorage& storage;bool submitted=false;
        ~Submission(){if(!submitted){
            backend.api_.glFinish();storage.phase.store(Phase::failed);
        }}
    } submission{*this,*storage};
    if(!ai_model_dma_program_){
        const char* source=R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=4) in;
uniform highp sampler2D src;
layout(rgba8,binding=0) writeonly uniform highp image2D dst;
float component(int at,int row){
    // Resident preparation produces flipped textures with logical RGBA reads.
    vec4 color=texelFetch(src,ivec2(at/3,95-row),0);
    return color.a>0.5?color[at%3]*255.0:0.0;
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(p.x>=1440 || p.y>=96)return;
    uint bits=packHalf2x16(vec2(component(p.x*2,p.y),component(p.x*2+1,p.y)));
    uvec4 bytes=uvec4(bits,bits>>8,bits>>16,bits>>24)&255u;
    imageStore(dst,p,vec4(bytes)/255.0);
}
)GLSL";
        auto shader=compileShader(GL_COMPUTE_SHADER,source,"ai.model.dma");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.model.dma");if(!program)return program.status();
        ai_model_dma_program_=program.value();api_.glUseProgram(ai_model_dma_program_);
        api_.glUniform1i(api_.glGetUniformLocation(ai_model_dma_program_,"src"),0);
    }
    std::array<GLuint,2> targets{};
    for(unsigned eye=0;eye<2;++eye){
        auto target=importDma("ai.model.dma."+std::to_string(eye),storage->buffers[eye],true);
        if(!target)return target.status();targets[eye]=target.value();
    }
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"ai.model.dma");
        api_.glUseProgram(ai_model_dma_program_);api_.glActiveTexture(GL_TEXTURE0);
        for(unsigned eye=0;eye<2;++eye){
            api_.glBindTexture(GL_TEXTURE_2D,model[eye]);
            api_.glBindImageTexture(0,targets[eye],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            api_.glDispatchCompute(1440/16,96/4,1);
        }
        api_.glMemoryBarrier(GL_ALL_BARRIER_BITS);
        api_.glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
    }
    auto status=checkGl("Native model input packing");if(!status)return status;
    status=submitDmaWork(storage->completion,{&storage->buffers[0],&storage->buffers[1]});
    if(!status)return status;
    // The parent publishes ready only after the auxiliary CPU images succeed.
    submission.submitted=true;
    return Status::success();
}
