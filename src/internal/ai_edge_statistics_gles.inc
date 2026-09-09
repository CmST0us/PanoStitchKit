// Optional bounded statistics collection from already-resident RGBA8 blur
// targets. Only the packed statistics cross the CPU boundary; no texture upload.
Status GlesComputeBackend::dispatchEdgeStatistics(const std::array<GLuint,2>& textures,
    std::size_t w,std::size_t h,float threshold) {
    if(!ai_edge_program_){
        auto shader=compileShader(GL_COMPUTE_SHADER,glesEdgeStatisticsShader,"ai.edge.statistics");
        if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.edge.statistics");if(!program)return program.status();
        ai_edge_program_=program.value();
    }
    struct Binding {
        GlApi& api;
        ~Binding(){api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
            api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,0);api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);}
    } binding{api_};
    if(!ai_edge_tables_)api_.glGenBuffers(1,&ai_edge_tables_);
    if(ai_edge_table_height_!=h || ai_edge_table_threshold_!=threshold){
        const auto table=makeGlesEdgeStatisticsTables(h,threshold);
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_edge_tables_);
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,table.size()*sizeof(std::uint32_t),table.data(),GL_STATIC_DRAW);
        auto status=checkGl("Edge statistics table allocation");if(!status)return status;
        ai_edge_table_height_=h;ai_edge_table_threshold_=threshold;
    }
    if(!ai_edge_output_)api_.glGenBuffers(1,&ai_edge_output_);
    const auto bytes=w*103*sizeof(std::uint32_t);
    if(ai_edge_output_bytes_!=bytes){
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_edge_output_);
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,nullptr,GL_STREAM_READ);
        auto status=checkGl("Edge statistics output allocation");if(!status)return status;
        ai_edge_output_bytes_=bytes;
    }
    api_.glUseProgram(ai_edge_program_);
    for(unsigned eye=0;eye<2;++eye){api_.glActiveTexture(GL_TEXTURE0+eye);api_.glBindTexture(GL_TEXTURE_2D,textures[eye]);}
    const auto uniform=[&](const char* name){return api_.glGetUniformLocation(ai_edge_program_,name);};
    api_.glUniform1i(uniform("first_image"),0);api_.glUniform1i(uniform("second_image"),1);
    api_.glUniform1ui(uniform("width"),w);api_.glUniform1i(uniform("height"),h);
    // Blur targets are physical RGBA, bottom-up. The ordinary CPU readback
    // separately swizzles BGRA; applying that swizzle here would swap colors.
    api_.glUniform1i(uniform("red_channel"),0);api_.glUniform1i(uniform("source_flipped"),1);
    api_.glUniform1f(uniform("alpha_threshold"),halfRound(.99f));
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,ai_edge_tables_);
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,ai_edge_output_);
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"ai.edge.statistics");
        api_.glUniform1i(uniform("phase"),0);
        api_.glDispatchCompute((w+63)/64,1,1);api_.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        api_.glUniform1i(uniform("phase"),1);
        api_.glDispatchCompute((w+63)/64,18,1);api_.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    }
    return checkGl("Edge statistics dispatch");
}
Result<DjiPreparedEdgeStatistics> GlesComputeBackend::readEdgeStatistics(std::size_t w,std::size_t h,float threshold) {
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_edge_output_);
    struct Mapping {
        GlApi& api;bool mapped=false;
        ~Mapping(){if(mapped)api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);}
    } mapping{api_};
    const auto* data=static_cast<const std::uint32_t*>(api_.glMapBufferRange(
        GL_SHADER_STORAGE_BUFFER,0,ai_edge_output_bytes_,GL_MAP_READ_BIT));
    mapping.mapped=data!=nullptr;
    auto status=checkGl("Edge statistics mapping");if(!status)return status;
    if(!data)return Status::error(ErrorCode::io_error,"Edge statistics mapping returned null");
    auto input=unpackGlesEdgeStatistics(data,w,ai_edge_bins_);
    const auto intact=api_.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);mapping.mapped=false;
    status=checkGl("Edge statistics unmapping");if(!status)return status;
    if(!intact)return Status::error(ErrorCode::io_error,"Edge statistics storage invalidated");
    return DjiPreparedEdgeStatistics{w,h,threshold,std::move(input)};
}
