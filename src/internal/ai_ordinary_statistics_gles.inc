// Runs once for this program/context before relying on native float UNORM8.
Status GlesComputeBackend::validateOrdinaryNormalization() {
    struct Scratch {
        GlApi& api;GLuint texture=0,buffer=0;bool mapped=false;
        ~Scratch(){if(mapped)api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,0);api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            if(buffer)api.glDeleteBuffers(1,&buffer);if(texture)api.glDeleteTextures(1,&texture);}
    } scratch{api_};
    std::array<std::uint8_t,256*4> pixels{};
    for(unsigned x=0;x<256;++x)for(unsigned c=0;c<4;++c)pixels[x*4+c]=(x+c*31)%256;
    api_.glGenTextures(1,&scratch.texture);api_.glActiveTexture(GL_TEXTURE0);
    api_.glBindTexture(GL_TEXTURE_2D,scratch.texture);api_.glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,256,1);
    api_.glPixelStorei(GL_UNPACK_ALIGNMENT,1);api_.glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
    api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,256,1,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    api_.glActiveTexture(GL_TEXTURE0+1);api_.glBindTexture(GL_TEXTURE_2D,scratch.texture);
    api_.glGenBuffers(1,&scratch.buffer);api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,scratch.buffer);
    api_.glBufferData(GL_SHADER_STORAGE_BUFFER,256*8*4,nullptr,GL_STREAM_READ);
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,scratch.buffer);api_.glUseProgram(ai_ordinary_program_);
    const auto uniform=[&](const char* name){return api_.glGetUniformLocation(ai_ordinary_program_,name);};
    api_.glUniform1i(uniform("first_image"),0);api_.glUniform1i(uniform("second_image"),1);
    api_.glUniform1ui(uniform("width"),256);api_.glUniform1i(uniform("height"),1);
    api_.glUniform1i(uniform("source_flipped"),0);api_.glUniform1i(uniform("phase"),4);
    api_.glDispatchCompute(4,1,1);api_.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    auto status=checkGl("Ordinary UNORM validation dispatch");if(!status)return status;
    const auto* mapped=api_.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,256*8*4,GL_MAP_READ_BIT);
    scratch.mapped=mapped!=nullptr;
    status=checkGl("Ordinary UNORM validation mapping");if(!status)return status;
    if(!mapped)return Status::error(ErrorCode::io_error,"Cannot map ordinary UNORM validation");
    std::array<float,256*8> values{};std::memcpy(values.data(),mapped,sizeof(values));
    const auto intact=api_.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);scratch.mapped=false;
    status=checkGl("Ordinary UNORM validation unmapping");if(!status)return status;
    if(!intact)return Status::error(ErrorCode::io_error,"Ordinary UNORM validation storage invalidated");
    for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<4;++c)for(unsigned x=0;x<256;++x){
        const float expected=float(pixels[x*4+c])/255.f;
        if(std::memcmp(&expected,&values[(eye*4+c)*256+x],4))
            return Status::error(ErrorCode::unsupported,"GLES float UNORM8 does not match ordinary statistics normalization");
    }
    return Status::success();
}
Status GlesComputeBackend::dispatchOrdinaryStatistics(const std::array<GLuint,2>& textures,
    std::size_t w,std::size_t h,std::array<float,2> thresholds) {
    if(!ai_ordinary_program_){
        auto shader=compileShader(GL_COMPUTE_SHADER,glesOrdinaryStatisticsShader,"ai.ordinary.statistics");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.ordinary.statistics");if(!program)return program.status();
        ai_ordinary_program_=program.value();
    }
    if(!ai_ordinary_normalization_valid_){auto status=validateOrdinaryNormalization();if(!status)return status;
        ai_ordinary_normalization_valid_=true;}
    struct Binding {
        GlApi& api;
        ~Binding(){for(unsigned i=0;i<3;++i)api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,0);
            api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);}
    } binding{api_};
    if(!ai_ordinary_buffers_[0])api_.glGenBuffers(3,ai_ordinary_buffers_);
    if(ai_ordinary_table_height_!=h || ai_ordinary_thresholds_!=thresholds){
        const auto table=makeGlesOrdinaryStatisticsTable(h,thresholds);
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_ordinary_buffers_[0]);
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,table.size()*4,table.data(),GL_STATIC_DRAW);
        auto status=checkGl("Ordinary statistics table allocation");if(!status)return status;
        ai_ordinary_table_height_=h;ai_ordinary_thresholds_=thresholds;
    }
    const auto raw_bytes=w*(87+h)*4,compact_bytes=(w*39+3072)*4;
    if(ai_ordinary_raw_bytes_!=raw_bytes){
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_ordinary_buffers_[1]);
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,raw_bytes,nullptr,GL_STREAM_READ);
        auto status=checkGl("Ordinary statistics scratch allocation");if(!status)return status;ai_ordinary_raw_bytes_=raw_bytes;
    }
    if(ai_ordinary_compact_bytes_!=compact_bytes){
        api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_ordinary_buffers_[2]);
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,compact_bytes,nullptr,GL_STREAM_READ);
        auto status=checkGl("Ordinary statistics compact allocation");if(!status)return status;ai_ordinary_compact_bytes_=compact_bytes;
    }
    api_.glUseProgram(ai_ordinary_program_);
    const auto uniform=[&](const char* name){return api_.glGetUniformLocation(ai_ordinary_program_,name);};
    api_.glUniform1i(uniform("first_image"),0);api_.glUniform1i(uniform("second_image"),1);
    api_.glUniform1ui(uniform("width"),w);api_.glUniform1i(uniform("height"),h);
    api_.glUniform1i(uniform("red_channel"),0);api_.glUniform1i(uniform("source_flipped"),1);
    const auto a=ordinaryRatioBoundary(2.2f),b=ordinaryRatioBoundary(halfRound(1.3f)),c=ordinaryRatioBoundary(halfRound(.3f));
    api_.glUniform3f(uniform("ratio_midpoints"),a.midpoint,b.midpoint,c.midpoint);
    api_.glUniform3i(uniform("ratio_ties_up"),a.ties_up,b.ties_up,c.ties_up);
    for(unsigned eye=0;eye<2;++eye){api_.glActiveTexture(GL_TEXTURE0+eye);api_.glBindTexture(GL_TEXTURE_2D,textures[eye]);}
    for(unsigned i=0;i<3;++i)api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,ai_ordinary_buffers_[i]);
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"ai.ordinary.statistics");
        for(unsigned phase=0;phase<4;++phase){
            api_.glUniform1i(uniform("phase"),phase);
            api_.glDispatchCompute((std::max<std::size_t>(w,64)+63)/64,phase==2?8:phase==3?49:1,1);
            api_.glMemoryBarrier(phase==3?GL_BUFFER_UPDATE_BARRIER_BIT:GL_SHADER_STORAGE_BARRIER_BIT);
        }
    }
    return checkGl("Ordinary statistics dispatch");
}
Result<DjiPreparedOrdinaryStatistics> GlesComputeBackend::readOrdinaryStatistics(
    std::size_t w,std::size_t h,std::array<float,2> thresholds) {
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_ordinary_buffers_[2]);
    struct Mapping {GlApi& api;bool mapped=false;
        ~Mapping(){if(mapped)api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);}
    } mapping{api_};
    const auto* data=static_cast<const std::uint32_t*>(api_.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,ai_ordinary_compact_bytes_,GL_MAP_READ_BIT));
    mapping.mapped=data!=nullptr;auto status=checkGl("Ordinary statistics mapping");if(!status)return status;
    if(!data)return Status::error(ErrorCode::io_error,"Cannot map ordinary statistics");
    auto result=unpackGlesOrdinaryStatistics(data,w,h,thresholds,ai_ordinary_words_);
    const auto intact=api_.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);mapping.mapped=false;
    status=checkGl("Ordinary statistics unmapping");if(!status)return status;
    if(!intact)return Status::error(ErrorCode::io_error,"Ordinary statistics storage invalidated");
    return result;
}
