// Synthetic full-frame encoder probe. No source video or model inputs.
#include <rk_mpi.h>
#include <rk_venc_cfg.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_meta.h>
#include <cstring>
#include <cstdint>
void check(MPP_RET r,const char* stage){if(r)throw std::runtime_error(std::string(stage)+" ret="+std::to_string(r));}
int main(int argc,char**argv){MppCtx ctx=nullptr;MppApi* api=nullptr;MppEncCfg cfg=nullptr;MppPacket packet=nullptr;MppFrame frame=nullptr;MppBufferGroup group=nullptr;MppBuffer input=nullptr,output=nullptr;FILE* file=nullptr;
try{if(argc!=3 || (std::string(argv[1])!="nv12" && std::string(argv[1])!="packed10"))throw std::runtime_error("usage: pano_mpp_encode_frame_probe nv12|packed10 output.hevc");
file=fopen(argv[2],"wbx");if(!file)throw std::runtime_error("output exists or cannot open");
check(mpp_create(&ctx,&api),"create");check(mpp_init(ctx,MPP_CTX_ENC,MPP_VIDEO_CodingHEVC),"init");
check(mpp_enc_cfg_init(&cfg),"cfg init");check(api->control(ctx,MPP_ENC_GET_CFG,cfg),"get cfg");
auto set=[&](const char*k,int v){check(mpp_enc_cfg_set_s32(cfg,k,v),k);};
bool ten=std::string(argv[1])=="packed10";
set("prep:width",128);set("prep:height",128);set("prep:hor_stride",ten?160:128);set("prep:ver_stride",128);set("prep:format",ten?MPP_FMT_YUV420SP_10BIT:MPP_FMT_YUV420SP);
MppPollType timeout=static_cast<MppPollType>(2000);check(api->control(ctx,MPP_SET_OUTPUT_TIMEOUT,&timeout),"output timeout");
set("rc:mode",MPP_ENC_RC_MODE_FIXQP);set("rc:fps_in_num",30);set("rc:fps_in_denom",1);set("rc:fps_out_num",30);set("rc:fps_out_denom",1);set("rc:gop",30);set("rc:qp_init",26);set("h265:profile",ten?2:1);
check(api->control(ctx,MPP_ENC_SET_CFG,cfg),"set cfg");
std::vector<unsigned char> bytes(65536);check(mpp_packet_init(&packet,bytes.data(),bytes.size()),"packet init");mpp_packet_set_length(packet,0);
check(api->control(ctx,MPP_ENC_GET_HDR_SYNC,packet),"get header");
auto write=[&](){auto length=mpp_packet_get_length(packet);if(fwrite(mpp_packet_get_pos(packet),1,length,file)!=length)throw std::runtime_error("write failed");};
write();mpp_packet_deinit(&packet);
check(mpp_buffer_group_get_internal(&group,static_cast<MppBufferType>(MPP_BUFFER_TYPE_DRM|MPP_BUFFER_FLAGS_CACHABLE)),"buffer group");
const unsigned stride=ten?160:128;const std::size_t frameSize=stride*128*3/2;
check(mpp_buffer_get(group,&input,frameSize),"input buffer");check(mpp_buffer_get(group,&output,1024*1024),"output buffer");
unsigned encoded=0;bool eos=false;
for(unsigned index=0;index<30;++index){
 check(mpp_buffer_sync_begin(input),"sync input begin");
 auto* bytes=static_cast<unsigned char*>(mpp_buffer_get_ptr(input));if(!bytes)throw std::runtime_error("input buffer not mapped");
 std::memset(bytes,0,frameSize);
 for(unsigned y=0;y<192;++y){
  if(!ten){for(unsigned x=0;x<128;++x)bytes[y*stride+x]=y<128?16+(x+index*7)%220:128;}
  else for(unsigned x=0;x<128;x+=4){
   std::uint64_t packed=0;for(unsigned lane=0;lane<4;++lane){unsigned value=y<128?64+((x+lane+index*7)%220)*4:512;packed|=std::uint64_t(value)<<(lane*10);}
   for(unsigned b=0;b<5;++b)bytes[y*stride+x/4*5+b]=static_cast<unsigned char>(packed>>(b*8));
  }
 }
 check(mpp_buffer_sync_end(input),"sync input end");
 check(mpp_frame_init(&frame),"frame init");mpp_frame_set_width(frame,128);mpp_frame_set_height(frame,128);
 mpp_frame_set_hor_stride(frame,stride);mpp_frame_set_ver_stride(frame,128);mpp_frame_set_fmt(frame,ten?MPP_FMT_YUV420SP_10BIT:MPP_FMT_YUV420SP);
 mpp_frame_set_pts(frame,index);mpp_frame_set_eos(frame,index==29);mpp_frame_set_buffer(frame,input);
 check(mpp_packet_init_with_buffer(&packet,output),"packet buffer");mpp_packet_set_length(packet,0);
 check(mpp_meta_set_packet(mpp_frame_get_meta(frame),KEY_OUTPUT_PACKET,packet),"output packet meta");
 check(api->encode_put_frame(ctx,frame),"put frame");mpp_frame_deinit(&frame);
 check(api->encode_get_packet(ctx,&packet),"get packet");
 if(!packet || !mpp_packet_get_length(packet))throw std::runtime_error("missing encoded frame");
 if(mpp_packet_is_partition(packet) && !mpp_packet_is_eoi(packet))throw std::runtime_error("unexpected split frame");
 if(mpp_packet_get_pts(packet)!=index)throw std::runtime_error("encoded PTS mismatch");
 eos=mpp_packet_get_eos(packet)!=0;if(eos!=(index==29))throw std::runtime_error("unexpected EOS state");
 write();++encoded;printf("frame=%u bytes=%zu pts=%lld eos=%d\n",index,mpp_packet_get_length(packet),static_cast<long long>(mpp_packet_get_pts(packet)),eos);
 mpp_packet_deinit(&packet);
}
if(fclose(file)){file=nullptr;throw std::runtime_error("close output failed");}file=nullptr;
printf("requested=%s encoded=%u eos=%d (verify actual bit depth with an independent decoder)\n",argv[1],encoded,eos);
mpp_enc_cfg_deinit(cfg);mpp_destroy(ctx);mpp_buffer_put(input);mpp_buffer_put(output);mpp_buffer_group_put(group);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());if(frame)mpp_frame_deinit(&frame);if(packet)mpp_packet_deinit(&packet);if(file)fclose(file);if(cfg)mpp_enc_cfg_deinit(cfg);if(ctx)mpp_destroy(ctx);if(input)mpp_buffer_put(input);if(output)mpp_buffer_put(output);if(group)mpp_buffer_group_put(group);return 1;}}
