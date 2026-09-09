// Configuration/SPS probe only: successful execution does not prove frame encoding support.
#include <rk_mpi.h>
#include <rk_venc_cfg.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
void check(MPP_RET r,const char* stage){if(r)throw std::runtime_error(std::string(stage)+" ret="+std::to_string(r));}
int main(int argc,char**argv){MppCtx ctx=nullptr;MppApi* api=nullptr;MppEncCfg cfg=nullptr;MppPacket packet=nullptr;
try{if(argc!=3 || (std::string(argv[1])!="nv12" && std::string(argv[1])!="packed10"))throw std::runtime_error("usage: pano_mpp_encode_header_probe nv12|packed10 header.hevc");
check(mpp_create(&ctx,&api),"create");check(mpp_init(ctx,MPP_CTX_ENC,MPP_VIDEO_CodingHEVC),"init");
check(mpp_enc_cfg_init(&cfg),"cfg init");check(api->control(ctx,MPP_ENC_GET_CFG,cfg),"get cfg");
auto set=[&](const char*k,int v){check(mpp_enc_cfg_set_s32(cfg,k,v),k);};
bool ten=std::string(argv[1])=="packed10";
set("prep:width",128);set("prep:height",128);set("prep:hor_stride",ten?160:128);set("prep:ver_stride",128);set("prep:format",ten?MPP_FMT_YUV420SP_10BIT:MPP_FMT_YUV420SP);
set("rc:mode",MPP_ENC_RC_MODE_FIXQP);set("rc:fps_in_num",30);set("rc:fps_in_denom",1);set("rc:fps_out_num",30);set("rc:fps_out_denom",1);set("rc:gop",30);set("rc:qp_init",26);set("h265:profile",ten?2:1);
check(api->control(ctx,MPP_ENC_SET_CFG,cfg),"set cfg");
std::vector<unsigned char> bytes(65536);check(mpp_packet_init(&packet,bytes.data(),bytes.size()),"packet init");mpp_packet_set_length(packet,0);
check(api->control(ctx,MPP_ENC_GET_HDR_SYNC,packet),"get header");
auto f=fopen(argv[2],"wbx");if(!f)throw std::runtime_error("output exists or cannot open");auto n=mpp_packet_get_length(packet);auto written=fwrite(mpp_packet_get_pos(packet),1,n,f);fclose(f);if(written!=n)throw std::runtime_error("write failed");
printf("requested=%s header_bytes=%zu (configuration/header only, not encode validation)\n",argv[1],n);
mpp_packet_deinit(&packet);mpp_enc_cfg_deinit(cfg);mpp_destroy(ctx);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());if(packet)mpp_packet_deinit(&packet);if(cfg)mpp_enc_cfg_deinit(cfg);if(ctx)mpp_destroy(ctx);return 1;}}
