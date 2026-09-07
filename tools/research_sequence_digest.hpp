#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
// Capture selection never skips processing: preceding frames still establish
// the original temporal state. Frame numbers remain absolute, starting at zero.
inline bool sequenceCaptureFrame(unsigned frame){
 const char* first=std::getenv("PSK_CAPTURE_FROM");
 const char* last=std::getenv("PSK_CAPTURE_THROUGH");
 if(!first&&!last)return true;
 if(!first||!last)throw std::runtime_error("Capture range needs both endpoints");
 const auto begin=std::stoul(first),end=std::stoul(last);
 if(begin>end)throw std::runtime_error("Invalid capture range");
 return frame>=begin&&frame<=end;
}
// Research only. SHA-256 of complete raw frame bytes, with explicit provenance.
inline void sequenceDigest(std::ofstream& out,const char* kind,unsigned frame,int eye,const void* data,std::size_t size){
 if(!out.is_open())return;
 if(size>UINT32_MAX)throw std::runtime_error("Digest frame exceeds CommonCrypto size limit");
 unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data,CC_LONG(size),digest);
 std::ostringstream hash;for(auto v:digest)hash<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);
 out<<"{\"kind\":\""<<kind<<"\",\"frame\":"<<frame<<",\"eye\":"<<eye<<",\"bytes\":"<<size<<",\"sha256\":\""<<hash.str()<<"\"}\n"<<std::flush;
 if(!out)throw std::runtime_error("Digest manifest write failed");
}
