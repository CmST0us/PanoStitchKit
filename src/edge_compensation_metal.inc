R"METAL(
kernel void pano_edge_mask(texture2d<half,access::read> left [[texture(0)]],texture2d<half,access::read> right [[texture(1)]],texture2d<half,access::write> output [[texture(2)]],constant float& threshold [[buffer(0)]],uint2 p [[thread_position_in_grid]]) {
 if(p.x>=left.get_width()||p.y>=left.get_height())return;
 half4 a=left.read(p),b=right.read(p);half3 difference=abs(a.rgb-b.rgb);
 float3 d=float3(difference);bool l=a.a>half(0.99f),r=b.a>half(0.99f);
 bool match=l&&r&&max(d.x,max(d.y,d.z))<=threshold;
 output.write(half4(half(l),half(r),half(match),half(0)),p);
}
kernel void pano_edge_scatter(texture2d<float,access::read> input [[texture(0)]],device uint* l [[buffer(0)]],device uint* r [[buffer(1)]],device uint* matches [[buffer(2)]],uint x [[thread_position_in_grid]]) {
 float4 v=input.read(uint2(x,0));l[x]=uint(v.x);r[x]=uint(v.y);matches[x]=uint(v.z);
}

// 1.2.11 EdgeStatLightInfoShader. Fixed native plane stride, half running sums.
kernel void pano_edge_light(texture2d<half,access::read> image [[texture(0)]],texture2d<half,access::read> mask [[texture(1)]],device const int* left [[buffer(0)]],device const int* right [[buffer(1)]],device float* forward [[buffer(2)]],device float* reverse [[buffer(3)]],device atomic_int* histogram [[buffer(4)]],device float* infos [[buffer(5)]],constant int& eye [[buffer(6)]],uint3 position [[thread_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint3 group [[threads_per_threadgroup]]) {
 uint x=position.x;if(x>=image.get_width())return;
 threadgroup atomic_int localHist[1024];
 for(uint i=tid;i<1024;i+=group.x)atomic_store_explicit(localHist+i,0,memory_order_relaxed);
 // Native lacks this barrier and can lose bins when another SIMD group clears late.
 threadgroup_barrier(mem_flags::mem_threadgroup);
 int h=int(image.get_height()),overlap=max(left[x]-h+right[x],0);
 int start=clamp(h-right[x],0,h),end=clamp(left[x],0,h),lo=start,hi=end;
 float missing=1.0f-float(overlap)/float(h);
 if(eye==0&&missing>.3f)lo=clamp(start-int(ceil(float(h)*.05f)),0,h);
 else if(eye!=0&&missing>.3f)hi=clamp(end+int(ceil(float(h)*.05f)),0,h);
 if(missing>1e-4f){lo=clamp(start+4,0,h);hi=clamp(end-4,0,h);}
 float invSpan=overlap>1?1.0f/(float(overlap)-1.0f):0.0f;
 float edge=overlap>0?max(.1f,4.0f/float(overlap)):.1f;
 int block=clamp(int(x)/max(int(image.get_width())/64,1),0,63);
 int counts[8]={};half ys[8]={},crs[8]={},cbs[8]={};float luminance=0;
 for(int y=lo;y<hi;++y){
  float4 p=float4(image.read(uint2(x,y)));if(p.a<.99f)continue;
  float t=overlap>1?clamp((float(y)-float(start))*invSpan,0.0f,1.0f):0.0f;
  float valid=1.0f;if(missing<.3f||(t>.1f&&t<.9f))valid=float(mask.read(uint2(x,y)).r);
  if(!(valid>.5f))continue;
  float Y=dot(p.rgb,float3(.299f,.587f,.114f));half3 color=half3(Y,(p.r-Y)*.713f+.5f,(p.b-Y)*.564f+.5f);
  if(t<edge){++counts[0];ys[0]+=color.x;crs[0]+=color.y;cbs[0]+=color.z;}
  if(t<.3f){++counts[1];ys[1]+=color.x;crs[1]+=color.y;cbs[1]+=color.z;}
  if(t>=.05f&&t<.35f){++counts[2];ys[2]+=color.x;crs[2]+=color.y;cbs[2]+=color.z;}
  if(t>=.2f&&t<.6f){++counts[3];ys[3]+=color.x;crs[3]+=color.y;cbs[3]+=color.z;}
  if(t>=.4f&&t<.8f){++counts[4];ys[4]+=color.x;crs[4]+=color.y;cbs[4]+=color.z;}
  if(t>=.65f&&t<.95f){++counts[5];ys[5]+=color.x;crs[5]+=color.y;cbs[5]+=color.z;}
  if(t>=.7f){++counts[6];ys[6]+=color.x;crs[6]+=color.y;cbs[6]+=color.z;}
  if(t>=1.0f-edge){++counts[7];ys[7]+=color.x;crs[7]+=color.y;cbs[7]+=color.z;}
  if(t>=.3f&&t<.7f){luminance+=float(color.x);int bin=clamp(int(Y*15.0f+.5f),0,15);atomic_fetch_add_explicit(localHist+block*16+bin,1,memory_order_relaxed);}
 }
 for(uint r=0;r<8;++r){infos[r*1920+x]=float(ys[r]);infos[(8+r)*1920+x]=float(crs[r]);infos[(16+r)*1920+x]=float(cbs[r]);infos[(24+r)*1920+x]=float(counts[r]);}
 float curve=luminance*255.0f/(float(overlap)*.4f+1e-5f);forward[x]=curve;reverse[image.get_width()-1-x]=curve;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint i=tid;i<1024;i+=group.x){int n=atomic_load_explicit(localHist+i,memory_order_relaxed);if(n>0)atomic_fetch_add_explicit(histogram+i,n,memory_order_relaxed);}
}
)METAL"
