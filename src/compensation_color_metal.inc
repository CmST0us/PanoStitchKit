R"METAL(
struct PanoHistInfo {
 uint2 bounds[64];float similarity[64],peak[64],mean_left[64],mean_right[64];int classes[64];
};
// Four planes: left all, left interior, right interior, right all.
kernel void pano_compensation_color(texture2d<float,access::read> a [[texture(0)]],
 texture2d<float,access::read> b [[texture(1)]],texture2d<float,access::read> mask [[texture(2)]],
 device int* counts [[buffer(0)]],device float* ys [[buffer(1)]],
 device float* crs [[buffer(2)]],device float* cbs [[buffer(3)]],
 device const int* valid_left [[buffer(4)]],device const int* valid_right [[buffer(5)]],
 device const PanoHistInfo& info [[buffer(6)]],device const int* columns [[buffer(7)]],uint x [[thread_position_in_grid]]){
 uint w=a.get_width();if(x>=w)return;
 int h=int(a.get_height()),start=h-valid_right[x],end=valid_left[x],block=columns[x];
 float overlap=saturate(float(end-start)/float(h));
 bool accept=info.peak[block]>=0.99f&&info.similarity[block]>=0.75f&&
  abs(info.mean_left[block]-info.mean_right[block])<0.3f&&overlap>0.95f&&info.classes[block]!=4;
 float4 n=0;half3 sums[4]={half3(0),half3(0),half3(0),half3(0)};
 for(int row=start;row<end;++row){
  uint2 p(x,row);float4 l=a.read(p),r=b.read(p);
  bool vl=!(l.a<float(half(0.99f))),vr=!(r.a<float(half(0.99f)));
  if(!(mask.read(p).r>0.5f||accept))continue;
  float3 rgb_l=l.rgb*float(vl),rgb_r=r.rgb*float(vr);
  float yl=dot(rgb_l,float3(0.299f,0.587f,0.114f)),yr=dot(rgb_r,float3(0.299f,0.587f,0.114f));
  float3 ycc_l(yl,(rgb_l.r-yl)*0.713f+0.5f,(rgb_l.b-yl)*0.564f+0.5f);
  float3 ycc_r(yr,(rgb_r.r-yr)*0.713f+0.5f,(rgb_r.b-yr)*0.564f+0.5f);
  if(vl&&vr&&row>=start+4&&row<end-4){n.y+=1;n.z+=1;sums[1]=half3(float3(sums[1])+ycc_l);sums[2]=half3(float3(sums[2])+ycc_r);}
  if(vl){n.x+=1;sums[0]=half3(float3(sums[0])+ycc_l);}
  if(vr){n.w+=1;sums[3]=half3(float3(sums[3])+ycc_r);}
 }
 for(unsigned plane=0;plane<4;++plane){uint i=x+plane*w;counts[i]=int(n[plane]);ys[i]=float(sums[plane].x);crs[i]=float(sums[plane].y);cbs[i]=float(sums[plane].z);}
}
)METAL"
