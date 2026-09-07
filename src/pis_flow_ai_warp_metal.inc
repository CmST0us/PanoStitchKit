R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Mesh {float4 position;float2 uv;};
struct Raster {float4 position [[position]];float2 uv;};
vertex Raster pano_ai_vertex(uint i [[vertex_id]],constant Mesh* v [[buffer(0)]]){return {v[i].position,v[i].uv};}
struct Pair {float4 a [[color(0)]];float4 b [[color(1)]];};
constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear);
fragment Pair pano_ai_warp(Raster in [[stage_in]],texture2d<float> flow [[texture(0)]],texture2d<float> a [[texture(1)]],texture2d<float> b [[texture(2)]],device const float* threshold [[buffer(0)]],constant float& sx [[buffer(1)]],constant float& sy [[buffer(2)]]) {
 float2 f=flow.sample(s,in.uv).xy;f.x*=sx;f.y*=sy;
 float t=threshold[int(in.position.x)],da=min(-f.y,t),db=max(f.y,-t);
 float aw=float(a.get_width()),ah=float(a.get_height()),bw=float(b.get_width()),bh=float(b.get_height());
 float ay=(ah+da)*in.uv.y,by=bh*in.uv.y+db*(1-in.uv.y);
 Pair out={float4(0),float4(0)};
 if(!(ay<0||ay>ah)){
  float ax=aw*in.uv.x+(-f.x)*in.uv.y;
  ax+=ax>aw?1-aw:0;
  out.a=a.sample(s,float2(ax/aw,clamp(ay,0.0f,ah)/ah));
 }
 if(!(by<0||by>bh)){
  float bx=bw*in.uv.x+f.x*(1-in.uv.y);
  bx+=bx>bw?1-bw:0;
  out.b=b.sample(s,float2(bx/bw,clamp(by,0.0f,bh)/bh));
 }
 return out;
}
kernel void pano_ai_threshold(texture2d<float> a [[texture(0)]],texture2d<float> b [[texture(1)]],device float* out [[buffer(0)]],uint x [[thread_position_in_grid]]) {
 uint h=a.get_height();if(x>=a.get_width())return;
 int bottom=0,top=int(h)-1;
 for(int y=int(h)-1;y>=0;--y)if(b.read(uint2(x,y)).a<0.5f){bottom=y+1;break;}
 for(int y=0;y<int(h);++y)if(a.read(uint2(x,y)).a<0.5f){top=max(y-1,0);break;}
 float gap=float(top-bottom),margin=(gap-45.0f)*0.5f;
 float size=float(h)+1.0e-6f;
 float first=margin/(1.0f-(float(top)-margin)/size)+1.0e-6f;
 float second=(size*margin)/(float(bottom)+margin)+1.0e-6f;
 out[x]=top-bottom<45?0.0f:min(min(first,second),float(h));
}
kernel void pano_ai_seam_blend(texture2d<float> a [[texture(0)]],texture2d<float> b [[texture(1)]],texture2d<float,access::write> out [[texture(2)]],device const int* last [[buffer(0)]],device const int* first [[buffer(1)]],device const int* seam [[buffer(2)]],uint2 p [[thread_position_in_grid]]) {
 if(p.x>=a.get_width()||p.y>=a.get_height())return;
 float margin=float(last[p.x]-first[p.x])*0.05f;
 float lo=float(first[p.x])+margin,hi=float(last[p.x])-margin;
 float start=max(min(float(seam[p.x]+55),hi)-110.0f,lo);
 int top=clamp(int(start),0,int(a.get_height())-1);
 float weight=1.0f;
 if(int(p.y)>=top){int bottom=clamp(int(min(start+110.0f,hi)),0,int(a.get_height())-1);bottom=bottom>top?bottom:top+1;
  weight=int(p.y)>bottom?0.0f:1.0f-float(int(p.y)-top)/float(bottom-top);
 }
 out.write(float4(mix(b.read(p).rgb,a.read(p).rgb,weight),1.0f),p);
}

float4 pano_ai_correct(float4 c,float3 gains,float3 edge,float alpha,uint row,uint effective,uint height,bool second,int device_type) {
 #pragma clang fp contract(off)
 if(device_type==1&&c.a<0.99f)return float4(0);
 float y=dot(c.rgb,float3(0.299f,0.587f,0.114f));
 float cb=fma(c.b-y,0.564f,0.5f);
 float cr=fma(c.r-y,0.713f,0.5f);
 float3 ycc=float3(y,cr,cb);
 // Native left and right branches round the gain product in different orders.
 float3 product=second?(gains*100.0f)*ycc:gains*(100.0f*ycc);
 float3 adjusted=clamp(product,0.0f,100.0f)*0.01f;
 float3 mixed=mix(ycc,adjusted,alpha);
 float weight;
 if(second){int offset=int(effective)-int(height)+int(row);weight=0.0f;if(offset>=0)weight=1.0f-clamp(float(offset)/float(effective),0.0f,1.0f);}
 else weight=clamp(float(row)/float(effective),0.0f,1.0f);
 float3 corrected=clamp(fma(weight,edge,mixed),0.0f,1.0f);
 float blue=fma(corrected.z-0.5f,1.7730495929718018f,corrected.x);
 float red=fma(corrected.y-0.5f,1.4025245904922485f,corrected.x);
 float green=fma(red,-0.299f,fma(blue,-0.114f,corrected.x))*1.7035775184631348f;
 return float4(red,green,blue,c.a);
}
kernel void pano_ai_compensate_blend(texture2d<float> a [[texture(0)]],texture2d<float> b [[texture(1)]],texture2d<float,access::write> out [[texture(2)]],
 constant float* va [[buffer(0)]],constant float* vb [[buffer(1)]],constant float* ga [[buffer(2)]],constant float* gb [[buffer(3)]],constant float* ea [[buffer(4)]],constant float* eb [[buffer(5)]],constant int& device_type [[buffer(6)]],constant int* last [[buffer(7)]],constant int* first [[buffer(8)]],constant int* seam [[buffer(9)]],uint2 p [[thread_position_in_grid]]) {
 if(p.x>=a.get_width()||p.y>=a.get_height())return;
 uint h=a.get_height(),w=a.get_width(),effective=h;
 if(float(w)*0.038f<float(h))effective=uint(float(h)*0.5f+float(w)*0.019f);
 float2 uv=(float2(p)+0.5f)/float2(w,h);
 float4 ca=pano_ai_correct(a.sample(s,uv),float3(ga[4*p.x],ga[4*p.x+1],ga[4*p.x+2]),float3(ea[3*p.x],ea[3*p.x+1],ea[3*p.x+2]),va[p.y],p.y,effective,h,false,device_type);
 float4 cb=pano_ai_correct(b.sample(s,uv),float3(gb[4*p.x],gb[4*p.x+1],gb[4*p.x+2]),float3(eb[3*p.x],eb[3*p.x+1],eb[3*p.x+2]),vb[p.y],p.y,effective,h,true,device_type);
 float margin=float(last[p.x]-first[p.x])*0.050000011920928955f;
 float lo=float(first[p.x])+margin,hi=float(last[p.x])-margin;
 float start=max(min(float(seam[p.x]+55),hi)-110.0f,lo);
 int top=clamp(int(start),0,int(a.get_height())-1);
 float weight=1.0f;
 if(int(p.y)>=top){int bottom=clamp(int(min(start+110.0f,hi)),0,int(a.get_height())-1);bottom=bottom>top?bottom:top+1;
  weight=int(p.y)>bottom?0.0f:1.0f-float(int(p.y)-top)/float(bottom-top);
 }
 out.write(float4(mix(cb.rgb,ca.rgb,weight),1.0f),p);
}
// Keep the native scalar struct layout and inline branch order: helper-based
// rewrites can change rounding at RGBA8 output boundaries.
struct PanoSeparateFactors {float y,cr,cb,gray;};
struct PanoSeparateEdge {float y,cr,cb;};
fragment Pair pano_ai_compensate_separate(Raster in [[stage_in]],texture2d<float> a [[texture(0)]],texture2d<float> b [[texture(1)]],texture1d<float> unused [[texture(2)]],constant float* va [[buffer(0)]],constant float* vb [[buffer(1)]],constant PanoSeparateFactors* ga [[buffer(2)]],constant PanoSeparateFactors* gb [[buffer(3)]],constant PanoSeparateEdge* ea [[buffer(4)]],constant PanoSeparateEdge* eb [[buffer(5)]],constant int& device_type [[buffer(6)]]) {
 uint w=a.get_width(),h=a.get_height(),effective=h;
 if(float(w)*.038f<float(h))effective=uint(float(h)*.5f+float(uint(float(w)*.019f)));
 uint2 p=uint2(float2(w,h)*in.uv);float4 ca=a.sample(s,in.uv),cb=b.sample(s,in.uv);float row=float(p.y);
 auto ha=ga[p.x],hb=gb[p.x];auto edgea=ea[p.x],edgeb=eb[p.x];Pair out;
 if(ca.a<0.990234375f&&(device_type==1||device_type==2))out.a=float4(0);
 else {float alpha=va[p.y];float y=dot(ca.rgb,float3(.299f,.587f,.114f));
  float cbb=(ca.b-y)*.564f+.5f,cr=(ca.r-y)*.713f+.5f;
  float3 ycc(y,cr,cbb),gains(ha.y,ha.cr,ha.cb);
  float3 adjusted=clamp((gains*100.0f)*ycc,0.0f,100.0f)*.01f;
  float3 mixed=mix(ycc,adjusted,alpha);float weight=clamp(row/float(effective),0.0f,1.0f);
  float3 corrected=clamp(weight*float3(edgea.y,edgea.cr,edgea.cb)+mixed,0.0f,1.0f);
  float blue=(corrected.z-.5f)*1.7730495929718018f+corrected.x,red=(corrected.y-.5f)*1.4025245904922485f+corrected.x;
  float green=((blue*(-.114f)+corrected.x)+red*(-.299f))*1.7035775184631348f;
  out.a=float4(red,green,blue,ca.a);
 }
 if(cb.a<0.990234375f&&(device_type==1||device_type==2))out.b=float4(0);
 else {float alpha=vb[p.y];float y=dot(cb.rgb,float3(.299f,.587f,.114f));
  float cbb=(cb.b-y)*.564f+.5f,cr=(cb.r-y)*.713f+.5f;
  float3 ycc(y,cr,cbb),gains(hb.y,hb.cr,hb.cb);
  float3 adjusted=clamp((gains*100.0f)*ycc,0.0f,100.0f)*.01f;
  float3 mixed=mix(ycc,adjusted,alpha);float weight=clamp(1.0f-clamp(float(effective-h+p.y)/float(effective),0.0f,1.0f),0.0f,1.0f);
  float3 corrected=clamp(weight*float3(edgeb.y,edgeb.cr,edgeb.cb)+mixed,0.0f,1.0f);
  float blue=(corrected.z-.5f)*1.7730495929718018f+corrected.x,red=(corrected.y-.5f)*1.4025245904922485f+corrected.x;
  float green=((blue*(-.114f)+corrected.x)+red*(-.299f))*1.7035775184631348f;
  out.b=float4(red,green,blue,cb.a);
 }
 return out;
}
kernel void pano_ai_boundaries(texture2d<float,access::read> upper [[texture(0)]],texture2d<float,access::read> lower [[texture(1)]],device int* left [[buffer(0)]],device int* right [[buffer(1)]],uint x [[thread_position_in_grid]]) {
 if(x>=upper.get_width())return;
 int h=int(upper.get_height());left[x]=h-1;right[x]=0;
 for(int y=h-1;y>=0;--y)if(lower.read(uint2(x,y)).a<.99f){right[x]=y+1;break;}
 for(int y=0;y<h;++y)if(upper.read(uint2(x,y)).a<.99f){left[x]=max(y-1,0);break;}
}
)METAL"
