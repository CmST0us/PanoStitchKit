R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void pano_ai_motion(texture2d<half,access::read> a [[texture(0)]],
 texture2d<half,access::read> b [[texture(1)]],
 texture2d<half,access::read_write> pa [[texture(2)]],
 texture2d<half,access::read_write> pb [[texture(3)]],
 texture2d<float,access::write> ml [[texture(4)]],
 texture2d<float,access::write> mr [[texture(5)]], uint2 p [[thread_position_in_grid]]) {
 half4 ca=a.read(p), cb=b.read(p), xa=pa.read(p), xb=pb.read(p);
 half da0=abs(ca.r-xa.r), da1=abs(ca.g-xa.g), da2=abs(ca.b-xa.b);
 half db0=abs(cb.r-xb.r), db1=abs(cb.g-xb.g), db2=abs(cb.b-xb.b);
 half da=half(da1+da0)+da2, db=half(db1+db0)+db2;
 float motion=min(1.0f,max(float(da)*0.637499988079071f,float(db)*0.637499988079071f));
 ml.write(float4(motion),p); mr.write(float4(motion),p);
 pa.write(a.read(p),p); pb.write(b.read(p),p);
}
kernel void pano_ai_fused_ema(texture2d<float,access::read> ml [[texture(0)]],
 texture2d<float,access::read> mr [[texture(1)]],
 texture2d<float,access::read_write> previous [[texture(2)]],
 texture2d<float,access::read_write> current [[texture(3)]],uint2 p [[thread_position_in_grid]]) {
 // Explicit contractions match the 1.2.11 native GPU rounding order.
 #pragma clang fp contract(off)
 int height=int(ml.get_height());
 float cap=(int(p.y)<height/4 || int(p.y)>(height*3)/4) ? 0.5f : 0.8f;
 float motion=max(ml.read(p).r,mr.read(p).r);
 float4 value=current.read(p);
 float alpha=clamp(fma(-(motion*4.0f),abs(value.y),1.0f),0.1f,cap);
 float4 filtered=fma(float4(previous.read(p).xy,0,0),float4(alpha),(1.0f-alpha)*float4(value.xy,0,0));
 current.write(filtered,p); previous.write(filtered,p);
}
kernel void pano_ai_resize(texture2d<float,access::read> input [[texture(0)]],
 texture2d<float,access::write> output [[texture(1)]],constant float& sx [[buffer(0)]],
 constant float& sy [[buffer(1)]],uint2 p [[thread_position_in_grid]]) {
 int w=int(input.get_width()),h=int(input.get_height());
 float px=(float(p.x)+0.5f)*float(w)/float(output.get_width())-0.5f;
 float py=(float(p.y)+0.5f)*float(h)/float(output.get_height())-0.5f;
 int x=int(floor(px)),y=int(floor(py));float4 value;
 if(x<0||y<0||x>=w||y>=h) value=input.read(uint2(clamp(x,0,w-1),clamp(y,0,h-1)));
 else {
  float dx=px-float(x),dy=py-float(y);
  float a=(1.0f-dx)*(1.0f-dy),b=(1.0f-dy)*dx,c=(1.0f-dx)*dy,d=dx*dy;
  int x1=min(x+1,w-1),y1=min(y+1,h-1);
  value=a*input.read(uint2(x,y))+b*input.read(uint2(x1,y));
  value=value+c*input.read(uint2(x,y1));value=value+d*input.read(uint2(x1,y1));
 }
 value.x*=sx;value.y*=sy;output.write(value,p);
}
kernel void pano_ai_pack(texture2d<float,access::read> input [[texture(0)]],
 device float* output [[buffer(2)]],uint2 p [[thread_position_in_grid]]) {
 uint w=input.get_width(),h=input.get_height();if(p.x>=w||p.y>=h)return;
 float4 value=input.read(p);uint i=p.y*w+p.x,plane=w*h;
 output[i]=value.a>0.5f?value.r*255.0f:0.0f;
 output[i+plane]=value.a>0.5f?value.g*255.0f:0.0f;
 output[i+plane*2]=value.a>0.5f?value.b*255.0f:0.0f;
}
)METAL"
