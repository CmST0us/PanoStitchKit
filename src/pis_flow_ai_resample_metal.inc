R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Mesh {float4 position;float2 textureCoordinate;};
struct Raster {float4 position [[position]];float2 textureCoordinate;};
vertex Raster pano_ai_vertex(uint i [[vertex_id]],constant Mesh* vertices [[buffer(0)]]) {
 return {vertices[i].position,vertices[i].textureCoordinate};
}
struct Pair {float4 a [[color(0)]];float4 b [[color(1)]];};
constexpr sampler linearSampler(coord::normalized,address::clamp_to_edge,filter::linear);
fragment Pair pano_ai_linear(Raster in [[stage_in]],texture2d<half> a [[texture(0)]],texture2d<half> b [[texture(1)]]) {
 return {float4(a.sample(linearSampler,in.textureCoordinate)),float4(b.sample(linearSampler,in.textureCoordinate))};
}
constant float weights[5][5]={
 {0.0144195556640625f,0.0280914306640625f,0.035064697265625f,0.0280914306640625f,0.0144195556640625f},
 {0.0280914306640625f,0.0546875f,0.06829833984375f,0.0546875f,0.0280914306640625f},
 {0.035064697265625f,0.06829833984375f,0.0853271484375f,0.06829833984375f,0.035064697265625f},
 {0.0280914306640625f,0.0546875f,0.06829833984375f,0.0546875f,0.0280914306640625f},
 {0.0144195556640625f,0.0280914306640625f,0.035064697265625f,0.0280914306640625f,0.0144195556640625f}
};
fragment Pair pano_ai_gaussian(Raster in [[stage_in]],texture2d<float> a [[texture(0)]],texture2d<float> b [[texture(1)]]) {
 float2 size=float2(a.get_width(),a.get_height());
 float4 centerA=a.sample(linearSampler,in.textureCoordinate),centerB=b.sample(linearSampler,in.textureCoordinate);
 float3 x=0,y=0;
 for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
  float2 p=float2(dx,dy)/size+in.textureCoordinate;float w=weights[dy+2][dx+2];
  x=a.sample(linearSampler,p).rgb*w+x;y=b.sample(linearSampler,p).rgb*w+y;
 }
 return {float4(x,centerA.a),float4(y,centerB.a)};
}
)METAL"
