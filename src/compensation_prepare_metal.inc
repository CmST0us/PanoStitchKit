R"METAL(
// DJI Studio 1.2.11 CropResizeBilinearShader, reconstructed from AIR.
kernel void pano_compensation_crop(texture2d<half> input [[texture(0)]],
 texture2d<half,access::write> output [[texture(1)]],
 constant uint& top [[buffer(0)]],constant uint& roi_height [[buffer(1)]],
 uint2 p [[thread_position_in_grid]]) {
 float u=(float(p.x)+0.5f)/float(output.get_width());
 float v=(float(top)+(float(roi_height)*(float(p.y)+0.5f))/float(output.get_height()))/float(input.get_height());
 output.write(input.sample(s,float2(u,v)),p);
}
)METAL"
