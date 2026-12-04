#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D first_image;
uniform highp sampler2D second_image;
uniform uint w,h;
uniform int swap_rb;
uniform float masked,valid,edge_threshold,inverse_height;
layout(std430,binding=0) buffer Output { uint o[]; };
layout(std430,binding=1) buffer Mask { uint mask[]; };
layout(std430,binding=2) readonly buffer Tables { float table[]; };
layout(std430,binding=3) readonly buffer Geometry { int geom[]; };
float halfRound(float v) { return unpackHalf2x16(packHalf2x16(vec2(v,0))).x; }
vec3 halfRound3(vec3 v) { return vec3(halfRound(v.x),halfRound(v.y),halfRound(v.z)); }
vec4 pixel(int eye,uint x,int y,bool halfNorm) {
    vec4 p=eye==0?texelFetch(first_image,ivec2(x,int(h)-1-y),0):texelFetch(second_image,ivec2(x,int(h)-1-y),0);
    if(swap_rb!=0) p=p.bgra;
    uvec4 b=uvec4(roundEven(p*255.0));
    uint off=halfNorm?0u:256u;
    return vec4(table[off+b.r],table[off+b.g],table[off+b.b],table[off+b.a]);
}
float y709(vec4 p) { return fma(p.b,.0722,fma(p.g,.7152,p.r*.2126)); }
vec3 ycc(vec4 p) {
    precise float y=fma(p.b,.114,fma(p.g,.587,p.r*.299));
    return vec3(y,fma(p.r-y,.713,.5),fma(p.b-y,.564,.5));
}
void putFloat(uint at,float v) { o[at]=floatBitsToUint(v); }
void histogram(uint x) {
    int ca=0,cb=0,n=0,edge_matches=0,H=int(h);
    float alpha=halfRound(.99);
    for(int y=0;y<H;++y) { ca+=int(pixel(0,x,y,true).a>alpha); cb+=int(pixel(1,x,y,true).a>alpha); }
    o[x]=uint(ca);o[w+x]=uint(cb);
    bool restricted=H-cb<ca-H/10;
    int lo=clamp(restricted?H-cb:0,0,H),hi=clamp(restricted?ca:H,lo,H);
    precise float factor=halfRound(clamp(1.0-float(max(ca+cb-H,0))/float(H),0.0,.2)*5.0);
    precise float threshold=halfRound(fma(halfRound(halfRound(masked)-halfRound(valid)),factor,halfRound(valid)));
    int bins[48]; for(int k=0;k<48;++k) bins[k]=0;
    precise vec4 sums=vec4(0);
    for(int y=0;y<H;++y) {
        uint at=uint(y)*w+x;mask[at]=0u;
        vec4 a=pixel(0,x,y,true),b=pixel(1,x,y,true);
        vec3 delta=abs(halfRound3(a.rgb-b.rgb));float diff=max(delta.r,max(delta.g,delta.b));
        edge_matches+=int(a.a>alpha&&b.a>alpha&&diff<=edge_threshold);
        bool va=y>=lo&&y<hi&&a.a>=alpha,vb=y>=lo&&y<hi&&b.a>=alpha;
        float ya=0.0,yb=0.0;
        if(va) { ya=y709(a);bins[clamp(int(fma(ya,23.0,.5)),0,23)]++;sums.x+=ya;sums.y+=1.0; }
        if(vb) { yb=y709(b);bins[24+clamp(int(fma(yb,23.0,.5)),0,23)]++;sums.z+=yb;sums.w+=1.0; }
        if(!(va&&vb))continue;
        bool reject=diff>threshold;
        if(!reject) {
            float high=halfRound(max(ya,yb)+.00100040435791015625),low=halfRound(min(ya,yb)+.00100040435791015625);
            reject=halfRound(high/low)>2.2||halfRound(diff/low)>halfRound(1.3)||halfRound(diff/high)>halfRound(.3);
        }
        mask[at]=reject?0u:1u;n+=int(!reject);
    }
    o[2u*w+x]=uint(n);
    for(uint k=0u;k<4u;++k)putFloat(3u*w+4u*x+k,sums[k]);
    for(uint k=0u;k<48u;++k)o[7u*w+x*48u+k]=uint(bins[k]);
    uint base=55u*w;o[base+x]=uint(ca);o[base+w+x]=uint(cb);o[base+2u*w+x]=uint(edge_matches);
}
// t increases monotonically down the column. Find the identical half-open range
// before accumulating, using the same binary32 comparison as the per-row test.
float edgePosition(int y,int start,int overlap,float scale) {
    return overlap>1 ? clamp(float(y-start)*scale,0.0,1.0) : 0.0;
}
int firstEdgeRow(int lo,int hi,float threshold,int start,int overlap,float scale) {
    while(lo<hi) {
        int mid=lo+(hi-lo)/2;
        if(edgePosition(mid,start,overlap,scale)<threshold)lo=mid+1;
        else hi=mid;
    }
    return lo;
}
void edgeRegion(uint x) {
    uint base=55u*w;
    int H=int(h),ca=int(o[base+x]),cb=int(o[base+w+x]);
    int overlap=max(ca-H+cb,0),start=H-cb,end=ca;
    uint ri=512u+uint(overlap)*4u;
    vec3 reciprocal=vec3(table[ri],table[ri+1u],table[ri+2u]);
    precise float missing=fma(-float(overlap),inverse_height,1.0);
#if STAT_MODE == 2
    uint eye=gl_GlobalInvocationID.y/8u,region=gl_GlobalInvocationID.y%8u;
#else
    uint eye=gl_GlobalInvocationID.y;
#endif
    int lo=start,hi=end,margin=int(ceil(float(H)*.05));
    if(eye==0u&&missing>.3)lo=clamp(start-margin,0,H);
    else if(eye!=0u&&missing>.3)hi=clamp(end+margin,0,H);
    if(missing>1e-4){lo=clamp(start+4,0,H);hi=clamp(end-4,0,H);}
    float lower=.3,upper=.7;
#if STAT_MODE == 2
    const vec2 intervals[8]=vec2[8](vec2(0,0),vec2(0,.3),vec2(.05,.35),vec2(.2,.6),
        vec2(.4,.8),vec2(.65,.95),vec2(.7,2),vec2(0,2));
    lower=region==7u ? 1.0-reciprocal.y : intervals[region].x;
    upper=region==0u ? reciprocal.y : intervals[region].y;
#endif
    if(lower>0.0)lo=firstEdgeRow(lo,hi,lower,start,overlap,reciprocal.x);
    if(upper<=1.0)hi=firstEdgeRow(lo,hi,upper,start,overlap,reciprocal.x);
    precise vec3 sum=vec3(0);int count=0;
    int bins[16];for(int k=0;k<16;++k)bins[k]=0;
    precise float lum=0.0;
    for(int y=lo;y<hi;++y) {
        precise float t=edgePosition(y,start,overlap,reciprocal.x);
        vec4 rgb=pixel(int(eye),x,y,true);if(rgb.a<.99)continue;
        if((missing<.3||(t>.1&&t<.9))&&!(pixel(0,x,y,true).a>halfRound(.99)))continue;
        vec3 full=ycc(rgb),value=halfRound3(full);
#if STAT_MODE == 2
        count++;sum=halfRound3(sum+value);
#else
        lum+=value.x;bins[clamp(int(fma(full.x,15.0,.5)),0,15)]++;
#endif
    }
#if STAT_MODE == 2
    for(uint c=0u;c<3u;++c)putFloat(base+7u*w+(eye*32u+c*8u+region)*w+x,sum[c]);
    putFloat(base+7u*w+(eye*32u+24u+region)*w+x,float(count));
#else
    precise float curve=lum*255.0*reciprocal.z;
    putFloat(base+3u*w+eye*2u*w+x,curve);putFloat(base+3u*w+(eye*2u+1u)*w+w-1u-x,curve);
    for(uint k=0u;k<16u;++k)o[base+71u*w+(eye*w+x)*16u+k]=uint(bins[k]);
#endif
}
void color(uint x) {
#if STAT_MODE == 5
    int lo=int(h)-int(o[w+x]),hi=int(o[x]);
    uint trusted=gl_GlobalInvocationID.y;
    bool accept=trusted!=0u&&float(hi-lo)/float(h)>.95;
    uint destination=(158u+trusted*16u)*w;
#else
    uint destination=0u;
    int lo=int(h)-geom[w+x],hi=geom[x];
    bool accept=geom[3u*w+uint(geom[2u*w+x])]!=0&&float(hi-lo)/float(h)>.95;
#endif
    precise vec3 sums[4];int counts[4];
    for(int k=0;k<4;++k){sums[k]=vec3(0);counts[k]=0;}
    for(int y=lo;y<hi;++y) {
        if(!(mask[uint(y)*w+x]!=0u||accept))continue;
        vec4 a=pixel(0,x,y,false),b=pixel(1,x,y,false);bool va=a.a>=halfRound(.99),vb=b.a>=halfRound(.99);
        a.rgb*=float(va);b.rgb*=float(vb);vec3 ac=ycc(a),bc=ycc(b);
        if(va&&vb&&y>=lo+4&&y<hi-4){counts[1]++;counts[2]++;sums[1]=halfRound3(sums[1]+ac);sums[2]=halfRound3(sums[2]+bc);}
        if(va){counts[0]++;sums[0]=halfRound3(sums[0]+ac);}
        if(vb){counts[3]++;sums[3]=halfRound3(sums[3]+bc);}
    }
    for(uint k=0u;k<4u;++k){uint at=destination+k*w+x;o[at]=uint(counts[k]);for(uint c=0u;c<3u;++c)putFloat(4u*w+c*4u*w+at,sums[k][c]);}
}
void main(){uint x=gl_GlobalInvocationID.x;if(x>=w)return;
#if STAT_MODE == 0
histogram(x);
#elif STAT_MODE == 2 || STAT_MODE == 3
edgeRegion(x);
#else
color(x);
#endif
}
