#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;

// DynamicSeamOptions::default operates on rows [6,42) of the 48-row model.
const int W=120, H=36, N=W*H;
layout(std430,binding=0) readonly buffer Inspection { uint inspected[]; };
layout(std430,binding=1) buffer Workspace {
    vec4 flow[N];
    uint valid[N];
    vec2 gradient[N];
    float weight[W];
    uint extreme[W];
    float cost[N];
};
layout(std430,binding=2) buffer History { int previous[2*W]; };
layout(std430,binding=3) writeonly buffer Path { int seam[]; };
uniform highp sampler2D forward_flow, backward_flow;
uniform ivec2 size, grid;
uniform int operation, read_slot, has_history;
uniform float zero;

uvec2 maskAt(int x,int y) {
    uint bits=inspected[size.x+y*grid.x+x];
    return uvec2(bits&255u,(bits>>8)&255u);
}
void gather(int i) {
    int x=i%W, y=i/W+6;
    // Compute the half-pixel abscissa as an exact rational before narrowing its fraction.
    int num=clamp((2*x+1)*grid.x-W,0,(grid.x-1)*2*W);
    int left=num/(2*W), right=min(left+1,grid.x-1);
    float t=float(num-left*(2*W))/float(2*W);
    vec4 a=vec4(texelFetch(forward_flow,ivec2(left,y),0).rg,texelFetch(backward_flow,ivec2(left,y),0).rg);
    vec4 b=vec4(texelFetch(forward_flow,ivec2(right,y),0).rg,texelFetch(backward_flow,ivec2(right,y),0).rg);
    precise vec4 v=fma(a,vec4(1.0-t),vec4(zero))+fma(b,vec4(t),vec4(zero));
    flow[i]=v;
    float scale=float(grid.x)/float(W);
    precise float px=fma(float(x),scale,fma(scale,.5,-.5));
    int end=int(ceil(px)), wx=int((float(end)-px)*128.0);
    uvec2 m=(maskAt(clamp(end-1,0,grid.x-1),y)*uint(wx)
           +maskAt(clamp(end,0,grid.x-1),y)*uint(128-wx)+64u)>>7u;
    valid[i]=uint(all(greaterThan(m,uvec2(0))));
}
int reflect101(int x,int n) { return x<0?-x:(x==n?n-2:x); }
vec4 smoothRow(int x,int y) {
    int row=reflect101(y,H)*W;
    precise vec4 edges=flow[row+reflect101(x-1,W)]+flow[row+reflect101(x+1,W)];
    return edges+flow[row+x]*2.0;
}
void gradients(int i) {
    int x=i%W, y=i/W;
    precise vec4 d=abs(smoothRow(x,y+1)-smoothRow(x,y-1));
    gradient[i]=vec2(d.x+d.y,d.z+d.w);
}
void columnState(int x) {
    // The CPU sums the eight largest values in ascending order.
    float tail[8]; for(int k=0;k<8;++k)tail[k]=0.0;
    bool outlier=false;
    for(int y=0;y<H;++y) {
        vec4 f=abs(flow[y*W+x]);
        outlier=outlier||f.y>11.0;
        float v=.5*(f.y+f.w);
        if(v>tail[0]) {
            int k=0;
            while(k<7 && v>tail[k+1]) { tail[k]=tail[k+1]; ++k; }
            tail[k]=v;
        }
    }
    precise float total=0.0;
    for(int k=0;k<8;++k)total+=tail[k];
    weight[x]=fma(.9,1.0-clamp(total*(1.0/32.0),0.0,1.0),.1);
    extreme[x]=uint(outlier);
}
void costs(int i) {
    int x=i%W, y=i/W;
    vec4 f=abs(flow[i]);
    float a=gradient[i].x,b=gradient[i].y;
    bool bad=extreme[x]!=0u && y!=17 && y!=18;
    for(int offset=-2;offset<=2;++offset) {
        int j=clamp(y+offset,0,H-1)*W+x;
        if(offset>0)a=max(a,gradient[j].x);
        if(offset<0)b=max(b,gradient[j].y);
        vec4 g=abs(flow[j]);
        bad=bad||valid[j]==0u||abs(g.x-g.z)+abs(g.y-g.w)>=3000.0;
    }
    precise float v=.5*(f.y+f.w);
    precise float normalized=clamp(fma(v,1.0/7.0,zero),0.0,1.0);
    precise float c=fma(.15,abs(float(y)-17.5)/18.0,1.0-sqrt(normalized+1e-6));
    if(has_history!=0) {
        float dist=min(abs(float(y-previous[read_slot*W+x])),1.0);
        c=fma(5.0*weight[x],dist,c);
    }
    c+=fma(3.0,.5*(a+b),zero);
    if(bad)c+=60.0;
    cost[i]=(valid[i]==0u||y<2||y>=H-2)?1e6:c;
}
shared float dp[2*H];
shared int direction[N];
void tracePath(int y) {
    if(y<H)dp[y]=cost[y*W];
    barrier();
    for(int x=1;x<W;++x) {
        int src=((x-1)&1)*H, dst=(x&1)*H;
        if(y<H) {
            float best=dp[src+y];
            int step=0;
            if(y>0) {
                precise float up=dp[src+y-1]+.1;
                if(up<best || (y==H-1 && up==best)) { best=up; step=-1; }
            }
            if(y+1<H) {
                precise float down=dp[src+y+1]+.1;
                if(down<best) { best=down; step=1; }
            }
            dp[dst+y]=cost[y*W+x]+best;
            direction[x*H+y]=step;
        }
        barrier();
    }
    if(y!=0)return;
    int finalSlot=((W-1)&1)*H, best=0;
    for(int k=1;k<H;++k)if(dp[finalSlot+k]<dp[finalSlot+best])best=k;
    for(int x=W-1;x>=0;--x) {
        int row=best;
        if(has_history!=0) {
            int old=previous[read_slot*W+x];
            row=old+clamp(best-old,-1,1);
        }
        previous[(1-read_slot)*W+x]=row;
        if(x>0)best+=direction[x*H+best];
    }
}
void upscale(int x) {
    precise float sx=clamp((float(x)+.5)/(float(size.x)/float(W))-.5,0.0,float(W-1));
    int lo=int(sx), hi=min(lo+1,W-1), slot=(1-read_slot)*W;
    float t=sx-float(lo);
    precise float v=fma(1.0-t,float(previous[slot+lo]+6),t*float(previous[slot+hi]+6));
    precise float row=fma(v+.5,float(size.y)/float(grid.y),-.5);
    seam[x]=clamp(int(floor(row+.5)),0,size.y-1);
}
void main() {
    int i=int(gl_GlobalInvocationID.x);
    if(operation==0 && i<N)gather(i);
    if(operation==1 && i<N)gradients(i);
    if(operation==2 && i<W)columnState(i);
    if(operation==3 && i<N)costs(i);
    if(operation==4)tracePath(int(gl_LocalInvocationID.x));
    if(operation==5 && i<size.x)upscale(i);
}
