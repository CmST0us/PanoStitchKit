R"METAL(
// DJI Studio 1.2.11 StatisticsHistPreShader. One thread owns one column.
kernel void pano_compensation_histogram(texture2d<half,access::read> a [[texture(0)]],
 texture2d<half,access::read> b [[texture(1)]],texture2d<half,access::write> comparison [[texture(2)]],
 device int* valid_a [[buffer(0)]],device int* valid_b [[buffer(1)]],
 device float* gray [[buffer(2)]],device int* hist [[buffer(3)]],device int* matches [[buffer(4)]],
 constant float& masked_threshold [[buffer(5)]],constant float& valid_threshold [[buffer(6)]],uint x [[thread_position_in_grid]]) {
 if(x>=a.get_width())return;
 int h=int(a.get_height()),na=0,nb=0;
 for(int y=0;y<h;++y){na+=a.read(uint2(x,y)).a>half(0.99f);nb+=b.read(uint2(x,y)).a>half(0.99f);}
 valid_a[x]=na;valid_b[x]=nb;
 bool restricted=h-nb<na-h/10;
 int start=clamp(restricted?h-nb:0,0,h),end=clamp(restricted?na:h,start,h);
 int overlap=max(na+nb-h,0);
 half factor=half(clamp(1.0f-float(overlap)/float(h),0.0f,0.2f)*5.0f);
 half vt=half(valid_threshold),mt=half(masked_threshold);
 half threshold=(mt-vt)*factor+vt;
 int ha[24],hb[24];for(int i=0;i<24;++i){ha[i]=0;hb[i]=0;}
 float sum_a=0,sum_b=0,count_a=0,count_b=0;int count=0;
 for(int y=0;y<h;++y){
  half4 ca=a.read(uint2(x,y)),cb=b.read(uint2(x,y));
  bool inside=y>=start&&y<end;
  bool va=inside&&!(ca.a<half(0.99f)),vb=inside&&!(cb.a<half(0.99f));
  float ya=0,yb=0;
  if(inside){
   count_a+=va?1.0f:0.0f;count_b+=vb?1.0f:0.0f;
   if(va){ya=dot(float3(ca.rgb),float3(0.2126f,0.7152f,0.0722f));++ha[clamp(int(ya*23.0f+0.5f),0,23)];sum_a+=ya;}
   if(vb){yb=dot(float3(cb.rgb),float3(0.2126f,0.7152f,0.0722f));++hb[clamp(int(yb*23.0f+0.5f),0,23)];sum_b+=yb;}
  }
  if(va&&vb){
   half3 diff=abs(ca.rgb-cb.rgb);half d=max(diff.r,max(diff.g,diff.b));
   bool rejected=d>threshold;
   if(!rejected){
    half high=half(max(ya,yb)+0.00100040435791015625f),low=half(min(ya,yb)+0.00100040435791015625f);
    rejected=float(half(high/low))>2.2f||half(d/low)>half(1.3f)||half(d/high)>half(0.3f);
   }
   half value=rejected?half(0):half(1);count+=!rejected;
   comparison.write(half4(value,value,value,1),uint2(x,y));
  }else comparison.write(half4(0),uint2(x,y));
 }
 matches[x]=count;gray[x*4]=sum_a;gray[x*4+1]=count_a;gray[x*4+2]=sum_b;gray[x*4+3]=count_b;
 for(int i=0;i<24;++i){hist[x*48+i]=ha[i];hist[x*48+24+i]=hb[i];}
}
)METAL"
