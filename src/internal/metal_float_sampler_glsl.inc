R"GLSL(
// low/high uint32 pairs; no 64-bit shader extension is required.
uvec2 samplerAdd(uvec2 a,uvec2 b){uint low=a.x+b.x;return uvec2(low,a.y+b.y+uint(low<a.x));}
uvec2 samplerSub(uvec2 a,uvec2 b){return uvec2(a.x-b.x,a.y-b.y-uint(a.x<b.x));}
uvec2 samplerRight(uvec2 a,int n){
    if(n<=0)return a;if(n>=64)return uvec2(0);
    if(n>=32)return uvec2(a.y>>uint(n-32),0);
    return uvec2((a.x>>uint(n))|(a.y<<uint(32-n)),a.y>>uint(n));
}
uvec2 samplerLeft(uvec2 a,int n){
    if(n<=0)return a;if(n>=64)return uvec2(0);
    if(n>=32)return uvec2(0,a.x<<uint(n-32));
    return uvec2(a.x<<uint(n),(a.y<<uint(n))|(a.x>>uint(32-n)));
}
float sampleMetalFloatInteger(vec4 values,uvec2 fraction){
    if(any(greaterThan(fraction,uvec2(256))))return uintBitsToFloat(0x7fc00000u);
    uvec4 weights=uvec4((256u-fraction.x)*(256u-fraction.y),fraction.x*(256u-fraction.y),
                       (256u-fraction.x)*fraction.y,fraction.x*fraction.y);
    uvec4 bits=floatBitsToUint(values);ivec4 exponents;int sharedExponent=-1024;
    for(int i=0;i<4;++i){
        uint encoded=(bits[i]>>23u)&255u;
        if(encoded==255u || (encoded==0u && (bits[i]&0x7fffffu)!=0u))return uintBitsToFloat(0x7fc00000u);
        exponents[i]=int(encoded)-127;
        if((bits[i]&0x7fffffffu)!=0u && weights[i]!=0u)
            sharedExponent=max(sharedExponent,exponents[i]+findMSB(weights[i])-15);
    }
    if(sharedExponent==-1024)return 0.0;
    uvec2 positive=uvec2(0),negative=uvec2(0);
    for(int i=0;i<4;++i){
        if((bits[i]&0x7fffffffu)==0u || weights[i]==0u)continue;
        uvec2 product;umulExtended((bits[i]&0x7fffffu)|0x800000u,weights[i],product.y,product.x);
        int shift=exponents[i]-sharedExponent;
        product=shift>=0?samplerLeft(product,shift):samplerRight(product,-shift);
        if((bits[i]>>31u)!=0u)negative=samplerAdd(negative,product);else positive=samplerAdd(positive,product);
    }
    bool sign=positive.y<negative.y || (positive.y==negative.y && positive.x<negative.x);
    uvec2 magnitude=sign?samplerSub(negative,positive):samplerSub(positive,negative);
    if(all(equal(magnitude,uvec2(0))))return 0.0;
    int highest=magnitude.y!=0u?32+findMSB(magnitude.y):findMSB(magnitude.x);
    int exponent=highest+sharedExponent-39;
    uint significand;
    if(highest<=23)significand=samplerLeft(magnitude,23-highest).x;
    else significand=samplerRight(magnitude,highest-23).x+(samplerRight(magnitude,highest-24).x&1u);
    if(significand==0x1000000u){significand>>=1u;++exponent;}
    if(exponent< -126 || exponent>127)return uintBitsToFloat(0x7fc00000u);
    return uintBitsToFloat((sign?0x80000000u:0u)|(uint(exponent+127)<<23u)|(significand&0x7fffffu));
}
)GLSL"
