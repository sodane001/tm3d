// Optional Sapporo texture encoder. The decoder is the standard GPU BC1 sampler.
// Endpoints and the contents of each 4x4 block are local to one worker.
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
using byte = std::uint8_t;
struct RGB { int r, g, b; };
inline int dot(RGB a, RGB b) { return a.r*b.r + a.g*b.g + a.b*b.b; }
inline RGB operator+(RGB a, RGB b) { return {a.r+b.r,a.g+b.g,a.b+b.b}; }
inline RGB operator-(RGB a, RGB b) { return {a.r-b.r,a.g-b.g,a.b-b.b}; }
inline RGB operator*(RGB a, int t) { return {a.r*t,a.g*t,a.b*t}; }

inline int pack(RGB x) {
    return ((x.r*31+127)/255 << 11) | ((x.g*63+127)/255 << 5) | ((x.b*31+127)/255);
}
inline RGB expand(int p) {
    const int r=p>>11, g=(p>>5)&63, b=p&31;
    return {(r<<3)|(r>>2),(g<<2)|(g>>4),(b<<3)|(b>>2)};
}
inline RGB interpolate(RGB a, RGB b) {
    return {(2*a.r+b.r)/3,(2*a.g+b.g)/3,(2*a.b+b.b)/3};
}

struct Block {
    RGB pixel[16];
    int score=0x7fffffff;
    int end0=0,end1=0;
    unsigned bits=0;

    // Leave the current block unchanged if these endpoints increase RGB error.
    void fit(int a, int b) {
        if (a<b) std::swap(a,b);
        if (end0==a && end1==b && score<0x7fffffff) return;
        const RGB c0=expand(a), c1=expand(b);
        unsigned code=0;
        int error=0;
        if (a==b) {
            for (RGB p:pixel) {
                const RGB d=p-c0;
                error+=dot(d,d);
            }
        } else {
            const RGB palette[4]={c0,c1,interpolate(c0,c1),interpolate(c1,c0)};
            const RGB line=c0-c1;
            const int span=dot(line,line);
            for (int i=0; i<16; ++i) {
                const int t=6*dot(pixel[i]-c1,line);
                const unsigned k=t<span ? 1u : t<3*span ? 3u : t<5*span ? 2u : 0u;
                code|=k<<(i*2);
                const RGB d=pixel[i]-palette[k];
                error+=dot(d,d);
            }
        }
        if (error<score) {
            end0=a; end1=b; score=error; bits=code;
        }
    }

    // Minimize the squared error of the two color endpoints for fixed selectors.
    void refine() {
        constexpr int weights[4]={3,0,2,1};
        RGB a={},b={};
        int aa=0,ab=0,bb=0;
        unsigned code=bits;
        for (RGB p:pixel) {
            const int u=weights[code&3],v=3-u;
            code>>=2;
            aa+=u*u; ab+=u*v; bb+=v*v;
            a=a+p*u; b=b+p*v;
        }
        const int det=aa*bb-ab*ab;
        if (det<=0) return;
        auto best=[det](RGB v) {
            auto channel=[det](int x) { return std::clamp((3*x+det/2)/det,0,255); };
            return pack({channel(v.r),channel(v.g),channel(v.b)});
        };
        fit(best(a*bb-b*ab),best(b*aa-a*ab));
    }

    void encode(const byte* src, int pitch, byte* dst) {
        RGB lo={255,255,255},hi={},sum={};
        for (int y=0; y<4; ++y) {
            const byte* line=src+y*pitch;
            for (int x=0; x<4; ++x) {
                const RGB p={line[3*x],line[3*x+1],line[3*x+2]};
                lo={std::min(lo.r,p.r),std::min(lo.g,p.g),std::min(lo.b,p.b)};
                hi={std::max(hi.r,p.r),std::max(hi.g,p.g),std::max(hi.b,p.b)};
                sum=sum+p;
                pixel[4*y+x]=p;
            }
        }
        const RGB range=hi-lo;
        const RGB inset={range.r>>4,range.g>>4,range.b>>4};
        // First evaluate the same min/max candidate as the NumPy implementation.
        fit(pack(hi-inset),pack(lo+inset));
        if (score>0 && dot(range,range)>49) {
            // Pick the best axis in the RGB box. The min/max diagonal alone
            // cannot encode e.g. red signage in front of blue glass.
            int rg=0,rb=0,gb=0;
            for (RGB p:pixel) {
                const RGB d=p*16-sum;
                rg+=d.r*d.g; rb+=d.r*d.b; gb+=d.g*d.b;
            }
            RGB first=hi-inset,last=lo+inset;
            if (range.g>=range.r && range.g>=range.b) {
                if (rg<0) std::swap(first.r,last.r);
                if (gb<0) std::swap(first.b,last.b);
            } else if (range.b>=range.r) {
                if (rb<0) std::swap(first.r,last.r);
                if (gb<0) std::swap(first.g,last.g);
            } else {
                if (rg<0) std::swap(first.g,last.g);
                if (rb<0) std::swap(first.b,last.b);
            }
            fit(pack(first),pack(last));
            const int prev=score;
            refine();
            if (score<prev && score>768) refine();
        }
        const unsigned ends=unsigned(end0) | (unsigned(end1)<<16);
        // The native target is little-endian Windows x64.
        std::memcpy(dst,&ends,4);
        std::memcpy(dst+4,&bits,4);
    }
};
}

extern "C" __declspec(dllexport) int tm3d_bc1_v1(const byte* rgb,int width,int height,byte* out) {
    if (!rgb || !out || width<4 || height<4 || (width&3) || (height&3)
        || width>65536 || height>65536) return 0;
    const int pitch=width*3;
    for (int y=0; y<height; y+=4) {
        for (int x=0; x<width; x+=4) {
            Block block;
            block.encode(rgb+x*3,pitch,out);
            out+=8;
        }
        rgb+=4*pitch;
    }
    return 1;
}
