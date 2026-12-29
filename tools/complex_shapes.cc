// Compare scalar reduction orders for ordinary complex dot products.
#include <cmath>
#include <cstdint>
#include <cstddef>
template<class T> struct Z { T r, i; };
template<class T> struct Parts {
    T rr, ii, ir, ri;
    inline void add(Z<T> x, Z<T> y, bool fuse) {
        if(fuse) {
            rr = std::fma(x.r, y.r, rr);
            ii = std::fma(x.i, y.i, ii);
            ir = std::fma(x.i, y.r, ir);
            ri = std::fma(x.r, y.i, ri);
        } else {
            rr += x.r * y.r;
            ii += x.i * y.i;
            ir += x.i * y.r;
            ri += x.r * y.i;
        }
    }
    inline Z<T> value() const { return {rr - ii, ir + ri}; }
};
template<class T>
void run(const Z<T> *a, const Z<T> *x, const Z<T> *y, int m, int n, int p, uint32_t *out) {
    for (int i=0;i<m;i++) for(int j=0;j<p;j++) {
        auto target = y[i*p+j];
        uint32_t matches=0;
        auto match = [&](int bit, Z<T> v) {
            if(target.r==v.r && target.i==v.i) matches |= (1u<<bit);
        };
        Parts<T> fused{}, non{};
        for (int k=0;k<n;k++) {
            auto u=a[i*n+k], v=x[k*p+j];
            fused.add(u,v,true); non.add(u,v,false);
        }
        match(0,fused.value()); match(1,non.value());
        if (p==1) {
            for (int tail=1;tail<=4;tail++) {
                Parts<T> parts{};
                for(int k=0;k<n;k++) parts.add(a[i*n+k],x[k],k<n-tail);
                match(17+tail,parts.value());
            }
            for(int mode=0;mode<8;mode++) {
                Parts<T> both[2]{};
                int end=(n-1)&~1;
                for(int k=0;k<n;k++) {
                    int lane=(k >= end && (mode&4)) ? k%2 : k==n-1?1:k%2;
                    bool fuse=mode%4==0 ? k<end : mode%4==1 ? true : mode%4==2 ? false : k>=end;
                    both[lane].add(a[i*n+k],x[k],fuse);
                }
                auto l=both[0],r=both[1];
                match(2+mode*2,{l.value().r+r.value().r,l.value().i+r.value().i});
                match(3+mode*2,{(l.rr+r.rr)-(l.ii+r.ii),(l.ir+r.ir)+(l.ri+r.ri)});
            }
        }
        out[i*p+j]=matches;
    }
}
extern "C" void cf(const Z<float>*a,const Z<float>*x,const Z<float>*y,int m,int n,int p,uint32_t*out) {
    run(a,x,y,m,n,p,out);
}
extern "C" void cd(const Z<double>*a,const Z<double>*x,const Z<double>*y,int m,int n,int p,uint32_t*out) {
    run(a,x,y,m,n,p,out);
}
