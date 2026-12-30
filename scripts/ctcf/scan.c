/* Matched single-thread dense benchmark. Inputs are already in memory.
   All paths score the same model. The reference totals are reused by all.
   Method 0 recomputes all placements in range for each alternate.
   Method 1 recomputes only overlapping placements, reusing the flanks.
   Method 2 applies one multiplicative update per affected placement. */
#include <math.h>
#include <stdint.h>

static inline double signal(double x, double B, double U, double a) {
    return a*(log(B+x)-log(U+x));
}
static inline int imin(int a, int b){return a<b?a:b;}
static inline int imax(int a, int b){return a>b?a:b;}

void run_scan(int method,const int8_t *seq,const double *mat,int n,int L,int m,
              int radius,const double *params,double *out) {
    const double scale=params[0], B=exp(params[1]), U=exp(params[2]);
    const int nt=L-m+1;
    double M[2*m][4], ratio[2*m][4][4];
    for (int j=0;j<m;j++) for (int b=0;b<4;b++) {
        M[j][b]=mat[4*j+b];
        M[m+j][b]=mat[4*(m-1-j)+3-b];
    }
    if (method==2)
        for (int j=0;j<2*m;j++) for (int r=0;r<4;r++)
            for (int b=0;b<4;b++) ratio[j][r][b]=exp(M[j][b]-M[j][r]);
    for(int i=0;i<n;i++){
        const int8_t *x=seq+L*i;
        double z[nt][2],cum[nt+1];
        cum[0]=0.;
        for(int t=0;t<nt;t++){
            double p=0.,q=0.;
            for(int j=0;j<m;j++){p+=M[j][x[t+j]]; q+=M[m+j][x[t+j]];}
            z[t][0]=exp(p); z[t][1]=exp(q);
            cum[t+1]=cum[t]+(z[t][0]+z[t][1]);
        }
        for(int p=0;p<L;p++) {
            int left=imax(0,p-m+1),right=imin(p+1,nt);
            int lo=imax(0,p-radius-(m-1)/2),hi=imin(nt,p+radius-m/2+1);
            double flank=(cum[left]-cum[lo])+(cum[hi]-cum[right]);
            double ref=signal(flank+ (cum[right]-cum[left]),B,U,scale);
            for(int b=0;b<4;b++){
                double *cell=out+4*(L*i+p)+b;
                if (b==x[p]){*cell=0.;continue;}
                double burden=method==0 ? 0. : flank;
                if(method==2){
                    for (int t=left;t<right;t++){
                        int j=p-t;
                        burden+=z[t][0]*ratio[j][x[p]][b]+z[t][1]*ratio[m+j][x[p]][b];
                    }
                } else {
                    for (int t=(method==0?lo:left);t<(method==0?hi:right);t++){
                        double u=0.,v=0.;
                        for (int j=0;j<m;j++){
                            int base=(t+j==p?b:x[t+j]);
                            u+=M[j][base]; v+=M[m+j][base];
                        }
                        burden+=exp(u)+exp(v);
                    }
                }
                *cell=signal(burden,B,U,scale)-ref;
            }
        }
    }
}
