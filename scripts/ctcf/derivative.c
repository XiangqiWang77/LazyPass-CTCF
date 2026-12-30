/* Exact sufficient statistics for an additive, two-strand position matrix.
   One row per input window and allele. Column zero holds K; columns j*4+b+1
   hold dK/dM[j,b]. The derivative is the total mass of alignments using b at j.
   No global state or cross-thread reductions. */
#include <math.h>
#include <stdint.h>

void affinity_sums(const int8_t *seqs, const int8_t *alt, const double *matrix,
                   int n, int length, int width, int p, int lo, int hi,
                   double *out) {
    #pragma omp parallel for schedule(static)
    for (int i=0; i<n; ++i) {
        const int8_t *x = seqs + i*length;
        int dim = width*4+1;
        double *ref = out + i*3*dim;
        double *mut = ref + dim;
        double *same = mut + dim;
        for (int t=lo; t<hi; ++t) {
            int changed = (t<=p && p<t+width);
            for (int strand=0; strand<2; ++strand) {
                int idx[128];
                double value = 0.0;
                for (int j=0; j<width; ++j) {
                    int base = strand ? 3-x[t+width-1-j] : x[t+j];
                    idx[j] = 4*j+base;
                    value += matrix[idx[j]];
                }
                double weight = exp(value);
                double *dest = changed ? ref : same;
                dest[0] += weight;
                for (int j=0; j<width; ++j)
                    dest[idx[j]+1] += weight;
                if (changed) {
                    int k = strand ? width-1-(p-t) : p-t;
                    int newidx = 4*k+(strand ? 3-alt[i] : alt[i]);
                    double v = exp(value+(matrix[newidx]-matrix[idx[k]]));
                    mut[0] += v;
                    idx[k] = newidx;
                    for (int j=0; j<width; ++j)
                        mut[idx[j]+1] += v;
                }
            }
        }
    }
}
