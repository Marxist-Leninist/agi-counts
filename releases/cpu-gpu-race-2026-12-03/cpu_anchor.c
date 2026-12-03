#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

static inline void candidate(const uint8_t *p, size_t n, size_t j, size_t *best, uint64_t *freq) {
    if (memcmp(p+j,p+n-9,9)!=0) return;
    const size_t end=j+9, upper=end<32?end:32;
    if (upper<*best) return;
    if (*best>9 && memcmp(p+end-*best,p+n-*best,*best-9)!=0) return;
    size_t k=*best>9?*best:9;
    while (k<upper && p[end-k-1]==p[n-k-1]) ++k;
    if (k>*best) {
        memset(freq,0,256*sizeof(*freq));
        *best=k;
    }
    ++freq[p[end]];
}

size_t counts_anchor(const uint8_t *p, size_t n, uint64_t freq[256]) {
    memset(freq,0,256*sizeof(*freq));
    if(n<10) return 0;
    size_t best=0,j=0, count=n-9;
#ifdef __SSE2__
    const __m128i x=_mm_set1_epi8((char)p[n-9]), y=_mm_set1_epi8((char)p[n-1]);
    for(;count-j>=16;j+=16) {
        const __m128i a=_mm_loadu_si128((const __m128i*)(p+j));
        const __m128i b=_mm_loadu_si128((const __m128i*)(p+j+8));
        unsigned mask=(unsigned)_mm_movemask_epi8(_mm_and_si128(_mm_cmpeq_epi8(a,x),_mm_cmpeq_epi8(b,y)));
        while(mask) {
            const unsigned bit=(unsigned)__builtin_ctz(mask);
            candidate(p,n,j+bit,&best,freq);
            mask &= mask-1;
        }
    }
#endif
    for(;j<count;++j) if (p[j]==p[n-9]&&p[j+8]==p[n-1]) candidate(p,n,j,&best,freq);
    return best;
}
