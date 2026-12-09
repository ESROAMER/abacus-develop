#ifndef ABACUS_ILP64_BLACS_CONNECTOR_H
#define ABACUS_ILP64_BLACS_CONNECTOR_H

#include <vector>
#include "blas_int.h"

extern "C"
{
void abacus_mkl_Cblacs_pinfo(MKL_INT*, MKL_INT*) __asm__("Cblacs_pinfo");
void Cblacs_get(BlasInt context, BlasInt what, BlasInt* value);
void abacus_mkl_Cblacs_gridinfo(MKL_INT, MKL_INT*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("Cblacs_gridinfo");
MKL_INT abacus_mkl_Cblacs_pnum(MKL_INT, MKL_INT, MKL_INT) __asm__("Cblacs_pnum");
void abacus_mkl_Cblacs_pcoord(MKL_INT, MKL_INT, MKL_INT*, MKL_INT*) __asm__("Cblacs_pcoord");

void abacus_mkl_Cigebs2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cigebs2d");
void abacus_mkl_Cigebr2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT, MKL_INT, MKL_INT) __asm__("Cigebr2d");
}

extern "C" void abacus_mkl_igsum2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT, MKL_INT, MKL_INT) __asm__("Cigsum2d");

namespace blacs_detail
{
// BLACS reads a column-major integer matrix. Skip the caller's padding.
inline std::vector<BlasInt> pack(const int* src, int rows, int cols, int lda)
{
    std::vector<BlasInt> packed(static_cast<std::size_t>(rows) * cols);
    for (int col = 0; col < cols; ++col)
    {
        const auto j = static_cast<std::size_t>(col);
        for (int row = 0; row < rows; ++row)
        {
            packed[j * rows + row] = src[j * lda + row];
        }
    }
    return packed;
}

inline void unpack(const std::vector<BlasInt>& packed, int* dst, int rows, int cols, int lda)
{
    for (int col = 0; col < cols; ++col)
    {
        const auto j = static_cast<std::size_t>(col);
        for (int row = 0; row < rows; ++row)
        {
            dst[j * lda + row] = static_cast<int>(packed[j * rows + row]);
        }
    }
}
} // namespace blacs_detail

inline void Cigsum2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda, int rdest, int cdest)
{
    auto packed = blacs_detail::pack(a, m, n, lda);
    abacus_mkl_igsum2d(ctxt, scope, top, m, n, packed.data(), m, rdest, cdest);
    blacs_detail::unpack(packed, a, m, n, lda);
}

inline void Cblacs_pinfo(int* myid, int* nprocs)
{
    MKL_INT myid64 = 0, nprocs64 = 0;
    abacus_mkl_Cblacs_pinfo(&myid64, &nprocs64);
    *myid = static_cast<int>(myid64);
    *nprocs = static_cast<int>(nprocs64);
}

inline void Cblacs_get(int icontxt, int what, int* val)
{
    MKL_INT val64 = 0;
    Cblacs_get(icontxt, what, &val64);
    *val = static_cast<int>(val64);
}

inline void Cblacs_gridinfo(int icontxt, int* nprow, int* npcol, int* myprow, int* mypcol)
{
    MKL_INT nprow64 = 0, npcol64 = 0, myprow64 = 0, mypcol64 = 0;
    abacus_mkl_Cblacs_gridinfo(static_cast<MKL_INT>(icontxt), &nprow64, &npcol64, &myprow64, &mypcol64);
    *nprow = static_cast<int>(nprow64);
    *npcol = static_cast<int>(npcol64);
    *myprow = static_cast<int>(myprow64);
    *mypcol = static_cast<int>(mypcol64);
}

inline int Cblacs_pnum(int icontxt, int prow, int pcol)
{
    return static_cast<int>(abacus_mkl_Cblacs_pnum(static_cast<MKL_INT>(icontxt), static_cast<MKL_INT>(prow), static_cast<MKL_INT>(pcol)));
}

inline void Cblacs_pcoord(int icontxt, int pnum, int* prow, int* pcol)
{
    MKL_INT prow64 = 0, pcol64 = 0;
    abacus_mkl_Cblacs_pcoord(static_cast<MKL_INT>(icontxt), static_cast<MKL_INT>(pnum), &prow64, &pcol64);
    *prow = static_cast<int>(prow64);
    *pcol = static_cast<int>(pcol64);
}

inline void Cigebs2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda)
{
    auto packed = blacs_detail::pack(a, m, n, lda);
    abacus_mkl_Cigebs2d(ctxt, scope, top, m, n, packed.data(), m);
}

inline void Cigebr2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda, int rsrc, int csrc)
{
    std::vector<BlasInt> packed(static_cast<std::size_t>(m) * n);
    abacus_mkl_Cigebr2d(ctxt, scope, top, m, n, packed.data(), m, rsrc, csrc);
    blacs_detail::unpack(packed, a, m, n, lda);
}

#endif
