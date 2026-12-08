#ifndef ABACUS_ILP64_SCALAPACK_CONNECTOR_H
#define ABACUS_ILP64_SCALAPACK_CONNECTOR_H

#include <algorithm>
#include <array>
#include "blas_abi.h"
#include <complex>
#include <cstddef>
#include <vector>
#include <mkl_types.h>

static_assert(sizeof(MKL_INT) == 8, "MKL_ILP64 requires 64-bit MKL_INT");

namespace abacus_ilp64_scalapack_detail
{
inline std::array<MKL_INT, 9> descriptor(const int* source)
{
    std::array<MKL_INT, 9> wide;
    std::copy_n(source, wide.size(), wide.begin());
    return wide;
}

inline std::vector<MKL_INT> copy_in(const int* src, std::size_t count)
{
    std::vector<MKL_INT> dst(count);
    for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<MKL_INT>(src[i]);
    return dst;
}
inline void copy_out(int* dst, const std::vector<MKL_INT>& src, std::size_t count)
{
    for (std::size_t i = 0; i < count; ++i) dst[i] = static_cast<int>(src[i]);
}
inline std::size_t pivot_size(const int* desc)
{
    const int lld = desc ? std::max(0, desc[8]) : 0;
    const int mb = desc ? std::max(0, desc[4]) : 0;
    return static_cast<std::size_t>(std::max(1, lld + mb));
}
inline std::size_t workspace_size(const int* length)
{
    return static_cast<std::size_t>(std::max(1, length ? *length : 1));
}
inline std::size_t cluster_size(const int* desc)
{
    MKL_INT context = static_cast<MKL_INT>(desc ? desc[1] : 0);
    MKL_INT nprow = 0, npcol = 0, myprow = 0, mypcol = 0;
    extern void abacus_mkl_scalapack_Cblacs_gridinfo(MKL_INT, MKL_INT*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("Cblacs_gridinfo");
    abacus_mkl_scalapack_Cblacs_gridinfo(context, &nprow, &npcol, &myprow, &mypcol);
    return static_cast<std::size_t>(2 * std::max<MKL_INT>(1, nprow * npcol));
}
}

extern "C"
{
MKL_INT abacus_mkl_scalapack_numroc_(const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("numroc");
void abacus_mkl_scalapack_descinit_(MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*) __asm__("descinit_");
void abacus_mkl_scalapack_pddot_(const MKL_INT*, double*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pddot_");
void abacus_mkl_scalapack_pzdotc_(const MKL_INT*, std::complex<double>*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pzdotc_");
void abacus_mkl_scalapack_pdpotrf_(char*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*) __asm__("pdpotrf_");
void abacus_mkl_scalapack_pzpotrf_(char*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*) __asm__("pzpotrf_");
void abacus_mkl_scalapack_pdtran_(const MKL_INT*, const MKL_INT*, const double*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pdtran_");
void abacus_mkl_scalapack_pztranu_(const MKL_INT*, const MKL_INT*, const std::complex<double>*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pztranu_");
void abacus_mkl_scalapack_pztranc_(const MKL_INT*, const MKL_INT*, const std::complex<double>*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pztranc_");
double abacus_mkl_scalapack_pdlange_(const char*, const MKL_INT*, const MKL_INT*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*) __asm__("pdlange_");
double abacus_mkl_scalapack_pzlange_(const char*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*) __asm__("pzlange_");
void abacus_mkl_scalapack_pzgemv_(const char*, const MKL_INT*, const MKL_INT*, const double*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pzgemv_");
void abacus_mkl_scalapack_pdgemv_(const char*, const MKL_INT*, const MKL_INT*, const double*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pdgemv_");
void abacus_mkl_scalapack_pdgemm_(const char*, const char*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pdgemm_");
void abacus_mkl_scalapack_pzgemm_(const char*, const char*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pzgemm_");
void abacus_mkl_scalapack_pdsymm_(const char* side, const char* uplo, const MKL_INT* m, const MKL_INT* n, const double* alpha, const double* a, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, const double* b, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb, const double* beta, double* c, const MKL_INT* ic, const MKL_INT* jc, const MKL_INT* descc) __asm__("pdsymm_");
void abacus_mkl_scalapack_pdtrmm_(char*, char*, char*, char*, MKL_INT*, MKL_INT*, double*, double*, MKL_INT*, MKL_INT*, MKL_INT*, double*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("pdtrmm_");
void abacus_mkl_scalapack_pztrmm_(char*, char*, char*, char*, MKL_INT*, MKL_INT*, std::complex<double>*, std::complex<double>*, MKL_INT*, MKL_INT*, MKL_INT*, std::complex<double>*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("pztrmm_");
void abacus_mkl_scalapack_pzhemm_(const char* side, const char* uplo, const MKL_INT* m, const MKL_INT* n, const std::complex<double>* alpha, const std::complex<double>* a, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, const std::complex<double>* b, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb, const std::complex<double>* beta, std::complex<double>* c, const MKL_INT* ic, const MKL_INT* jc, const MKL_INT* descc) __asm__("pzhemm_");
void abacus_mkl_scalapack_pzgetrf_(const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*, MKL_INT*) __asm__("pzgetrf_");
void abacus_mkl_scalapack_pzgesv_(const MKL_INT*, const MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*) __asm__("pzgesv_");
void abacus_mkl_scalapack_pzgetri_(const MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, MKL_INT*) __asm__("pzgetri_");
}

extern "C"
{
void abacus_mkl_scalapack_pdsygvx_(const MKL_INT*, const char*, const char*, const char*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, const double*, const MKL_INT*, const MKL_INT*, const double*, MKL_INT*, MKL_INT*, double*, const double*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*, const MKL_INT*, MKL_INT*, const MKL_INT*, MKL_INT*, MKL_INT*, double*, MKL_INT*) __asm__("pdsygvx_");
void abacus_mkl_scalapack_pzhegvx_(const MKL_INT*, const char*, const char*, const char*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const double*, const double*, const MKL_INT*, const MKL_INT*, const double*, MKL_INT*, MKL_INT*, double*, const double*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, double*, const MKL_INT*, MKL_INT*, const MKL_INT*, MKL_INT*, MKL_INT*, double*, MKL_INT*) __asm__("pzhegvx_");
void abacus_mkl_scalapack_pssygvx_(const MKL_INT*, const char*, const char*, const char*, const MKL_INT*, float*, const MKL_INT*, const MKL_INT*, const MKL_INT*, float*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const float*, const float*, const MKL_INT*, const MKL_INT*, const float*, MKL_INT*, MKL_INT*, float*, const float*, float*, const MKL_INT*, const MKL_INT*, const MKL_INT*, float*, const MKL_INT*, MKL_INT*, const MKL_INT*, MKL_INT*, MKL_INT*, float*, MKL_INT*) __asm__("pssygvx_");
void abacus_mkl_scalapack_pchegvx_(const MKL_INT*, const char*, const char*, const char*, const MKL_INT*, std::complex<float>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<float>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const float*, const float*, const MKL_INT*, const MKL_INT*, const float*, MKL_INT*, MKL_INT*, float*, const float*, std::complex<float>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<float>*, const MKL_INT*, float*, const MKL_INT*, MKL_INT*, const MKL_INT*, MKL_INT*, MKL_INT*, float*, MKL_INT*) __asm__("pchegvx_");
void abacus_mkl_scalapack_pzgeadd_(const char*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const std::complex<double>*, const std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pzgeadd_");
void abacus_mkl_scalapack_pdgemr2d_(const MKL_INT*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, double*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pdgemr2d_");
void abacus_mkl_scalapack_pzgemr2d_(const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, std::complex<double>*, const MKL_INT*, const MKL_INT*, const MKL_INT*, const MKL_INT*) __asm__("pzgemr2d_");
void abacus_mkl_scalapack_Cpigemr2d(MKL_INT, MKL_INT, MKL_INT*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cpigemr2d");
void abacus_mkl_scalapack_Cpdgemr2d(MKL_INT, MKL_INT, double*, MKL_INT, MKL_INT, MKL_INT*, double*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cpdgemr2d");
void abacus_mkl_scalapack_Cpzgemr2d(MKL_INT, MKL_INT, std::complex<double>*, MKL_INT, MKL_INT, MKL_INT*, std::complex<double>*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cpzgemr2d");
void abacus_mkl_scalapack_Cpsgemr2d(MKL_INT, MKL_INT, float*, MKL_INT, MKL_INT, MKL_INT*, float*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cpsgemr2d");
void abacus_mkl_scalapack_Cpcgemr2d(MKL_INT, MKL_INT, std::complex<float>*, MKL_INT, MKL_INT, MKL_INT*, std::complex<float>*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cpcgemr2d");
}

namespace abacus_ilp64_scalapack_detail
{
inline MKL_INT gcd(MKL_INT a, MKL_INT b)
{
    while (b != 0)
    {
        const MKL_INT r = a % b;
        a = b;
        b = r;
    }
    return a > 0 ? a : 1;
}

inline MKL_INT ceil_div(MKL_INT a, MKL_INT b)
{
    return b > 0 ? (a + b - 1) / b : 0;
}

inline MKL_INT pzgetri_iwork_size(const MKL_INT ja, const int* desc)
{
    if (desc == nullptr)
    {
        return 1;
    }

    const MKL_INT ctxt = static_cast<MKL_INT>(desc[1]);
    const MKL_INT ma = static_cast<MKL_INT>(desc[2]);
    const MKL_INT na = static_cast<MKL_INT>(desc[3]);
    const MKL_INT mb = static_cast<MKL_INT>(desc[4]);
    const MKL_INT nb = static_cast<MKL_INT>(desc[5]);
    const MKL_INT rsrc = static_cast<MKL_INT>(desc[6]);
    const MKL_INT csrc = static_cast<MKL_INT>(desc[7]);
    if (mb <= 0 || nb <= 0)
    {
        return 1;
    }

    MKL_INT nprow = 0, npcol = 0, myprow = 0, mypcol = 0;
    extern void abacus_mkl_scalapack_Cblacs_gridinfo(MKL_INT, MKL_INT*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("Cblacs_gridinfo");
    abacus_mkl_scalapack_Cblacs_gridinfo(ctxt, &nprow, &npcol, &myprow, &mypcol);
    if (nprow <= 0 || npcol <= 0)
    {
        return std::max<MKL_INT>(1, na + nb);
    }

    const MKL_INT local_n = na + (ja - 1) % nb;
    const MKL_INT local_cols = abacus_mkl_scalapack_numroc_(&local_n, &nb, &mypcol, &csrc, &npcol);
    if (nprow == npcol)
    {
        return std::max<MKL_INT>(1, local_cols + nb);
    }

    const MKL_INT local_rows = abacus_mkl_scalapack_numroc_(&ma, &mb, &myprow, &rsrc, &nprow);
    const MKL_INT lcm = nprow / gcd(nprow, npcol) * npcol;
    const MKL_INT row_term = ceil_div(ceil_div(local_rows, mb), std::max<MKL_INT>(1, lcm / nprow));
    return std::max<MKL_INT>(1, local_cols + std::max(row_term, nb));
}
}

inline int abacus_ilp64_numroc_(const int* n, const int* nb, const int* iproc, const int* srcproc, const int* nprocs)
{
    return static_cast<int>(abacus_mkl_scalapack_numroc_(blas_abi::input(n), blas_abi::input(nb), blas_abi::input(iproc), blas_abi::input(srcproc), blas_abi::input(nprocs)));
}

inline void abacus_ilp64_descinit_(int* desc, const int* m, const int* n, const int* mb, const int* nb, const int* irsrc, const int* icsrc, const int* ictxt, const int* lld, int* info)
{
    std::vector<MKL_INT> desc64(9);
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_descinit_(desc64.data(), blas_abi::input(m), blas_abi::input(n), blas_abi::input(mb), blas_abi::input(nb), blas_abi::input(irsrc), blas_abi::input(icsrc), blas_abi::input(ictxt), blas_abi::input(lld), &info64);
    abacus_ilp64_scalapack_detail::copy_out(desc, desc64, 9);
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pddot_(int* n, double* dot, double* x, int* ix, int* jx, int* descx, int* incx, double* y, int* iy, int* jy, int* descy, int* incy)
{
    abacus_mkl_scalapack_pddot_(blas_abi::input(n), dot, x, blas_abi::input(ix), blas_abi::input(jx), abacus_ilp64_scalapack_detail::descriptor(descx).data(), blas_abi::input(incx), y, blas_abi::input(iy), blas_abi::input(jy), abacus_ilp64_scalapack_detail::descriptor(descy).data(), blas_abi::input(incy));
}

inline void abacus_ilp64_pzdotc_(int* n, std::complex<double>* dot, std::complex<double>* x, int* ix, int* jx, int* descx, int* incx, std::complex<double>* y, int* iy, int* jy, int* descy, int* incy)
{
    abacus_mkl_scalapack_pzdotc_(blas_abi::input(n), dot, x, blas_abi::input(ix), blas_abi::input(jx), abacus_ilp64_scalapack_detail::descriptor(descx).data(), blas_abi::input(incx), y, blas_abi::input(iy), blas_abi::input(jy), abacus_ilp64_scalapack_detail::descriptor(descy).data(), blas_abi::input(incy));
}

inline void abacus_ilp64_pdpotrf_(char* uplo, int* n, double* a, int* ia, int* ja, int* desca, int* info)
{
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_pdpotrf_(uplo, blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), &info64);
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pzpotrf_(char* uplo, int* n, std::complex<double>* a, int* ia, int* ja, int* desca, int* info)
{
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_pzpotrf_(uplo, blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), &info64);
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pdtran_(const int* m, const int* n, const double* alpha, const double* a, const int* ia, const int* ja, const int* desca, const double* beta, double* c, const int* ic, const int* jc, const int* descc)
{
    abacus_mkl_scalapack_pdtran_(blas_abi::input(m), blas_abi::input(n), alpha, a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), beta, c, blas_abi::input(ic), blas_abi::input(jc), abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline void abacus_ilp64_pztranu_(const int* m, const int* n, const std::complex<double>* alpha, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, const std::complex<double>* beta, std::complex<double>* c, const int* ic, const int* jc, const int* descc)
{
    abacus_mkl_scalapack_pztranu_(blas_abi::input(m), blas_abi::input(n), alpha, a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), beta, c, blas_abi::input(ic), blas_abi::input(jc), abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline void abacus_ilp64_pztranc_(const int* m, const int* n, const std::complex<double>* alpha, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, const std::complex<double>* beta, std::complex<double>* c, const int* ic, const int* jc, const int* descc)
{
    abacus_mkl_scalapack_pztranc_(blas_abi::input(m), blas_abi::input(n), alpha, a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), beta, c, blas_abi::input(ic), blas_abi::input(jc), abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline double abacus_ilp64_pdlange_(const char* norm, const int* m, const int* n, const double* a, const int* ia, const int* ja, const int* desca, double* work)
{
    return abacus_mkl_scalapack_pdlange_(norm, blas_abi::input(m), blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), work);
}

inline double abacus_ilp64_pzlange_(const char* norm, const int* m, const int* n, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, double* work)
{
    return abacus_mkl_scalapack_pzlange_(norm, blas_abi::input(m), blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), work);
}

inline void abacus_ilp64_pzgemv_(const char* transa, const int* M, const int* N, const double* alpha, const std::complex<double>* A, const int* IA, const int* JA, const int* DESCA, const std::complex<double>* B, const int* IB, const int* JB, const int* DESCB, const int* K, const double* beta, std::complex<double>* C, const int* IC, const int* JC, const int* DESCC, const int* L)
{
    abacus_mkl_scalapack_pzgemv_(transa, blas_abi::input(M), blas_abi::input(N), alpha, A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), blas_abi::input(K), beta, C, blas_abi::input(IC), blas_abi::input(JC), abacus_ilp64_scalapack_detail::descriptor(DESCC).data(), blas_abi::input(L));
}

inline void abacus_ilp64_pdgemv_(const char* transa, const int* M, const int* N, const double* alpha, const double* A, const int* IA, const int* JA, const int* DESCA, const double* B, const int* IB, const int* JB, const int* DESCB, const int* K, const double* beta, double* C, const int* IC, const int* JC, const int* DESCC, const int* L)
{
    abacus_mkl_scalapack_pdgemv_(transa, blas_abi::input(M), blas_abi::input(N), alpha, A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), blas_abi::input(K), beta, C, blas_abi::input(IC), blas_abi::input(JC), abacus_ilp64_scalapack_detail::descriptor(DESCC).data(), blas_abi::input(L));
}

inline void abacus_ilp64_pdgemm_(const char* transa, const char* transb, const int* M, const int* N, const int* K, const double* alpha, const double* A, const int* IA, const int* JA, const int* DESCA, const double* B, const int* IB, const int* JB, const int* DESCB, const double* beta, double* C, const int* IC, const int* JC, const int* DESCC)
{
    abacus_mkl_scalapack_pdgemm_(transa, transb, blas_abi::input(M), blas_abi::input(N), blas_abi::input(K), alpha, A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), beta, C, blas_abi::input(IC), blas_abi::input(JC), abacus_ilp64_scalapack_detail::descriptor(DESCC).data());
}

inline void abacus_ilp64_pzgemm_(const char* transa, const char* transb, const int* M, const int* N, const int* K, const std::complex<double>* alpha, const std::complex<double>* A, const int* IA, const int* JA, const int* DESCA, const std::complex<double>* B, const int* IB, const int* JB, const int* DESCB, const std::complex<double>* beta, std::complex<double>* C, const int* IC, const int* JC, const int* DESCC)
{
    abacus_mkl_scalapack_pzgemm_(transa, transb, blas_abi::input(M), blas_abi::input(N), blas_abi::input(K), alpha, A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), beta, C, blas_abi::input(IC), blas_abi::input(JC), abacus_ilp64_scalapack_detail::descriptor(DESCC).data());
}

inline void abacus_ilp64_pdsymm_(const char* side, const char* uplo, const int* m, const int* n, const double* alpha, const double* a, const int* ia, const int* ja, const int* desca, const double* b, const int* ib, const int* jb, const int* descb, const double* beta, double* c, const int* ic, const int* jc, const int* descc)
{
    MKL_INT m64 = *m, n64 = *n, ia64 = *ia, ja64 = *ja, ib64 = *ib, jb64 = *jb, ic64 = *ic, jc64 = *jc;
    abacus_mkl_scalapack_pdsymm_(side, uplo, &m64, &n64, alpha, a, &ia64, &ja64, abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, &ib64, &jb64, abacus_ilp64_scalapack_detail::descriptor(descb).data(), beta, c, &ic64, &jc64, abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline void abacus_ilp64_pdtrmm_(char* side, char* uplo, char* transa, char* diag, int* m, int* n, double* alpha, double* a, int* ia, int* ja, int* desca, double* b, int* ib, int* jb, int* descb)
{
    MKL_INT m64 = *m, n64 = *n, ia64 = *ia, ja64 = *ja, ib64 = *ib, jb64 = *jb;
    abacus_mkl_scalapack_pdtrmm_(side, uplo, transa, diag, &m64, &n64, alpha, a, &ia64, &ja64, abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, &ib64, &jb64, abacus_ilp64_scalapack_detail::descriptor(descb).data());
}

inline void abacus_ilp64_pztrmm_(char* side, char* uplo, char* transa, char* diag, int* m, int* n, std::complex<double>* alpha, std::complex<double>* a, int* ia, int* ja, int* desca, std::complex<double>* b, int* ib, int* jb, int* descb)
{
    MKL_INT m64 = *m, n64 = *n, ia64 = *ia, ja64 = *ja, ib64 = *ib, jb64 = *jb;
    abacus_mkl_scalapack_pztrmm_(side, uplo, transa, diag, &m64, &n64, alpha, a, &ia64, &ja64, abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, &ib64, &jb64, abacus_ilp64_scalapack_detail::descriptor(descb).data());
}

inline void abacus_ilp64_pzhemm_(const char* side, const char* uplo, const int* m, const int* n, const std::complex<double>* alpha, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, const std::complex<double>* b, const int* ib, const int* jb, const int* descb, const std::complex<double>* beta, std::complex<double>* c, const int* ic, const int* jc, const int* descc)
{
    MKL_INT m64 = *m, n64 = *n, ia64 = *ia, ja64 = *ja, ib64 = *ib, jb64 = *jb, ic64 = *ic, jc64 = *jc;
    abacus_mkl_scalapack_pzhemm_(side, uplo, &m64, &n64, alpha, a, &ia64, &ja64, abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, &ib64, &jb64, abacus_ilp64_scalapack_detail::descriptor(descb).data(), beta, c, &ic64, &jc64, abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline void abacus_ilp64_pzgetrf_(const int* M, const int* N, std::complex<double>* A, const int* IA, const int* JA, const int* DESCA, int* ipiv, int* info)
{
    auto ipiv64 = abacus_ilp64_scalapack_detail::copy_in(ipiv, abacus_ilp64_scalapack_detail::pivot_size(DESCA));
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_pzgetrf_(blas_abi::input(M), blas_abi::input(N), A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), ipiv64.data(), &info64);
    abacus_ilp64_scalapack_detail::copy_out(ipiv, ipiv64, ipiv64.size());
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pzgesv_(const int* n, const int* nrhs, const std::complex<double>* A, const int* ia, const int* ja, const int* desca, int* ipiv, std::complex<double>* B, const int* ib, const int* jb, const int* descb, int* info)
{
    auto ipiv64 = abacus_ilp64_scalapack_detail::copy_in(ipiv, abacus_ilp64_scalapack_detail::pivot_size(desca));
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_pzgesv_(blas_abi::input(n), blas_abi::input(nrhs), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), ipiv64.data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), &info64);
    abacus_ilp64_scalapack_detail::copy_out(ipiv, ipiv64, ipiv64.size());
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pzgetri_(const int* n, const std::complex<double>* A, const int* ia, const int* ja, const int* desca, int* ipiv, const std::complex<double>* work, const int* lwork, int* iwork, const int* liwork, int* info)
{
    const MKL_INT ja64 = *ja;
    const bool query_iwork = *liwork < 0;
    MKL_INT liwork64 = query_iwork ? abacus_ilp64_scalapack_detail::pzgetri_iwork_size(ja64, desca) : *liwork;
    auto ipiv64 = abacus_ilp64_scalapack_detail::copy_in(ipiv, abacus_ilp64_scalapack_detail::pivot_size(desca));
    auto iwork64 = query_iwork
        ? std::vector<MKL_INT>(static_cast<std::size_t>(std::max<MKL_INT>(1, liwork64)), 0)
        : abacus_ilp64_scalapack_detail::copy_in(iwork, abacus_ilp64_scalapack_detail::workspace_size(liwork));
    MKL_INT info64 = 0;
    abacus_mkl_scalapack_pzgetri_(blas_abi::input(n), A, blas_abi::input(ia), &ja64, abacus_ilp64_scalapack_detail::descriptor(desca).data(), ipiv64.data(), work, blas_abi::input(lwork), iwork64.data(), &liwork64, &info64);
    if (query_iwork)
    {
        *iwork = static_cast<int>(iwork64[0]);
    }
    *info = static_cast<int>(info64);
}

inline void abacus_ilp64_pzgeadd_(const char* transa, const int* m, const int* n, const std::complex<double>* alpha, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, const std::complex<double>* beta, const std::complex<double>* c, const int* ic, const int* jc, const int* descc)
{
    abacus_mkl_scalapack_pzgeadd_(transa, blas_abi::input(m), blas_abi::input(n), alpha, a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), beta, c, blas_abi::input(ic), blas_abi::input(jc), abacus_ilp64_scalapack_detail::descriptor(descc).data());
}

inline void abacus_ilp64_pdgemr2d_(const int* M, const int* N, double* A, const int* IA, const int* JA, const int* DESCA, double* B, const int* IB, const int* JB, const int* DESCB, const int* ICTXT)
{
    abacus_mkl_scalapack_pdgemr2d_(blas_abi::input(M), blas_abi::input(N), A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), blas_abi::input(ICTXT));
}

inline void abacus_ilp64_pzgemr2d_(const int* M, const int* N, std::complex<double>* A, const int* IA, const int* JA, const int* DESCA, std::complex<double>* B, const int* IB, const int* JB, const int* DESCB, const int* ICTXT)
{
    abacus_mkl_scalapack_pzgemr2d_(blas_abi::input(M), blas_abi::input(N), A, blas_abi::input(IA), blas_abi::input(JA), abacus_ilp64_scalapack_detail::descriptor(DESCA).data(), B, blas_abi::input(IB), blas_abi::input(JB), abacus_ilp64_scalapack_detail::descriptor(DESCB).data(), blas_abi::input(ICTXT));
}

namespace abacus_ilp64_scalapack_detail
{
// A global submatrix maps to a contiguous interval of local rows and columns.
// Preserve elements outside that interval, including leading-dimension padding.
struct IntegerSubmatrix
{
    MKL_INT row_begin = 0;
    MKL_INT row_end = 0;
    MKL_INT col_begin = 0;
    MKL_INT col_end = 0;
    MKL_INT stride = 0;
    std::vector<MKL_INT> values;

    IntegerSubmatrix(const MKL_INT* desc, MKL_INT ia, MKL_INT ja, MKL_INT m, MKL_INT n)
    {
        if (desc[1] < 0 || !m || !n) return;
        MKL_INT rows, cols, row, col;
        extern void abacus_mkl_scalapack_Cblacs_gridinfo(MKL_INT, MKL_INT*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("Cblacs_gridinfo");
        abacus_mkl_scalapack_Cblacs_gridinfo(desc[1], &rows, &cols, &row, &col);
        if (row < 0 || col < 0) return;
        const auto local_count = [](MKL_INT end, const MKL_INT* block, MKL_INT process,
                                    const MKL_INT* first, MKL_INT count) {
            return abacus_mkl_scalapack_numroc_(&end, block, &process, first, &count);
        };
        row_begin = local_count(ia - 1, desc + 4, row, desc + 6, rows);
        row_end = local_count(ia - 1 + m, desc + 4, row, desc + 6, rows);
        col_begin = local_count(ja - 1, desc + 5, col, desc + 7, cols);
        col_end = local_count(ja - 1 + n, desc + 5, col, desc + 7, cols);
        stride = desc[8];
        values.resize(static_cast<std::size_t>(stride) * col_end);
    }

    template <class From, class To>
    void copy(const From* from, To* to) const
    {
        for (MKL_INT j = col_begin; j < col_end; ++j)
            for (MKL_INT i = row_begin; i < row_end; ++i)
            {
                const auto index = static_cast<std::size_t>(j) * stride + i;
                to[index] = static_cast<To>(from[index]);
            }
    }
};
}

inline void abacus_ilp64_Cpigemr2d(int m, int n, int* A, int ia, int ja, int* desca, int* B, int ib, int jb, int* descb, int ictxt)
{
    using namespace abacus_ilp64_scalapack_detail;
    auto src_desc = descriptor(desca);
    auto dst_desc = descriptor(descb);
    IntegerSubmatrix src(src_desc.data(), ia, ja, m, n);
    IntegerSubmatrix dst(dst_desc.data(), ib, jb, m, n);
    src.copy(A, src.values.data());
    abacus_mkl_scalapack_Cpigemr2d(m, n, src.values.data(), ia, ja, src_desc.data(),
                                   dst.values.data(), ib, jb, dst_desc.data(), ictxt);
    dst.copy(dst.values.data(), B);
}

inline void abacus_ilp64_Cpdgemr2d(int m, int n, double* A, int ia, int ja, int* desca, double* B, int ib, int jb, int* descb, int ictxt)
{
    abacus_mkl_scalapack_Cpdgemr2d(m, n, A, ia, ja, abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, ib, jb, abacus_ilp64_scalapack_detail::descriptor(descb).data(), ictxt);
}

inline void abacus_ilp64_Cpzgemr2d(int m, int n, std::complex<double>* A, int ia, int ja, int* desca, std::complex<double>* B, int ib, int jb, int* descb, int ictxt)
{
    abacus_mkl_scalapack_Cpzgemr2d(m, n, A, ia, ja, abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, ib, jb, abacus_ilp64_scalapack_detail::descriptor(descb).data(), ictxt);
}

inline void abacus_ilp64_Cpsgemr2d(int m, int n, float* A, int ia, int ja, int* desca, float* B, int ib, int jb, int* descb, int ictxt)
{
    abacus_mkl_scalapack_Cpsgemr2d(m, n, A, ia, ja, abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, ib, jb, abacus_ilp64_scalapack_detail::descriptor(descb).data(), ictxt);
}

inline void abacus_ilp64_Cpcgemr2d(int m, int n, std::complex<float>* A, int ia, int ja, int* desca, std::complex<float>* B, int ib, int jb, int* descb, int ictxt)
{
    abacus_mkl_scalapack_Cpcgemr2d(m, n, A, ia, ja, abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, ib, jb, abacus_ilp64_scalapack_detail::descriptor(descb).data(), ictxt);
}

extern "C" void abacus_mkl_pdlacpy(const char* uplo, const MKL_INT* m, const MKL_INT* n, const double* a, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, double* b, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb) __asm__("pdlacpy_");
inline void abacus_ilp64_pdlacpy_(const char* uplo, const int* m, const int* n, const double* a, const int* ia, const int* ja, const int* desca, double* b, const int* ib, const int* jb, const int* descb)
{
    abacus_mkl_pdlacpy(uplo, blas_abi::input(m), blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data());
}
#define pdlacpy_ abacus_ilp64_pdlacpy_

extern "C" void abacus_mkl_pzlacpy(const char* uplo, const MKL_INT* m, const MKL_INT* n, const std::complex<double>* a, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, std::complex<double>* b, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb) __asm__("pzlacpy_");
inline void abacus_ilp64_pzlacpy_(const char* uplo, const int* m, const int* n, const std::complex<double>* a, const int* ia, const int* ja, const int* desca, std::complex<double>* b, const int* ib, const int* jb, const int* descb)
{
    abacus_mkl_pzlacpy(uplo, blas_abi::input(m), blas_abi::input(n), a, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), b, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data());
}
#define pzlacpy_ abacus_ilp64_pzlacpy_

extern "C" void abacus_mkl_pdgesv( const MKL_INT *n, const MKL_INT *nrhs, double *A, const MKL_INT *ia, const MKL_INT *ja, const MKL_INT *desca, MKL_INT *ipiv, double* B, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT*descb, MKL_INT *info ) __asm__("pdgesv_");
inline void abacus_ilp64_pdgesv_( const int *n, const int *nrhs, double *A, const int *ia, const int *ja, const int *desca, int *ipiv, double* B, const int* ib, const int* jb, const int*descb, int *info )
{
    std::vector<MKL_INT> pivots(abacus_ilp64_scalapack_detail::pivot_size(desca));
    MKL_INT status = 0;
    abacus_mkl_pdgesv(blas_abi::input(n), blas_abi::input(nrhs), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), pivots.data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), &status);
    abacus_ilp64_scalapack_detail::copy_out(ipiv, pivots, pivots.size());
    *info = static_cast<int>(status);
}
#define pdgesv_ abacus_ilp64_pdgesv_

extern "C" void abacus_mkl_pdpotrs(const char* uplo, const MKL_INT* n, const MKL_INT* nrhs, const double* A, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, double* B, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb, MKL_INT* info) __asm__("pdpotrs_");
inline void abacus_ilp64_pdpotrs_(const char* uplo, const int* n, const int* nrhs, const double* A, const int* ia, const int* ja, const int* desca, double* B, const int* ib, const int* jb, const int* descb, int* info)
{
    MKL_INT status = 0;
    abacus_mkl_pdpotrs(uplo, blas_abi::input(n), blas_abi::input(nrhs), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), &status);
    *info = static_cast<int>(status);
}
#define pdpotrs_ abacus_ilp64_pdpotrs_

extern "C" void abacus_mkl_pzpotrs(const char* uplo, const MKL_INT* n, const MKL_INT* nrhs, const std::complex<double>* A, const MKL_INT* ia, const MKL_INT* ja, const MKL_INT* desca, std::complex<double>* B, const MKL_INT* ib, const MKL_INT* jb, const MKL_INT* descb, MKL_INT* info) __asm__("pzpotrs_");
inline void abacus_ilp64_pzpotrs_(const char* uplo, const int* n, const int* nrhs, const std::complex<double>* A, const int* ia, const int* ja, const int* desca, std::complex<double>* B, const int* ib, const int* jb, const int* descb, int* info)
{
    MKL_INT status = 0;
    abacus_mkl_pzpotrs(uplo, blas_abi::input(n), blas_abi::input(nrhs), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), &status);
    *info = static_cast<int>(status);
}
#define pzpotrs_ abacus_ilp64_pzpotrs_

#define numroc_ abacus_ilp64_numroc_
#define descinit_ abacus_ilp64_descinit_
#define pddot_ abacus_ilp64_pddot_
#define pzdotc_ abacus_ilp64_pzdotc_
#define pdpotrf_ abacus_ilp64_pdpotrf_
#define pzpotrf_ abacus_ilp64_pzpotrf_
#define pdtran_ abacus_ilp64_pdtran_
#define pztranu_ abacus_ilp64_pztranu_
#define pztranc_ abacus_ilp64_pztranc_
#define pdlange_ abacus_ilp64_pdlange_
#define pzlange_ abacus_ilp64_pzlange_
#define pzgemv_ abacus_ilp64_pzgemv_
#define pdgemv_ abacus_ilp64_pdgemv_
#define pdgemm_ abacus_ilp64_pdgemm_
#define pzgemm_ abacus_ilp64_pzgemm_
#define pdsymm_ abacus_ilp64_pdsymm_
#define pdtrmm_ abacus_ilp64_pdtrmm_
#define pztrmm_ abacus_ilp64_pztrmm_
#define pzhemm_ abacus_ilp64_pzhemm_
#define pzgetrf_ abacus_ilp64_pzgetrf_
#define pzgesv_ abacus_ilp64_pzgesv_
#define pzgetri_ abacus_ilp64_pzgetri_
#define pdsygvx_ abacus_ilp64_pdsygvx_
#define pzhegvx_ abacus_ilp64_pzhegvx_
#define pssygvx_ abacus_ilp64_pssygvx_
#define pchegvx_ abacus_ilp64_pchegvx_
#define pzgeadd_ abacus_ilp64_pzgeadd_
#define pdgemr2d_ abacus_ilp64_pdgemr2d_
#define pzgemr2d_ abacus_ilp64_pzgemr2d_
#define Cpigemr2d abacus_ilp64_Cpigemr2d
#define Cpdgemr2d abacus_ilp64_Cpdgemr2d
#define Cpzgemr2d abacus_ilp64_Cpzgemr2d
#define Cpsgemr2d abacus_ilp64_Cpsgemr2d
#define Cpcgemr2d abacus_ilp64_Cpcgemr2d


inline void abacus_ilp64_pdsygvx_(const int* itype, const char* jobz, const char* range, const char* uplo, const int* n, double* A, const int* ia, const int* ja, const int* desca, double* B, const int* ib, const int* jb, const int* descb, const double* vl, const double* vu, const int* il, const int* iu, const double* abstol, int* m, int* nz, double* w, const double* orfac, double* Z, const int* iz, const int* jz, const int* descz, double* work, int* lwork, int* iwork, int* liwork, int* ifail, int* iclustr, double* gap, int* info)
{
    const bool query = *lwork == -1 || *liwork == -1;
    MKL_INT m64 = 0, nz64 = 0, liwork64 = *liwork, info64 = 0;
    std::vector<MKL_INT> iwork64(query ? 1 : abacus_ilp64_scalapack_detail::workspace_size(liwork));
    std::vector<MKL_INT> ifail64(query ? 1 : std::max(1, *n));
    std::vector<MKL_INT> iclustr64(query ? 1 : abacus_ilp64_scalapack_detail::cluster_size(desca));
    abacus_mkl_scalapack_pdsygvx_(blas_abi::input(itype), jobz, range, uplo, blas_abi::input(n), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), vl, vu, blas_abi::input(il), blas_abi::input(iu), abstol, &m64, &nz64, w, orfac, Z, blas_abi::input(iz), blas_abi::input(jz), abacus_ilp64_scalapack_detail::descriptor(descz).data(), work, blas_abi::input(lwork), iwork64.data(), &liwork64, ifail64.data(), iclustr64.data(), gap, &info64);
    *m = static_cast<int>(m64); *nz = static_cast<int>(nz64); *liwork = static_cast<int>(liwork64); *info = static_cast<int>(info64);
    if (info64 < 0) return;
    iwork[0] = static_cast<int>(iwork64[0]);
    if (query || *jobz == 'N' || *jobz == 'n') return;
    abacus_ilp64_scalapack_detail::copy_out(ifail, ifail64, ifail64.size());
    abacus_ilp64_scalapack_detail::copy_out(iclustr, iclustr64, iclustr64.size());
}

inline void abacus_ilp64_pzhegvx_(const int* itype, const char* jobz, const char* range, const char* uplo, const int* n, std::complex<double>* A, const int* ia, const int* ja, const int* desca, std::complex<double>* B, const int* ib, const int* jb, const int* descb, const double* vl, const double* vu, const int* il, const int* iu, const double* abstol, int* m, int* nz, double* w, const double* orfac, std::complex<double>* Z, const int* iz, const int* jz, const int* descz, std::complex<double>* work, int* lwork, double* rwork, int* lrwork, int* iwork, int* liwork, int* ifail, int* iclustr, double* gap, int* info)
{
    const bool query = *lwork == -1 || *liwork == -1 || *lrwork == -1;
    MKL_INT m64 = 0, nz64 = 0, liwork64 = *liwork, info64 = 0;
    std::vector<MKL_INT> iwork64(query ? 1 : abacus_ilp64_scalapack_detail::workspace_size(liwork));
    std::vector<MKL_INT> ifail64(query ? 1 : std::max(1, *n));
    std::vector<MKL_INT> iclustr64(query ? 1 : abacus_ilp64_scalapack_detail::cluster_size(desca));
    abacus_mkl_scalapack_pzhegvx_(blas_abi::input(itype), jobz, range, uplo, blas_abi::input(n), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), vl, vu, blas_abi::input(il), blas_abi::input(iu), abstol, &m64, &nz64, w, orfac, Z, blas_abi::input(iz), blas_abi::input(jz), abacus_ilp64_scalapack_detail::descriptor(descz).data(), work, blas_abi::input(lwork), rwork, blas_abi::input(lrwork), iwork64.data(), &liwork64, ifail64.data(), iclustr64.data(), gap, &info64);
    *m = static_cast<int>(m64); *nz = static_cast<int>(nz64); *liwork = static_cast<int>(liwork64); *info = static_cast<int>(info64);
    if (info64 < 0) return;
    iwork[0] = static_cast<int>(iwork64[0]);
    if (query || *jobz == 'N' || *jobz == 'n') return;
    abacus_ilp64_scalapack_detail::copy_out(ifail, ifail64, ifail64.size());
    abacus_ilp64_scalapack_detail::copy_out(iclustr, iclustr64, iclustr64.size());
}

inline void abacus_ilp64_pssygvx_(const int* itype, const char* jobz, const char* range, const char* uplo, const int* n, float* A, const int* ia, const int* ja, const int* desca, float* B, const int* ib, const int* jb, const int* descb, const float* vl, const float* vu, const int* il, const int* iu, const float* abstol, int* m, int* nz, float* w, const float* orfac, float* Z, const int* iz, const int* jz, const int* descz, float* work, int* lwork, int* iwork, int* liwork, int* ifail, int* iclustr, float* gap, int* info)
{
    const bool query = *lwork == -1 || *liwork == -1;
    MKL_INT m64 = 0, nz64 = 0, liwork64 = *liwork, info64 = 0;
    std::vector<MKL_INT> iwork64(query ? 1 : abacus_ilp64_scalapack_detail::workspace_size(liwork));
    std::vector<MKL_INT> ifail64(query ? 1 : std::max(1, *n));
    std::vector<MKL_INT> iclustr64(query ? 1 : abacus_ilp64_scalapack_detail::cluster_size(desca));
    abacus_mkl_scalapack_pssygvx_(blas_abi::input(itype), jobz, range, uplo, blas_abi::input(n), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), vl, vu, blas_abi::input(il), blas_abi::input(iu), abstol, &m64, &nz64, w, orfac, Z, blas_abi::input(iz), blas_abi::input(jz), abacus_ilp64_scalapack_detail::descriptor(descz).data(), work, blas_abi::input(lwork), iwork64.data(), &liwork64, ifail64.data(), iclustr64.data(), gap, &info64);
    *m = static_cast<int>(m64); *nz = static_cast<int>(nz64); *liwork = static_cast<int>(liwork64); *info = static_cast<int>(info64);
    if (info64 < 0) return;
    iwork[0] = static_cast<int>(iwork64[0]);
    if (query || *jobz == 'N' || *jobz == 'n') return;
    abacus_ilp64_scalapack_detail::copy_out(ifail, ifail64, ifail64.size());
    abacus_ilp64_scalapack_detail::copy_out(iclustr, iclustr64, iclustr64.size());
}

inline void abacus_ilp64_pchegvx_(const int* itype, const char* jobz, const char* range, const char* uplo, const int* n, std::complex<float>* A, const int* ia, const int* ja, const int* desca, std::complex<float>* B, const int* ib, const int* jb, const int* descb, const float* vl, const float* vu, const int* il, const int* iu, const float* abstol, int* m, int* nz, float* w, const float* orfac, std::complex<float>* Z, const int* iz, const int* jz, const int* descz, std::complex<float>* work, int* lwork, float* rwork, int* lrwork, int* iwork, int* liwork, int* ifail, int* iclustr, float* gap, int* info)
{
    const bool query = *lwork == -1 || *liwork == -1 || *lrwork == -1;
    MKL_INT m64 = 0, nz64 = 0, liwork64 = *liwork, info64 = 0;
    std::vector<MKL_INT> iwork64(query ? 1 : abacus_ilp64_scalapack_detail::workspace_size(liwork));
    std::vector<MKL_INT> ifail64(query ? 1 : std::max(1, *n));
    std::vector<MKL_INT> iclustr64(query ? 1 : abacus_ilp64_scalapack_detail::cluster_size(desca));
    abacus_mkl_scalapack_pchegvx_(blas_abi::input(itype), jobz, range, uplo, blas_abi::input(n), A, blas_abi::input(ia), blas_abi::input(ja), abacus_ilp64_scalapack_detail::descriptor(desca).data(), B, blas_abi::input(ib), blas_abi::input(jb), abacus_ilp64_scalapack_detail::descriptor(descb).data(), vl, vu, blas_abi::input(il), blas_abi::input(iu), abstol, &m64, &nz64, w, orfac, Z, blas_abi::input(iz), blas_abi::input(jz), abacus_ilp64_scalapack_detail::descriptor(descz).data(), work, blas_abi::input(lwork), rwork, blas_abi::input(lrwork), iwork64.data(), &liwork64, ifail64.data(), iclustr64.data(), gap, &info64);
    *m = static_cast<int>(m64); *nz = static_cast<int>(nz64); *liwork = static_cast<int>(liwork64); *info = static_cast<int>(info64);
    if (info64 < 0) return;
    iwork[0] = static_cast<int>(iwork64[0]);
    if (query || *jobz == 'N' || *jobz == 'n') return;
    abacus_ilp64_scalapack_detail::copy_out(ifail, ifail64, ifail64.size());
    abacus_ilp64_scalapack_detail::copy_out(iclustr, iclustr64, iclustr64.size());
}

#endif
