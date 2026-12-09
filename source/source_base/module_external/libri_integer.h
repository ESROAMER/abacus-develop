#ifndef ABACUS_LIBRI_INTEGER_H
#define ABACUS_LIBRI_INTEGER_H
// LibRI's header-only CPU interface owns int scalar arguments. Isolate its
// upstream LP64 declarations and route only its calls to the typed functions.
#include "source_base/module_container/base/third_party/blas.h"
#include "source_base/module_container/base/third_party/lapack.h"
extern "C" void ssyev_(const char*, const char*, const MathInt*, float*, const MathInt*, float*, float*, const MathInt*, MathInt*);
extern "C" void dsyrk_(const char*, const char*, const MathInt*, const MathInt*, const double*, const double*, const MathInt*, const double*, double*, const MathInt*);
#define snrm2_ libri_lp64_snrm2_
#define dnrm2_ libri_lp64_dnrm2_
#define scnrm2_ libri_lp64_scnrm2_
#define dznrm2_ libri_lp64_dznrm2_
#define saxpy_ libri_lp64_saxpy_
#define daxpy_ libri_lp64_daxpy_
#define caxpy_ libri_lp64_caxpy_
#define zaxpy_ libri_lp64_zaxpy_
#define sdot_ libri_lp64_sdot_
#define ddot_ libri_lp64_ddot_
#define sgemv_ libri_lp64_sgemv_
#define dgemv_ libri_lp64_dgemv_
#define cgemv_ libri_lp64_cgemv_
#define zgemv_ libri_lp64_zgemv_
#define sgemm_ libri_lp64_sgemm_
#define dgemm_ libri_lp64_dgemm_
#define cgemm_ libri_lp64_cgemm_
#define zgemm_ libri_lp64_zgemm_
#define dsyrk_ libri_lp64_dsyrk_
#define spotrf_ libri_lp64_spotrf_
#define dpotrf_ libri_lp64_dpotrf_
#define cpotrf_ libri_lp64_cpotrf_
#define zpotrf_ libri_lp64_zpotrf_
#define spotri_ libri_lp64_spotri_
#define dpotri_ libri_lp64_dpotri_
#define cpotri_ libri_lp64_cpotri_
#define zpotri_ libri_lp64_zpotri_
#define ssyev_ libri_lp64_ssyev_
#define dsyev_ libri_lp64_dsyev_
#define cheev_ libri_lp64_cheev_
#define zheev_ libri_lp64_zheev_
#include <RI/global/Blas-Fortran.h>
#include <RI/global/Lapack-Fortran.h>
#undef snrm2_
#undef dnrm2_
#undef scnrm2_
#undef dznrm2_
#undef saxpy_
#undef daxpy_
#undef caxpy_
#undef zaxpy_
#undef sdot_
#undef ddot_
#undef sgemv_
#undef dgemv_
#undef cgemv_
#undef zgemv_
#undef sgemm_
#undef dgemm_
#undef cgemm_
#undef zgemm_
#undef dsyrk_
#undef spotrf_
#undef dpotrf_
#undef cpotrf_
#undef zpotrf_
#undef spotri_
#undef dpotri_
#undef cpotri_
#undef zpotri_
#undef ssyev_
#undef dsyev_
#undef cheev_
#undef zheev_

namespace libri_integer
{
inline MathInput argument(const int* p) { return math_input(p); }
template <class T> inline T* argument(T* p) { return p; }
}
namespace RI { namespace Blas_Interface {
#define ABACUS_RI_BLAS(name) \
template <class... P> inline auto name(P*... p) -> decltype(::name(libri_integer::argument(p)...)) \
{ return ::name(libri_integer::argument(p)...); }
ABACUS_RI_BLAS(snrm2_)
ABACUS_RI_BLAS(dnrm2_)
ABACUS_RI_BLAS(scnrm2_)
ABACUS_RI_BLAS(dznrm2_)
ABACUS_RI_BLAS(saxpy_)
ABACUS_RI_BLAS(daxpy_)
ABACUS_RI_BLAS(caxpy_)
ABACUS_RI_BLAS(zaxpy_)
ABACUS_RI_BLAS(sdot_)
ABACUS_RI_BLAS(ddot_)
ABACUS_RI_BLAS(sgemv_)
ABACUS_RI_BLAS(dgemv_)
ABACUS_RI_BLAS(cgemv_)
ABACUS_RI_BLAS(zgemv_)
ABACUS_RI_BLAS(sgemm_)
ABACUS_RI_BLAS(dgemm_)
ABACUS_RI_BLAS(cgemm_)
ABACUS_RI_BLAS(zgemm_)
ABACUS_RI_BLAS(dsyrk_)
#undef ABACUS_RI_BLAS
} namespace Lapack_Interface {
inline void spotrf_(const char* u, const int* n, float* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::spotrf_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void dpotrf_(const char* u, const int* n, double* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::dpotrf_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void cpotrf_(const char* u, const int* n, std::complex<float>* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::cpotrf_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void zpotrf_(const char* u, const int* n, std::complex<double>* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::zpotrf_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void spotri_(const char* u, const int* n, float* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::spotri_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void dpotri_(const char* u, const int* n, double* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::dpotri_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void cpotri_(const char* u, const int* n, std::complex<float>* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::cpotri_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void zpotri_(const char* u, const int* n, std::complex<double>* a, const int* lda, int* info)
{
    MathInt status = 0;
    ::zpotri_(u, math_input(n), a, math_input(lda), &status);
    *info = math_int_to_int(status);
}
inline void ssyev_(const char* job, const char* u, const int* n, float* a, const int* lda, float* w, float* work, const int* lw, int* info)
{
    MathInt status = 0;
    ::ssyev_(job, u, math_input(n), a, math_input(lda), w, work, math_input(lw), &status);
    *info = math_int_to_int(status);
}
inline void dsyev_(const char* job, const char* u, const int* n, double* a, const int* lda, double* w, double* work, const int* lw, int* info)
{
    MathInt status = 0;
    ::dsyev_(job, u, math_input(n), a, math_input(lda), w, work, math_input(lw), &status);
    *info = math_int_to_int(status);
}
inline void cheev_(const char* job, const char* u, const int* n, std::complex<float>* a, const int* lda, float* w, std::complex<float>* work, const int* lw, float* rw, int* info)
{
    MathInt status = 0;
    ::cheev_(job, u, math_input(n), a, math_input(lda), w, work, math_input(lw), rw, &status);
    *info = math_int_to_int(status);
}
inline void zheev_(const char* job, const char* u, const int* n, std::complex<double>* a, const int* lda, double* w, std::complex<double>* work, const int* lw, double* rw, int* info)
{
    MathInt status = 0;
    ::zheev_(job, u, math_input(n), a, math_input(lda), w, work, math_input(lw), rw, &status);
    *info = math_int_to_int(status);
}
} }
#include <RI/global/Blas_Interface.h>
#include <RI/global/Lapack_Interface.h>
#endif
