#ifndef ABACUS_BLAS_ABI_H
#define ABACUS_BLAS_ABI_H

#include <complex>

#ifdef MKL_ILP64
#include <mkl_types.h>
using BlasInt = MKL_INT;
static_assert(sizeof(BlasInt) == 8, "MKL_ILP64 requires 64-bit math integers");
// Distinct C identifiers let third-party headers keep their LP64 declarations.
#define ABACUS_BLAS(name) abacus_mkl_##name
#define ABACUS_BLAS_LINK(name) __asm__(#name "_")
#else
using BlasInt = int;
#define ABACUS_BLAS(name) name##_
#define ABACUS_BLAS_LINK(name)
#endif

extern "C"
{
// Level 1 BLAS
void ABACUS_BLAS(sscal)(const BlasInt *N, const float *alpha, float *X, const BlasInt *incX) ABACUS_BLAS_LINK(sscal);
void ABACUS_BLAS(dscal)(const BlasInt *N, const double *alpha, double *X, const BlasInt *incX) ABACUS_BLAS_LINK(dscal);
void ABACUS_BLAS(cscal)(const BlasInt *N, const std::complex<float> *alpha, std::complex<float> *X, const BlasInt *incX) ABACUS_BLAS_LINK(cscal);
void ABACUS_BLAS(zscal)(const BlasInt *N, const std::complex<double> *alpha, std::complex<double> *X, const BlasInt *incX) ABACUS_BLAS_LINK(zscal);

void ABACUS_BLAS(saxpy)(const BlasInt *N, const float *alpha, const float *X, const BlasInt *incX, float *Y, const BlasInt *incY) ABACUS_BLAS_LINK(saxpy);
void ABACUS_BLAS(daxpy)(const BlasInt *N, const double *alpha, const double *X, const BlasInt *incX, double *Y, const BlasInt *incY) ABACUS_BLAS_LINK(daxpy);
void ABACUS_BLAS(caxpy)(const BlasInt *N, const std::complex<float> *alpha, const std::complex<float> *X, const BlasInt *incX, std::complex<float> *Y, const BlasInt *incY) ABACUS_BLAS_LINK(caxpy);
void ABACUS_BLAS(zaxpy)(const BlasInt *N, const std::complex<double> *alpha, const std::complex<double> *X, const BlasInt *incX, std::complex<double> *Y, const BlasInt *incY) ABACUS_BLAS_LINK(zaxpy);

void ABACUS_BLAS(scopy)(const BlasInt *n, const float *a, const BlasInt *incx, float *b, const BlasInt *incy) ABACUS_BLAS_LINK(scopy);
void ABACUS_BLAS(dcopy)(const BlasInt *n, const double *a, const BlasInt *incx, double *b, const BlasInt *incy) ABACUS_BLAS_LINK(dcopy);
void ABACUS_BLAS(ccopy)(const BlasInt *n, const std::complex<float> *a, const BlasInt *incx, std::complex<float> *b, const BlasInt *incy) ABACUS_BLAS_LINK(ccopy);
void ABACUS_BLAS(zcopy)(const BlasInt *n, const std::complex<double> *a, const BlasInt *incx, std::complex<double> *b, const BlasInt *incy) ABACUS_BLAS_LINK(zcopy);

// Note: sdot_/ddot_ return by value
float ABACUS_BLAS(sdot)(const BlasInt *N, const float *X, const BlasInt *incX, const float *Y, const BlasInt *incY) ABACUS_BLAS_LINK(sdot);
double ABACUS_BLAS(ddot)(const BlasInt *N, const double *X, const BlasInt *incX, const double *Y, const BlasInt *incY) ABACUS_BLAS_LINK(ddot);

float ABACUS_BLAS(snrm2)(const BlasInt *n, const float *X, const BlasInt *incX) ABACUS_BLAS_LINK(snrm2);
double ABACUS_BLAS(dnrm2)(const BlasInt *n, const double *X, const BlasInt *incX) ABACUS_BLAS_LINK(dnrm2);
float ABACUS_BLAS(scnrm2)(const BlasInt *n, const std::complex<float> *X, const BlasInt *incX) ABACUS_BLAS_LINK(scnrm2);
double ABACUS_BLAS(dznrm2)(const BlasInt *n, const std::complex<double> *X, const BlasInt *incX) ABACUS_BLAS_LINK(dznrm2);

// Level 2 BLAS

void ABACUS_BLAS(sgemv)(const char *transa, const BlasInt *m, const BlasInt *n,
            const float *alpha, const float *a, const BlasInt *lda,
            const float *x, const BlasInt *incx,
            const float *beta, float *y, const BlasInt *incy) ABACUS_BLAS_LINK(sgemv);

void ABACUS_BLAS(dgemv)(const char *transa, const BlasInt *m, const BlasInt *n,
            const double *alpha, const double *a, const BlasInt *lda,
            const double *x, const BlasInt *incx,
            const double *beta, double *y, const BlasInt *incy) ABACUS_BLAS_LINK(dgemv);

void ABACUS_BLAS(cgemv)(const char *trans, const BlasInt *m, const BlasInt *n,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const BlasInt *lda,
            const std::complex<float> *x, const BlasInt *incx,
            const std::complex<float> *beta,
            std::complex<float> *y, const BlasInt *incy) ABACUS_BLAS_LINK(cgemv);

void ABACUS_BLAS(zgemv)(const char *trans, const BlasInt *m, const BlasInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const BlasInt *lda,
            const std::complex<double> *x, const BlasInt *incx,
            const std::complex<double> *beta,
            std::complex<double> *y, const BlasInt *incy) ABACUS_BLAS_LINK(zgemv);

void ABACUS_BLAS(dsymv)(const char *uplo, const BlasInt *n,
            const double *alpha, const double *a, const BlasInt *lda,
            const double *x, const BlasInt *incx,
            const double *beta, double *y, const BlasInt *incy) ABACUS_BLAS_LINK(dsymv);

void ABACUS_BLAS(dger)(const BlasInt *m, const BlasInt *n,
           const double *alpha,
           const double *x, const BlasInt *incx,
           const double *y, const BlasInt *incy,
           double *a, const BlasInt *lda) ABACUS_BLAS_LINK(dger);

void ABACUS_BLAS(zgerc)(const BlasInt *m, const BlasInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *x, const BlasInt *incx,
            const std::complex<double> *y, const BlasInt *incy,
            std::complex<double> *a, const BlasInt *lda) ABACUS_BLAS_LINK(zgerc);

// Level 3 BLAS

void ABACUS_BLAS(ctrmm)(const char* side, const char* uplo, const char* trans, const char* diag,
            const BlasInt* m, const BlasInt* n, const std::complex<float>* alpha,
            const std::complex<float>* a, const BlasInt* lda, std::complex<float>* b, const BlasInt* ldb) ABACUS_BLAS_LINK(ctrmm);
void ABACUS_BLAS(ztrmm)(const char* side, const char* uplo, const char* trans, const char* diag,
            const BlasInt* m, const BlasInt* n, const std::complex<double>* alpha,
            const std::complex<double>* a, const BlasInt* lda, std::complex<double>* b, const BlasInt* ldb) ABACUS_BLAS_LINK(ztrmm);

void ABACUS_BLAS(sgemm)(const char *transa, const char *transb,
            const BlasInt *m, const BlasInt *n, const BlasInt *k,
            const float *alpha,
            const float *a, const BlasInt *lda,
            const float *b, const BlasInt *ldb,
            const float *beta,
            float *c, const BlasInt *ldc) ABACUS_BLAS_LINK(sgemm);

void ABACUS_BLAS(dgemm)(const char *transa, const char *transb,
            const BlasInt *m, const BlasInt *n, const BlasInt *k,
            const double *alpha,
            const double *a, const BlasInt *lda,
            const double *b, const BlasInt *ldb,
            const double *beta,
            double *c, const BlasInt *ldc) ABACUS_BLAS_LINK(dgemm);

void ABACUS_BLAS(cgemm)(const char *transa, const char *transb,
            const BlasInt *m, const BlasInt *n, const BlasInt *k,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const BlasInt *lda,
            const std::complex<float> *b, const BlasInt *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(cgemm);

void ABACUS_BLAS(zgemm)(const char *transa, const char *transb,
            const BlasInt *m, const BlasInt *n, const BlasInt *k,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const BlasInt *lda,
            const std::complex<double> *b, const BlasInt *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(zgemm);

void ABACUS_BLAS(ssymm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const float *alpha,
            const float *a, const BlasInt *lda,
            const float *b, const BlasInt *ldb,
            const float *beta,
            float *c, const BlasInt *ldc) ABACUS_BLAS_LINK(ssymm);

void ABACUS_BLAS(dsymm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const double *alpha,
            const double *a, const BlasInt *lda,
            const double *b, const BlasInt *ldb,
            const double *beta,
            double *c, const BlasInt *ldc) ABACUS_BLAS_LINK(dsymm);

void ABACUS_BLAS(csymm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const BlasInt *lda,
            const std::complex<float> *b, const BlasInt *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(csymm);

void ABACUS_BLAS(zsymm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const BlasInt *lda,
            const std::complex<double> *b, const BlasInt *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(zsymm);

void ABACUS_BLAS(chemm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const BlasInt *lda,
            const std::complex<float> *b, const BlasInt *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(chemm);

void ABACUS_BLAS(zhemm)(const char *side, const char *uplo,
            const BlasInt *m, const BlasInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const BlasInt *lda,
            const std::complex<double> *b, const BlasInt *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c, const BlasInt *ldc) ABACUS_BLAS_LINK(zhemm);

void ABACUS_BLAS(dtrsm)(const char *side, const char *uplo, const char *transa, const char *diag,
            const BlasInt *m, const BlasInt *n,
            const double *alpha,
            const double *a, const BlasInt *lda,
            double *b, const BlasInt *ldb) ABACUS_BLAS_LINK(dtrsm);

void ABACUS_BLAS(ztrsm)(const char *side, const char *uplo, const char *transa, const char *diag,
            const BlasInt *m, const BlasInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const BlasInt *lda,
            std::complex<double> *b, const BlasInt *ldb) ABACUS_BLAS_LINK(ztrsm);

// === Hermitian rank-k update ===
void ABACUS_BLAS(cherk)(const char* uplo, const char* trans, const BlasInt* n, const BlasInt* k,
            const float* alpha,
            const std::complex<float>* a, const BlasInt* lda,
            const float* beta,
            std::complex<float>* c, const BlasInt* ldc) ABACUS_BLAS_LINK(cherk);

void ABACUS_BLAS(zherk)(const char* uplo, const char* trans, const BlasInt* n, const BlasInt* k,
            const double* alpha,
            const std::complex<double>* a, const BlasInt* lda,
            const double* beta,
            std::complex<double>* c, const BlasInt* ldc) ABACUS_BLAS_LINK(zherk);

// === Symmetric rank-k update ===
void ABACUS_BLAS(dsyrk)(const char* uplo, const char* trans, const BlasInt* n, const BlasInt* k,
            const double* alpha,
            const double* a, const BlasInt* lda,
            const double* beta,
            double* c,
            const BlasInt* ldc) ABACUS_BLAS_LINK(dsyrk);
}


#ifdef MKL_ILP64
// Legacy pointer-style BLAS calls contain only input integer scalars.
// The widened value lives through the complete native function call.
namespace blas_abi
{
struct InputInteger
{
    BlasInt value;
    operator const BlasInt*() const { return &value; }
};

inline InputInteger input(const int* p) { return {*p}; }
inline InputInteger input(int* p) { return {*p}; }
template <typename T> inline T* input(T* p) { return p; }
}

#define ABACUS_BLAS_COMPAT(name)                                                   \
    template <typename... T>                                                       \
    inline auto name##_(T*... args)                                                \
        -> decltype(ABACUS_BLAS(name)(blas_abi::input(args)...))                    \
    {                                                                              \
        return ABACUS_BLAS(name)(blas_abi::input(args)...);                         \
    }
ABACUS_BLAS_COMPAT(sscal)
ABACUS_BLAS_COMPAT(dscal)
ABACUS_BLAS_COMPAT(cscal)
ABACUS_BLAS_COMPAT(zscal)
ABACUS_BLAS_COMPAT(saxpy)
ABACUS_BLAS_COMPAT(daxpy)
ABACUS_BLAS_COMPAT(caxpy)
ABACUS_BLAS_COMPAT(zaxpy)
ABACUS_BLAS_COMPAT(scopy)
ABACUS_BLAS_COMPAT(dcopy)
ABACUS_BLAS_COMPAT(ccopy)
ABACUS_BLAS_COMPAT(zcopy)
ABACUS_BLAS_COMPAT(sdot)
ABACUS_BLAS_COMPAT(ddot)
ABACUS_BLAS_COMPAT(snrm2)
ABACUS_BLAS_COMPAT(dnrm2)
ABACUS_BLAS_COMPAT(scnrm2)
ABACUS_BLAS_COMPAT(dznrm2)
ABACUS_BLAS_COMPAT(sgemv)
ABACUS_BLAS_COMPAT(dgemv)
ABACUS_BLAS_COMPAT(cgemv)
ABACUS_BLAS_COMPAT(zgemv)
ABACUS_BLAS_COMPAT(dsymv)
ABACUS_BLAS_COMPAT(dger)
ABACUS_BLAS_COMPAT(zgerc)
ABACUS_BLAS_COMPAT(ctrmm)
ABACUS_BLAS_COMPAT(ztrmm)
ABACUS_BLAS_COMPAT(sgemm)
ABACUS_BLAS_COMPAT(dgemm)
ABACUS_BLAS_COMPAT(cgemm)
ABACUS_BLAS_COMPAT(zgemm)
ABACUS_BLAS_COMPAT(ssymm)
ABACUS_BLAS_COMPAT(dsymm)
ABACUS_BLAS_COMPAT(csymm)
ABACUS_BLAS_COMPAT(zsymm)
ABACUS_BLAS_COMPAT(chemm)
ABACUS_BLAS_COMPAT(zhemm)
ABACUS_BLAS_COMPAT(dtrsm)
ABACUS_BLAS_COMPAT(ztrsm)
ABACUS_BLAS_COMPAT(cherk)
ABACUS_BLAS_COMPAT(zherk)
ABACUS_BLAS_COMPAT(dsyrk)
#undef ABACUS_BLAS_COMPAT
#endif
#endif
