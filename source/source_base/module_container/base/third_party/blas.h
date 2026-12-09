#ifndef BASE_THIRD_PARTY_BLAS_H_
#define BASE_THIRD_PARTY_BLAS_H_

#include <cstdint>

#include <complex>

#if defined(__CUDA)
#include <base/third_party/cublas.h>
#elif defined(__ROCM)
#include <base/third_party/hipblas.h>
#endif

#include "source_base/module_external/math_int.h"
extern "C"
{
// level 1: std::vector-std::vector operations, O(n) data and O(n) work.

// Peize Lin add ?scal 2016-08-04, to compute x=a*x
void sscal_(const MathInt *N, const float *alpha, float *x, const MathInt *incx);
void dscal_(const MathInt *N, const double *alpha, double *x, const MathInt *incx);
void cscal_(const MathInt *N, const std::complex<float> *alpha, std::complex<float> *x, const MathInt *incx);
void zscal_(const MathInt *N, const std::complex<double> *alpha, std::complex<double> *x, const MathInt *incx);

// Peize Lin add ?axpy 2016-08-04, to compute y=a*x+y
void saxpy_(const MathInt *N, const float *alpha, const float *x, const MathInt *incx, float *y, const MathInt *incy);
void daxpy_(const MathInt *N, const double *alpha, const double *x, const MathInt *incx, double *y, const MathInt *incy);
void caxpy_(const MathInt *N, const std::complex<float> *alpha, const std::complex<float> *x, const MathInt *incx, std::complex<float> *y, const MathInt *incy);
void zaxpy_(const MathInt *N, const std::complex<double> *alpha, const std::complex<double> *x, const MathInt *incx, std::complex<double> *y, const MathInt *incy);

void scopy_(const MathInt *n, const float *a, const MathInt *incx, float *b, MathInt const *incy);
void dcopy_(const MathInt *n, const double *a, const MathInt *incx, double *b, MathInt const *incy);
void ccopy_(const MathInt *n, const std::complex<float> *a, const MathInt *incx, std::complex<float> *b, MathInt const *incy);
void zcopy_(const MathInt *n, const std::complex<double> *a, const MathInt *incx, std::complex<double> *b, MathInt const *incy);


//reason for passing results as argument instead of returning it:
//see https://www.numbercrunch.de/blog/2014/07/lost-in-translation/
void cdotc_(const MathInt *n, const std::complex<float> *zx, const MathInt *incx,
            const std::complex<float> *zy, const MathInt *incy, std::complex<float> *result);
void zdotc_(const MathInt *n, const std::complex<double> *zx, const MathInt *incx,
            const std::complex<double> *zy, const MathInt *incy, std::complex<double> *result);
// Peize Lin add ?dot 2017-10-27, to compute d=x*y
float sdot_(const MathInt *N, const float *x, const MathInt *incx, const float *y, const MathInt *incy);
double ddot_(const MathInt *N, const double *x, const MathInt *incx, const double *y, const MathInt *incy);

// Peize Lin add ?nrm2 2018-06-12, to compute out = ||x||_2 = \sqrt{ \sum_i x_i**2 }
float snrm2_( const MathInt *n, const float *x, const MathInt *incx );
double dnrm2_( const MathInt *n, const double *x, const MathInt *incx );
float scnrm2_( const MathInt *n, const std::complex<float> *x, const MathInt *incx );
double dznrm2_( const MathInt *n, const std::complex<double> *x, const MathInt *incx );

// level 2: matrix-std::vector operations, O(n^2) data and O(n^2) work.
void sgemv_(const char*const transa, const MathInt*const m, const MathInt*const n,
            const float*const alpha, const float*const a, const MathInt*const lda, const float*const x, const MathInt*const incx,
            const float*const eta, float*const y, const MathInt*const incy);
void dgemv_(const char*const transa, const MathInt*const m, const MathInt*const n,
            const double*const alpha, const double*const a, const MathInt*const lda, const double*const x, const MathInt*const incx,
            const double*const beta, double*const y, const MathInt*const incy);

void cgemv_(const char *trans, const MathInt *m, const MathInt *n, const std::complex<float> *alpha,
            const std::complex<float> *a, const MathInt *lda, const std::complex<float> *x, const MathInt *incx,
            const std::complex<float> *beta, std::complex<float> *y, const MathInt *incy);

void zgemv_(const char *trans, const MathInt *m, const MathInt *n, const std::complex<double> *alpha,
            const std::complex<double> *a, const MathInt *lda, const std::complex<double> *x, const MathInt *incx,
            const std::complex<double> *beta, std::complex<double> *y, const MathInt *incy);

void dsymv_(const char *uplo, const MathInt *n,
            const double *alpha, const double *a, const MathInt *lda,
            const double *x, const MathInt *incx,
            const double *beta, double *y, const MathInt *incy);

// A := alpha x * y.T + A
void dger_(const MathInt* m,
           const MathInt* n,
           const double* alpha,
           const double* x,
           const MathInt* incx,
           const double* y,
           const MathInt* incy,
           double* a,
           const MathInt* lda);
void zgerc_(const MathInt* m,
            const MathInt* n,
            const std::complex<double>* alpha,
            const std::complex<double>* x,
            const MathInt* incx,
            const std::complex<double>* y,
            const MathInt* incy,
            std::complex<double>* a,
            const MathInt* lda);

// level 3: matrix-matrix operations, O(n^2) data and O(n^3) work.

// Peize Lin add ?gemm 2017-10-27, to compute C = a * A.? * B.? + b * C
// A is general
void sgemm_(const char *transa, const char *transb, const MathInt *m, const MathInt *n, const MathInt *k,
            const float *alpha, const float *a, const MathInt *lda, const float *b, const MathInt *ldb,
            const float *beta, float *c, const MathInt *ldc);
void dgemm_(const char *transa, const char *transb, const MathInt *m, const MathInt *n, const MathInt *k,
            const double *alpha, const double *a, const MathInt *lda, const double *b, const MathInt *ldb,
            const double *beta, double *c, const MathInt *ldc);
void cgemm_(const char *transa, const char *transb, const MathInt *m, const MathInt *n, const MathInt *k,
            const std::complex<float> *alpha, const std::complex<float> *a, const MathInt *lda, const std::complex<float> *b, const MathInt *ldb,
            const std::complex<float> *beta, std::complex<float> *c, const MathInt *ldc);
void zgemm_(const char *transa, const char *transb, const MathInt *m, const MathInt *n, const MathInt *k,
            const std::complex<double> *alpha, const std::complex<double> *a, const MathInt *lda, const std::complex<double> *b, const MathInt *ldb,
            const std::complex<double> *beta, std::complex<double> *c, const MathInt *ldc);


//a is symmetric
void dsymm_(const char *side, const char *uplo, const MathInt *m, const MathInt *n,
            const double *alpha, const double *a, const MathInt *lda, const double *b, const MathInt *ldb,
            const double *beta, double *c, const MathInt *ldc);
//a is hermitian
void zhemm_(const char *side, const char *uplo,
            const MathInt *m, const MathInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const MathInt *lda,
            const std::complex<double> *b, const MathInt *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c, const MathInt *ldc);

//solving triangular matrix with multiple right hand sides
void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const MathInt *m, const MathInt *n,
            const double *alpha,
            const double *a, const MathInt *lda,
            double *b, const MathInt *ldb);

void ztrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const MathInt *m, const MathInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const MathInt *lda,
            std::complex<double> *b, const MathInt *ldb);

}

namespace container {

// Class BlasConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	BlasConnector::functionname(parameter list).
namespace BlasConnector {
using Integer = MathInt;


// Column-major triangular solve; B is overwritten by the solution.
static inline
void trsm(const char side, const char uplo, const char transa, const char diag,
          const Integer m, const Integer n, const std::complex<double> alpha,
          const std::complex<double>* a, const Integer lda,
          std::complex<double>* b, const Integer ldb)
{
    ztrsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

// Column-major rank-one update; preserve the supplied vector strides and leading dimension.
static inline
void ger(const Integer m, const Integer n, const double alpha,
         const double* x, const Integer incx, const double* y, const Integer incy,
         double* a, const Integer lda)
{
    dger_(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
}

static inline
void axpy( const Integer& n, const float& alpha, const float *x, const Integer& incx, float *y, const Integer& incy)
{
    saxpy_(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const Integer& n, const double& alpha, const double *x, const Integer& incx, double *y, const Integer& incy)
{
    daxpy_(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const Integer& n, const std::complex<float>& alpha, const std::complex<float> *x, const Integer& incx, std::complex<float> *y, const Integer& incy)
{
    caxpy_(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const Integer& n, const std::complex<double>& alpha, const std::complex<double> *x, const Integer& incx, std::complex<double> *y, const Integer& incy)
{
    zaxpy_(&n, &alpha, x, &incx, y, &incy);
}

// Peize Lin add 2016-08-04
// x=a*x
static inline
void scal( const Integer& n,  const float& alpha, float *x, const Integer& incx)
{
    sscal_(&n, &alpha, x, &incx);
}
static inline
void scal( const Integer& n, const double& alpha, double *x, const Integer& incx)
{
    dscal_(&n, &alpha, x, &incx);
}
static inline
void scal( const Integer& n, const std::complex<float>& alpha, std::complex<float> *x, const Integer& incx)
{
    cscal_(&n, &alpha, x, &incx);
}
static inline
void scal( const Integer& n, const std::complex<double>& alpha, std::complex<double> *x, const Integer& incx)
{
    zscal_(&n, &alpha, x, &incx);
}

// Peize Lin add 2017-10-27
// d=x*y
static inline
float dot( const Integer& n, const float *x, const Integer& incx, const float *y, const Integer& incy)
{
    return sdot_(&n, x, &incx, y, &incy);
}
static inline
double dot( const Integer& n, const double *x, const Integer& incx, const double *y, const Integer& incy)
{
    return ddot_(&n, x, &incx, y, &incy);
}
// Denghui Lu add 2023-8-01
static inline
std::complex<float> dot(const Integer& n, const std::complex<float> *x, const Integer& incx, const std::complex<float> *y, const Integer& incy)
{
    std::complex<float> result = {0, 0};
    // cdotc_(&n, x, &incx, y, &incy, &result);
    for (Integer ii = 0; ii < n; ii++) {
        result += std::conj(x[ii * incx]) * y[ii * incy];
    }
    return result;
}
static inline
std::complex<double> dot(const Integer& n, const std::complex<double> *x, const Integer& incx, const std::complex<double> *y, const Integer& incy)
{
    std::complex<double> result = {0, 0};
    // zdotc_(&n, x, &incx, y, &incy, &result);
    for (Integer ii = 0; ii < n; ii++) {
        result += std::conj(x[ii * incx]) * y[ii * incy];
    }
    return result;
}

// Peize Lin add 2017-10-27, fix bug trans 2019-01-17
// C = a * A.? * B.? + b * C
static inline
void gemm(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const float& alpha, const float* A, const Integer& lda, const float* B, const Integer& ldb,
          const float& beta, float* C, const Integer& ldc)
{
    sgemm_(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const double& alpha, const double* A, const Integer& lda, const double* B, const Integer& ldb,
          const double& beta, double* C, const Integer& ldc)
{
    dgemm_(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const std::complex<float>& alpha, const std::complex<float>* A, const Integer& lda, const std::complex<float>* B, const Integer& ldb,
          const std::complex<float>& beta, std::complex<float>* C, const Integer& ldc)
{
    cgemm_(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const std::complex<double>& alpha, const std::complex<double>* A, const Integer& lda, const std::complex<double>* B, const Integer& ldb,
          const std::complex<double>& beta, std::complex<double>* C, const Integer& ldc)
{
    zgemm_(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}

template <typename T>
static inline
void gemm_batched(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const T& alpha, T** A, const Integer& lda, T** B, const Integer& ldb,
          const T& beta, T** C, const Integer& ldc, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ++ii) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemm(transa, transb, m, n, k, alpha, A[ii], lda, B[ii], ldb, beta, C[ii], ldc);
    }
}

template <typename T>
static inline
void gemm_batched_strided(const char& transa, const char& transb, const Integer& m, const Integer& n, const Integer& k,
          const T& alpha, const T* A, const Integer& lda, const Integer& stride_a, const T* B, const Integer& ldb, const Integer& stride_b,
          const T& beta, T* C, const Integer& ldc, const Integer& stride_c, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ii++) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemm(transa, transb, m, n, k, alpha, A + ii * stride_a, lda, B + ii * stride_b, ldb, beta, C + ii * stride_c, ldc);
    }
}

static inline
void gemv(const char& trans, const Integer& m, const Integer& n,
          const float& alpha, const float *A, const Integer& lda, const float *x, const Integer& incx,
          const float& beta, float *y, const Integer& incy)
{
    sgemv_(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const Integer& m, const Integer& n,
          const double& alpha, const double *A, const Integer& lda, const double *x, const Integer& incx,
          const double& beta, double *y, const Integer& incy)
{
    dgemv_(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const Integer& m, const Integer& n,
          const std::complex<float>& alpha, const std::complex<float> *A, const Integer& lda, const std::complex<float> *x, const Integer& incx,
          const std::complex<float>& beta, std::complex<float> *y, const Integer& incy)
{
    cgemv_(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const Integer& m, const Integer& n,
          const std::complex<double>& alpha, const std::complex<double> *A, const Integer& lda, const std::complex<double> *x, const Integer& incx,
          const std::complex<double>& beta, std::complex<double> *y, const Integer& incy)
{
    zgemv_(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}

template <typename T>
static inline
void gemv_batched(const char& trans, const Integer& m, const Integer& n,
          const T& alpha, T** A, const Integer& lda, T** x, const Integer& incx,
          const T& beta, T** y, const Integer& incy, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ++ii) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemv(trans, m, n, alpha, A[ii], lda, x[ii], incx, beta, y[ii], incy);
    }
}

template <typename T>
static inline
void gemv_batched_strided(const char& transa, const Integer& m, const Integer& n,
          const T& alpha, const T* A, const Integer& lda, const int64_t& stride_a, const T* x, const Integer& incx, const int64_t& stride_x,
          const T& beta, T* y, const Integer& incy, const int64_t& stride_y, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ii++) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemv(transa, m, n, alpha, A + ii * stride_a, lda, x + ii * stride_x, incx, beta, y + ii * stride_y, incy);
    }
}

// Peize Lin add 2018-06-12
// out = ||x||_2
static inline
float nrm2( const Integer n, const float *x, const Integer incx )
{
    return snrm2_( &n, x, &incx );
}
static inline
double nrm2( const Integer n, const double *x, const Integer incx )
{
    return dnrm2_( &n, x, &incx );
}
static inline
double nrm2( const Integer n, const std::complex<float> *x, const Integer incx )
{
    return scnrm2_( &n, x, &incx );
}
static inline
double nrm2( const Integer n, const std::complex<double> *x, const Integer incx )
{
    return dznrm2_( &n, x, &incx );
}

// copies a into b
static inline
void copy(const Integer n, const float *a, const Integer incx, float *b, const Integer incy)
{
    scopy_(&n, a, &incx, b, &incy);
}
static inline
void copy(const Integer n, const double *a, const Integer incx, double *b, const Integer incy)

{
    dcopy_(&n, a, &incx, b, &incy);
}
static inline
void copy(const Integer n, const std::complex<float> *a, const Integer incx, std::complex<float> *b, const Integer incy)
{
    ccopy_(&n, a, &incx, b, &incy);
}
static inline
void copy(const Integer n, const std::complex<double> *a, const Integer incx, std::complex<double> *b, const Integer incy)
{
    zcopy_(&n, a, &incx, b, &incy);
}

} // namespace BlasConnector
} // namespace container

#endif // BASE_THIRD_PARTY_BLAS_H_
