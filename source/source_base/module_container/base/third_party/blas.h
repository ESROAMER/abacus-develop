#ifndef BASE_THIRD_PARTY_BLAS_H_
#define BASE_THIRD_PARTY_BLAS_H_

#include <cstdint>

#include <complex>

#if defined(__CUDA)
#include <base/third_party/cublas.h>
#elif defined(__ROCM)
#include <base/third_party/hipblas.h>
#endif

#include "source_base/module_external/blas_abi.h"

namespace container {

// Class BlasConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	BlasConnector::functionname(parameter list).
namespace BlasConnector {

// Column-major triangular solve; B is overwritten by the solution.
static inline
void trsm(const char side, const char uplo, const char transa, const char diag,
          const BlasInt m, const BlasInt n, const std::complex<double> alpha,
          const std::complex<double>* a, const BlasInt lda,
          std::complex<double>* b, const BlasInt ldb)
{
    ABACUS_BLAS(ztrsm)(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

// Column-major rank-one update; preserve the supplied vector strides and leading dimension.
static inline
void ger(const BlasInt m, const BlasInt n, const double alpha,
         const double* x, const BlasInt incx, const double* y, const BlasInt incy,
         double* a, const BlasInt lda)
{
    ABACUS_BLAS(dger)(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
}

static inline
void axpy( const BlasInt n, const float& alpha, const float *x, const BlasInt incx, float *y, const BlasInt incy)
{
    ABACUS_BLAS(saxpy)(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const BlasInt n, const double& alpha, const double *x, const BlasInt incx, double *y, const BlasInt incy)
{
    ABACUS_BLAS(daxpy)(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const BlasInt n, const std::complex<float>& alpha, const std::complex<float> *x, const BlasInt incx, std::complex<float> *y, const BlasInt incy)
{
    ABACUS_BLAS(caxpy)(&n, &alpha, x, &incx, y, &incy);
}
static inline
void axpy( const BlasInt n, const std::complex<double>& alpha, const std::complex<double> *x, const BlasInt incx, std::complex<double> *y, const BlasInt incy)
{
    ABACUS_BLAS(zaxpy)(&n, &alpha, x, &incx, y, &incy);
}

// Peize Lin add 2016-08-04
// x=a*x
static inline
void scal( const BlasInt n,  const float& alpha, float *x, const BlasInt incx)
{
    ABACUS_BLAS(sscal)(&n, &alpha, x, &incx);
}
static inline
void scal( const BlasInt n, const double& alpha, double *x, const BlasInt incx)
{
    ABACUS_BLAS(dscal)(&n, &alpha, x, &incx);
}
static inline
void scal( const BlasInt n, const std::complex<float>& alpha, std::complex<float> *x, const BlasInt incx)
{
    ABACUS_BLAS(cscal)(&n, &alpha, x, &incx);
}
static inline
void scal( const BlasInt n, const std::complex<double>& alpha, std::complex<double> *x, const BlasInt incx)
{
    ABACUS_BLAS(zscal)(&n, &alpha, x, &incx);
}

// Peize Lin add 2017-10-27
// d=x*y
static inline
float dot( const BlasInt n, const float *x, const BlasInt incx, const float *y, const BlasInt incy)
{
    return ABACUS_BLAS(sdot)(&n, x, &incx, y, &incy);
}
static inline
double dot( const BlasInt n, const double *x, const BlasInt incx, const double *y, const BlasInt incy)
{
    return ABACUS_BLAS(ddot)(&n, x, &incx, y, &incy);
}
// Denghui Lu add 2023-8-01
static inline
std::complex<float> dot(const BlasInt n, const std::complex<float> *x, const BlasInt incx, const std::complex<float> *y, const BlasInt incy)
{
    std::complex<float> result = {0, 0};
    // cdotc_(&n, x, &incx, y, &incy, &result);
    for (int ii = 0; ii < n; ii++) {
        result += std::conj(x[ii * incx]) * y[ii * incy];
    }
    return result;
}
static inline
std::complex<double> dot(const BlasInt n, const std::complex<double> *x, const BlasInt incx, const std::complex<double> *y, const BlasInt incy)
{
    std::complex<double> result = {0, 0};
    // zdotc_(&n, x, &incx, y, &incy, &result);
    for (int ii = 0; ii < n; ii++) {
        result += std::conj(x[ii * incx]) * y[ii * incy];
    }
    return result;
}

// Peize Lin add 2017-10-27, fix bug trans 2019-01-17
// C = a * A.? * B.? + b * C
static inline
void gemm(const char& transa, const char& transb, const BlasInt m, const BlasInt n, const BlasInt k,
          const float& alpha, const float* A, const BlasInt lda, const float* B, const BlasInt ldb,
          const float& beta, float* C, const BlasInt ldc)
{
    ABACUS_BLAS(sgemm)(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const BlasInt m, const BlasInt n, const BlasInt k,
          const double& alpha, const double* A, const BlasInt lda, const double* B, const BlasInt ldb,
          const double& beta, double* C, const BlasInt ldc)
{
    ABACUS_BLAS(dgemm)(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const BlasInt m, const BlasInt n, const BlasInt k,
          const std::complex<float>& alpha, const std::complex<float>* A, const BlasInt lda, const std::complex<float>* B, const BlasInt ldb,
          const std::complex<float>& beta, std::complex<float>* C, const BlasInt ldc)
{
    ABACUS_BLAS(cgemm)(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}
static inline
void gemm(const char& transa, const char& transb, const BlasInt m, const BlasInt n, const BlasInt k,
          const std::complex<double>& alpha, const std::complex<double>* A, const BlasInt lda, const std::complex<double>* B, const BlasInt ldb,
          const std::complex<double>& beta, std::complex<double>* C, const BlasInt ldc)
{
    ABACUS_BLAS(zgemm)(&transa, &transb, &m, &n, &k,
           &alpha, A, &lda, B, &ldb,
           &beta, C, &ldc);
}

template <typename T>
static inline
void gemm_batched(const char& transa, const char& transb, const int& m, const int& n, const int& k,
          const T& alpha, T** A, const int& lda, T** B, const int& ldb,
          const T& beta, T** C, const int& ldc, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ++ii) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemm(transa, transb, m, n, k, alpha, A[ii], lda, B[ii], ldb, beta, C[ii], ldc);
    }
}

template <typename T>
static inline
void gemm_batched_strided(const char& transa, const char& transb, const int& m, const int& n, const int& k,
          const T& alpha, const T* A, const int& lda, const int& stride_a, const T* B, const int& ldb, const int& stride_b,
          const T& beta, T* C, const int& ldc, const int& stride_c, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ii++) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemm(transa, transb, m, n, k, alpha, A + ii * stride_a, lda, B + ii * stride_b, ldb, beta, C + ii * stride_c, ldc);
    }
}

static inline
void gemv(const char& trans, const BlasInt m, const BlasInt n,
          const float& alpha, const float *A, const BlasInt lda, const float *x, const BlasInt incx,
          const float& beta, float *y, const BlasInt incy)
{
    ABACUS_BLAS(sgemv)(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const BlasInt m, const BlasInt n,
          const double& alpha, const double *A, const BlasInt lda, const double *x, const BlasInt incx,
          const double& beta, double *y, const BlasInt incy)
{
    ABACUS_BLAS(dgemv)(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const BlasInt m, const BlasInt n,
          const std::complex<float>& alpha, const std::complex<float> *A, const BlasInt lda, const std::complex<float> *x, const BlasInt incx,
          const std::complex<float>& beta, std::complex<float> *y, const BlasInt incy)
{
    ABACUS_BLAS(cgemv)(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}
static inline
void gemv(const char& trans, const BlasInt m, const BlasInt n,
          const std::complex<double>& alpha, const std::complex<double> *A, const BlasInt lda, const std::complex<double> *x, const BlasInt incx,
          const std::complex<double>& beta, std::complex<double> *y, const BlasInt incy)
{
    ABACUS_BLAS(zgemv)(&trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
}

template <typename T>
static inline
void gemv_batched(const char& trans, const int& m, const int& n,
          const T& alpha, T** A, const int& lda, T** x, const int& incx,
          const T& beta, T** y, const int& incy, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ++ii) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemv(trans, m, n, alpha, A[ii], lda, x[ii], incy, beta, y[ii], incy);
    }
}

template <typename T>
static inline
void gemv_batched_strided(const char& transa, const int& m, const int& n,
          const T& alpha, const T* A, const int& lda, const int64_t& stride_a, const T* x, const int& incx, const int64_t& stride_x,
          const T& beta, T* y, const int& incy, const int64_t& stride_y, const int& batch_size)
{
    for (int ii = 0; ii < batch_size; ii++) {
        // Call the single GEMV for each pair of matrix A[ii] and vector x[ii]
        BlasConnector::gemv(transa, m, n, alpha, A + ii * stride_a, lda, x + ii * stride_x, incx, beta, y + ii * stride_y, incy);
    }
}

// Peize Lin add 2018-06-12
// out = ||x||_2
static inline
float nrm2( const BlasInt n, const float *x, const BlasInt incx )
{
    return ABACUS_BLAS(snrm2)( &n, x, &incx );
}
static inline
double nrm2( const BlasInt n, const double *x, const BlasInt incx )
{
    return ABACUS_BLAS(dnrm2)( &n, x, &incx );
}
static inline
double nrm2( const BlasInt n, const std::complex<float> *x, const BlasInt incx )
{
    return ABACUS_BLAS(scnrm2)( &n, x, &incx );
}
static inline
double nrm2( const BlasInt n, const std::complex<double> *x, const BlasInt incx )
{
    return ABACUS_BLAS(dznrm2)( &n, x, &incx );
}

// copies a into b
static inline
void copy(const BlasInt n, const float *a, const BlasInt incx, float *b, const BlasInt incy)
{
    ABACUS_BLAS(scopy)(&n, a, &incx, b, &incy);
}
static inline
void copy(const BlasInt n, const double *a, const BlasInt incx, double *b, const BlasInt incy)

{
    ABACUS_BLAS(dcopy)(&n, a, &incx, b, &incy);
}
static inline
void copy(const BlasInt n, const std::complex<float> *a, const BlasInt incx, std::complex<float> *b, const BlasInt incy)
{
    ABACUS_BLAS(ccopy)(&n, a, &incx, b, &incy);
}
static inline
void copy(const BlasInt n, const std::complex<double> *a, const BlasInt incx, std::complex<double> *b, const BlasInt incy)
{
    ABACUS_BLAS(zcopy)(&n, a, &incx, b, &incy);
}

} // namespace BlasConnector
} // namespace container

#endif // BASE_THIRD_PARTY_BLAS_H_
