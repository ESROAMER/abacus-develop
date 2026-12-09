#ifndef BLAS_CONNECTOR_H
#define BLAS_CONNECTOR_H

#include "source_base/module_container/base/third_party/blas.h"
#include <complex>
#include "source_base/module_device/types.h"
#include "../macros.h"

// These still need to be linked in the header file
// Because quite a lot of code will directly use the original cblas kernels.

// The following declarations cover only a subset of BLAS routines.
// If you need a BLAS function that is not included here, feel free to add its declaration as needed.
#include "source_base/module_external/math_int.h"
extern "C"
{
void ctrmm_(const char* side, const char* uplo, const char* trans, const char* diag,
            const MathInt* m, const MathInt* n, const std::complex<float>* alpha,
            const std::complex<float>* a, const MathInt* lda, std::complex<float>* b, const MathInt* ldb);

void ztrmm_(const char* side, const char* uplo, const char* trans, const char* diag,
            const MathInt* m, const MathInt* n, const std::complex<double>* alpha,
            const std::complex<double>* a, const MathInt* lda, std::complex<double>* b, const MathInt* ldb);

void ssymm_(const char *side, const char *uplo,
            const MathInt *m, const MathInt *n,
            const float *alpha,
            const float *a, const MathInt *lda,
            const float *b, const MathInt *ldb,
            const float *beta,
            float *c, const MathInt *ldc);

void csymm_(const char *side, const char *uplo,
            const MathInt *m, const MathInt *n,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const MathInt *lda,
            const std::complex<float> *b, const MathInt *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c, const MathInt *ldc);

void zsymm_(const char *side, const char *uplo,
            const MathInt *m, const MathInt *n,
            const std::complex<double> *alpha,
            const std::complex<double> *a, const MathInt *lda,
            const std::complex<double> *b, const MathInt *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c, const MathInt *ldc);

void chemm_(const char *side, const char *uplo,
            const MathInt *m, const MathInt *n,
            const std::complex<float> *alpha,
            const std::complex<float> *a, const MathInt *lda,
            const std::complex<float> *b, const MathInt *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c, const MathInt *ldc);

void cherk_(const char* uplo, const char* trans, const MathInt* n, const MathInt* k,
            const float* alpha,
            const std::complex<float>* a, const MathInt* lda,
            const float* beta,
            std::complex<float>* c, const MathInt* ldc);

void zherk_(const char* uplo, const char* trans, const MathInt* n, const MathInt* k,
            const double* alpha,
            const std::complex<double>* a, const MathInt* lda,
            const double* beta,
            std::complex<double>* c, const MathInt* ldc);

void dsyrk_(const char* uplo, const char* trans, const MathInt* n, const MathInt* k,
            const double* alpha,
            const double* a, const MathInt* lda,
            const double* beta, 
            double* c,
            const MathInt* ldc);
}

// Class BlasConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	BlasConnector::functionname(parameter list).
class BlasConnector
{
public:

    // Peize Lin add 2016-08-04
    // y=a*x+y
    static
    void axpy( const MathInt n, const float alpha, const float *X, const MathInt incX, float *Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void axpy( const MathInt n, const double alpha, const double *X, const MathInt incX, double *Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void axpy( const MathInt n, const std::complex<float> alpha, const std::complex<float> *X, const MathInt incX, std::complex<float> *Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void axpy( const MathInt n, const std::complex<double> alpha, const std::complex<double> *X, const MathInt incX, std::complex<double> *Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);


    // Peize Lin add 2016-08-04
    // x=a*x
    static
    void scal( const MathInt n,  const float alpha, float *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void scal( const MathInt n, const double alpha, double *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void scal( const MathInt n, const std::complex<float> alpha, std::complex<float> *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void scal( const MathInt n, const std::complex<double> alpha, std::complex<double> *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);


    // Peize Lin add 2017-10-27
    // d=x*y
    static
    float dot( const MathInt n, const float*const X, const MathInt incX, const float*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    double dot( const MathInt n, const double*const X, const MathInt incX, const double*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // d=x*y
    static
    float dotu( const MathInt n, const float*const X, const MathInt incX, const float*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    double dotu( const MathInt n, const double*const X, const MathInt incX, const double*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    std::complex<float> dotu( const MathInt n, const std::complex<float>*const X, const MathInt incX, const std::complex<float>*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    std::complex<double> dotu( const MathInt n, const std::complex<double>*const X, const MathInt incX, const std::complex<double>*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // d=x.conj()*y
    static
    float dotc( const MathInt n, const float*const X, const MathInt incX, const float*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    double dotc( const MathInt n, const double*const X, const MathInt incX, const double*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    std::complex<float> dotc( const MathInt n, const std::complex<float>*const X, const MathInt incX, const std::complex<float>*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    std::complex<double> dotc( const MathInt n, const std::complex<double>*const X, const MathInt incX, const std::complex<double>*const Y, const MathInt incY, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // Peize Lin add 2017-10-27, fix bug trans 2019-01-17
    // C = a * A.? * B.? + b * C
    // Row Major by default
    static
    void gemm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const float alpha, const float *a, const MathInt lda, const float *b, const MathInt ldb,
        const float beta, float *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const double alpha, const double *a, const MathInt lda, const double *b, const MathInt ldb,
        const double beta, double *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
              const std::complex<float> alpha, const std::complex<float> *a, const MathInt lda, const std::complex<float> *b, const MathInt ldb,
              const std::complex<float> beta, std::complex<float> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const std::complex<double> alpha, const std::complex<double> *a, const MathInt lda, const std::complex<double> *b, const MathInt ldb,
        const std::complex<double> beta, std::complex<double> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // Col-Major if you need to use it

    static
    void gemm_cm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const float alpha, const float *a, const MathInt lda, const float *b, const MathInt ldb,
        const float beta, float *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm_cm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const double alpha, const double *a, const MathInt lda, const double *b, const MathInt ldb,
        const double beta, double *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm_cm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
              const std::complex<float> alpha, const std::complex<float> *a, const MathInt lda, const std::complex<float> *b, const MathInt ldb,
              const std::complex<float> beta, std::complex<float> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemm_cm(const char transa, const char transb, const MathInt m, const MathInt n, const MathInt k,
        const std::complex<double> alpha, const std::complex<double> *a, const MathInt lda, const std::complex<double> *b, const MathInt ldb,
        const std::complex<double> beta, std::complex<double> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // side=='L': C = a * A * B + b * C.
    // side=='R': C = a * B * A + b * C.
    // 		A == A^T
    // Because you cannot pack symm or hemm into a row-major kernel by exchanging parameters, so only col-major functions are provided.
    static
    void symm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
        const float alpha, const float *a, const MathInt lda, const float *b, const MathInt ldb,
        const float beta, float *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void symm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
        const double alpha, const double *a, const MathInt lda, const double *b, const MathInt ldb,
        const double beta, double *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void symm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
              const std::complex<float> alpha, const std::complex<float> *a, const MathInt lda, const std::complex<float> *b, const MathInt ldb,
              const std::complex<float> beta, std::complex<float> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void symm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
        const std::complex<double> alpha, const std::complex<double> *a, const MathInt lda, const std::complex<double> *b, const MathInt ldb,
        const std::complex<double> beta, std::complex<double> *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // side=='L': C = a * A * B + b * C.
    // side=='R': C = a * B * A + b * C.
    // 		A == A^H
    static
    void hemm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
        const float alpha, const float *a, const MathInt lda, const float *b, const MathInt ldb,
        const float beta, float *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void hemm_cm(const char side, const char uplo, const MathInt m, const MathInt n,
        const double alpha, const double *a, const MathInt lda, const double *b, const MathInt ldb,
        const double beta, double *c, const MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void hemm_cm(char side, char uplo, MathInt m, MathInt n,
            std::complex<float> alpha, std::complex<float> *a, MathInt lda, std::complex<float> *b, MathInt ldb,
            std::complex<float> beta, std::complex<float> *c, MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void hemm_cm(char side, char uplo, MathInt m, MathInt n,
        std::complex<double> alpha, std::complex<double> *a, MathInt lda, std::complex<double> *b, MathInt ldb,
        std::complex<double> beta, std::complex<double> *c, MathInt ldc, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // y = A*x + beta*y
    static
    void gemv(const char trans, const MathInt m, const MathInt n,
        const float alpha, const float* A, const MathInt lda, const float* X, const MathInt incx,
        const float beta, float* Y, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemv(const char trans, const MathInt m, const MathInt n,
        const double alpha, const double* A, const MathInt lda, const double* X, const MathInt incx,
        const double beta, double* Y, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemv(const char trans, const MathInt m, const MathInt n,
          const std::complex<float> alpha, const std::complex<float> *A, const MathInt lda, const std::complex<float> *X, const MathInt incx,
          const std::complex<float> beta, std::complex<float> *Y, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void gemv(const char trans, const MathInt m, const MathInt n,
              const std::complex<double> alpha, const std::complex<double> *A, const MathInt lda, const std::complex<double> *X, const MathInt incx,
              const std::complex<double> beta, std::complex<double> *Y, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // Peize Lin add 2018-06-12
    // out = ||x||_2
    static
    float nrm2( const MathInt n, const float *X, const MathInt, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice );

    static
    double nrm2( const MathInt n, const double *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice );

    static
    double nrm2( const MathInt n, const std::complex<double> *X, const MathInt incX, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice );


    // copies a into b
    static
    void copy(const MathInt n, const double *a, const MathInt incx, double *b, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void copy(const MathInt n, const float *a, const MathInt incx, float *b, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void copy(const MathInt n, const std::complex<float> *a, const MathInt incx, std::complex<float> *b, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    static
    void copy(const MathInt n, const std::complex<double> *a, const MathInt incx, std::complex<double> *b, const MathInt incy, base_device::AbacusDevice_t device_type = base_device::AbacusDevice_t::CpuDevice);

    // There is some other operators needed, so implemented manually here
    template <typename T, typename Operand>
    static
    void vector_mul_vector(const int& dim,
                           T* result,
                           const T* vector1,
                           const Operand* vector2,
                           base_device::AbacusDevice_t device_type);

    template <typename T, typename Operand>
    static
    void vector_div_vector(const int& dim,
                           T* result,
                           const T* vector1,
                           const Operand* vector2,
                           base_device::AbacusDevice_t device_type);

    // result = constant1 * vector1 + constant2 * vector2
    template <typename T, typename Scalar>
    static
    void vector_add_vector(const int& dim,
                           T* result,
                           const T* vector1,
                           const Scalar constant1,
                           const T* vector2,
                           const Scalar constant2,
                           base_device::AbacusDevice_t device_type);

#ifdef __DSP
    /// @brief Inject the DSP cluster id used by mt-allocator BLAS kernels.
    /// Caller-injected (typically once after input parameters are read).
    /// Defaults to 0 if never set.
    static void set_dsp_cluster_id(int id);

private:
    static int dsp_cluster_id_;
#endif
};

#ifdef __CUDA

#include <cuda_runtime.h>
#include "cublas_v2.h"

// If you want to use cublas, you need these functions to create and destroy the cublas/hipblas handle.
// You also need to use these functions to translate the transpose parameter into cublas/hipblas datatype.

namespace BlasUtils{

    extern cublasHandle_t cublas_handle;

    void createGpuBlasHandle(); // Create a cublas/hipblas handle.

    void destoryBLAShandle(); // Destroy the cublas/hipblas handle. Do this when the software is about to end.

    cublasOperation_t judge_trans(bool is_complex, const char& trans, const char* name); // Translate a normal transpose parameter to a cublas/hipblas type.

    cublasSideMode_t judge_side(const char& trans); // Translate a normal side parameter to a cublas/hipblas type.

    cublasFillMode_t judge_fill(const char& trans); // Translate a normal fill parameter to a cublas/hipblas type.

}

#endif

// If GATHER_INFO is defined, the original function is replaced with a "i" suffix,
// preventing changes on the original code.
// The real function call is at gather_math_lib_info.cpp
#ifdef GATHER_INFO

#undef zgemm_
#define zgemm_ zgemm_i
extern "C" void zgemm_i(const char *transa,
             const char *transb,
             const MathInt *m,
             const MathInt *n,
             const MathInt *k,
             const std::complex<double> *alpha,
             const std::complex<double> *a,
             const MathInt *lda,
             const std::complex<double> *b,
             const MathInt *ldb,
             const std::complex<double> *beta,
             std::complex<double> *c,
             const MathInt *ldc);

#undef zaxpy_
#define zaxpy_  zaxpy_i
extern "C" void zaxpy_i(const MathInt *N,
            const std::complex<double> *alpha,
            const std::complex<double> *X,
            const MathInt *incX,
            std::complex<double> *Y,
            const MathInt *incY);

/*
#define zgemv_ zgemv_i

void zgemv_i(const char *trans,
             const MathInt *m,
             const MathInt *n,
             const std::complex<double> *alpha,
             const std::complex<double> *a,
             const MathInt *lda,
             const std::complex<double> *x,
             const MathInt *incx,
             const std::complex<double> *beta,
             std::complex<double> *y,
             const MathInt *incy);
*/

#endif // GATHER_INFO
#endif // BLAS_CONNECTOR_H
