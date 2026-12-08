#include "blas_connector.h"
#include "../macros.h"

#ifdef __DSP
#include "source_base/kernels/dsp/dsp_connector.h"

int BlasConnector::dsp_cluster_id_ = 0;

void BlasConnector::set_dsp_cluster_id(int id)
{
    dsp_cluster_id_ = id;
}
#endif

#ifdef __CUDA
#include <base/macros/macros.h>
#include <base/third_party/cublas.h>
#include <cuda_runtime.h>
#include "cublas_v2.h"
#include "source_base/kernels/math_kernel_op.h"
#include "source_base/module_device/memory_op.h"
#endif


// C = a * A.? * B.? + b * C
// Row-Major part
void BlasConnector::gemm(const char transa, const char transb, const BlasInt m, const BlasInt n, const BlasInt k,
    const float alpha, const float *a, const BlasInt lda, const float *b, const BlasInt ldb,
    const float beta, float *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(sgemm)(&transb, &transa, &n, &m, &k,
        &alpha, b, &ldb, a, &lda,
        &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice){
        mtfunc::sgemm_mth_(&transb, &transa, &n, &m, &k,
        &alpha, b, &ldb, a, &lda,
        &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        gemm_cm(transb, transa, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, device_type);
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm(const char transa,
                         const char transb,
                         const BlasInt m,
                         const BlasInt n,
                         const BlasInt k,
                         const double alpha,
                         const double* a,
                         const BlasInt lda,
                         const double* b,
                         const BlasInt ldb,
                         const double beta,
                         double* c,
                         const BlasInt ldc,
                         base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(dgemm)(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::dgemm_mth_(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
    }
#endif
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
#ifdef __CUDA
        gemm_cm(transb, transa, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, device_type);
#endif
    }
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm(const char transa,
                         const char transb,
                         const BlasInt m,
                         const BlasInt n,
                         const BlasInt k,
                         const std::complex<float> alpha,
                         const std::complex<float>* a,
                         const BlasInt lda,
                         const std::complex<float>* b,
                         const BlasInt ldb,
                         const std::complex<float> beta,
                         std::complex<float>* c,
                         const BlasInt ldc,
                         base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(cgemm)(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::cgemm_pack_mth_(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
        // cgemm_mth_ for raw dsp mth;
        // cgemm_pack_mth_ for dsp mth with memcpy to DSP buffer
    }
#endif
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
#ifdef __CUDA
        gemm_cm(transb, transa, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, device_type);
#endif
    }
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm(const char transa,
                         const char transb,
                         const BlasInt m,
                         const BlasInt n,
                         const BlasInt k,
                         const std::complex<double> alpha,
                         const std::complex<double>* a,
                         const BlasInt lda,
                         const std::complex<double>* b,
                         const BlasInt ldb,
                         const std::complex<double> beta,
                         std::complex<double>* c,
                         const BlasInt ldc,
                         base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(zgemm)(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::zgemm_pack_mth_(&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
        // zgemm_mth_ for raw dsp mth;
        // zgemm_pack_mth_ for dsp mth with memcpy to DSP buffer
    }
#endif
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
#ifdef __CUDA
        gemm_cm(transb, transa, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, device_type);
#endif
    }
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

// Col-Major part
void BlasConnector::gemm_cm(const char transa, const char transb, const BlasInt m, const BlasInt n, const BlasInt k,
    const float alpha, const float *a, const BlasInt lda, const float *b, const BlasInt ldb,
    const float beta, float *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(sgemm)(&transa, &transb, &m, &n, &k,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice){
        mtfunc::sgemm_mth_(&transb, &transa, &m, &n, &k,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasOperation_t cutransA = BlasUtils::judge_trans(false, transa, "gemm_op");
        cublasOperation_t cutransB = BlasUtils::judge_trans(false, transb, "gemm_op");
        CHECK_CUBLAS(cublasSgemm(BlasUtils::cublas_handle, cutransA, cutransB, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm_cm(const char transa,
                            const char transb,
                            const BlasInt m,
                            const BlasInt n,
                            const BlasInt k,
                            const double alpha,
                            const double* a,
                            const BlasInt lda,
                            const double* b,
                            const BlasInt ldb,
                            const double beta,
                            double* c,
                            const BlasInt ldc,
                            base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(dgemm)(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::dgemm_mth_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
        cublasOperation_t cutransA = BlasUtils::judge_trans(false, transa, "gemm_op");
        cublasOperation_t cutransB = BlasUtils::judge_trans(false, transb, "gemm_op");
        CHECK_CUBLAS(
            cublasDgemm(BlasUtils::cublas_handle, cutransA, cutransB, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm_cm(const char transa,
                            const char transb,
                            const BlasInt m,
                            const BlasInt n,
                            const BlasInt k,
                            const std::complex<float> alpha,
                            const std::complex<float>* a,
                            const BlasInt lda,
                            const std::complex<float>* b,
                            const BlasInt ldb,
                            const std::complex<float> beta,
                            std::complex<float>* c,
                            const BlasInt ldc,
                            base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(cgemm)(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::cgemm_pack_mth_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
        // cgemm_mth_ for raw dsp mth;
        // cgemm_pack_mth_ for dsp mth with memcpy to DSP buffer
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
        container::cuBlasConnector::gemm(BlasUtils::cublas_handle, transa, transb, m, n, k,
                                         alpha, a, lda, b, ldb, beta, c, ldc);
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemm_cm(const char transa,
                            const char transb,
                            const BlasInt m,
                            const BlasInt n,
                            const BlasInt k,
                            const std::complex<double> alpha,
                            const std::complex<double>* a,
                            const BlasInt lda,
                            const std::complex<double>* b,
                            const BlasInt ldb,
                            const std::complex<double> beta,
                            std::complex<double>* c,
                            const BlasInt ldc,
                            base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice)
    {
        ABACUS_BLAS(zgemm)(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice)
    {
        mtfunc::zgemm_pack_mth_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc, BlasConnector::dsp_cluster_id_);
        // zgemm_mth_ for raw dsp mth;
        // zgemm_pack_mth_ for dsp mth with memcpy to DSP buffer
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice)
    {
        container::cuBlasConnector::gemm(BlasUtils::cublas_handle, transa, transb, m, n, k,
                                         alpha, a, lda, b, ldb, beta, c, ldc);
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

// Symm and Hemm part. Only col-major is supported.

void BlasConnector::symm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const float alpha, const float *a, const BlasInt lda, const float *b, const BlasInt ldb,
    const float beta, float *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(ssymm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        CHECK_CUBLAS(cublasSsymm(BlasUtils::cublas_handle, sideMode, fillMode, m, n, &alpha, a, lda, b, ldb, &beta, c, ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::symm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const double alpha, const double *a, const BlasInt lda, const double *b, const BlasInt ldb,
    const double beta, double *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(dsymm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        CHECK_CUBLAS(cublasDsymm(BlasUtils::cublas_handle, sideMode, fillMode, m, n, &alpha, a, lda, b, ldb, &beta, c, ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::symm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const std::complex<float> alpha, const std::complex<float> *a, const BlasInt lda, const std::complex<float> *b, const BlasInt ldb,
    const std::complex<float> beta, std::complex<float> *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(csymm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        const cuComplex alpha_cu = make_cuComplex(alpha.real(), alpha.imag());
        const cuComplex beta_cu = make_cuComplex(beta.real(), beta.imag());
        CHECK_CUBLAS(cublasCsymm(BlasUtils::cublas_handle, sideMode, fillMode, m, n,
                                 &alpha_cu, reinterpret_cast<const cuComplex*>(a), lda,
                                 reinterpret_cast<const cuComplex*>(b), ldb,
                                 &beta_cu, reinterpret_cast<cuComplex*>(c), ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::symm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const std::complex<double> alpha, const std::complex<double> *a, const BlasInt lda, const std::complex<double> *b, const BlasInt ldb,
    const std::complex<double> beta, std::complex<double> *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(zsymm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        const cuDoubleComplex alpha_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
        const cuDoubleComplex beta_cu = make_cuDoubleComplex(beta.real(), beta.imag());
        CHECK_CUBLAS(cublasZsymm(BlasUtils::cublas_handle, sideMode, fillMode, m, n,
                                 &alpha_cu, reinterpret_cast<const cuDoubleComplex*>(a), lda,
                                 reinterpret_cast<const cuDoubleComplex*>(b), ldb,
                                 &beta_cu, reinterpret_cast<cuDoubleComplex*>(c), ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::hemm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const float alpha, const float *a, const BlasInt lda, const float *b, const BlasInt ldb,
    const float beta, float *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    symm_cm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc, device_type);
}

void BlasConnector::hemm_cm(const char side, const char uplo, const BlasInt m, const BlasInt n,
    const double alpha, const double *a, const BlasInt lda, const double *b, const BlasInt ldb,
    const double beta, double *c, const BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    symm_cm(side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc, device_type);
}

void BlasConnector::hemm_cm(char side, char uplo, BlasInt m, BlasInt n,
    std::complex<float> alpha, std::complex<float> *a, BlasInt lda, std::complex<float> *b, BlasInt ldb,
    std::complex<float> beta, std::complex<float> *c, BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(chemm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        const cuComplex alpha_cu = make_cuComplex(alpha.real(), alpha.imag());
        const cuComplex beta_cu = make_cuComplex(beta.real(), beta.imag());
        CHECK_CUBLAS(cublasChemm(BlasUtils::cublas_handle, sideMode, fillMode, m, n,
                                 &alpha_cu, reinterpret_cast<const cuComplex*>(a), lda,
                                 reinterpret_cast<const cuComplex*>(b), ldb,
                                 &beta_cu, reinterpret_cast<cuComplex*>(c), ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::hemm_cm(char side, char uplo, BlasInt m, BlasInt n,
    std::complex<double> alpha, std::complex<double> *a, BlasInt lda, std::complex<double> *b, BlasInt ldb,
    std::complex<double> beta, std::complex<double> *c, BlasInt ldc, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(zhemm)(&side, &uplo, &m, &n,
        &alpha, a, &lda, b, &ldb,
        &beta, c, &ldc);
    }
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasSideMode_t sideMode = BlasUtils::judge_side(side);
        cublasFillMode_t fillMode = BlasUtils::judge_fill(uplo);
        const cuDoubleComplex alpha_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
        const cuDoubleComplex beta_cu = make_cuDoubleComplex(beta.real(), beta.imag());
        CHECK_CUBLAS(cublasZhemm(BlasUtils::cublas_handle, sideMode, fillMode, m, n,
                                 &alpha_cu, reinterpret_cast<const cuDoubleComplex*>(a), lda,
                                 reinterpret_cast<const cuDoubleComplex*>(b), ldb,
                                 &beta_cu, reinterpret_cast<cuDoubleComplex*>(c), ldc));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemv(const char trans, const BlasInt m, const BlasInt n,
    const float alpha, const float* A, const BlasInt lda, const float* X, const BlasInt incx,
    const float beta, float* Y, const BlasInt incy, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(sgemv)(&trans, &m, &n, &alpha, A, &lda, X, &incx, &beta, Y, &incy);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice) {
        mtfunc::sgemv_mth_(&trans,
                          &m,
                          &n,
                          &alpha,
                          A,
                          &lda,
                          X,
                          &incx,
                          &beta,
                          Y,
                          &incy,
                          BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasOperation_t cutransA = BlasUtils::judge_trans(false, trans, "gemv_op");
        CHECK_CUBLAS(cublasSgemv(BlasUtils::cublas_handle, cutransA, m, n, &alpha, A, lda, X, incx, &beta, Y, incy));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemv(const char trans, const BlasInt m, const BlasInt n,
    const double alpha, const double* A, const BlasInt lda, const double* X, const BlasInt incx,
    const double beta, double* Y, const BlasInt incy, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(dgemv)(&trans, &m, &n, &alpha, A, &lda, X, &incx, &beta, Y, &incy);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice) {
        mtfunc::dgemv_mth_(&trans,
                          &m,
                          &n,
                          &alpha,
                          A,
                          &lda,
                          X,
                          &incx,
                          &beta,
                          Y,
                          &incy,
                          BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cublasOperation_t cutransA = BlasUtils::judge_trans(false, trans, "gemv_op");
        CHECK_CUBLAS(cublasDgemv(BlasUtils::cublas_handle, cutransA, m, n, &alpha, A, lda, X, incx, &beta, Y, incy));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemv(const char trans, const BlasInt m, const BlasInt n,
    const std::complex<float> alpha, const std::complex<float> *A, const BlasInt lda, const std::complex<float> *X, const BlasInt incx,
    const std::complex<float> beta, std::complex<float> *Y, const BlasInt incy, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(cgemv)(&trans, &m, &n, &alpha, A, &lda, X, &incx, &beta, Y, &incy);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice) {
        mtfunc::cgemv_mth_(&trans,
                          &m,
                          &n,
                          &alpha,
                          A,
                          &lda,
                          X,
                          &incx,
                          &beta,
                          Y,
                          &incy,
                          BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cuFloatComplex alpha_cu = make_cuFloatComplex(alpha.real(), alpha.imag());
        cuFloatComplex beta_cu = make_cuFloatComplex(beta.real(), beta.imag());
        cublasOperation_t cutransA = BlasUtils::judge_trans(true, trans, "gemv_op");
        CHECK_CUBLAS(cublasCgemv(BlasUtils::cublas_handle, cutransA, m, n, &alpha_cu, (cuFloatComplex*)A, lda, (cuFloatComplex*)X, incx, &beta_cu, (cuFloatComplex*)Y, incy));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}

void BlasConnector::gemv(const char trans, const BlasInt m, const BlasInt n,
    const std::complex<double> alpha, const std::complex<double> *A, const BlasInt lda, const std::complex<double> *X, const BlasInt incx,
    const std::complex<double> beta, std::complex<double> *Y, const BlasInt incy, base_device::AbacusDevice_t device_type)
{
    if (device_type == base_device::AbacusDevice_t::CpuDevice) {
        ABACUS_BLAS(zgemv)(&trans, &m, &n, &alpha, A, &lda, X, &incx, &beta, Y, &incy);
    }
#ifdef __DSP
    else if (device_type == base_device::AbacusDevice_t::DspDevice) {
        mtfunc::zgemv_mth_(&trans,
                          &m,
                          &n,
                          &alpha,
                          A,
                          &lda,
                          X,
                          &incx,
                          &beta,
                          Y,
                          &incy,
                          BlasConnector::dsp_cluster_id_);
    }
#endif
#ifdef __CUDA
    else if (device_type == base_device::AbacusDevice_t::GpuDevice) {
        cuDoubleComplex alpha_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
        cuDoubleComplex beta_cu = make_cuDoubleComplex(beta.real(), beta.imag());
        cublasOperation_t cutransA = BlasUtils::judge_trans(true, trans, "gemv_op");
        CHECK_CUBLAS(cublasZgemv(BlasUtils::cublas_handle, cutransA, m, n, &alpha_cu, (cuDoubleComplex*)A, lda, (cuDoubleComplex*)X, incx, &beta_cu, (cuDoubleComplex*)Y, incy));
    }
#endif
    else {
        throw std::invalid_argument("device_type = " + std::to_string(device_type) + " in " + std::string(__FILE__) + " line " + std::to_string(__LINE__));
    }
}
