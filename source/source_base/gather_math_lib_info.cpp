// This file defines the math lib wrapper for output information before executing computations.

/*
When MATH_INFO is enabled in CMake, the GATHER_INFO macro will be defined.
This macro will be used to output information before executing computations.
Results will output to OUT/math_info.log, see ModuleBase::Global_File::make_dir_out .
*/

#include <ostream>
#undef GATHER_INFO
#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/lapack_connector.h"

#include <iostream>

template <class Integer>
void zgemm_i(const char *transa,
             const char *transb,
             const Integer *m,
             const Integer *n,
             const Integer *k,
             const std::complex<double> *alpha,
             const std::complex<double> *a,
             const Integer *lda,
             const std::complex<double> *b,
             const Integer *ldb,
             const std::complex<double> *beta,
             std::complex<double> *c,
             const Integer *ldc)
{
    GlobalV::ofs_info.unsetf(std::ios_base::floatfield);
    GlobalV::ofs_info << "zgemm " << *transa << " " << *transb << " " << *m << " " << *n << " "
                      << *k << " " << *alpha << " " << *lda << " " << *ldb << " " << *beta << " " << *ldc << std::endl;
    zgemm_(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <class Integer>
void zaxpy_i(const Integer *N,
             const std::complex<double> *alpha,
             const std::complex<double> *X,
             const Integer *incX,
             std::complex<double> *Y,
             const Integer *incY)
{
    // std::cout << "zaxpy " << *N << std::endl;
    // alpha is a coefficient
    // incX, incY is always 1
    zaxpy_(N, alpha, X, incX, Y, incY);
}

template <class Integer>
void zhegvx_i(const Integer *itype,
              const char *jobz,
              const char *range,
              const char *uplo,
              const Integer *n,
              std::complex<double> *a,
              const Integer *lda,
              std::complex<double> *b,
              const Integer *ldb,
              const double *vl,
              const double *vu,
              const Integer *il,
              const Integer *iu,
              const double *abstol,
              Integer *m,
              double *w,
              std::complex<double> *z,
              const Integer *ldz,
              std::complex<double> *work,
              const Integer *lwork,
              double *rwork,
              Integer *iwork,
              Integer *ifail,
              Integer *info)
{
    GlobalV::ofs_info.unsetf(std::ios_base::floatfield);
    GlobalV::ofs_info << "zhegvx " << *itype << " " << *jobz << " " << *range << " " << *uplo
                      << " " << *n << " " << *lda << " " << *ldb << " " << *vl << " " << *vu << " " << *il << " " << *iu
                      << " " << *abstol << " " << *m << " " << *lwork << " " << *info << std::endl;
    zhegvx_(itype, jobz, range, uplo, n, a, lda, b, ldb, vl, vu, il, iu, abstol, m, w, z, ldz, work, lwork, rwork,
            iwork, ifail, info);
}

template void zgemm_i<int>(const char *transa,
             const char *transb,
             const int *m,
             const int *n,
             const int *k,
             const std::complex<double> *alpha,
             const std::complex<double> *a,
             const int *lda,
             const std::complex<double> *b,
             const int *ldb,
             const std::complex<double> *beta,
             std::complex<double> *c,
             const int *ldc);
#ifdef MKL_ILP64
template void zgemm_i<BlasInt>(const char *transa,
             const char *transb,
             const BlasInt *m,
             const BlasInt *n,
             const BlasInt *k,
             const std::complex<double> *alpha,
             const std::complex<double> *a,
             const BlasInt *lda,
             const std::complex<double> *b,
             const BlasInt *ldb,
             const std::complex<double> *beta,
             std::complex<double> *c,
             const BlasInt *ldc);
#endif

template void zaxpy_i<int>(const int *N,
             const std::complex<double> *alpha,
             const std::complex<double> *X,
             const int *incX,
             std::complex<double> *Y,
             const int *incY);
#ifdef MKL_ILP64
template void zaxpy_i<BlasInt>(const BlasInt *N,
             const std::complex<double> *alpha,
             const std::complex<double> *X,
             const BlasInt *incX,
             std::complex<double> *Y,
             const BlasInt *incY);
#endif

template decltype(zhegvx_i<int>) zhegvx_i<int>;
#ifdef MKL_ILP64
template decltype(zhegvx_i<BlasInt>) zhegvx_i<BlasInt>;
#endif
