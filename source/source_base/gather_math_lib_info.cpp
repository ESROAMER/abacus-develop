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
             const MathInt *ldc)
{
    GlobalV::ofs_info.unsetf(std::ios_base::floatfield);
    GlobalV::ofs_info << "zgemm " << *transa << " " << *transb << " " << *m << " " << *n << " "
                      << *k << " " << *alpha << " " << *lda << " " << *ldb << " " << *beta << " " << *ldc << std::endl;
    zgemm_(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

extern "C" void zaxpy_i(const MathInt *N,
             const std::complex<double> *alpha,
             const std::complex<double> *X,
             const MathInt *incX,
             std::complex<double> *Y,
             const MathInt *incY)
{
    // std::cout << "zaxpy " << *N << std::endl;
    // alpha is a coefficient
    // incX, incY is always 1
    zaxpy_(N, alpha, X, incX, Y, incY);
}

extern "C" void zhegvx_i(const MathInt *itype,
              const char *jobz,
              const char *range,
              const char *uplo,
              const MathInt *n,
              std::complex<double> *a,
              const MathInt *lda,
              std::complex<double> *b,
              const MathInt *ldb,
              const double *vl,
              const double *vu,
              const MathInt *il,
              const MathInt *iu,
              const double *abstol,
              MathInt *m,
              double *w,
              std::complex<double> *z,
              const MathInt *ldz,
              std::complex<double> *work,
              const MathInt *lwork,
              double *rwork,
              MathInt *iwork,
              MathInt *ifail,
              MathInt *info)
{
    GlobalV::ofs_info.unsetf(std::ios_base::floatfield);
    GlobalV::ofs_info << "zhegvx " << *itype << " " << *jobz << " " << *range << " " << *uplo
                      << " " << *n << " " << *lda << " " << *ldb << " " << *vl << " " << *vu << " " << *il << " " << *iu
                      << " " << *abstol << " " << *m << " " << *lwork << " " << *info << std::endl;
    zhegvx_(itype, jobz, range, uplo, n, a, lda, b, ldb, vl, vu, il, iu, abstol, m, w, z, ldz, work, lwork, rwork,
            iwork, ifail, info);
}
