#ifndef ABACUS_LAPACK_SELECTED_H
#define ABACUS_LAPACK_SELECTED_H

#include "blas_int.h"
#include <complex>

// Serial LAPACK selected eigenpairs, column-major Fortran ABI.
extern "C"
{
void ssygvx_(const BlasInt* itype, const char* jobz, const char* range, const char* uplo,
             const BlasInt* n, float* A, const BlasInt* lda, float* B, const BlasInt* ldb,
             const float* vl, const float* vu, const BlasInt* il, const BlasInt* iu,
             const float* abstol, BlasInt* m, float* w, float* Z, const BlasInt* ldz,
             float* work, const BlasInt* lwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void dsygvx_(const BlasInt* itype, const char* jobz, const char* range, const char* uplo,
             const BlasInt* n, double* A, const BlasInt* lda, double* B, const BlasInt* ldb,
             const double* vl, const double* vu, const BlasInt* il, const BlasInt* iu,
             const double* abstol, BlasInt* m, double* w, double* Z, const BlasInt* ldz,
             double* work, const BlasInt* lwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void chegvx_(const BlasInt* itype, const char* jobz, const char* range, const char* uplo,
             const BlasInt* n, std::complex<float>* A, const BlasInt* lda, std::complex<float>* B, const BlasInt* ldb,
             const float* vl, const float* vu, const BlasInt* il, const BlasInt* iu,
             const float* abstol, BlasInt* m, float* w, std::complex<float>* Z, const BlasInt* ldz,
             std::complex<float>* work, const BlasInt* lwork, float* rwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void zhegvx_(const BlasInt* itype, const char* jobz, const char* range, const char* uplo,
             const BlasInt* n, std::complex<double>* A, const BlasInt* lda, std::complex<double>* B, const BlasInt* ldb,
             const double* vl, const double* vu, const BlasInt* il, const BlasInt* iu,
             const double* abstol, BlasInt* m, double* w, std::complex<double>* Z, const BlasInt* ldz,
             std::complex<double>* work, const BlasInt* lwork, double* rwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void ssyevx_(const char* jobz, const char* range, const char* uplo, const BlasInt* n,
             float* a, const BlasInt* lda,
             const float* vl, const float* vu, const BlasInt* il, const BlasInt* iu,
             const float* abstol, BlasInt* m, float* w, float* z, const BlasInt* ldz,
             float* work, const BlasInt* lwork,  BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void dsyevx_(const char* jobz, const char* range, const char* uplo, const BlasInt* n,
             double* a, const BlasInt* lda,
             const double* vl, const double* vu, const BlasInt* il, const BlasInt* iu,
             const double* abstol, BlasInt* m, double* w, double* z, const BlasInt* ldz,
             double* work, const BlasInt* lwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void cheevx_(const char* jobz, const char* range, const char* uplo, const BlasInt* n,
             std::complex<float>* a, const BlasInt* lda,
             const float* vl, const float* vu, const BlasInt* il, const BlasInt* iu,
             const float* abstol, BlasInt* m, float* w, std::complex<float>* z, const BlasInt* ldz,
             std::complex<float>* work, const BlasInt* lwork, float* rwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);

void zheevx_(const char* jobz, const char* range, const char* uplo, const BlasInt* n,
             std::complex<double>* a, const BlasInt* lda,
             const double* vl, const double* vu, const BlasInt* il, const BlasInt* iu,
             const double* abstol, BlasInt* m, double* w, std::complex<double>* z, const BlasInt* ldz,
             std::complex<double>* work, const BlasInt* lwork, double* rwork, BlasInt* iwork, BlasInt* ifail, BlasInt* info);
}
#endif
