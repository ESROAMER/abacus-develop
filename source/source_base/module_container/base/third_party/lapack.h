/**
 * @file lapack.h
 * @brief This is a direct wrapper of some LAPACK routines.
 * \b Column-Major version.
 * Direct wrapping of standard LAPACK routines. (Column-Major, fortran style)
 *
 * @warning For Row-major version, please refer to \c source/source_base/module_external/lapack_connector.h.
 *
 * @note
 * Some slight modification are made to fit the C++ style for overloading purpose.
 * You can find some function with different parameter list than the original LAPACK routine.
 * And some of these parameters are not referred in the function body. They are included just to
 * ensure the same parameter list for overloaded functions with a uniform name.
 */

#ifndef BASE_THIRD_PARTY_LAPACK_H_
#define BASE_THIRD_PARTY_LAPACK_H_

#include <complex>
#include "source_base/module_external/blas_abi.h"

#if defined(__CUDA)
#include <base/third_party/cusolver.h>
#elif defined(__ROCM)
#include <base/third_party/hipsolver.h>
#endif

/// This is a wrapper of some LAPACK routines.
/// Direct wrapping of standard LAPACK routines. (column major, fortran style)
/// with some slight modification to fit the C++ style for overloading purpose.

//Naming convention of lapack subroutines : ammxxx, where
//"a" specifies the data type:
//  - d stands for double
//  - z stands for complex double
//"mm" specifies the type of matrix, for example:
//  - he stands for hermitian
//  - sy stands for symmetric
//"xxx" specifies the type of problem, for example:
//  - gv stands for generalized eigenvalue

extern "C"
{
// ILAENV - environment inquiry
BlasInt ABACUS_BLAS(ilaenv)(const BlasInt* ispec, const char* name, const char* opts,
            const BlasInt* n1, const BlasInt* n2, const BlasInt* n3, const BlasInt* n4) ABACUS_BLAS_LINK(ilaenv);

// Symmetric/Hermitian eigenproblems (QR algorithm)
void dsyev_(const char* jobz, const char* uplo, const int* n, double* a,
            const int* lda, double* w, double* work, const int* lwork, int* info);
void cheev_(const char* jobz, const char* uplo, const int* n, std::complex<float>* a,
            const int* lda, float* w, std::complex<float>* work, const int* lwork,
            float* rwork, int* info);
void zheev_(const char* jobz, const char* uplo, const int* n, std::complex<double>* a,
            const int* lda, double* w, std::complex<double>* work, const int* lwork,
            double* rwork, int* info);

// Generalized symmetric/Hermitian eigenproblems (QR algorithm)
void dsygv_(const int* itype, const char* jobz, const char* uplo, const int* n,
            double* a, const int* lda, double* b, const int* ldb, double* w,
            double* work, const int* lwork, int* info);
void zhegv_(const int* itype, const char* jobz, const char* uplo, const int* n,
            std::complex<double>* a, const int* lda, std::complex<double>* b,
            const int* ldb, double* w, std::complex<double>* work,
            const int* lwork, double* rwork, int* info);

// General nonsymmetric eigenproblems
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda,
            double* wr, double* wi, double* vl, const int* ldvl, double* vr,
            const int* ldvr, double* work, const int* lwork, int* info);
void zgeev_(const char* jobvl, const char* jobvr, const int* n, std::complex<double>* a,
            const int* lda, std::complex<double>* w, std::complex<double>* vl, const int* ldvl,
            std::complex<double>* vr, const int* ldvr, std::complex<double>* work,
            const int* lwork, double* rwork, int* info);

// Generalized symmetric-definite eigenproblems (divide-and-conquer)
void ssygvd_(const int* itype, const char* jobz, const char* uplo, const int* n,
             float* a, const int* lda,
             float* b, const int* ldb,
             float* w,
             float* work, const int* lwork,
             int* iwork, const int* liwork,
             int* info);

void dsygvd_(const int* itype, const char* jobz, const char* uplo, const int* n,
             double* a, const int* lda,
             double* b, const int* ldb,
             double* w,
             double* work, const int* lwork,
             int* iwork, const int* liwork,
             int* info);

void chegvd_(const int* itype, const char* jobz, const char* uplo, const int* n,
             std::complex<float>* a, const int* lda,
             std::complex<float>* b, const int* ldb,
             float* w,
             std::complex<float>* work, const int* lwork,
             float* rwork, const int* lrwork,
             int* iwork, const int* liwork,
             int* info);

void zhegvd_(const int* itype, const char* jobz, const char* uplo, const int* n,
             std::complex<double>* a, const int* lda,
             std::complex<double>* b, const int* ldb,
             double* w,
             std::complex<double>* work, const int* lwork,
             double* rwork, const int* lrwork,
             int* iwork, const int* liwork,
             int* info);

// Generalized symmetric-definite eigenproblems (selected eigenvalues/vectors)
void ssygvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
             const int* n, float* A, const int* lda, float* B, const int* ldb,
             const float* vl, const float* vu, const int* il, const int* iu,
             const float* abstol, int* m, float* w, float* Z, const int* ldz,
             float* work, const int* lwork, int* iwork, int* ifail, int* info);

void dsygvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
             const int* n, double* A, const int* lda, double* B, const int* ldb,
             const double* vl, const double* vu, const int* il, const int* iu,
             const double* abstol, int* m, double* w, double* Z, const int* ldz,
             double* work, const int* lwork, int* iwork, int* ifail, int* info);

void chegvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
             const int* n, std::complex<float>* A, const int* lda, std::complex<float>* B, const int* ldb,
             const float* vl, const float* vu, const int* il, const int* iu,
             const float* abstol, int* m, float* w, std::complex<float>* Z, const int* ldz,
             std::complex<float>* work, const int* lwork, float* rwork, int* iwork, int* ifail, int* info);

void zhegvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
             const int* n, std::complex<double>* A, const int* lda, std::complex<double>* B, const int* ldb,
             const double* vl, const double* vu, const int* il, const int* iu,
             const double* abstol, int* m, double* w, std::complex<double>* Z, const int* ldz,
             std::complex<double>* work, const int* lwork, double* rwork, int* iwork, int* ifail, int* info);

// Standard symmetric eigenproblems (selected)
void ssyevx_(const char* jobz, const char* range, const char* uplo, const int* n,
             float* a, const int* lda,
             const float* vl, const float* vu, const int* il, const int* iu,
             const float* abstol, int* m, float* w, float* z, const int* ldz,
             float* work, const int* lwork,  int* iwork, int* ifail, int* info);

void dsyevx_(const char* jobz, const char* range, const char* uplo, const int* n,
             double* a, const int* lda,
             const double* vl, const double* vu, const int* il, const int* iu,
             const double* abstol, int* m, double* w, double* z, const int* ldz,
             double* work, const int* lwork, int* iwork, int* ifail, int* info);

void cheevx_(const char* jobz, const char* range, const char* uplo, const int* n,
             std::complex<float>* a, const int* lda,
             const float* vl, const float* vu, const int* il, const int* iu,
             const float* abstol, int* m, float* w, std::complex<float>* z, const int* ldz,
             std::complex<float>* work, const int* lwork, float* rwork, int* iwork, int* ifail, int* info);

void zheevx_(const char* jobz, const char* range, const char* uplo, const int* n,
             std::complex<double>* a, const int* lda,
             const double* vl, const double* vu, const int* il, const int* iu,
             const double* abstol, int* m, double* w, std::complex<double>* z, const int* ldz,
             std::complex<double>* work, const int* lwork, double* rwork, int* iwork, int* ifail, int* info);

// Standard symmetric eigenproblems (divide-and-conquer)
void ssyevd_(const char* jobz, const char* uplo, const int* n,
             float* a, const int* lda, float* w,
             float* work, const int* lwork,
             int* iwork, const int* liwork, int* info);

void dsyevd_(const char* jobz, const char* uplo, const int* n,
             double* a, const int* lda, double* w,
             double* work, const int* lwork,
             int* iwork, const int* liwork, int* info);

void cheevd_(const char* jobz, const char* uplo, const int* n,
             std::complex<float>* a, const int* lda, float* w,
             std::complex<float>* work, const int* lwork, float* rwork, const int* lrwork,
             int* iwork, const int* liwork, int* info);

void zheevd_(const char* jobz, const char* uplo, const int* n,
             std::complex<double>* a, const int* lda, double* w,
             std::complex<double>* work, const int* lwork, double* rwork, const int* lrwork,
             int* iwork, const int* liwork, int* info);

// Cholesky factorization
void spotrf_(const char* uplo, const int* n, float* A, const int* lda, int* info);
void dpotrf_(const char* uplo, const int* n, double* A, const int* lda, int* info);
void cpotrf_(const char* uplo, const int* n, std::complex<float>* A, const int* lda, int* info);
void zpotrf_(const char* uplo, const int* n, std::complex<double>* A, const int* lda, int* info);

// Inverse using Cholesky factorization
void spotri_(const char* uplo, const int* n, float* A, const int* lda, int* info);
void dpotri_(const char* uplo, const int* n, double* A, const int* lda, int* info);
void cpotri_(const char* uplo, const int* n, std::complex<float>* A, const int* lda, int* info);
void zpotri_(const char* uplo, const int* n, std::complex<double>* A, const int* lda, int* info);

// Inverse of triangular matrix
void strtri_(const char* uplo, const char* diag, const int* n, float* a, const int* lda, int* info);
void dtrtri_(const char* uplo, const char* diag, const int* n, double* a, const int* lda, int* info);
void ctrtri_(const char* uplo, const char* diag, const int* n, std::complex<float>* a, const int* lda, int* info);
void ztrtri_(const char* uplo, const char* diag, const int* n, std::complex<double>* a, const int* lda, int* info);

// LU factorization
void ABACUS_BLAS(sgetrf)(const BlasInt* m, const BlasInt* n, float* a, const BlasInt* lda, BlasInt* ipiv, BlasInt* info) ABACUS_BLAS_LINK(sgetrf);
void ABACUS_BLAS(dgetrf)(const BlasInt* m, const BlasInt* n, double* a, const BlasInt* lda, BlasInt* ipiv, BlasInt* info) ABACUS_BLAS_LINK(dgetrf);
void ABACUS_BLAS(cgetrf)(const BlasInt* m, const BlasInt* n, std::complex<float>* a, const BlasInt* lda, BlasInt* ipiv, BlasInt* info) ABACUS_BLAS_LINK(cgetrf);
void ABACUS_BLAS(zgetrf)(const BlasInt* m, const BlasInt* n, std::complex<double>* a, const BlasInt* lda, BlasInt* ipiv, BlasInt* info) ABACUS_BLAS_LINK(zgetrf);

// Inverse using LU factorization
void ABACUS_BLAS(sgetri)(const BlasInt* n, float* A, const BlasInt* lda, const BlasInt* ipiv, float* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(sgetri);
void ABACUS_BLAS(dgetri)(const BlasInt* n, double* A, const BlasInt* lda, const BlasInt* ipiv, double* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(dgetri);
void ABACUS_BLAS(cgetri)(const BlasInt* n, std::complex<float>* A, const BlasInt* lda, const BlasInt* ipiv, std::complex<float>* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(cgetri);
void ABACUS_BLAS(zgetri)(const BlasInt* n, std::complex<double>* A, const BlasInt* lda, const BlasInt* ipiv, std::complex<double>* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(zgetri);

// Solve linear system using LU factorization
void ABACUS_BLAS(sgetrs)(const char* trans, const BlasInt* n, const BlasInt* nrhs,
             const float* A, const BlasInt* lda, const BlasInt* ipiv,
             float* B, const BlasInt* ldb, BlasInt* info) ABACUS_BLAS_LINK(sgetrs);
void ABACUS_BLAS(dgetrs)(const char* trans, const BlasInt* n, const BlasInt* nrhs,
             const double* A, const BlasInt* lda, const BlasInt* ipiv,
             double* B, const BlasInt* ldb, BlasInt* info) ABACUS_BLAS_LINK(dgetrs);
void ABACUS_BLAS(cgetrs)(const char* trans, const BlasInt* n, const BlasInt* nrhs,
             const std::complex<float>* A, const BlasInt* lda, const BlasInt* ipiv,
             std::complex<float>* B, const BlasInt* ldb, BlasInt* info) ABACUS_BLAS_LINK(cgetrs);
void ABACUS_BLAS(zgetrs)(const char* trans, const BlasInt* n, const BlasInt* nrhs,
             const std::complex<double>* A, const BlasInt* lda, const BlasInt* ipiv,
             std::complex<double>* B, const BlasInt* ldb, BlasInt* info) ABACUS_BLAS_LINK(zgetrs);

// QR factorization
// build R and Householder
void ABACUS_BLAS(sgeqrf)(const BlasInt* m, const BlasInt* n, float* A, const BlasInt* lda, float* tau, float *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(sgeqrf);
void ABACUS_BLAS(dgeqrf)(const BlasInt* m, const BlasInt* n, double* A, const BlasInt* lda, double* tau, double *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(dgeqrf);
void ABACUS_BLAS(cgeqrf)(const BlasInt* m, const BlasInt* n, std::complex<float>* A, const BlasInt* lda, std::complex<float>* tau, std::complex<float> *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(cgeqrf);
void ABACUS_BLAS(zgeqrf)(const BlasInt* m, const BlasInt* n, std::complex<double>* A, const BlasInt* lda, std::complex<double>* tau, std::complex<double> *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(zgeqrf);
// make explicit Q
void ABACUS_BLAS(sorgqr)(const BlasInt* m, const BlasInt* n, const BlasInt* k, float* A, const BlasInt* lda, const float* tau, float* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(sorgqr);
void ABACUS_BLAS(dorgqr)(const BlasInt* m, const BlasInt* n, const BlasInt* k, double* A, const BlasInt* lda, const double* tau, double* work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(dorgqr);
void ABACUS_BLAS(cungqr)(const BlasInt* m, const BlasInt* n, const BlasInt* k, std::complex<float>* A, const BlasInt* lda, const std::complex<float>* tau, std::complex<float> *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(cungqr);
void ABACUS_BLAS(zungqr)(const BlasInt* m, const BlasInt* n, const BlasInt* k, std::complex<double>* A, const BlasInt* lda, const std::complex<double>* tau, std::complex<double> *work, const BlasInt* lwork, BlasInt* info) ABACUS_BLAS_LINK(zungqr);

}

#if defined(MKL_ILP64)
#include "source_base/module_external/ilp64_lapack_connector.h"
#endif

// Class LapackConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	LapackConnector::functionname(parameter list).
namespace container {
namespace lapackConnector
{
static inline
BlasInt ilaenv( BlasInt ispec, const char *name,const char *opts,const BlasInt n1,const BlasInt n2,
            const BlasInt n3,const BlasInt n4)
{
    const BlasInt nb = ABACUS_BLAS(ilaenv)(&ispec, name, opts, &n1, &n2, &n3, &n4);
    return nb;
}
// wrap function of fortran lapack routine zhegvd. (pointer version)
static inline
void hegvd(const int itype, const char jobz, const char uplo, const int n,
            float* a, const int lda,
            float* b, const int ldb, float* w,
            float* work, int lwork, float* rwork, int lrwork,
            int* iwork, int liwork, int info)
{
    // call the fortran routine
    ssygvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork,
            iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void hegvd(const int itype, const char jobz, const char uplo, const int n,
            double* a, const int lda,
            double* b, const int ldb, double* w,
            double* work, int lwork, double* rwork, int lrwork,
            int* iwork, int liwork, int info)
{
    // call the fortran routine
    dsygvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork,
            iwork, &liwork, &info);
}
static inline
void hegvd(const int itype, const char jobz, const char uplo, const int n,
            std::complex<float>* a, const int lda,
            std::complex<float>* b, const int ldb, float* w,
            std::complex<float>* work, int lwork, float* rwork, int lrwork,
            int* iwork, int liwork, int info)
{
    // call the fortran routine
    chegvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork, rwork, &lrwork,
            iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void hegvd(const int itype, const char jobz, const char uplo, const int n,
            std::complex<double>* a, const int lda,
            std::complex<double>* b, const int ldb, double* w,
            std::complex<double>* work, int lwork, double* rwork, int lrwork,
            int* iwork, int liwork, int info)
{
    // call the fortran routine
    zhegvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork, rwork, &lrwork,
            iwork, &liwork, &info);
}

// Note
// rwork is only needed for complex version
// and we include rwork in the function parameter list
// for simplicity of function overloading
// and unification of function parameter list
static inline
void hegvx(const int itype, const char jobz, const char range, const char uplo, const int n,
            float* a, const int lda, float* b, const int ldb,
            const float vl, const float vu, const int il, const int iu, const float abstol,
            int m, float* w, float* z, const int ldz,
            float* work, const int lwork, float* rwork, int* iwork, int* ifail, int& info)
{
    ssygvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}

static inline
void hegvx(const int itype, const char jobz, const char range, const char uplo, const int n,
            double* a, const int lda, double* b, const int ldb,
            const double vl, const double vu, const int il, const int iu, const double abstol,
            int m, double* w, double* z, const int ldz,
            double* work, const int lwork, double* rwork, int* iwork, int* ifail, int& info)
{
    dsygvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}

static inline
void hegvx(const int itype, const char jobz, const char range, const char uplo, const int n,
            std::complex<float>* a, const int lda, std::complex<float>* b, const int ldb,
            const float vl, const float vu, const int il, const int iu, const float abstol,
            int m, float* w, std::complex<float>* z, const int ldz,
            std::complex<float>* work, const int lwork, float* rwork, int* iwork, int* ifail, int& info)
{
    chegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}

static inline
void hegvx(const int itype, const char jobz, const char range, const char uplo, const int n,
            std::complex<double>* a, const int lda, std::complex<double>* b, const int ldb,
            const double vl, const double vu, const int il, const int iu, const double abstol,
            int m, double* w, std::complex<double>* z, const int ldz,
            std::complex<double>* work, const int lwork, double* rwork, int* iwork, int* ifail, int& info)
{
    zhegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}


// Return the computed eigenpair count through m.
static inline
void hegvx(const int itype, const char jobz, const char range, const char uplo, const int n,
            std::complex<double>* a, const int lda, std::complex<double>* b, const int ldb,
            const double vl, const double vu, const int il, const int iu, const double abstol,
            int* m, double* w, std::complex<double>* z, const int ldz,
            std::complex<double>* work, const int lwork, double* rwork, int* iwork, int* ifail, int& info)
{
    zhegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}


// Column-major general eigenproblems; preserve the supplied workspace/query policy.
static inline
void geev(const char jobvl, const char jobvr, const int n, double* a, const int lda,
          double* wr, double* wi, double* vl, const int ldvl, double* vr,
          const int ldvr, double* work, const int lwork, int& info)
{
    dgeev_(&jobvl, &jobvr, &n, a, &lda, wr, wi, vl, &ldvl, vr, &ldvr, work, &lwork, &info);
}
static inline
void geev(const char jobvl, const char jobvr, const int n, std::complex<double>* a, const int lda,
          std::complex<double>* w, std::complex<double>* vl, const int ldvl,
          std::complex<double>* vr, const int ldvr, std::complex<double>* work,
          const int lwork, double* rwork, int& info)
{
    zgeev_(&jobvl, &jobvr, &n, a, &lda, w, vl, &ldvl, vr, &ldvr, work, &lwork, rwork, &info);
}

// Column-major symmetric/Hermitian eigenproblems; lwork=-1 queries the workspace.
static inline
void heev(const char jobz, const char uplo, const int n, double* a, const int lda,
          double* w, double* work, const int lwork, int& info)
{
    dsyev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, &info);
}
static inline
void heev(const char jobz, const char uplo, const int n, std::complex<float>* a, const int lda,
          float* w, std::complex<float>* work, const int lwork, float* rwork, int& info)
{
    cheev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &info);
}
static inline
void heev(const char jobz, const char uplo, const int n, std::complex<double>* a, const int lda,
          double* w, std::complex<double>* work, const int lwork, double* rwork, int& info)
{
    zheev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &info);
}

// Column-major generalized eigenproblems; preserve uplo, workspace queries, and info.
static inline
void hegv(const int itype, const char jobz, const char uplo, const int n,
          double* a, const int lda, double* b, const int ldb, double* w,
          double* work, const int lwork, int& info)
{
    dsygv_(&itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork, &info);
}
static inline
void hegv(const int itype, const char jobz, const char uplo, const int n,
          std::complex<double>* a, const int lda, std::complex<double>* b, const int ldb,
          double* w, std::complex<double>* work, const int lwork, double* rwork, int& info)
{
    zhegv_(&itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork, rwork, &info);
}

// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const int n,
             float* a, const int lda,
             const float vl, const float vu, const int il, const int iu, const float abstol,
             int m, float* w, float* z, const int ldz,
             float* work, const int lwork, float* rwork, int* iwork, int* ifail, int info)
{
    ssyevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork,  iwork, ifail, &info);
}
// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const int n,
            double* a, const int lda,
            const double vl, const double vu, const int il, const int iu, const double abstol,
            int m, double* w, double* z, const int ldz,
            double* work, const int lwork, double* rwork, int* iwork, int* ifail, int info)
{
    dsyevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}
static inline
void heevx(const char jobz, const char range, const char uplo, const int n,
             std::complex<float>* a, const int lda,
             const float vl, const float vu, const int il, const int iu, const float abstol,
             int m, float* w, std::complex<float>* z, const int ldz,
             std::complex<float>* work, const int lwork, float* rwork, int* iwork, int* ifail, int info)
{
    cheevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}
// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const int n,
             std::complex<double>* a, const int lda,
             const double vl, const double vu, const int il, const int iu, const double abstol,
             int m, double* w, std::complex<double>* z, const int ldz,
             std::complex<double>* work, const int lwork, double* rwork, int* iwork, int* ifail, int info)
{
    zheevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}

static inline
void heevd(const char jobz, const char uplo, const int n,
            float* a, const int lda, float* w,
            float* work, int lwork, float* rwork, int lrwork,
            int* iwork, int liwork, int& info)
{
    // call the fortran routine
    ssyevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork,
             iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void heevd(const char jobz, const char uplo, const int n,
            double* a, const int lda, double* w,
            double* work, int lwork, double* rwork, int lrwork,
            int* iwork, int liwork, int& info)
{
    // call the fortran routine
    dsyevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork,
             iwork, &liwork, &info);
}
static inline
void heevd(const char jobz, const char uplo, const int n,
            std::complex<float>* a, const int lda, float* w,
            std::complex<float>* work, int lwork, float* rwork, int lrwork,
            int* iwork, int liwork, int& info)
{
    // call the fortran routine
    cheevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork, rwork, &lrwork,
             iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void heevd(const char jobz, const char uplo, const int n,
            std::complex<double>* a, const int lda, double* w,
            std::complex<double>* work, int lwork, double* rwork, int lrwork,
            int* iwork, int liwork, int& info)
{
    // call the fortran routine
    zheevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork, rwork, &lrwork,
             iwork, &liwork, &info);
}

static inline
void potrf( const char &uplo, const int &n, float* A, const int &lda, int &info )
{
	spotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const int &n, double* A, const int &lda, int &info )
{
	dpotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const int &n, std::complex<float>* A, const int &lda, int &info )
{
	cpotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const int &n, std::complex<double>* A, const int &lda, int &info )
{
	zpotrf_( &uplo, &n, A, &lda, &info );
}

static inline
void trtri( const char &uplo, const char &diag, const int &n, float* A, const int &lda, int &info )
{
    strtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const int &n, double* A, const int &lda, int &info)
{
    dtrtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const int &n, std::complex<float>* A, const int &lda, int &info )
{
    ctrtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const int &n, std::complex<double>* A, const int &lda, int &info)
{
    ztrtri_( &uplo, &diag, &n, A, &lda, &info);
}

static inline
void getrf(const BlasInt m, const BlasInt n, float* A, const BlasInt lda, BlasInt* ipiv, BlasInt &info)
{
    ABACUS_BLAS(sgetrf)(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const BlasInt m, const BlasInt n, double* A, const BlasInt lda, BlasInt* ipiv, BlasInt &info)
{
    ABACUS_BLAS(dgetrf)(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const BlasInt m, const BlasInt n, std::complex<float>* A, const BlasInt lda, BlasInt* ipiv, BlasInt &info)
{
    ABACUS_BLAS(cgetrf)(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const BlasInt m, const BlasInt n, std::complex<double>* A, const BlasInt lda, BlasInt* ipiv, BlasInt &info)
{
    ABACUS_BLAS(zgetrf)(&m, &n, A, &lda, ipiv, &info);
}

static inline
void getri(const BlasInt n, float* A, const BlasInt lda, const BlasInt* ipiv, float* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(sgetri)(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const BlasInt n, double* A, const BlasInt lda, const BlasInt* ipiv, double* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(dgetri)(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const BlasInt n, std::complex<float>* A, const BlasInt lda, const BlasInt* ipiv, std::complex<float>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(cgetri)(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const BlasInt n, std::complex<double>* A, const BlasInt lda, const BlasInt* ipiv, std::complex<double>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(zgetri)(&n, A, &lda, ipiv, work, &lwork, &info);
}

static inline
void getrs(const char& trans, const BlasInt n, const BlasInt nrhs, float* A, const BlasInt lda, const BlasInt* ipiv, float* B, const BlasInt ldb, BlasInt& info)
{
    ABACUS_BLAS(sgetrs)(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const BlasInt n, const BlasInt nrhs, double* A, const BlasInt lda, const BlasInt* ipiv, double* B, const BlasInt ldb, BlasInt& info)
{
    ABACUS_BLAS(dgetrs)(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const BlasInt n, const BlasInt nrhs, std::complex<float>* A, const BlasInt lda, const BlasInt* ipiv, std::complex<float>* B, const BlasInt ldb, BlasInt& info)
{
    ABACUS_BLAS(cgetrs)(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const BlasInt n, const BlasInt nrhs, std::complex<double>* A, const BlasInt lda, const BlasInt* ipiv, std::complex<double>* B, const BlasInt ldb, BlasInt& info)
{
    ABACUS_BLAS(zgetrs)(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}

// LAPACK routines for QR decomposition
static inline
void geqrf(const BlasInt m, const BlasInt n, float* A, const BlasInt lda, float* tau, float* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(sgeqrf)(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const BlasInt m, const BlasInt n, double* A, const BlasInt lda, double* tau, double* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(dgeqrf)(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const BlasInt m, const BlasInt n, std::complex<float>* A, const BlasInt lda, std::complex<float>* tau, std::complex<float>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(cgeqrf)(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const BlasInt m, const BlasInt n, std::complex<double>* A, const BlasInt lda, std::complex<double>* tau, std::complex<double>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(zgeqrf)(&m, &n, A, &lda, tau, work, &lwork, &info);
}
// these routines generate the orthogonal matrix Q from the QR decomposition
static inline
void orgqr(const BlasInt m, const BlasInt n, const BlasInt k, float* A, const BlasInt lda, const float* tau, float* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(sorgqr)(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const BlasInt m, const BlasInt n, const BlasInt k, double* A, const BlasInt lda, const double* tau, double* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(dorgqr)(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const BlasInt m, const BlasInt n, const BlasInt k, std::complex<float>* A, const BlasInt lda, const std::complex<float>* tau, std::complex<float>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(cungqr)(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const BlasInt m, const BlasInt n, const BlasInt k, std::complex<double>* A, const BlasInt lda, const std::complex<double>* tau, std::complex<double>* work, const BlasInt lwork, BlasInt& info)
{
    ABACUS_BLAS(zungqr)(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}

} // namespace lapackConnector
} // namespace container

#endif  // BASE_THIRD_PARTY_LAPACK_H_
