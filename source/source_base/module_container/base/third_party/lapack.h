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

#include "source_base/module_external/math_int.h"
extern "C"
{
// ILAENV - environment inquiry
MathInt ilaenv_(const MathInt* ispec, const char* name, const char* opts,
            const MathInt* n1, const MathInt* n2, const MathInt* n3, const MathInt* n4);

// Symmetric/Hermitian eigenproblems (QR algorithm)
void dsyev_(const char* jobz, const char* uplo, const MathInt* n, double* a,
            const MathInt* lda, double* w, double* work, const MathInt* lwork, MathInt* info);
void cheev_(const char* jobz, const char* uplo, const MathInt* n, std::complex<float>* a,
            const MathInt* lda, float* w, std::complex<float>* work, const MathInt* lwork,
            float* rwork, MathInt* info);
void zheev_(const char* jobz, const char* uplo, const MathInt* n, std::complex<double>* a,
            const MathInt* lda, double* w, std::complex<double>* work, const MathInt* lwork,
            double* rwork, MathInt* info);

// Generalized symmetric/Hermitian eigenproblems (QR algorithm)
void dsygv_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
            double* a, const MathInt* lda, double* b, const MathInt* ldb, double* w,
            double* work, const MathInt* lwork, MathInt* info);
void zhegv_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
            std::complex<double>* a, const MathInt* lda, std::complex<double>* b,
            const MathInt* ldb, double* w, std::complex<double>* work,
            const MathInt* lwork, double* rwork, MathInt* info);

// General nonsymmetric eigenproblems
void dgeev_(const char* jobvl, const char* jobvr, const MathInt* n, double* a, const MathInt* lda,
            double* wr, double* wi, double* vl, const MathInt* ldvl, double* vr,
            const MathInt* ldvr, double* work, const MathInt* lwork, MathInt* info);
void zgeev_(const char* jobvl, const char* jobvr, const MathInt* n, std::complex<double>* a,
            const MathInt* lda, std::complex<double>* w, std::complex<double>* vl, const MathInt* ldvl,
            std::complex<double>* vr, const MathInt* ldvr, std::complex<double>* work,
            const MathInt* lwork, double* rwork, MathInt* info);

// Generalized symmetric-definite eigenproblems (divide-and-conquer)
void ssygvd_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
             float* a, const MathInt* lda,
             float* b, const MathInt* ldb,
             float* w,
             float* work, const MathInt* lwork,
             MathInt* iwork, const MathInt* liwork,
             MathInt* info);

void dsygvd_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
             double* a, const MathInt* lda,
             double* b, const MathInt* ldb,
             double* w,
             double* work, const MathInt* lwork,
             MathInt* iwork, const MathInt* liwork,
             MathInt* info);

void chegvd_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
             std::complex<float>* a, const MathInt* lda,
             std::complex<float>* b, const MathInt* ldb,
             float* w,
             std::complex<float>* work, const MathInt* lwork,
             float* rwork, const MathInt* lrwork,
             MathInt* iwork, const MathInt* liwork,
             MathInt* info);

void zhegvd_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
             std::complex<double>* a, const MathInt* lda,
             std::complex<double>* b, const MathInt* ldb,
             double* w,
             std::complex<double>* work, const MathInt* lwork,
             double* rwork, const MathInt* lrwork,
             MathInt* iwork, const MathInt* liwork,
             MathInt* info);

// Generalized symmetric-definite eigenproblems (selected eigenvalues/vectors)
void ssygvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
             const MathInt* n, float* A, const MathInt* lda, float* B, const MathInt* ldb,
             const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
             const float* abstol, MathInt* m, float* w, float* Z, const MathInt* ldz,
             float* work, const MathInt* lwork, MathInt* iwork, MathInt* ifail, MathInt* info);

void dsygvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
             const MathInt* n, double* A, const MathInt* lda, double* B, const MathInt* ldb,
             const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
             const double* abstol, MathInt* m, double* w, double* Z, const MathInt* ldz,
             double* work, const MathInt* lwork, MathInt* iwork, MathInt* ifail, MathInt* info);

void chegvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
             const MathInt* n, std::complex<float>* A, const MathInt* lda, std::complex<float>* B, const MathInt* ldb,
             const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
             const float* abstol, MathInt* m, float* w, std::complex<float>* Z, const MathInt* ldz,
             std::complex<float>* work, const MathInt* lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt* info);

void zhegvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
             const MathInt* n, std::complex<double>* A, const MathInt* lda, std::complex<double>* B, const MathInt* ldb,
             const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
             const double* abstol, MathInt* m, double* w, std::complex<double>* Z, const MathInt* ldz,
             std::complex<double>* work, const MathInt* lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt* info);

// Standard symmetric eigenproblems (selected)
void ssyevx_(const char* jobz, const char* range, const char* uplo, const MathInt* n,
             float* a, const MathInt* lda,
             const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
             const float* abstol, MathInt* m, float* w, float* z, const MathInt* ldz,
             float* work, const MathInt* lwork,  MathInt* iwork, MathInt* ifail, MathInt* info);

void dsyevx_(const char* jobz, const char* range, const char* uplo, const MathInt* n,
             double* a, const MathInt* lda,
             const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
             const double* abstol, MathInt* m, double* w, double* z, const MathInt* ldz,
             double* work, const MathInt* lwork, MathInt* iwork, MathInt* ifail, MathInt* info);

void cheevx_(const char* jobz, const char* range, const char* uplo, const MathInt* n,
             std::complex<float>* a, const MathInt* lda,
             const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
             const float* abstol, MathInt* m, float* w, std::complex<float>* z, const MathInt* ldz,
             std::complex<float>* work, const MathInt* lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt* info);

void zheevx_(const char* jobz, const char* range, const char* uplo, const MathInt* n,
             std::complex<double>* a, const MathInt* lda,
             const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
             const double* abstol, MathInt* m, double* w, std::complex<double>* z, const MathInt* ldz,
             std::complex<double>* work, const MathInt* lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt* info);

// Standard symmetric eigenproblems (divide-and-conquer)
void ssyevd_(const char* jobz, const char* uplo, const MathInt* n,
             float* a, const MathInt* lda, float* w,
             float* work, const MathInt* lwork,
             MathInt* iwork, const MathInt* liwork, MathInt* info);

void dsyevd_(const char* jobz, const char* uplo, const MathInt* n,
             double* a, const MathInt* lda, double* w,
             double* work, const MathInt* lwork,
             MathInt* iwork, const MathInt* liwork, MathInt* info);

void cheevd_(const char* jobz, const char* uplo, const MathInt* n,
             std::complex<float>* a, const MathInt* lda, float* w,
             std::complex<float>* work, const MathInt* lwork, float* rwork, const MathInt* lrwork,
             MathInt* iwork, const MathInt* liwork, MathInt* info);

void zheevd_(const char* jobz, const char* uplo, const MathInt* n,
             std::complex<double>* a, const MathInt* lda, double* w,
             std::complex<double>* work, const MathInt* lwork, double* rwork, const MathInt* lrwork,
             MathInt* iwork, const MathInt* liwork, MathInt* info);

// Cholesky factorization
void spotrf_(const char* uplo, const MathInt* n, float* A, const MathInt* lda, MathInt* info);
void dpotrf_(const char* uplo, const MathInt* n, double* A, const MathInt* lda, MathInt* info);
void cpotrf_(const char* uplo, const MathInt* n, std::complex<float>* A, const MathInt* lda, MathInt* info);
void zpotrf_(const char* uplo, const MathInt* n, std::complex<double>* A, const MathInt* lda, MathInt* info);

// Inverse using Cholesky factorization
void spotri_(const char* uplo, const MathInt* n, float* A, const MathInt* lda, MathInt* info);
void dpotri_(const char* uplo, const MathInt* n, double* A, const MathInt* lda, MathInt* info);
void cpotri_(const char* uplo, const MathInt* n, std::complex<float>* A, const MathInt* lda, MathInt* info);
void zpotri_(const char* uplo, const MathInt* n, std::complex<double>* A, const MathInt* lda, MathInt* info);

// Inverse of triangular matrix
void strtri_(const char* uplo, const char* diag, const MathInt* n, float* a, const MathInt* lda, MathInt* info);
void dtrtri_(const char* uplo, const char* diag, const MathInt* n, double* a, const MathInt* lda, MathInt* info);
void ctrtri_(const char* uplo, const char* diag, const MathInt* n, std::complex<float>* a, const MathInt* lda, MathInt* info);
void ztrtri_(const char* uplo, const char* diag, const MathInt* n, std::complex<double>* a, const MathInt* lda, MathInt* info);

// LU factorization
void sgetrf_(const MathInt* m, const MathInt* n, float* a, const MathInt* lda, MathInt* ipiv, MathInt* info);
void dgetrf_(const MathInt* m, const MathInt* n, double* a, const MathInt* lda, MathInt* ipiv, MathInt* info);
void cgetrf_(const MathInt* m, const MathInt* n, std::complex<float>* a, const MathInt* lda, MathInt* ipiv, MathInt* info);
void zgetrf_(const MathInt* m, const MathInt* n, std::complex<double>* a, const MathInt* lda, MathInt* ipiv, MathInt* info);

// Inverse using LU factorization
void sgetri_(const MathInt* n, float* A, const MathInt* lda, const MathInt* ipiv, float* work, const MathInt* lwork, MathInt* info);
void dgetri_(const MathInt* n, double* A, const MathInt* lda, const MathInt* ipiv, double* work, const MathInt* lwork, MathInt* info);
void cgetri_(const MathInt* n, std::complex<float>* A, const MathInt* lda, const MathInt* ipiv, std::complex<float>* work, const MathInt* lwork, MathInt* info);
void zgetri_(const MathInt* n, std::complex<double>* A, const MathInt* lda, const MathInt* ipiv, std::complex<double>* work, const MathInt* lwork, MathInt* info);

// Solve linear system using LU factorization
void sgetrs_(const char* trans, const MathInt* n, const MathInt* nrhs,
             const float* A, const MathInt* lda, const MathInt* ipiv,
             float* B, const MathInt* ldb, MathInt* info);
void dgetrs_(const char* trans, const MathInt* n, const MathInt* nrhs,
             const double* A, const MathInt* lda, const MathInt* ipiv,
             double* B, const MathInt* ldb, MathInt* info);
void cgetrs_(const char* trans, const MathInt* n, const MathInt* nrhs,
             const std::complex<float>* A, const MathInt* lda, const MathInt* ipiv,
             std::complex<float>* B, const MathInt* ldb, MathInt* info);
void zgetrs_(const char* trans, const MathInt* n, const MathInt* nrhs,
             const std::complex<double>* A, const MathInt* lda, const MathInt* ipiv,
             std::complex<double>* B, const MathInt* ldb, MathInt* info);

// QR factorization
// build R and Householder
void sgeqrf_(const MathInt* m, const MathInt* n, float* A, const MathInt* lda, float* tau, float *work, const MathInt* lwork, MathInt* info);
void dgeqrf_(const MathInt* m, const MathInt* n, double* A, const MathInt* lda, double* tau, double *work, const MathInt* lwork, MathInt* info);
void cgeqrf_(const MathInt* m, const MathInt* n, std::complex<float>* A, const MathInt* lda, std::complex<float>* tau, std::complex<float> *work, const MathInt* lwork, MathInt* info);
void zgeqrf_(const MathInt* m, const MathInt* n, std::complex<double>* A, const MathInt* lda, std::complex<double>* tau, std::complex<double> *work, const MathInt* lwork, MathInt* info);
// make explicit Q
void sorgqr_(const MathInt* m, const MathInt* n, const MathInt* k, float* A, const MathInt* lda, const float* tau, float* work, const MathInt* lwork, MathInt* info);
void dorgqr_(const MathInt* m, const MathInt* n, const MathInt* k, double* A, const MathInt* lda, const double* tau, double* work, const MathInt* lwork, MathInt* info);
void cungqr_(const MathInt* m, const MathInt* n, const MathInt* k, std::complex<float>* A, const MathInt* lda, const std::complex<float>* tau, std::complex<float> *work, const MathInt* lwork, MathInt* info);
void zungqr_(const MathInt* m, const MathInt* n, const MathInt* k, std::complex<double>* A, const MathInt* lda, const std::complex<double>* tau, std::complex<double> *work, const MathInt* lwork, MathInt* info);

}

// Class LapackConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	LapackConnector::functionname(parameter list).
namespace container {
namespace lapackConnector
{
static inline
MathInt ilaenv( MathInt ispec, const char *name,const char *opts,const MathInt n1,const MathInt n2,
            const MathInt n3,const MathInt n4)
{
    const MathInt nb = ilaenv_(&ispec, name, opts, &n1, &n2, &n3, &n4);
    return nb;
}
// wrap function of fortran lapack routine zhegvd. (pointer version)
static inline
void hegvd(const MathInt itype, const char jobz, const char uplo, const MathInt n,
            float* a, const MathInt lda,
            float* b, const MathInt ldb, float* w,
            float* work, MathInt lwork, float* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    ssygvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork,
            iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void hegvd(const MathInt itype, const char jobz, const char uplo, const MathInt n,
            double* a, const MathInt lda,
            double* b, const MathInt ldb, double* w,
            double* work, MathInt lwork, double* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    dsygvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork,
            iwork, &liwork, &info);
}
static inline
void hegvd(const MathInt itype, const char jobz, const char uplo, const MathInt n,
            std::complex<float>* a, const MathInt lda,
            std::complex<float>* b, const MathInt ldb, float* w,
            std::complex<float>* work, MathInt lwork, float* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    chegvd_(&itype, &jobz, &uplo, &n,
            a, &lda, b, &ldb, w,
            work, &lwork, rwork, &lrwork,
            iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void hegvd(const MathInt itype, const char jobz, const char uplo, const MathInt n,
            std::complex<double>* a, const MathInt lda,
            std::complex<double>* b, const MathInt ldb, double* w,
            std::complex<double>* work, MathInt lwork, double* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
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
void hegvx(const MathInt itype, const char jobz, const char range, const char uplo, const MathInt n,
            float* a, const MathInt lda, float* b, const MathInt ldb,
            const float vl, const float vu, const MathInt il, const MathInt iu, const float abstol,
            MathInt m, float* w, float* z, const MathInt ldz,
            float* work, const MathInt lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    ssygvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}

static inline
void hegvx(const MathInt itype, const char jobz, const char range, const char uplo, const MathInt n,
            double* a, const MathInt lda, double* b, const MathInt ldb,
            const double vl, const double vu, const MathInt il, const MathInt iu, const double abstol,
            MathInt m, double* w, double* z, const MathInt ldz,
            double* work, const MathInt lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    dsygvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}

static inline
void hegvx(const MathInt itype, const char jobz, const char range, const char uplo, const MathInt n,
            std::complex<float>* a, const MathInt lda, std::complex<float>* b, const MathInt ldb,
            const float vl, const float vu, const MathInt il, const MathInt iu, const float abstol,
            MathInt m, float* w, std::complex<float>* z, const MathInt ldz,
            std::complex<float>* work, const MathInt lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    chegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}

static inline
void hegvx(const MathInt itype, const char jobz, const char range, const char uplo, const MathInt n,
            std::complex<double>* a, const MathInt lda, std::complex<double>* b, const MathInt ldb,
            const double vl, const double vu, const MathInt il, const MathInt iu, const double abstol,
            MathInt m, double* w, std::complex<double>* z, const MathInt ldz,
            std::complex<double>* work, const MathInt lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    zhegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}


// Return the computed eigenpair count through m.
static inline
void hegvx(const MathInt itype, const char jobz, const char range, const char uplo, const MathInt n,
            std::complex<double>* a, const MathInt lda, std::complex<double>* b, const MathInt ldb,
            const double vl, const double vu, const MathInt il, const MathInt iu, const double abstol,
            MathInt* m, double* w, std::complex<double>* z, const MathInt ldz,
            std::complex<double>* work, const MathInt lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    zhegvx_(&itype, &jobz, &range, &uplo, &n,
            a, &lda, b, &ldb,
            &vl, &vu, &il, &iu,
            &abstol, m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}


// Column-major general eigenproblems; preserve the supplied workspace/query policy.
static inline
void geev(const char jobvl, const char jobvr, const MathInt n, double* a, const MathInt lda,
          double* wr, double* wi, double* vl, const MathInt ldvl, double* vr,
          const MathInt ldvr, double* work, const MathInt lwork, MathInt& info)
{
    dgeev_(&jobvl, &jobvr, &n, a, &lda, wr, wi, vl, &ldvl, vr, &ldvr, work, &lwork, &info);
}
static inline
void geev(const char jobvl, const char jobvr, const MathInt n, std::complex<double>* a, const MathInt lda,
          std::complex<double>* w, std::complex<double>* vl, const MathInt ldvl,
          std::complex<double>* vr, const MathInt ldvr, std::complex<double>* work,
          const MathInt lwork, double* rwork, MathInt& info)
{
    zgeev_(&jobvl, &jobvr, &n, a, &lda, w, vl, &ldvl, vr, &ldvr, work, &lwork, rwork, &info);
}

// Column-major symmetric/Hermitian eigenproblems; lwork=-1 queries the workspace.
static inline
void heev(const char jobz, const char uplo, const MathInt n, double* a, const MathInt lda,
          double* w, double* work, const MathInt lwork, MathInt& info)
{
    dsyev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, &info);
}
static inline
void heev(const char jobz, const char uplo, const MathInt n, std::complex<float>* a, const MathInt lda,
          float* w, std::complex<float>* work, const MathInt lwork, float* rwork, MathInt& info)
{
    cheev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &info);
}
static inline
void heev(const char jobz, const char uplo, const MathInt n, std::complex<double>* a, const MathInt lda,
          double* w, std::complex<double>* work, const MathInt lwork, double* rwork, MathInt& info)
{
    zheev_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &info);
}

// Column-major generalized eigenproblems; preserve uplo, workspace queries, and info.
static inline
void hegv(const MathInt itype, const char jobz, const char uplo, const MathInt n,
          double* a, const MathInt lda, double* b, const MathInt ldb, double* w,
          double* work, const MathInt lwork, MathInt& info)
{
    dsygv_(&itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork, &info);
}
static inline
void hegv(const MathInt itype, const char jobz, const char uplo, const MathInt n,
          std::complex<double>* a, const MathInt lda, std::complex<double>* b, const MathInt ldb,
          double* w, std::complex<double>* work, const MathInt lwork, double* rwork, MathInt& info)
{
    zhegv_(&itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork, rwork, &info);
}

// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const MathInt n,
             float* a, const MathInt lda,
             const float vl, const float vu, const MathInt il, const MathInt iu, const float abstol,
             MathInt m, float* w, float* z, const MathInt ldz,
             float* work, const MathInt lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    ssyevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork,  iwork, ifail, &info);
}
// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const MathInt n,
            double* a, const MathInt lda,
            const double vl, const double vu, const MathInt il, const MathInt iu, const double abstol,
            MathInt m, double* w, double* z, const MathInt ldz,
            double* work, const MathInt lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    dsyevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, iwork, ifail, &info);
}
static inline
void heevx(const char jobz, const char range, const char uplo, const MathInt n,
             std::complex<float>* a, const MathInt lda,
             const float vl, const float vu, const MathInt il, const MathInt iu, const float abstol,
             MathInt m, float* w, std::complex<float>* z, const MathInt ldz,
             std::complex<float>* work, const MathInt lwork, float* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    cheevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}
// wrap function of fortran lapack routine zheevx.
static inline
void heevx(const char jobz, const char range, const char uplo, const MathInt n,
             std::complex<double>* a, const MathInt lda,
             const double vl, const double vu, const MathInt il, const MathInt iu, const double abstol,
             MathInt m, double* w, std::complex<double>* z, const MathInt ldz,
             std::complex<double>* work, const MathInt lwork, double* rwork, MathInt* iwork, MathInt* ifail, MathInt& info)
{
    zheevx_(&jobz, &range, &uplo, &n,
            a, &lda, &vl, &vu, &il, &iu,
            &abstol, &m, w, z, &ldz,
            work, &lwork, rwork, iwork, ifail, &info);
}

static inline
void heevd(const char jobz, const char uplo, const MathInt n,
            float* a, const MathInt lda, float* w,
            float* work, MathInt lwork, float* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    ssyevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork,
             iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void heevd(const char jobz, const char uplo, const MathInt n,
            double* a, const MathInt lda, double* w,
            double* work, MathInt lwork, double* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    dsyevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork,
             iwork, &liwork, &info);
}
static inline
void heevd(const char jobz, const char uplo, const MathInt n,
            std::complex<float>* a, const MathInt lda, float* w,
            std::complex<float>* work, MathInt lwork, float* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    cheevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork, rwork, &lrwork,
             iwork, &liwork, &info);
}
// wrap function of fortran lapack routine zhegvd.
static inline
void heevd(const char jobz, const char uplo, const MathInt n,
            std::complex<double>* a, const MathInt lda, double* w,
            std::complex<double>* work, MathInt lwork, double* rwork, MathInt lrwork,
            MathInt* iwork, MathInt liwork, MathInt& info)
{
    // call the fortran routine
    zheevd_( &jobz, &uplo, &n,
             a, &lda, w,
             work, &lwork, rwork, &lrwork,
             iwork, &liwork, &info);
}

static inline
void potrf( const char &uplo, const MathInt &n, float* A, const MathInt &lda, MathInt &info )
{
	spotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const MathInt &n, double* A, const MathInt &lda, MathInt &info )
{
	dpotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const MathInt &n, std::complex<float>* A, const MathInt &lda, MathInt &info )
{
	cpotrf_(&uplo, &n, A, &lda, &info );
}
static inline
void potrf( const char &uplo, const MathInt &n, std::complex<double>* A, const MathInt &lda, MathInt &info )
{
	zpotrf_( &uplo, &n, A, &lda, &info );
}

static inline
void trtri( const char &uplo, const char &diag, const MathInt &n, float* A, const MathInt &lda, MathInt &info )
{
    strtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const MathInt &n, double* A, const MathInt &lda, MathInt &info)
{
    dtrtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const MathInt &n, std::complex<float>* A, const MathInt &lda, MathInt &info )
{
    ctrtri_( &uplo, &diag, &n, A, &lda, &info);
}
static inline
void trtri( const char &uplo, const char &diag, const MathInt &n, std::complex<double>* A, const MathInt &lda, MathInt &info)
{
    ztrtri_( &uplo, &diag, &n, A, &lda, &info);
}

static inline
void getrf(const MathInt m, const MathInt n, float* A, const MathInt lda, MathInt* ipiv, MathInt &info)
{
    sgetrf_(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const MathInt m, const MathInt n, double* A, const MathInt lda, MathInt* ipiv, MathInt &info)
{
    dgetrf_(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const MathInt m, const MathInt n, std::complex<float>* A, const MathInt lda, MathInt* ipiv, MathInt &info)
{
    cgetrf_(&m, &n, A, &lda, ipiv, &info);
}
static inline
void getrf(const MathInt m, const MathInt n, std::complex<double>* A, const MathInt lda, MathInt* ipiv, MathInt &info)
{
    zgetrf_(&m, &n, A, &lda, ipiv, &info);
}

static inline
void getri(const MathInt n, float* A, const MathInt lda, const MathInt* ipiv, float* work, const MathInt lwork, MathInt& info)
{
    sgetri_(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const MathInt n, double* A, const MathInt lda, const MathInt* ipiv, double* work, const MathInt lwork, MathInt& info)
{
    dgetri_(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const MathInt n, std::complex<float>* A, const MathInt lda, const MathInt* ipiv, std::complex<float>* work, const MathInt lwork, MathInt& info)
{
    cgetri_(&n, A, &lda, ipiv, work, &lwork, &info);
}
static inline
void getri(const MathInt n, std::complex<double>* A, const MathInt lda, const MathInt* ipiv, std::complex<double>* work, const MathInt lwork, MathInt& info)
{
    zgetri_(&n, A, &lda, ipiv, work, &lwork, &info);
}

static inline
void getrs(const char& trans, const MathInt n, const MathInt nrhs, float* A, const MathInt lda, const MathInt* ipiv, float* B, const MathInt ldb, MathInt& info)
{
    sgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const MathInt n, const MathInt nrhs, double* A, const MathInt lda, const MathInt* ipiv, double* B, const MathInt ldb, MathInt& info)
{
    dgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const MathInt n, const MathInt nrhs, std::complex<float>* A, const MathInt lda, const MathInt* ipiv, std::complex<float>* B, const MathInt ldb, MathInt& info)
{
    cgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}
static inline
void getrs(const char& trans, const MathInt n, const MathInt nrhs, std::complex<double>* A, const MathInt lda, const MathInt* ipiv, std::complex<double>* B, const MathInt ldb, MathInt& info)
{
    zgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
}

// LAPACK routines for QR decomposition
static inline
void geqrf(const MathInt m, const MathInt n, float* A, const MathInt lda, float* tau, float* work, const MathInt lwork, MathInt& info)
{
    sgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const MathInt m, const MathInt n, double* A, const MathInt lda, double* tau, double* work, const MathInt lwork, MathInt& info)
{
    dgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const MathInt m, const MathInt n, std::complex<float>* A, const MathInt lda, std::complex<float>* tau, std::complex<float>* work, const MathInt lwork, MathInt& info)
{
    cgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
}
static inline
void geqrf(const MathInt m, const MathInt n, std::complex<double>* A, const MathInt lda, std::complex<double>* tau, std::complex<double>* work, const MathInt lwork, MathInt& info)
{
    zgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
}
// these routines generate the orthogonal matrix Q from the QR decomposition
static inline
void orgqr(const MathInt m, const MathInt n, const MathInt k, float* A, const MathInt lda, const float* tau, float* work, const MathInt lwork, MathInt& info)
{
    sorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const MathInt m, const MathInt n, const MathInt k, double* A, const MathInt lda, const double* tau, double* work, const MathInt lwork, MathInt& info)
{
    dorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const MathInt m, const MathInt n, const MathInt k, std::complex<float>* A, const MathInt lda, const std::complex<float>* tau, std::complex<float>* work, const MathInt lwork, MathInt& info)
{
    cungqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}
static inline
void orgqr(const MathInt m, const MathInt n, const MathInt k, std::complex<double>* A, const MathInt lda, const std::complex<double>* tau, std::complex<double>* work, const MathInt lwork, MathInt& info)
{
    zungqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
}

} // namespace lapackConnector
} // namespace container

#endif  // BASE_THIRD_PARTY_LAPACK_H_
