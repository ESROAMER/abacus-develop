/**
 * @file lapack_connector.h
 * 
 * @brief This is a wrapper of some LAPACK routines.
 * \b Row-Major version.
 * 
 * @warning MAY BE DEPRECATED IN THE FUTURE.
 * @warning For Column-major version, please refer to \c source/source_base/module_container/base/third_party/lapack.h.
 * 
 * @note 
 * !!! Note that 
 * This wrapper is a <b>C++ style</b> wrapper of LAPACK routines,
 * i.e., assuming that the input matrices are in \b row-major order.
 * The data layout in C++ is row-major, C style,
 * while the original LAPACK is column-major, fortran style.
 * (ModuleBase::ComplexMatrix is in row-major order)
 * The wrapper will do the data transformation between
 * row-major and column-major order automatically.
 * 
 */

#ifndef LAPACK_CONNECTOR_HPP
#define LAPACK_CONNECTOR_HPP

#include "source_base/module_container/base/third_party/lapack.h"
#include <new>
#include <stdexcept>
#include <iostream>
#include <cassert>
#include "../matrix.h"
#include "../complexmatrix.h"
#include "../global_function.h"

#include <limits>
// =========================================================
// Tolerances for LAPACK/ScaLAPACK eigenvalue routines
// =========================================================
// Huawei KML strictly validates input parameters.
// It rejects abstol=0 and orfac=-1, which are standard
// defaults in open-source LAPACK to trigger internal logic.
// We must explicitly pass the mathematically equivalent defaults.
#ifdef __KML
    constexpr double LAPACK_ABSTOL = 2*std::numeric_limits<double>::min();          // 2*PDLAMCH('S')
    constexpr double LAPACK_ORFAC  = 2.0e-12;                                       // Default value
#else
    constexpr double LAPACK_ABSTOL = 0.0;
    constexpr double LAPACK_ORFAC  = -1.0;
#endif
// =========================================================

//Naming convention of lapack subroutines : ammxxx, where
//"a" specifies the data type:
// - s stands for float
// - d stands for double
// - c stands for complex float
// - z stands for complex double
//"mm" specifies the type of matrix, for example:
//  - he stands for hermitian
//  - sy stands for symmetric
//"xxx" specifies the type of problem, for example:
//  - gv stands for generalized eigenvalue

// The following declarations cover only a subset of LAPACK routines.
// If you need a LAPACK function that is not included here, feel free to add its declaration as needed.
extern "C"
{

// === Selected eigenvalues/vectors: generalized Hermitian ===

#ifdef __DSP
void cpack_zhegvx_driver(const int* itype, const char* jobz, const char* range, const char* uplo,
             const int* n,
             std::complex<double>* a, const int* lda,
             std::complex<double>* b, const int* ldb,
             const double* vl, const double* vu,
             const int* il, const int* iu,
             const double* abstol,
             int* m, double* w, std::complex<double>* z, const int* ldz,
             std::complex<double>* work, const int* lwork,
             double* rwork, int* iwork, int* ifail,
             int* info);
#endif

// === Generalized Hermitian: all eigenvalues (simple driver) ===

void chegv_(const MathInt* itype, const char* jobz, const char* uplo, const MathInt* n,
            std::complex<float>* a, const MathInt* lda,
            std::complex<float>* b, const MathInt* ldb,
            float* w,
            std::complex<float>* work, const MathInt* lwork,
            float* rwork,
            MathInt* info);

// === Standard Hermitian eigenproblem ===

    void ssyev_(const char* jobz,
                const char* uplo,
                const MathInt* n,
                float* a,
                const MathInt* lda,
                float* w,
                float* work,
                const MathInt* lwork,
                MathInt* info);

// === Symmetric indefinite inversion (Bunch-Kaufman) ===

void dsytrf_(const char* uplo, const MathInt* n, double* a, const MathInt* lda,
             MathInt* ipiv, double* work, const MathInt* lwork, MathInt* info);

void dsytri_(const char* uplo, const MathInt* n, double* a, const MathInt* lda,
             const MathInt* ipiv, double* work, MathInt* info);

// === Tridiagonal eigen solvers ===

void dsterf_(const MathInt* n, double* d, double* e, MathInt* info);

void dstein_(const MathInt* n, const double* d, const double* e,
             const MathInt* m, const double* w,
             const MathInt* iblock, const MathInt* isplit,
             double* z, const MathInt* ldz,
             double* work, MathInt* iwork, MathInt* ifail,
             MathInt* info);

void zstein_(const MathInt* n, const double* d, const double* e,
             const MathInt* m, const double* w,
             const MathInt* iblock, const MathInt* isplit,
             std::complex<double>* z, const MathInt* ldz,
             double* work, MathInt* iwork, MathInt* ifail,
             MathInt* info);

// === Unblocked Cholesky (level 2 BLAS) ===

void dpotf2_(const char* uplo, const MathInt* n, double* a, const MathInt* lda, MathInt* info);
void zpotf2_(const char* uplo, const MathInt* n, std::complex<double>* a, const MathInt* lda, MathInt* info);

// === Tridiagonal solver ===

void dgtsv_(const MathInt* n, const MathInt* nrhs,
            double* dl, double* d, double* du,
            double* b, const MathInt* ldb,
            MathInt* info);

// === Symmetric indefinite linear solver ===

void dsysv_(const char* uplo, const MathInt* n, const MathInt* nrhs,
            double* a, const MathInt* lda,
            MathInt* ipiv,
            double* b, const MathInt* ldb,
            double* work, const MathInt* lwork,
            MathInt* info);

// === calculate matrix norm ===
double dlange_(const char* norm, const MathInt* m, const MathInt* n, const double* A, const MathInt* lda, double* work);
double zlange_(const char* norm, const MathInt* m, const MathInt* n, const std::complex<double>* A, const MathInt* lda, double* work);
}  // extern "C"

#ifdef GATHER_INFO
#undef zhegvx_
#define zhegvx_ zhegvx_i
extern "C" void zhegvx_i(const MathInt* itype,
              const char* jobz,
              const char* range,
              const char* uplo,
              const MathInt* n,
              std::complex<double>* a,
              const MathInt* lda,
              std::complex<double>* b,
              const MathInt* ldb,
              const double* vl,
              const double* vu,
              const MathInt* il,
              const MathInt* iu,
              const double* abstol,
              MathInt* m,
              double* w,
              std::complex<double>* z,
              const MathInt* ldz,
              std::complex<double>* work,
              const MathInt* lwork,
              double* rwork,
              MathInt* iwork,
              MathInt* ifail,
              MathInt* info);
#endif // GATHER_INFO

// Class LapackConnector provide the connector to fortran lapack routine.
// The entire function in this class are static and inline function.
// Usage example:	LapackConnector::functionname(parameter list).
namespace LapackConnector
{
    // Transpose the std::complex matrix to the fortran-form real-std::complex array.
    static inline
    std::complex<double>* transpose(const ModuleBase::ComplexMatrix& a, const MathInt n, const MathInt lda)
    {
        std::complex<double>* aux = new std::complex<double>[lda*n];
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                aux[i*lda+j] = a(j,i);		// aux[i*lda+j] means aux[i][j] in semantic, not in syntax!
            }
        }
        return aux;
    }

    static inline
    std::complex<float>* transpose(const std::complex<float>* a, const MathInt n, const MathInt lda, const MathInt nbase_x)
    {
        std::complex<float>* aux = new std::complex<float>[lda*n];
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                aux[j * n + i] = a[i * nbase_x + j];
            }
        }
        return aux;
    }

    static inline
    std::complex<double>* transpose(const std::complex<double>* a, const MathInt n, const MathInt lda, const MathInt nbase_x)
    {
        std::complex<double>* aux = new std::complex<double>[lda*n];
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                aux[j * n + i] = a[i * nbase_x + j];
            }
        }
        return aux;
    }

    // Transpose the fortran-form real-std::complex array to the std::complex matrix.
    static inline
    void transpose(const std::complex<double>* aux, ModuleBase::ComplexMatrix& a, const MathInt n, const MathInt lda)
    {
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                a(j, i) = aux[i*lda+j];		// aux[i*lda+j] means aux[i][j] in semantic, not in syntax!
            }
        }
    }

    // Transpose the fortran-form real-std::complex array to the std::complex matrix.
    static inline
    void transpose(const std::complex<float>* aux, std::complex<float>* a, const MathInt n, const MathInt lda, const MathInt nbase_x)
    {
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                a[j * nbase_x + i] = aux[i * lda + j];		// aux[i*lda+j] means aux[i][j] in semantic, not in syntax!
            }
        }
    }

    // Transpose the fortran-form real-std::complex array to the std::complex matrix.
    static inline
    void transpose(const std::complex<double>* aux, std::complex<double>* a, const MathInt n, const MathInt lda, const MathInt nbase_x)
    {
        for (MathInt i = 0; i < n; ++i)
        {
            for (MathInt j = 0; j < lda; ++j)
            {
                a[j * nbase_x + i] = aux[i * lda + j];		// aux[i*lda+j] means aux[i][j] in semantic, not in syntax!
            }
        }
    }

    // Peize Lin add 2015-12-27
    static inline
    char change_uplo(const char &uplo)
    {
        switch(uplo)
        {
            case 'U': return 'L';
            case 'L': return 'U';
            default: throw std::invalid_argument("uplo must be 'U' or 'L'");
        }
    }

    // Peize Lin add 2019-04-14
    static inline
    char change_trans_NC(const char &trans)
    {
        switch(trans)
        {
            case 'N': return 'C';
            case 'C': return 'N';
            default: throw std::invalid_argument("trans must be 'N' or 'C'");
        }
    }

    // wrap function of fortran lapack routine zheev.
    static inline
    void zheev( const char jobz,
                const char uplo,
                const MathInt n,
                ModuleBase::ComplexMatrix& a,
                const MathInt lda,
                double* w,
                std::complex< double >* work,
                const MathInt lwork,
                double* rwork,
                MathInt *info	)
    {	// Transpose the std::complex matrix to the fortran-form real-std::complex array.
        std::complex<double> *aux = LapackConnector::transpose(a, n, lda);
        // call the fortran routine
        zheev_(&jobz, &uplo, &n, aux, &lda, w, work, &lwork, rwork, info);
        // Transpose the fortran-form real-std::complex array to the std::complex matrix.
        LapackConnector::transpose(aux, a, n, lda);
        // free the memory.
        delete[] aux;
    }

    static inline
    void zgetrf(MathInt m, MathInt n, ModuleBase::ComplexMatrix &a, const MathInt lda, MathInt *ipiv, MathInt *info)
    {
        std::complex<double> *aux = LapackConnector::transpose(a, n, lda);
        zgetrf_( &m, &n, aux, &lda, ipiv, info);
        LapackConnector::transpose(aux, a, n, lda);
        delete[] aux;
                return;
    }
    static inline
    void zgetri(MathInt n, ModuleBase::ComplexMatrix &a,  MathInt lda, MathInt *ipiv, std::complex<double> * work, MathInt lwork, MathInt *info)
    {
        std::complex<double> *aux = LapackConnector::transpose(a, n, lda);
        zgetri_( &n, aux, &lda, ipiv, work, &lwork, info);
        LapackConnector::transpose(aux, a, n, lda);
        delete[] aux;
        return;
    }

    // Peize Lin add 2016-07-09
    static inline
    void potrf( const char &uplo, const MathInt &n, float*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        spotrf_( &uplo_changed, &n, A, &lda, &info );
    }	
    static inline
    void potrf( const char &uplo, const MathInt &n, double*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        dpotrf_( &uplo_changed, &n, A, &lda, &info );
    }	
    static inline
    void potrf( const char &uplo, const MathInt &n, std::complex<float>*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        cpotrf_( &uplo_changed, &n, A, &lda, &info );
    }	
    static inline
    void potrf( const char &uplo, const MathInt &n, std::complex<double>*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        zpotrf_( &uplo_changed, &n, A, &lda, &info );
    }	

    
    // Peize Lin add 2016-07-09
    static inline
    void potri( const char &uplo, const MathInt &n, float*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        spotri_( &uplo_changed, &n, A, &lda, &info);		
    }	
    static inline
    void potri( const char &uplo, const MathInt &n, double*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        dpotri_( &uplo_changed, &n, A, &lda, &info);		
    }
    static inline
    void potri( const char &uplo, const MathInt &n, std::complex<float>*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        cpotri_( &uplo_changed, &n, A, &lda, &info);		
    }
    static inline
    void potri( const char &uplo, const MathInt &n, std::complex<double>*const A, const MathInt &lda, MathInt &info )
    {
        const char uplo_changed = change_uplo(uplo);
        zpotri_( &uplo_changed, &n, A, &lda, &info);		
    }

    // Peize Lin add 2016-07-09
    static inline
    void potrf( const char &uplo, const MathInt &n, ModuleBase::matrix &A, const MathInt &lda, MathInt &info )
    {
        potrf( uplo, n, A.c, lda, info );
    }	
    static inline
    void potrf( const char &uplo, const MathInt &n, ModuleBase::ComplexMatrix &A, const MathInt &lda, MathInt &info )
    {
        potrf( uplo, n, A.c, lda, info );
    }	
    
    // Peize Lin add 2016-07-09
    static inline
    void potri( const char &uplo, const MathInt &n, ModuleBase::matrix &A, const MathInt &lda, MathInt &info )
    {
        potri( uplo, n, A.c, lda, info);		
    }	
    static inline
    void potri( const char &uplo, const MathInt &n, ModuleBase::ComplexMatrix &A, const MathInt &lda, MathInt &info )
    {
        potri( uplo, n, A.c, lda, info);		
    }	
    
    // Peize Lin add 2019-04-14
    // if trans=='N':	C = a * A * A.H + b * C
    // if trans=='C':	C = a * A.H * A + b * C
    static inline
        void herk(const char uplo, const char trans, const MathInt n, const MathInt k,
        const double alpha, const std::complex<double> *A, const MathInt lda,
        const double beta, std::complex<double> *C, const MathInt ldc)
    {
        const char uplo_changed = change_uplo(uplo);
        const char trans_changed = change_trans_NC(trans);
        zherk_(&uplo_changed, &trans_changed, &n, &k, &alpha, A, &lda, &beta, C, &ldc);
    }
    static inline
        void herk(const char uplo, const char trans, const MathInt n, const MathInt k,
            const float alpha, const std::complex<float>* A, const MathInt lda,
            const float beta, std::complex<float>* C, const MathInt ldc)
    {
        const char uplo_changed = change_uplo(uplo);
        const char trans_changed = change_trans_NC(trans);
        cherk_(&uplo_changed, &trans_changed, &n, &k, &alpha, A, &lda, &beta, C, &ldc);
    }

    static inline
    double lange(const char& norm, const MathInt& m, const MathInt& n, const double* A, const MathInt& lda, double* work)
    {
        return dlange_(&norm, &m, &n, A, &lda, work);
    }

    static inline
    double lange(const char& norm, const MathInt& m, const MathInt& n, const std::complex<double>* A, const MathInt& lda, double* work)
    {
        return zlange_(&norm, &m, &n, A, &lda, work);
    }

};
#endif  // LAPACKCONNECTOR_HPP
