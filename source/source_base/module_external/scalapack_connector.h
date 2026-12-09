#ifndef SCALAPACK_CONNECTOR_H
#define SCALAPACK_CONNECTOR_H

#include <limits>
// =========================================================
// Tolerances for LAPACK/ScaLAPACK eigenvalue routines
// =========================================================
// Huawei KML strictly validates input parameters.
// It rejects abstol=0 and orfac=-1, which are standard 
// defaults in open-source ScaLAPACK to trigger internal logic.
// We must explicitly pass the mathematically equivalent defaults.
#ifdef __KML
    constexpr double SCALAPACK_ABSTOL = 2*std::numeric_limits<double>::min();          // 2*PDLAMCH('S')
    constexpr double SCALAPACK_ORFAC  = 2.0e-12;                                       // Default value
#else
    constexpr double SCALAPACK_ABSTOL = 0.0;
    constexpr double SCALAPACK_ORFAC  = -1.0;
#endif
// =========================================================

#ifdef __MPI
#include "blacs_connector.h"

#include <complex>

#include "source_base/module_external/math_int.h"
extern "C"
{
    MathInt numroc_( const MathInt *n, const MathInt *nb, const MathInt *iproc, const MathInt *srcproc, const MathInt *nprocs );
    void descinit_( 
        MathInt *desc,
        const MathInt *m, const MathInt *n, const MathInt *mb, const MathInt *nb, const MathInt *irsrc, const MathInt *icsrc,
        const MathInt *ictxt, const MathInt *lld, MathInt *info);
    
    void pddot_(const MathInt* n, double* dot, double* x, const MathInt* ix, const MathInt* jx, MathInt* descx, const MathInt* incx,
        double* y, const MathInt* iy, const MathInt* jy, MathInt* descy, const MathInt* incy);
    void pzdotc_(const MathInt* n, std::complex<double>* dot, std::complex<double>* x, const MathInt* ix, const MathInt* jx, MathInt* descx, const MathInt* incx,
        std::complex<double>* y, const MathInt* iy, const MathInt* jy, MathInt* descy, const MathInt* incy);

    void pdpotrf_(char *uplo, const MathInt *n, double *a, const MathInt *ia, const MathInt *ja, MathInt *desca, MathInt *info);
//	void pzpotrf_(char *uplo, const MathInt *n, double _Complex *a, const MathInt *ia, const MathInt *ja, MathInt *desca, MathInt *info);
    void pzpotrf_(char *uplo, const MathInt *n, std::complex<double> *a, const MathInt *ia, const MathInt *ja, MathInt *desca, MathInt *info);

    void pdtran_(const MathInt* m, const MathInt* n,
        const double* alpha, const double* a, const MathInt* ia, const MathInt* ja, const  MathInt* desca,
        const double* beta, double* c, const MathInt* ic, const MathInt* jc, const MathInt* descc);
    void pztranu_(const MathInt *m,const MathInt*n,
        const std::complex<double>* alpha, const std::complex<double>* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        const std::complex<double> *beta , std::complex<double> *c, const MathInt *ic, const MathInt *jc, const MathInt *descc);
    void pztranc_(const MathInt *m, const MathInt *n,
        const std::complex<double> *alpha, const std::complex<double> *a, const MathInt *ia, const MathInt *ja, const MathInt *desca,
        const std::complex<double> *beta, std::complex<double> *c, const MathInt *ic, const MathInt *jc, const MathInt *descc);

    void pdlacpy_(const char* uplo, const MathInt* m, const MathInt* n,
        const double* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        double* b, const MathInt* ib, const MathInt* jb, const MathInt* descb);
    void pzlacpy_(const char* uplo, const MathInt* m, const MathInt* n,
        const std::complex<double>* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        std::complex<double>* b, const MathInt* ib, const MathInt* jb, const MathInt* descb);

    double pdlange_(const char* norm,
        const MathInt* m, const MathInt* n,
        const double* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        double* work);

    double pzlange_(const char* norm,
        const MathInt* m, const MathInt* n,
        const std::complex<double>* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        double* work);
    
    void pzgemv_(
        const char *transa,
        const MathInt *M, const MathInt *N,
        const double *alpha,
        const std::complex<double> *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        const std::complex<double> *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB, const MathInt *K,
        const double *beta, std::complex<double> *C, const MathInt *IC, const MathInt *JC, const MathInt *DESCC,const MathInt *L);
    void pdgemv_(
        const char *transa,
        const MathInt *M, const MathInt *N,
        const double *alpha,
        const double *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        const double *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB, const MathInt *K,
        const double *beta, double *C, const MathInt *IC, const MathInt *JC, const MathInt *DESCC,const MathInt *L);
    // C = a * A.? * B.? + b * C
    void pdgemm_(
        const char *transa, const char *transb,
        const MathInt *M, const MathInt *N, const MathInt *K,
        const double *alpha,
        const double *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        const double *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB,
        const double *beta,
        double *C, const MathInt *IC, const MathInt *JC, const MathInt *DESCC);
    void pzgemm_(
        const char *transa, const char *transb,
        const MathInt *M, const MathInt *N, const MathInt *K,
        const std::complex<double> *alpha,
        const std::complex<double> *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        const std::complex<double> *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB,
        const std::complex<double> *beta,
        std::complex<double> *C, const MathInt *IC, const MathInt *JC, const MathInt *DESCC);
    void pdsymm_(const char* side, const char* uplo, const MathInt* m, const MathInt* n,
        const double* alpha, const double* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        const double* b, const MathInt* ib, const MathInt* jb, const MathInt* descb,
        const double* beta, double* c, const MathInt* ic, const MathInt* jc, const MathInt* descc);
    void pdtrmm_(char *side , char *uplo , char *transa , char *diag , const MathInt *m , const MathInt *n ,
        double *alpha , double *a , const MathInt *ia , const MathInt *ja , MathInt *desca ,
        double *b , const MathInt *ib , const MathInt *jb , MathInt *descb );
//	void pztrmm_(char *side , char *uplo , char *transa , char *diag , const MathInt *m , const MathInt *n ,
//		double *alpha , double _Complex *a , const MathInt *ia , const MathInt *ja , MathInt *desca ,
//		double _Complex *b , const MathInt *ib , const MathInt *jb , MathInt *descb );
    void pztrmm_(char *side , char *uplo , char *transa , char *diag , const MathInt *m , const MathInt *n ,
        std::complex<double> *alpha , std::complex<double> *a , const MathInt *ia , const MathInt *ja , MathInt *desca ,
        std::complex<double> *b , const MathInt *ib , const MathInt *jb , MathInt *descb );
    void pzhemm_(const char* side, const char* uplo, const MathInt* m, const MathInt* n,
        const std::complex<double>* alpha, const std::complex<double>* a, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        const std::complex<double>* b, const MathInt* ib, const MathInt* jb, const MathInt* descb,
        const std::complex<double>* beta, std::complex<double>* c, const MathInt* ic, const MathInt* jc, const MathInt* descc);
    void pzgetrf_(
        const MathInt *M, const MathInt *N,
        std::complex<double> *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        MathInt *ipiv,  MathInt *info);
    
    void pzgesv_(
            const MathInt *n, const MathInt *nrhs,
            const std::complex<double> *A, const MathInt *ia, const MathInt *ja, const MathInt *desca,
            MathInt *ipiv, std::complex<double>* B, const MathInt* ib, const MathInt* jb, const MathInt*descb, MathInt *info
        );

    void pdgesv_(
            const MathInt *n, const MathInt *nrhs,
            double *A, const MathInt *ia, const MathInt *ja, const MathInt *desca,
            MathInt *ipiv, double* B, const MathInt* ib, const MathInt* jb, const MathInt*descb, MathInt *info
        );

    void pdpotrs_(const char* uplo, const MathInt* n, const MathInt* nrhs,
        const double* A, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        double* B, const MathInt* ib, const MathInt* jb, const MathInt* descb, MathInt* info);

    void pzpotrs_(const char* uplo, const MathInt* n, const MathInt* nrhs,
        const std::complex<double>* A, const MathInt* ia, const MathInt* ja, const MathInt* desca,
        std::complex<double>* B, const MathInt* ib, const MathInt* jb, const MathInt* descb, MathInt* info);

    void pdsygvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
        const MathInt* n, double* A, const MathInt* ia, const MathInt* ja, const MathInt*desca, double* B, const MathInt* ib, const MathInt* jb, const MathInt*descb,
        const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
        const double* abstol, MathInt* m, MathInt* nz, double* w, const double*orfac, double* Z, const MathInt* iz, const MathInt* jz, const MathInt*descz,
        double* work, const MathInt* lwork, MathInt*iwork, const MathInt*liwork, MathInt* ifail, MathInt*iclustr, double*gap, MathInt* info);

    void pzhegvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
        const MathInt* n, std::complex<double>* A, const MathInt* ia, const MathInt* ja, const MathInt*desca, std::complex<double>* B, const MathInt* ib, const MathInt* jb, const MathInt*descb,
        const double* vl, const double* vu, const MathInt* il, const MathInt* iu,
        const double* abstol, MathInt* m, MathInt* nz, double* w, const double*orfac, std::complex<double>* Z, const MathInt* iz, const MathInt* jz, const MathInt*descz,
        std::complex<double>* work, const MathInt* lwork, double* rwork, const MathInt* lrwork, MathInt*iwork, const MathInt*liwork, MathInt* ifail, MathInt*iclustr, double*gap, MathInt* info);

    void pssygvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
        const MathInt* n, float* A, const MathInt* ia, const MathInt* ja, const MathInt*desca, float* B, const MathInt* ib, const MathInt* jb, const MathInt*descb,
        const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
        const float* abstol, MathInt* m, MathInt* nz, float* w, const float*orfac, float* Z, const MathInt* iz, const MathInt* jz, const MathInt*descz,
        float* work, const MathInt* lwork, MathInt*iwork, const MathInt*liwork, MathInt* ifail, MathInt*iclustr, float*gap, MathInt* info);
        
    void pchegvx_(const MathInt* itype, const char* jobz, const char* range, const char* uplo,
        const MathInt* n, std::complex<float>* A, const MathInt* ia, const MathInt* ja, const MathInt*desca, std::complex<float>* B, const MathInt* ib, const MathInt* jb, const MathInt*descb,
        const float* vl, const float* vu, const MathInt* il, const MathInt* iu,
        const float* abstol, MathInt* m, MathInt* nz, float* w, const float*orfac, std::complex<float>* Z, const MathInt* iz, const MathInt* jz, const MathInt*descz,
        std::complex<float>* work, const MathInt* lwork, float* rwork, const MathInt* lrwork, MathInt*iwork, const MathInt*liwork, MathInt* ifail, MathInt*iclustr, float*gap, MathInt* info);


    void pzgetri_(
        const MathInt *n,
        const std::complex<double> *A, const MathInt *ia, const MathInt *ja, const MathInt *desca,
        MathInt *ipiv, const std::complex<double> *work, const MathInt *lwork, MathInt *iwork, const MathInt *liwork, MathInt *info);

    void pzgeadd_(
        const char *transa,
        const MathInt *m, const MathInt *n,
        const std::complex<double> *alpha,
        const std::complex<double> *a, const MathInt *ia, const MathInt *ja, const MathInt *desca,
                        const std::complex<double> *beta,
        const std::complex<double> *c, const MathInt *ic, const MathInt *jc, const MathInt *descc);

    void pdgemr2d_(const MathInt *M, const MathInt *N,
        double *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        double *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB,
        const MathInt *ICTXT);
        
    void pzgemr2d_(const MathInt *M, const MathInt *N,
        std::complex<double> *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA,
        std::complex<double> *B, const MathInt *IB, const MathInt *JB, const MathInt *DESCB,
        const MathInt *ICTXT);

    // Scalapack wrappers to copy 2D blocks of data
    // more info: 
    // https://netlib.org/scalapack/explore-html/da/db5/pigemr_8c.html
    // https://netlib.org/scalapack/explore-html/dd/dcd/pdgemr_8c.html
    // https://netlib.org/scalapack/explore-html/d5/dd4/pzgemr_8c.html
    // https://netlib.org/scalapack/explore-html/d5/deb/psgemr_8c.html
    // https://netlib.org/scalapack/explore-html/d4/dad/pcgemr_8c.html
    void Cpigemr2d (MathInt m, MathInt n, MathInt *ptrmyblock, MathInt ia, MathInt ja, MathInt *ma, MathInt *ptrmynewblock, MathInt ib, MathInt jb, MathInt *mb, MathInt globcontext);
    void Cpdgemr2d (MathInt m, MathInt n, double *ptrmyblock, MathInt ia, MathInt ja, MathInt *ma, double *ptrmynewblock, MathInt ib, MathInt jb, MathInt *mb, MathInt globcontext);
    void Cpzgemr2d (MathInt m, MathInt n, std::complex<double> *ptrmyblock, MathInt ia, MathInt ja, MathInt *ma, std::complex<double> *ptrmynewblock, MathInt ib, MathInt jb, MathInt *mb, MathInt globcontext);
    void Cpsgemr2d (MathInt m, MathInt n, float *ptrmyblock, MathInt ia, MathInt ja, MathInt *ma, float *ptrmynewblock, MathInt ib, MathInt jb, MathInt *mb, MathInt globcontext);
    void Cpcgemr2d (MathInt m, MathInt n, std::complex<float> *ptrmyblock, MathInt ia, MathInt ja, MathInt *ma, std::complex<float> *ptrmynewblock, MathInt ib, MathInt jb, MathInt *mb, MathInt globcontext);
}

    template <typename T>
    struct block2d_data_type
    {
        constexpr static bool value = std::is_same<T, double>::value || std::is_same<T, std::complex<double>>::value || std::is_same<T, float>::value || std::is_same<T, std::complex<float>>::value || std::is_same<T, MathInt>::value;
    };


    /**
     * Copies a 2D block of data from matrix A to matrix B using the Scalapack library.
     * This function supports different data types: double, std::complex<double>, float, std::complex<float>, and MathInt.
     *
     * @tparam T The data type of the matrices A and B.
     * @param M The number of rows of matrix A.
     * @param N The number of columns of matrix A.
     * @param A Pointer to the source matrix A.
     * @param IA The starting row index of the block in matrix A.
     * @param JA The starting column index of the block in matrix A.
     * @param DESCA Descriptor array for matrix A.
     * @param B Pointer to the destination matrix B.
     * @param IB The starting row index of the block in matrix B.
     * @param JB The starting column index of the block in matrix B.
     * @param DESCB Descriptor array for matrix B.
     * @param ICTXT The context identifier.
     */
    template <typename T>
    typename std::enable_if<block2d_data_type<T>::value,void>::type Cpxgemr2d(MathInt M, MathInt N, T *A, MathInt IA, MathInt JA, MathInt *DESCA, T *B, MathInt IB, MathInt JB, MathInt *DESCB, MathInt ICTXT)
    {
        if (std::is_same<T,double>::value) Cpdgemr2d(M, N, reinterpret_cast<double*>(A),IA, JA, DESCA,reinterpret_cast<double*>(B),IB,JB, DESCB,ICTXT);
        if (std::is_same<T,std::complex<double>>::value) Cpzgemr2d(M, N, reinterpret_cast<std::complex<double>*>(A),IA, JA, DESCA,reinterpret_cast<std::complex<double>*>(B),IB,JB, DESCB,ICTXT);
        if (std::is_same<T,float>::value) Cpsgemr2d(M, N, reinterpret_cast<float*>(A),IA, JA, DESCA,reinterpret_cast<float*>(B),IB,JB, DESCB,ICTXT);
        if (std::is_same<T,std::complex<float>>::value) Cpcgemr2d(M, N, reinterpret_cast<std::complex<float>*>(A),IA, JA, DESCA,reinterpret_cast<std::complex<float>*>(B),IB,JB, DESCB,ICTXT);
        if (std::is_same<T,MathInt>::value) Cpigemr2d(M, N, reinterpret_cast<MathInt*>(A),IA, JA, DESCA,reinterpret_cast<MathInt*>(B),IB,JB, DESCB,ICTXT);
    };
    

#ifdef MKL_ILP64
namespace scalapack_detail
{
struct LocalIntegerBlock
{
    MathInt first = 0;
    MathInt rows = 0;
    MathInt cols = 0;
    MathInt stride = 1;
    std::vector<MathInt> values{0};

    LocalIntegerBlock(const MathInt* d, MathInt ia, MathInt ja, MathInt m, MathInt n)
    {
        if (d[1] < 0 || m == 0 || n == 0) return;
        MathInt nr, nc, r, c;
        Cblacs_gridinfo(d[1], &nr, &nc, &r, &c);
        if (r < 0 || c < 0) return;
        --ia;
        --ja;
        const MathInt end_row = ia + m;
        const MathInt end_col = ja + n;
        const MathInt i = numroc_(&ia, d + 4, &r, d + 6, &nr);
        const MathInt j = numroc_(&ja, d + 5, &c, d + 7, &nc);
        rows = numroc_(&end_row, d + 4, &r, d + 6, &nr) - i;
        cols = numroc_(&end_col, d + 5, &c, d + 7, &nc) - j;
        stride = d[8];
        first = j * stride + i;
        if (rows && cols) values.resize(first + (cols - 1) * stride + rows);
    }
    template <class From, class To> void copy(const From* src, To* dst) const
    {
        if (!rows || !cols) return;
        for (MathInt j = 0; j < cols; ++j)
        {
            const MathInt offset = first + j * stride;
            std::copy_n(src + offset, rows, dst + offset);
        }
    }
};
}
inline void Cpxgemr2d(MathInt m, MathInt n, int* a, MathInt ia, MathInt ja, MathInt* da,
                     int* b, MathInt ib, MathInt jb, MathInt* db, MathInt context)
{
    scalapack_detail::LocalIntegerBlock src(da, ia, ja, m, n);
    scalapack_detail::LocalIntegerBlock dst(db, ib, jb, m, n);
    src.copy(a, src.values.data());
    Cpigemr2d(m, n, src.values.data(), ia, ja, da, dst.values.data(), ib, jb, db, context);
    dst.copy(dst.values.data(), b);
}
#endif

class ScalapackConnector
{
public:
    // Preserve the block-cyclic descriptor layout and local column-major leading dimension.
    static inline
    void descinit(MathInt* desc, const MathInt m, const MathInt n, const MathInt mb, const MathInt nb,
                  const MathInt irsrc, const MathInt icsrc, const MathInt ictxt, const MathInt lld, MathInt& info)
    {
        descinit_(desc, &m, &n, &mb, &nb, &irsrc, &icsrc, &ictxt, &lld, &info);
    }

    static inline
    void geadd(
        const char transa,
        const MathInt m, const MathInt n,
        const std::complex<double> alpha,
        const std::complex<double> *a, const MathInt ia, const MathInt ja, const MathInt *desca,
        const std::complex<double> beta,
        const std::complex<double> *c, const MathInt ic, const MathInt jc, const MathInt *descc)
    {
        pzgeadd_(&transa, &m, &n, &alpha, a, &ia, &ja, desca, &beta, c, &ic, &jc, descc);
    }

    static inline
    void dot(MathInt n,
        double& dot,
        double* a,
        MathInt ia,
        MathInt ja,
        MathInt inca,
        double* b,
        MathInt ib,
        MathInt jb,
        MathInt incb,
        MathInt* desc)
    {
        pddot_(&n, &dot, a, &ia, &ja, desc, &inca, b, &ib, &jb, desc, &incb);
    }

    static inline
    void dot(MathInt n,
        std::complex<double>& dotc,
        std::complex<double>* a,
        MathInt ia,
        MathInt ja,
        MathInt inca,
        std::complex<double>* b,
        MathInt ib,
        MathInt jb,
        MathInt incb,
        MathInt* desc)
    {
        pzdotc_(&n, &dotc, a, &ia, &ja, desc, &inca, b, &ib, &jb, desc, &incb);
    }

    static inline
        void gemm(
            const char transa, const char transb,
            const MathInt M, const MathInt N, const MathInt K,
            const double alpha,
            const double* A, const MathInt IA, const MathInt JA, const MathInt* DESCA,
            const double* B, const MathInt IB, const MathInt JB, const MathInt* DESCB,
            const double beta,
            double* C, const MathInt IC, const MathInt JC, const MathInt* DESCC)
    {
        pdgemm_(&transa, &transb, &M, &N, &K, &alpha, A, &IA, &JA, DESCA,
            B, &IB, &JB, DESCB, &beta, C, &IC, &JC, DESCC);
    }

    static inline
    void gemm(
        const char transa, const char transb,
        const MathInt M, const MathInt N, const MathInt K,
        const std::complex<double> alpha,
        const std::complex<double> *A, const MathInt IA, const MathInt JA, const MathInt *DESCA,
        const std::complex<double> *B, const MathInt IB, const MathInt JB, const MathInt *DESCB,
        const std::complex<double> beta,
        std::complex<double> *C, const MathInt IC, const MathInt JC, const MathInt *DESCC)
    {
        pzgemm_(&transa, &transb, &M, &N, &K, &alpha, A, &IA, &JA, DESCA, 
            B, &IB, &JB, DESCB, &beta, C, &IC, &JC, DESCC);
    }

    static inline
    void gemm(char transa, char transb, MathInt M, MathInt N, MathInt K,
        double alpha,
        double* A,
        double* B,
        double beta,
        double* C,
        MathInt* DESC)
    {
        MathInt isrc = 1;
        pdgemm_(&transa,
                &transb,
                &M,
                &N,
                &K,
                &alpha,
                A,
                &isrc,
                &isrc,
                DESC,
                B,
                &isrc,
                &isrc,
                DESC,
                &beta,
                C,
                &isrc,
                &isrc,
                DESC);
    }

    static inline
    void gemm(char transa, char transb, MathInt M, MathInt N, MathInt K,
        std::complex<double> alpha,
        std::complex<double>* A,
        std::complex<double>* B,
        std::complex<double> beta,
        std::complex<double>* C,
        MathInt* DESC)
    {
        
        MathInt isrc = 1;
        pzgemm_(&transa,
            &transb,
            &M,
            &N,
            &K,
            &alpha,
            A,
            &isrc,
            &isrc,
            DESC,
            B,
            &isrc,
            &isrc,
            DESC,
            &beta,
            C,
            &isrc,
            &isrc,
            DESC);
    }

    static inline
    void symm(char side, char uplo, MathInt m, MathInt n, double alpha,
              const double* a, const MathInt* desca, const double* b, const MathInt* descb,
              double beta, double* c, const MathInt* descc)
    {
        const MathInt one = 1;
        pdsymm_(&side, &uplo, &m, &n, &alpha, a, &one, &one, desca, b, &one, &one, descb,
                &beta, c, &one, &one, descc);
    }

    static inline 
    void symm(char side,
        char uplo,
        MathInt m,
        MathInt n,
        double alpha,
        double* a,
        double* b,
        double beta,
        double* c,
        MathInt* desc)
    {
        symm(side, uplo, m, n, alpha, a, desc, b, desc, beta, c, desc);
    }

    static inline
    void getrf(
        const MathInt M, const MathInt N,
        std::complex<double> *A, const MathInt IA, const MathInt JA, const MathInt *DESCA,
        MathInt *ipiv,  MathInt *info) //fix a bug: info is output and we must use MathInt*
    {
        pzgetrf_(&M, &N, A, &IA, &JA, DESCA, ipiv, info);
    }

    static inline
    void getri(
        const MathInt n,
        const std::complex<double> *A, const MathInt ia, const MathInt ja, const MathInt *desca, MathInt *ipiv,
        const std::complex<double> *work, const MathInt *lwork, MathInt *iwork, const MathInt *liwork, MathInt *info)
    {
        pzgetri_(&n, A, &ia, &ja, desca, ipiv, work, lwork, iwork, liwork, info);
    }

    static inline
    void gesv(
        const MathInt n, const MathInt nrhs,
        const std::complex<double> *A, const MathInt ia, const MathInt ja, const MathInt *desca,
        MathInt *ipiv, std::complex<double>* B, const MathInt ib, const MathInt jb, const MathInt*descb, MathInt *info)
    {
        pzgesv_(&n, &nrhs, A, &ia, &ja, desca, ipiv, B, &ib, &jb, descb, info);
    }

    static inline
    void gesv(
        const MathInt n, const MathInt nrhs,
        double *A, const MathInt ia, const MathInt ja, const MathInt *desca,
        MathInt *ipiv, double* B, const MathInt ib, const MathInt jb, const MathInt*descb, MathInt *info)
    {
        pdgesv_(&n, &nrhs, A, &ia, &ja, desca, ipiv, B, &ib, &jb, descb, info);
    }

    static inline
    void potrs(
        const char uplo, const MathInt n, const MathInt nrhs,
        const double* A, const MathInt ia, const MathInt ja, const MathInt* desca,
        double* B, const MathInt ib, const MathInt jb, const MathInt* descb, MathInt* info)
    {
        pdpotrs_(&uplo, &n, &nrhs, A, &ia, &ja, desca, B, &ib, &jb, descb, info);
    }

    static inline
    void potrs(
        const char uplo, const MathInt n, const MathInt nrhs,
        const std::complex<double>* A, const MathInt ia, const MathInt ja, const MathInt* desca,
        std::complex<double>* B, const MathInt ib, const MathInt jb, const MathInt* descb, MathInt* info)
    {
        pzpotrs_(&uplo, &n, &nrhs, A, &ia, &ja, desca, B, &ib, &jb, descb, info);
    }

    static inline
    void tranu(
        const MathInt m, const MathInt n,
        const double alpha, const double *a, const MathInt ia, const MathInt ja, const MathInt *desca,
        const double beta, double *c, const MathInt ic, const MathInt jc, const MathInt *descc)
    {
        pdtran_(&m, &n, &alpha, a, &ia, &ja, desca, &beta, c, &ic, &jc, descc);
    }
    static inline
    void tranu(
        const MathInt m, const MathInt n,
        const std::complex<double> alpha, const std::complex<double> *a, const MathInt ia, const MathInt ja, const MathInt *desca,
        const std::complex<double> beta, std::complex<double> *c, const MathInt ic, const MathInt jc, const MathInt *descc)
    {
        pztranu_(&m, &n, &alpha, a, &ia, &ja, desca, &beta, c, &ic, &jc, descc);
    }
    static inline
    void tranc(
        const MathInt m, const MathInt n,
        const double alpha, const double *a, const MathInt ia, const MathInt ja, const MathInt *desca,
        const double beta, double *c, const MathInt ic, const MathInt jc, const MathInt *descc)
    {
        pdtran_(&m, &n, &alpha, a, &ia, &ja, desca, &beta, c, &ic, &jc, descc);
    }
    static inline
    void tranc(
        const MathInt m, const MathInt n,
        const std::complex<double> alpha, const std::complex<double> *a, const MathInt ia, const MathInt ja, const MathInt *desca,
        const std::complex<double> beta, std::complex<double> *c, const MathInt ic, const MathInt jc, const MathInt *descc)
    {
        pztranc_(&m, &n, &alpha, a, &ia, &ja, desca, &beta, c, &ic, &jc, descc);
    }

    static inline
    void lacpy(char uplo, MathInt m, MathInt n, const double* a, const MathInt* desca,
               double* b, const MathInt* descb)
    {
        const MathInt one = 1;
        pdlacpy_(&uplo, &m, &n, a, &one, &one, desca, b, &one, &one, descb);
    }

    static inline
    void lacpy(char uplo, MathInt m, MathInt n, const std::complex<double>* a, const MathInt* desca,
               std::complex<double>* b, const MathInt* descb)
    {
        const MathInt one = 1;
        pzlacpy_(&uplo, &m, &n, a, &one, &one, desca, b, &one, &one, descb);
    }

    static inline
    double lange(
        const char norm,
        const MathInt m, const MathInt n,
        const double* a, const MathInt ia, const MathInt ja, const MathInt* desca,
        double* work)
    {
        return pdlange_(&norm, &m, &n, a, &ia, &ja, desca, work);
    }
    static inline
    double lange(
        const char norm,
        const MathInt m, const MathInt n,
        const std::complex<double>* a, const MathInt ia, const MathInt ja, const MathInt* desca,
        double* work)
    {
        return pzlange_(&norm, &m, &n, a, &ia, &ja, desca, work);
    }

    static inline
    MathInt potrf(char uplo, MathInt na, double* U, MathInt* desc)
    {
        MathInt isrc = 1;
        MathInt info;
        pdpotrf_(&uplo, &na, U, &isrc, &isrc, desc, &info);
        return info;
    }

    static inline
    MathInt potrf(char uplo, MathInt na, std::complex<double>* U, MathInt* desc)
    {
        MathInt isrc = 1;
        MathInt info;
        pzpotrf_(&uplo, &na, U, &isrc, &isrc, desc, &info);
        return info;
    }

    static inline
    void trmm(char side,
        char uplo,
        char trans,
        char diag,
        MathInt m,
        MathInt n,
        double alpha,
        double* a,
        double* b,
        MathInt* desc)
    {
        MathInt isrc = 1;
        pdtrmm_(&side, &uplo, &trans, &diag, &m, &n, &alpha, a, &isrc, &isrc, desc, b, &isrc, &isrc, desc);
    }

    static inline
    void trmm(char side,
        char uplo,
        char trans,
        char diag,
        MathInt m,
        MathInt n,
        std::complex<double> alpha,
        std::complex<double>* a,
        std::complex<double>* b,
        MathInt* desc)
    {
        MathInt isrc = 1;
        pztrmm_(&side, &uplo, &trans, &diag, &m, &n, &alpha, a, &isrc, &isrc, desc, b, &isrc, &isrc, desc);
    }

    static inline
    void hemm(char side, char uplo, MathInt m, MathInt n, double alpha,
              const double* a, const MathInt* desca, const double* b, const MathInt* descb,
              double beta, double* c, const MathInt* descc)
    {
        symm(side, uplo, m, n, alpha, a, desca, b, descb, beta, c, descc);
    }

    static inline
    void hemm(char side, char uplo, MathInt m, MathInt n, std::complex<double> alpha,
              const std::complex<double>* a, const MathInt* desca, const std::complex<double>* b, const MathInt* descb,
              std::complex<double> beta, std::complex<double>* c, const MathInt* descc)
    {
        const MathInt one = 1;
        pzhemm_(&side, &uplo, &m, &n, &alpha, a, &one, &one, desca, b, &one, &one, descb,
                &beta, c, &one, &one, descc);
    }

    static inline
    void hemm(char side,
        char uplo,
        MathInt na,
        std::complex<double> alpha,
        std::complex<double>* a,
        std::complex<double>* b,
        std::complex<double> beta,
        std::complex<double>* c,
        MathInt* desc)
    {
        hemm(side, uplo, na, na, alpha, a, desc, b, desc, beta, c, desc);
    }
};

#endif // __MPI

#endif
