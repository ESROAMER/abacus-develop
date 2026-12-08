#ifndef ABACUS_ILP64_BLACS_CONNECTOR_H
#define ABACUS_ILP64_BLACS_CONNECTOR_H

#include <vector>
#include "blas_int.h"

#ifdef __MPI
#include <mpi.h>
#endif

extern "C"
{
void abacus_mkl_Cblacs_pinfo(MKL_INT*, MKL_INT*) __asm__("Cblacs_pinfo");
void abacus_mkl_Cblacs_get(MKL_INT, MKL_INT, MKL_INT*) __asm__("Cblacs_get");
void abacus_mkl_Cblacs_gridinfo(MKL_INT, MKL_INT*, MKL_INT*, MKL_INT*, MKL_INT*) __asm__("Cblacs_gridinfo");
void abacus_mkl_Cblacs_gridinit(MKL_INT*, char*, MKL_INT, MKL_INT) __asm__("Cblacs_gridinit");
MKL_INT abacus_mkl_Cblacs_pnum(MKL_INT, MKL_INT, MKL_INT) __asm__("Cblacs_pnum");
void abacus_mkl_Cblacs_pcoord(MKL_INT, MKL_INT, MKL_INT*, MKL_INT*) __asm__("Cblacs_pcoord");

void abacus_mkl_Cigebs2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT) __asm__("Cigebs2d");
void abacus_mkl_Cigebr2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT, MKL_INT, MKL_INT) __asm__("Cigebr2d");

#ifdef __MPI
MKL_INT abacus_mkl_Csys2blacs_handle(MPI_Comm) __asm__("Csys2blacs_handle");
#endif
}

extern "C" void abacus_mkl_gridmap(MKL_INT*, MKL_INT*, MKL_INT, MKL_INT, MKL_INT) __asm__("Cblacs_gridmap");
extern "C" void abacus_mkl_igsum2d(MKL_INT, char*, char*, MKL_INT, MKL_INT, MKL_INT*, MKL_INT, MKL_INT, MKL_INT) __asm__("Cigsum2d");

inline void Cblacs_gridmap(int* context, int* map, int stride, int rows, int cols)
{
    MKL_INT wide_context = *context;
    std::vector<MKL_INT> packed(static_cast<std::size_t>(rows) * cols);
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            packed[static_cast<std::size_t>(j) * rows + i] = map[static_cast<std::size_t>(j) * stride + i];
    abacus_mkl_gridmap(&wide_context, packed.data(), rows, rows, cols);
    *context = static_cast<int>(wide_context);
}

inline void Cigsum2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda, int rdest, int cdest)
{
    std::vector<MKL_INT> packed(static_cast<std::size_t>(m) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            packed[static_cast<std::size_t>(j) * m + i] = a[static_cast<std::size_t>(j) * lda + i];
    abacus_mkl_igsum2d(ctxt, scope, top, m, n, packed.data(), m, rdest, cdest);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            a[static_cast<std::size_t>(j) * lda + i] = static_cast<int>(packed[static_cast<std::size_t>(j) * m + i]);
}

inline void Cblacs_pinfo(int* myid, int* nprocs)
{
    MKL_INT myid64 = 0, nprocs64 = 0;
    abacus_mkl_Cblacs_pinfo(&myid64, &nprocs64);
    *myid = static_cast<int>(myid64);
    *nprocs = static_cast<int>(nprocs64);
}

inline void Cblacs_get(int icontxt, int what, int* val)
{
    MKL_INT val64 = 0;
    abacus_mkl_Cblacs_get(static_cast<MKL_INT>(icontxt), static_cast<MKL_INT>(what), &val64);
    *val = static_cast<int>(val64);
}

inline void Cblacs_gridinfo(int icontxt, int* nprow, int* npcol, int* myprow, int* mypcol)
{
    MKL_INT nprow64 = 0, npcol64 = 0, myprow64 = 0, mypcol64 = 0;
    abacus_mkl_Cblacs_gridinfo(static_cast<MKL_INT>(icontxt), &nprow64, &npcol64, &myprow64, &mypcol64);
    *nprow = static_cast<int>(nprow64);
    *npcol = static_cast<int>(npcol64);
    *myprow = static_cast<int>(myprow64);
    *mypcol = static_cast<int>(mypcol64);
}

inline void Cblacs_gridinit(int* icontxt, char* layout, int nprow, int npcol)
{
    MKL_INT context64 = static_cast<MKL_INT>(*icontxt);
    abacus_mkl_Cblacs_gridinit(&context64, layout, static_cast<MKL_INT>(nprow), static_cast<MKL_INT>(npcol));
    *icontxt = static_cast<int>(context64);
}

inline int Cblacs_pnum(int icontxt, int prow, int pcol)
{
    return static_cast<int>(abacus_mkl_Cblacs_pnum(static_cast<MKL_INT>(icontxt), static_cast<MKL_INT>(prow), static_cast<MKL_INT>(pcol)));
}

inline void Cblacs_pcoord(int icontxt, int pnum, int* prow, int* pcol)
{
    MKL_INT prow64 = 0, pcol64 = 0;
    abacus_mkl_Cblacs_pcoord(static_cast<MKL_INT>(icontxt), static_cast<MKL_INT>(pnum), &prow64, &pcol64);
    *prow = static_cast<int>(prow64);
    *pcol = static_cast<int>(pcol64);
}

#ifdef __MPI
inline int Csys2blacs_handle(MPI_Comm sys_ctxt)
{
    return static_cast<int>(abacus_mkl_Csys2blacs_handle(sys_ctxt));
}

#endif

inline void Cigebs2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda)
{
    // Integer payloads, not only dimensions, use MKL_INT in ILP64 BLACS.
    std::vector<MKL_INT> buffer(static_cast<std::size_t>(m) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            buffer[static_cast<std::size_t>(j) * m + i] = a[static_cast<std::size_t>(j) * lda + i];
    abacus_mkl_Cigebs2d(static_cast<MKL_INT>(ctxt), scope, top, static_cast<MKL_INT>(m), static_cast<MKL_INT>(n), buffer.data(), static_cast<MKL_INT>(m));
}

inline void Cigebr2d(int ctxt, char* scope, char* top, int m, int n, int* a, int lda, int rsrc, int csrc)
{
    std::vector<MKL_INT> buffer(static_cast<std::size_t>(m) * n);
    abacus_mkl_Cigebr2d(static_cast<MKL_INT>(ctxt), scope, top, static_cast<MKL_INT>(m), static_cast<MKL_INT>(n), buffer.data(), static_cast<MKL_INT>(m), static_cast<MKL_INT>(rsrc), static_cast<MKL_INT>(csrc));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            a[static_cast<std::size_t>(j) * lda + i] = static_cast<int>(buffer[static_cast<std::size_t>(j) * m + i]);
}

#endif
