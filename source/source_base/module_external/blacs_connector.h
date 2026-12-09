//------------------------------------>8======================================
//  Copyright (c) 2016, Yu Shen (shenyu@ustc.edu.cn)
//  All rights reserved.
//  
//  Redistribution and use in source and binary forms, with or without
//  modification, are permitted provided that the following conditions are met:
//      * Redistributions of source code must retain the above copyright
//        notice, this list of conditions and the following disclaimer.
//      * Redistributions in binary form must reproduce the above copyright
//        notice, this list of conditions and the following disclaimer in the
//        documentation and/or other materials provided with the distribution.
//      * Neither the name of the <organization> nor the
//        names of its contributors may be used to endorse or promote products
//        derived from this software without specific prior written permission.
//  
//  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
//  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
//  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//  DISCLAIMED. IN NO EVENT Yu Shen SHALL BE LIABLE FOR ANY
//  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
//  (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
//  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
//  ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
//  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
//  SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//====================================8<----------------------------------------
// blacs
    // Initialization
#ifndef BLACS_CONNECTOR_H
#define BLACS_CONNECTOR_H

#include <complex>

#include "math_int.h"
#include <algorithm>
#include <vector>

extern "C"
{
    void Cblacs_pinfo(MathInt *myid, MathInt *nprocs);
    void Cblacs_get(MathInt icontxt, MathInt what, MathInt *val);
    void Cblacs_gridmap(MathInt* icontxt, MathInt *usermap, MathInt ldumap, MathInt nprow, MathInt npcol);
        // Informational and Miscellaneous
    void Cblacs_gridinfo(MathInt icontxt, MathInt* nprow, MathInt *npcol, MathInt *myprow, MathInt *mypcol);
    void Cblacs_gridinit(MathInt* icontxt, char* layout, MathInt nprow, MathInt npcol);
    void Cblacs_gridexit(MathInt icontxt);
    MathInt Cblacs_pnum(MathInt icontxt, MathInt prow, MathInt pcol);
    void Cblacs_pcoord(MathInt icontxt, MathInt pnum, MathInt *prow, MathInt *pcol);
    void Cblacs_exit(MathInt icontxt);

    void Cblacs_barrier(MathInt icontxt, char *scope);
    void Cdgesd2d(MathInt icontxt, MathInt m, MathInt n, double *a, MathInt lda, MathInt rdest, MathInt cdest);
    void Cdgerv2d(MathInt icontxt, MathInt m, MathInt n, double *a, MathInt lda, MathInt rsrc, MathInt csrc);
    void Czgesd2d(MathInt icontxt, MathInt m, MathInt n, std::complex<double> *a, MathInt lda, MathInt rdest, MathInt cdest);
    void Czgerv2d(MathInt icontxt, MathInt m, MathInt n, std::complex<double> *a, MathInt lda, MathInt rsrc, MathInt csrc);

    // broadcast (send/recv)
    void Cigebs2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, MathInt *A, MathInt lda);
    void Cigebr2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, MathInt *A, MathInt lda, MathInt rsrc, MathInt csrc);

    void Csgebs2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, float *A, MathInt lda);
    void Csgebr2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, float *A, MathInt lda, MathInt rsrc, MathInt csrc);

    void Cdgebs2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, double *A, MathInt lda);
    void Cdgebr2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, double *A, MathInt lda, MathInt rsrc, MathInt csrc);

    void Ccgebs2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, std::complex<float> *A, MathInt lda);
    void Ccgebr2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, std::complex<float> *A, MathInt lda, MathInt rsrc, MathInt csrc);

    void Czgebs2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, std::complex<double> *A, MathInt lda);
    void Czgebr2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, std::complex<double> *A, MathInt lda, MathInt rsrc, MathInt csrc);

    // element-wise sum over `scope`; rdest = -1 leaves the result on every process
    void Cigsum2d(MathInt ConTxt, char *scope, char *top, MathInt m, MathInt n, MathInt *A, MathInt lda, MathInt rdest, MathInt cdest);
}


#ifdef MKL_ILP64
namespace blacs_detail
{
// BLACS uses column-major matrices. The application owns only the active rows.
inline std::vector<MathInt> pack(const int* src, int rows, int cols, int stride)
{
    std::vector<MathInt> values(static_cast<std::size_t>(rows) * cols);
    for (int j = 0; j < cols; ++j)
        std::copy_n(src + static_cast<std::size_t>(j) * stride, rows, values.data() + static_cast<std::size_t>(j) * rows);
    return values;
}
inline void unpack(const std::vector<MathInt>& src, int* dst, int rows, int cols, int stride)
{
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            dst[static_cast<std::size_t>(j) * stride + i] = math_int_to_int(src[static_cast<std::size_t>(j) * rows + i]);
}
}
inline void Cblacs_pinfo(int* rank, int* size)
{
    MathInt r, n;
    Cblacs_pinfo(&r, &n);
    *rank = static_cast<int>(r);
    *size = static_cast<int>(n);
}
inline void Cblacs_gridinfo(MathInt context, int* rows, int* cols, int* row, int* col)
{
    MathInt nr, nc, r, c;
    Cblacs_gridinfo(context, &nr, &nc, &r, &c);
    *rows = static_cast<int>(nr);
    *cols = static_cast<int>(nc);
    *row = static_cast<int>(r);
    *col = static_cast<int>(c);
}
inline void Cblacs_pcoord(MathInt context, int rank, int* row, int* col)
{
    MathInt r, c;
    Cblacs_pcoord(context, rank, &r, &c);
    *row = static_cast<int>(r);
    *col = static_cast<int>(c);
}
inline void Cblacs_get(MathInt context, int what, int* value)
{
    MathInt values[2] = {-1, -1};
    Cblacs_get(context, what, values);
    if (what != 1 || values[0] >= 0) value[0] = math_int_to_int(values[0]);
    if (what == 1 && values[1] >= 0) value[1] = math_int_to_int(values[1]);
}
inline void Cblacs_gridinit(int* context, char* order, int rows, int cols)
{
    MathInt native = *context;
    Cblacs_gridinit(&native, order, rows, cols);
    *context = math_int_to_int(native);
}
inline void Cblacs_gridmap(MathInt* context, int* map, int stride, int rows, int cols)
{
    std::vector<MathInt> values = blacs_detail::pack(map, rows, cols, stride);
    Cblacs_gridmap(context, values.data(), rows, rows, cols);
}
inline void Cblacs_gridmap(int* context, int* map, int stride, int rows, int cols)
{
    MathInt native = *context;
    Cblacs_gridmap(&native, map, stride, rows, cols);
    *context = math_int_to_int(native);
}
inline void Cigebs2d(MathInt ctxt, char* scope, char* top, int m, int n, int* a, int lda)
{
    std::vector<MathInt> values = blacs_detail::pack(a, m, n, lda);
    Cigebs2d(ctxt, scope, top, m, n, values.data(), m);
}
inline void Cigebr2d(MathInt ctxt, char* scope, char* top, int m, int n, int* a, int lda, int row, int col)
{
    std::vector<MathInt> values(static_cast<std::size_t>(m) * n);
    Cigebr2d(ctxt, scope, top, m, n, values.data(), m, row, col);
    blacs_detail::unpack(values, a, m, n, lda);
}
inline void Cigsum2d(MathInt ctxt, char* scope, char* top, int m, int n, int* a, int lda, int row, int col)
{
    std::vector<MathInt> values = blacs_detail::pack(a, m, n, lda);
    Cigsum2d(ctxt, scope, top, m, n, values.data(), m, row, col);
    blacs_detail::unpack(values, a, m, n, lda);
}
#endif

class BlacsConnector
{
public:
    static inline void get(int context, int what, int& value)
    {
        if (what == 1) throw std::invalid_argument("BLACS message ID range requires two output integers");
        Cblacs_get(context, what, &value);
    }

    static inline void pinfo(int& rank, int& size)
    {
        Cblacs_pinfo(&rank, &size);
    }

    // BLACS reads usermap in column-major order with the supplied leading dimension.
    static inline void gridmap(int& context, int* usermap, int ldumap, int nprow, int npcol)
    {
        Cblacs_gridmap(&context, usermap, ldumap, nprow, npcol);
    }

    static inline void gridinfo(MathInt context, int& nprow, int& npcol, int& myprow, int& mypcol)
    {
        Cblacs_gridinfo(context, &nprow, &npcol, &myprow, &mypcol);
    }
};

// unified interface for broadcast
template <typename T>
void Cxgebs2d(MathInt ConTxt, char *scope, char *top, int m, int n, T *A, int lda)
{
    static_assert(
        std::is_same<T, int>::value ||
        std::is_same<T, float>::value ||
        std::is_same<T, double>::value ||
        std::is_same<T,std::complex<float>>::value ||
        std::is_same<T,std::complex<double>>::value,
        "Type not supported");

    if (std::is_same<T, int>::value) {
        Cigebs2d(ConTxt, scope, top, m, n, reinterpret_cast<int*>(A), lda);
    }
    if (std::is_same<T, float>::value) {
        Csgebs2d(ConTxt, scope, top, m, n, reinterpret_cast<float*>(A), lda);
    }
    if (std::is_same<T, double>::value) {
        Cdgebs2d(ConTxt, scope, top, m, n, reinterpret_cast<double*>(A), lda);
    }
    if (std::is_same<T, std::complex<float>>::value) {
        Ccgebs2d(ConTxt, scope, top, m, n, reinterpret_cast<std::complex<float>*>(A), lda);
    }
    if (std::is_same<T, std::complex<double>>::value) {
        Czgebs2d(ConTxt, scope, top, m, n, reinterpret_cast<std::complex<double>*>(A), lda);
    }
}

template <typename T>
void Cxgebr2d(MathInt ConTxt, char *scope, char *top, int m, int n, T *A, int lda, int rsrc, int csrc)
{
    static_assert(
        std::is_same<T, int>::value ||
        std::is_same<T, float>::value ||
        std::is_same<T, double>::value ||
        std::is_same<T,std::complex<float>>::value ||
        std::is_same<T,std::complex<double>>::value,
        "Type not supported");

    if (std::is_same<T, int>::value) {
        Cigebr2d(ConTxt, scope, top, m, n, reinterpret_cast<int*>(A), lda, rsrc, csrc);
    }
    if (std::is_same<T, float>::value) {
        Csgebr2d(ConTxt, scope, top, m, n, reinterpret_cast<float*>(A), lda, rsrc, csrc);
    }
    if (std::is_same<T, double>::value) {
        Cdgebr2d(ConTxt, scope, top, m, n, reinterpret_cast<double*>(A), lda, rsrc, csrc);
    }
    if (std::is_same<T, std::complex<float>>::value) {
        Ccgebr2d(ConTxt, scope, top, m, n, reinterpret_cast<std::complex<float>*>(A), lda, rsrc, csrc);
    }
    if (std::is_same<T, std::complex<double>>::value) {
        Czgebr2d(ConTxt, scope, top, m, n, reinterpret_cast<std::complex<double>*>(A), lda, rsrc, csrc);
    }
}


#ifdef __MPI
#include <mpi.h>
extern "C"
{
    MathInt Csys2blacs_handle(MPI_Comm SysCtxt);
    MPI_Comm Cblacs2sys_handle(MathInt BlacsCtxt);
}
#endif // __MPI

#endif
