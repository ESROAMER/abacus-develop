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
#include <stdexcept>
#include <type_traits>
#ifdef MKL_ILP64
#include <limits>
#endif
#include "blas_int.h"

// Native BLACS integer arguments follow the selected math ABI.
extern "C"
{
    void Cblacs_get(BlasInt context, BlasInt what, BlasInt* value);
    void Cblacs_gridmap(BlasInt* context, BlasInt* map, BlasInt stride, BlasInt rows, BlasInt cols);
    void Cblacs_gridinit(BlasInt* context, char* layout, BlasInt nprow, BlasInt npcol);
    void Cblacs_gridexit(BlasInt context);
    void Cblacs_exit(BlasInt not_done);
    void Cblacs_barrier(BlasInt context, char* scope);

    void Csgebs2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  float* a, BlasInt lda);
    void Csgebr2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  float* a, BlasInt lda, BlasInt rsrc, BlasInt csrc);

    void Cdgebs2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  double* a, BlasInt lda);
    void Cdgebr2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  double* a, BlasInt lda, BlasInt rsrc, BlasInt csrc);

    void Ccgebs2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  std::complex<float>* a, BlasInt lda);
    void Ccgebr2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  std::complex<float>* a, BlasInt lda, BlasInt rsrc, BlasInt csrc);

    void Czgebs2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  std::complex<double>* a, BlasInt lda);
    void Czgebr2d(BlasInt context, char* scope, char* top, BlasInt m, BlasInt n,
                  std::complex<double>* a, BlasInt lda, BlasInt rsrc, BlasInt csrc);
}

namespace blacs_detail
{
constexpr int message_id_range = 1;
}

#ifdef MKL_ILP64
#include "ilp64_blacs_connector.h"

inline void Cblacs_get(int context, int what, int* value)
{
    const bool range = what == blacs_detail::message_id_range;
    // Message IDs are nonnegative. Preserve caller storage when the backend
    // leaves this optional range unanswered, without reading output-only slots.
    constexpr BlasInt no_id = -1;
    BlasInt native[2] = {range ? no_id : 0, no_id};
    Cblacs_get(context, what, native);
    if (!range || native[0] != no_id)
    {
        value[0] = static_cast<int>(native[0]);
    }
    if (range && native[1] != no_id)
    {
        value[1] = static_cast<int>(native[1]);
    }
}
#else
extern "C"
{
    void Cblacs_pinfo(int *myid, int *nprocs);
        // Informational and Miscellaneous
    void Cblacs_gridinfo(int icontxt, int* nprow, int *npcol, int *myprow, int *mypcol);
    int Cblacs_pnum(int icontxt, int prow, int pcol);
    void Cblacs_pcoord(int icontxt, int pnum, int *prow, int *pcol);

    // broadcast (send/recv)
    void Cigebs2d(int ConTxt, char *scope, char *top, int m, int n, int *A, int lda);
    void Cigebr2d(int ConTxt, char *scope, char *top, int m, int n, int *A, int lda, int rsrc, int csrc);

    // element-wise sum over `scope`; rdest = -1 leaves the result on every process
    void Cigsum2d(int ConTxt, char *scope, char *top, int m, int n, int *A, int lda, int rdest, int cdest);
}

#endif

class BlacsConnector
{
public:
    // Transfer a newly created grid into ABACUS's int-based descriptor.
    // Release an unrepresentable valid grid while its full handle is available.
    static int checked_grid_context(BlasInt context)
    {
#ifdef MKL_ILP64
        if (context < std::numeric_limits<int>::min() || context > std::numeric_limits<int>::max())
        {
            if (context >= 0)
            {
                Cblacs_gridexit(context);
            }
            throw std::overflow_error("BLACS grid context does not fit in int");
        }
#endif
        return static_cast<int>(context);
    }

    static inline void get(int context, int what, int& value)
    {
        if (what == blacs_detail::message_id_range)
        {
            throw std::invalid_argument("BLACS message ID range requires two output integers");
        }
        Cblacs_get(context, what, &value);
    }

    static inline void pinfo(int& rank, int& size)
    {
        Cblacs_pinfo(&rank, &size);
    }

    // BLACS reads usermap in column-major order with the supplied leading dimension.
    static inline void gridmap(int& context, int* usermap, int ldumap, int nprow, int npcol)
    {
#ifdef MKL_ILP64
        auto packed = blacs_detail::pack(usermap, nprow, npcol, ldumap);
        BlasInt native_context = context;
        Cblacs_gridmap(&native_context, packed.data(), nprow, nprow, npcol);
        context = checked_grid_context(native_context);
#else
        Cblacs_gridmap(&context, usermap, ldumap, nprow, npcol);
#endif
    }

    static inline void gridinfo(int context, int& nprow, int& npcol, int& myprow, int& mypcol)
    {
        Cblacs_gridinfo(context, &nprow, &npcol, &myprow, &mypcol);
    }
};

#ifdef MKL_ILP64
inline void Cblacs_gridmap(int* context, int* map, int stride, int rows, int cols)
{
    BlacsConnector::gridmap(*context, map, stride, rows, cols);
}

// Compatibility for callers that already store the input context in an int.
inline void Cblacs_gridinit(int* context, char* layout, int nprow, int npcol)
{
    BlasInt native_context = *context;
    Cblacs_gridinit(&native_context, layout, nprow, npcol);
    *context = BlacsConnector::checked_grid_context(native_context);
}
#endif

// unified interface for broadcast
template <typename T>
void Cxgebs2d(int ConTxt, char *scope, char *top, int m, int n, T *A, int lda)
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
void Cxgebr2d(int ConTxt, char *scope, char *top, int m, int n, T *A, int lda, int rsrc, int csrc)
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
    BlasInt Csys2blacs_handle(MPI_Comm comm);
    MPI_Comm Cblacs2sys_handle(BlasInt context);
}
#endif // __MPI

#endif
