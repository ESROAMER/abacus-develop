#ifndef ABACUS_BLAS_INT_H
#define ABACUS_BLAS_INT_H

#ifdef MKL_ILP64
#include <mkl_types.h>
using BlasInt = MKL_INT;
static_assert(sizeof(BlasInt) == 8, "MKL_ILP64 requires 64-bit math integers");
#else
using BlasInt = int;
#endif

#endif
