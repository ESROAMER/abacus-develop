#pragma once

#include "blas_abi.h"
#include "ilp64_lapack_connector.h"

// LibRI declares its own int-based Fortran symbols in RI. Its BLAS calls
// must resolve to the adapters even when a LibRI header is included first.
namespace RI
{
namespace Blas_Interface
{
using ::saxpy_;
using ::daxpy_;
using ::caxpy_;
using ::zaxpy_;
using ::sdot_;
using ::ddot_;
using ::snrm2_;
using ::dnrm2_;
using ::scnrm2_;
using ::dznrm2_;
using ::sgemv_;
using ::dgemv_;
using ::cgemv_;
using ::zgemv_;
using ::sgemm_;
using ::dgemm_;
using ::cgemm_;
using ::zgemm_;
using ::dsyrk_;
}
}
