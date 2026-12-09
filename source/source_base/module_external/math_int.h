#ifndef ABACUS_MATH_INT_H
#define ABACUS_MATH_INT_H
#include <limits>
#include <stdexcept>
#ifdef MKL_ILP64
#include <mkl_types.h>
using MathInt = MKL_INT;
static_assert(sizeof(MathInt) == 8, "The ILP64 math interface requires eight-byte integers");
#else
using MathInt = int;
#endif

inline int math_int_to_int(MathInt value)
{
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        throw std::overflow_error("math integer exceeds application int range");
    return static_cast<int>(value);
}

// For input-only scalar arguments owned by an int-based application interface.
inline const MathInt* math_input(const MathInt* p) { return p; }
#ifdef MKL_ILP64
struct MathInput
{
    MathInt value;
    operator const MathInt*() const { return &value; }
};
inline MathInput math_input(const int* p) { return {*p}; }
#endif
#endif
