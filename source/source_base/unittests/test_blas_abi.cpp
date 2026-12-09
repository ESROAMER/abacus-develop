#include "source_base/module_container/base/third_party/blas.h"
#include "source_base/module_container/base/third_party/lapack.h"

#include "source_base/module_external/blacs_connector.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>

TEST(BlasAbi, GemmUsesCallerLeadingDimension)
{
    const double a[] = {1, 2, 99, 3, 4, 99};
    const double b[] = {5, 6};
    double c[] = {0, 0, 77};
    container::BlasConnector::gemm('N', 'N', 2, 1, 2, 1.0, a, 3, b, 2, 0.0, c, 3);
    EXPECT_EQ(23, c[0]);
    EXPECT_EQ(34, c[1]);
    EXPECT_EQ(77, c[2]);
}

TEST(BlasAbi, RectangularLuWritesOnlyTwoPivots)
{
    double a[] = {1, 4, 2, 5, 3, 6};
    BlasInt pivots[] = {0, 0, 77};
    BlasInt info = -1;
    container::lapackConnector::getrf(2, 3, a, 2, pivots, info);
    EXPECT_EQ(0, info);
    EXPECT_EQ(2, pivots[0]);
    EXPECT_EQ(2, pivots[1]);
    EXPECT_EQ(77, pivots[2]);
}

TEST(BlasAbi, BlacsByValueArgumentsUseMathIntegerWidth)
{
    using Send = void (*)(BlasInt, char*, char*, BlasInt, BlasInt, double*, BlasInt);
    using Receive = void (*)(BlasInt, char*, char*, BlasInt, BlasInt, double*, BlasInt, BlasInt, BlasInt);
    EXPECT_TRUE((std::is_same<decltype(&Cdgebs2d), Send>::value));
    EXPECT_TRUE((std::is_same<decltype(&Cdgebr2d), Receive>::value));
    EXPECT_TRUE((std::is_same<decltype(&Cblacs_gridexit), void (*)(BlasInt)>::value));
}

TEST(BlasAbi, GridContextFitsDescriptor)
{
    const int lowest = std::numeric_limits<int>::min();
    const int highest = std::numeric_limits<int>::max();
    EXPECT_EQ(-1, BlacsConnector::checked_grid_context(-1));
    EXPECT_EQ(lowest, BlacsConnector::checked_grid_context(lowest));
    EXPECT_EQ(highest, BlacsConnector::checked_grid_context(highest));
#ifdef MKL_ILP64
    EXPECT_THROW(BlacsConnector::checked_grid_context(static_cast<BlasInt>(lowest) - 1), std::overflow_error);
#endif
}
