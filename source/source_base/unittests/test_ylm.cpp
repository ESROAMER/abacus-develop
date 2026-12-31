#include "source_base/ylm.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace
{
using Point = std::array<double, 3>;
using Hessians = std::vector<std::vector<double>>;

void check_hessian(int lmax, const Point& point)
{
    const int count = (lmax + 1) * (lmax + 1);
    Hessians hessian;
    ModuleBase::Ylm::hes_rl_sph_harm(lmax, point[0], point[1], point[2], hessian);
    ASSERT_EQ(hessian.size(), count);
    const int packed[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int index = 0; index < count; ++index)
    {
        ASSERT_EQ(hessian[index].size(), 6u);
        const std::vector<double>& row = hessian[index];
        const double trace = row[0] + row[3] + row[5];
        EXPECT_NEAR(trace, 0., 1.e-10) << index;
    }
    // The centered six-point stencil differentiates polynomials through
    // degree six exactly. A solid harmonic of order l is a polynomial of degree l.
    const double h = 1. / 32.;
    const double weights[] = {45., -9., 1.};
    for (int axis = 0; axis < 3; ++axis)
    {
        std::vector<double> derivative(3 * count, 0.);
        for (int offset = 1; offset <= 3; ++offset)
        {
            for (int sign : {-1, 1})
            {
                Point x = point;
                x[axis] += sign * offset * h;
                std::vector<double> value(count);
                std::vector<double> grad(3 * count);
                ModuleBase::Ylm::grad_rl_sph_harm(lmax, x[0], x[1], x[2], value.data(), grad.data());
                for (int j = 0; j < 3 * count; ++j)
                {
                    derivative[j] += sign * weights[offset - 1] * grad[j];
                }
            }
        }
        for (int index = 0; index < count; ++index)
        {
            for (int other = 0; other < 3; ++other)
            {
                const double expected = derivative[3 * index + other] / (60. * h);
                const double actual = hessian[index][packed[axis][other]];
                const double tolerance = 2.e-11 * std::max(1., std::abs(expected));
                EXPECT_NEAR(actual, expected, tolerance) << "lm=" << index << " axes=" << axis << other;
            }
        }
    }
}

TEST(SolidHarmonics, FollowsTheSignsOfTheRealBasis)
{
    Hessians hessian;
    ModuleBase::Ylm::hes_rl_sph_harm(2, 0., 0., 0., hessian);
    const double c = std::sqrt(15. / (4. * std::acos(-1.)));
    EXPECT_NEAR(hessian[5][2], -c, 1.e-14); // xz
    EXPECT_NEAR(hessian[6][4], -c, 1.e-14); // yz
    EXPECT_NEAR(hessian[8][1], c, 1.e-14);  // xy
}

TEST(SolidHarmonics, EveryOrderAndCartesianComponent)
{
    for (int l = 0; l <= 6; ++l)
    {
        SCOPED_TRACE(l);
        check_hessian(l, {{0.37, -0.83, 1.19}});
    }
    check_hessian(6, {{0., 0., 0.}});
    check_hessian(6, {{0., 0.73, 0.}});
    check_hessian(6, {{-1.13, 0., -.47}});
}
} // namespace
