#include "source_base/module_container/base/third_party/lapack.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <complex>

// The native and compatibility paths must agree on queries, subset selection,
// and writeback. Guards catch writes past caller-owned INTEGER workspace.
template <class T, class Integer>
static void check_selected_eigenpairs()
{
    using Real = decltype(std::real(T{}));
    constexpr int n = 3;
    for (bool generalized : {false, true})
    {
        std::array<T, n*n> a = {{2,0,0, 0,6,0, 0,0,12}};
        std::array<T, n*n> b = {{1,0,0, 0,2,0, 0,0,3}};
        std::array<T, n*n> z{};
        std::array<Real, n> w{};
        std::array<Real, 7*n> rwork{};
        std::array<T, 128> work{};
        std::array<Integer, 5*n+2> iwork{};
        std::array<Integer, n+2> ifail{};
        for (bool query : {true, false})
        {
            iwork.fill(-99);
            ifail.fill(-77);
            Integer info = -91;
            const int lwork = query ? -1 : static_cast<int>(work.size());
            if (generalized)
            {
                container::lapackConnector::hegvx(1, 'V', 'I', 'U', n, a.data(), n, b.data(), n,
                    Real(0), Real(0), 2, 3, Real(0), 0, w.data(), z.data(), n, work.data(), lwork,
                    rwork.data(), iwork.data()+1, ifail.data()+1, info);
            }
            else
            {
                container::lapackConnector::heevx('V', 'I', 'U', n, a.data(), n, Real(0), Real(0),
                    2, 3, Real(0), 0, w.data(), z.data(), n, work.data(), lwork,
                    rwork.data(), iwork.data()+1, ifail.data()+1, info);
            }
            ASSERT_EQ(0, info);
            EXPECT_EQ(-99, iwork.front());
            EXPECT_EQ(-99, iwork.back());
            EXPECT_EQ(-77, ifail.front());
            EXPECT_EQ(-77, ifail.back());
            if (query)
            {
                EXPECT_GT(std::real(work[0]), 0);
                EXPECT_TRUE(std::all_of(ifail.begin(), ifail.end(), [](Integer v) { return v == -77; }));
            }
            else
            {
                EXPECT_NEAR(generalized ? 3 : 6, w[0], 1e-5);
                EXPECT_NEAR(generalized ? 4 : 12, w[1], 1e-5);
                const Real diagonal[] = {2, 6, 12};
                for (int j = 0; j < 2; ++j)
                {
                    Real norm = 0;
                    for (int i = 0; i < n; ++i)
                    {
                        const Real metric = generalized ? Real(i + 1) : Real(1);
                        const T v = z[i + j * n];
                        EXPECT_NEAR(0, std::abs((diagonal[i] - w[j] * metric) * v), 1e-5);
                        norm += metric * std::norm(v);
                    }
                    EXPECT_NEAR(1, norm, 1e-5);
                }
            }
        }
        if (generalized)
        {
            b.fill(T{});
            b[0] = T(-1);
            Integer info = 0;
            container::lapackConnector::hegvx(1, 'N', 'A', 'U', n, a.data(), n, b.data(), n,
                Real(0), Real(0), 1, n, Real(0), 0, w.data(), z.data(), n, work.data(), 128,
                rwork.data(), iwork.data()+1, nullptr, info);
            EXPECT_EQ(n + 1, info); // The first leading minor of B is not positive definite.
        }
    }
}
TEST(LapackSelected, NativeWorkspaces)
{
    check_selected_eigenpairs<float, BlasInt>();
    check_selected_eigenpairs<double, BlasInt>();
    check_selected_eigenpairs<std::complex<float>, BlasInt>();
    check_selected_eigenpairs<std::complex<double>, BlasInt>();
}
#ifdef MKL_ILP64
TEST(LapackSelected, LegacyIntWorkspaces)
{
    check_selected_eigenpairs<float, int>();
    check_selected_eigenpairs<double, int>();
    check_selected_eigenpairs<std::complex<float>, int>();
    check_selected_eigenpairs<std::complex<double>, int>();
}
#endif
