#include "source_base/module_container/base/third_party/blas.h"
#include "source_base/module_container/base/third_party/lapack.h"
#include "gtest/gtest.h"
#include <array>
#ifdef __MPI
#include "source_base/module_external/blacs_connector.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/parallel_common.h"
#include <vector>
#endif

TEST(MathInteger, BatchedGemvUsesIndependentIntegerStrides)
{
    double identity[] = {1, 0, 0, 1};
    double input[] = {7, -99, 11};
    double output[] = {0, 0};
    double* matrices[] = {identity};
    double* x[] = {input};
    double* y[] = {output};
    container::BlasConnector::gemv_batched('N', 2, 2, 1.0, matrices, 2, x, 2, 0.0, y, 1, 1);
    EXPECT_DOUBLE_EQ(output[0], 7);
    EXPECT_DOUBLE_EQ(output[1], 11);
}

TEST(MathInteger, PivotAndQueryWriteOnlyTheDeclaredOutputs)
{
    const MathInt n = 2;
    const MathInt query = -1;
    const MathInt lwork = 16;
    double a[] = {0, 2, 1, 0};
    std::array<MathInt, 4> pivots = {{-7, -7, -7, -7}};
    MathInt info = -1;
    dgetrf_(&n, &n, a, &n, pivots.data() + 1, &info);
    ASSERT_EQ(info, 0);
    EXPECT_EQ(pivots[1], 2);
    const std::array<MathInt, 4> saved = pivots;
    double work[16] = {};
    dgetri_(&n, a, &n, pivots.data() + 1, work, &query, &info);
    ASSERT_EQ(info, 0);
    EXPECT_EQ(pivots, saved);
    EXPECT_GT(work[0], 0);
    dgetri_(&n, a, &n, pivots.data() + 1, work, &lwork, &info);
    ASSERT_EQ(info, 0);
    EXPECT_DOUBLE_EQ(a[1], 1.0);
    EXPECT_DOUBLE_EQ(a[2], 0.5);
    EXPECT_EQ(pivots.front(), -7);
    EXPECT_EQ(pivots.back(), -7);
}

TEST(MathInteger, SelectedGeneralizedEigenpairs)
{
    const MathInt one = 1;
    const MathInt n = 3;
    const MathInt two = 2;
    const char vectors = 'V';
    const char indices = 'I';
    const char upper = 'U';
    const double zero = 0;
    double a[] = {2,0,0, 0,6,0, 0,0,12};
    double b[] = {1,0,0, 0,2,0, 0,0,3};
    double w[3] = {};
    double z[9] = {};
    double work[128] = {};
    std::array<MathInt, 17> iw{};
    std::array<MathInt, 5> fail = {{-7, -7, -7, -7, -7}};
    MathInt found = 0;
    MathInt info = -1;
    for (const MathInt lwork : {-1, 128})
    {
        dsygvx_(&one, &vectors, &indices, &upper, &n, a, &n, b, &n, &zero, &zero,
                &two, &n, &zero, &found, w, z, &n, work, &lwork, iw.data()+1, fail.data()+1, &info);
        ASSERT_EQ(info, 0);
        if (lwork == -1)
        {
            EXPECT_GT(work[0], 0);
            EXPECT_EQ(fail[1], -7);
        }
    }
    EXPECT_EQ(found, 2);
    EXPECT_NEAR(w[0], 3, 1e-12);
    EXPECT_NEAR(w[1], 4, 1e-12);
    EXPECT_EQ(fail.front(), -7);
    EXPECT_EQ(fail.back(), -7);
}

#ifdef MKL_ILP64
TEST(MathInteger, NativeLeadingDimensionExceeds32Bits)
{
    using Integer = container::BlasConnector::Integer;
    static_assert(sizeof(Integer) == 8, "oneMKL ILP64 requires 64-bit INTEGER");
    // Only element (1,1) is accessed. Narrowing LDA to 32 bits gives zero.
    const Integer lda = Integer(1) << 32;
    const double a = 3;
    const double b = 4;
    double c = 1;
    container::BlasConnector::gemm('N', 'N', 1, 1, 1, 1.0, &a, lda, &b, lda, 1.0, &c, lda);
    EXPECT_DOUBLE_EQ(c, 13);
#ifdef __MPI
    const Integer one = 1;
    const Integer zero = 0;
    EXPECT_EQ(lda, numroc_(&lda, &one, &zero, &zero, &one));
#endif
}
#endif

#ifdef __MPI
TEST(MathInteger, RedistributesOnlyTheSelectedIntegerSubmatrix)
{
    const MathInt size = Parallel_Common::comm_size(MPI_COMM_WORLD);
    MathInt handle = Csys2blacs_handle(MPI_COMM_WORLD);
    char order[] = "R";
    Cblacs_gridinit(&handle, order, 1, size);
    const MathInt context = handle;
    MathInt npcol = 0;
    MathInt nprow = 0;
    MathInt myrow = 0;
    MathInt mycol = 0;
    Cblacs_gridinfo(context, &nprow, &npcol, &myrow, &mycol);

    const MathInt rows = 5;
    const MathInt cols = 2 * size + 1;
    const MathInt block = 2;
    const MathInt stride = 7;
    const MathInt zero = 0;
    const MathInt local_cols = numroc_(&cols, &block, &mycol, &zero, &npcol);
    std::array<MathInt, 9> desc{};
    MathInt info = -1;
    descinit_(desc.data(), &rows, &cols, &block, &block, &zero, &zero, &context, &stride, &info);
    EXPECT_EQ(info, 0);

    std::vector<int> src(stride * local_cols, -99);
    std::vector<int> dst(src.size(), -77);
    for (int j = 0; j < local_cols; ++j)
    {
        const MathInt global_col = (j / block * size + mycol) * block + j % block;
        for (int i = 0; i < rows; ++i) src[j * stride + i] = 100 * global_col + i;
    }
    // Fortran indices. The shift crosses block owners and leaves padding untouched.
    Cpxgemr2d(2, cols - 1, src.data(), 2, 2, desc.data(), dst.data(), 3, 1, desc.data(), context);
    for (int j = 0; j < local_cols; ++j)
    {
        const MathInt global_col = (j / block * size + mycol) * block + j % block;
        for (int i = 0; i < stride; ++i)
        {
            const bool copied = global_col < cols - 1 && i >= 2 && i < 4;
            const MathInt expected = copied ? 100 * (global_col + 1) + i - 1 : -77;
            EXPECT_EQ(dst[j * stride + i], expected);
        }
    }
    Cblacs_gridexit(context);
}

#endif
