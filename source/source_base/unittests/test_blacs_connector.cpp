#include "source_base/module_external/blacs_connector.h"

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <vector>

TEST(BlacsConnector, StridedIntegerBroadcastAndSum)
{
    int rank = 0;
    int size = 0;
    BlacsConnector::pinfo(rank, size);

    // Reverse the rank order. Every second map entry is padding.
    std::vector<int> map(2 * size, -1);
    for (int col = 0; col < size; ++col)
    {
        map[2 * col] = size - 1 - col;
    }
    int context = -1;
    BlacsConnector::get(-1, 0, context);
    BlacsConnector::gridmap(context, map.data(), 2, 1, size);
    int rows = 0;
    int cols = 0;
    int row = -1;
    int col = -1;
    BlacsConnector::gridinfo(context, rows, cols, row, col);
    EXPECT_EQ(1, rows);
    EXPECT_EQ(size, cols);
    EXPECT_EQ(0, row);
    EXPECT_EQ(size - 1 - rank, col);

    char scope[] = "All";
    char top[] = " ";
    // Distinct padding on each process detects accidental copying on receive.
    const int guard = 70 + rank;
    const std::array<int, 6> expected = {{-2, 5, guard, 11, -7, -guard}};
    std::array<int, 6> data = {{0, 0, guard, 0, 0, -guard}};
    if (col == 0)
    {
        data = expected;
        Cigebs2d(context, scope, top, 2, 2, data.data(), 3);
    }
    else
    {
        Cigebr2d(context, scope, top, 2, 2, data.data(), 3, 0, 0);
    }
    EXPECT_EQ(expected, data);

    for (const bool all : {true, false})
    {
        auto result = data;
        result[0] = rank;
        const int dest_col = all ? -1 : size - 1;
        Cigsum2d(context, scope, top, 2, 2, result.data(), 3, all ? -1 : 0, dest_col);
        EXPECT_EQ(guard, result[2]);
        EXPECT_EQ(-guard, result[5]);
        if (all || col == dest_col)
        {
            const std::array<int, 6> sum = {{size * (size - 1) / 2, 5 * size, guard, 11 * size, -7 * size, -guard}};
            EXPECT_EQ(sum, result);
        }
    }
    Cblacs_gridexit(context);
}

TEST(BlacsConnector, QueryWritesExactlyTheRequestedValues)
{
    int rank = 0;
    int size = 0;
    BlacsConnector::pinfo(rank, size);
    BlasInt grid = Csys2blacs_handle(MPI_COMM_WORLD);
    char order = 'R';
    Cblacs_gridinit(&grid, &order, 1, size);
    const int context = BlacsConnector::checked_grid_context(grid);
    constexpr int guard = -127;

    for (const int what : {0, 1, 10})
    {
        std::array<BlasInt, 2> native = {{-101, -102}};
        Cblacs_get(grid, what, native.data());
        std::array<int, 4> actual = {{guard, -101, -102, guard}};
        Cblacs_get(context, what, &actual[1]);
        EXPECT_EQ(guard, actual.front());
        EXPECT_EQ(native[0], actual[1]);
        EXPECT_EQ(guard, actual.back());

        int scalar = guard;
        if (what == 1)
        {
            EXPECT_EQ(native[1], actual[2]);
            EXPECT_THROW(BlacsConnector::get(context, what, scalar), std::invalid_argument);
            EXPECT_EQ(guard, scalar);
        }
        else
        {
            EXPECT_EQ(-102, actual[2]);
            BlacsConnector::get(context, what, scalar);
            EXPECT_EQ(native[0], scalar);
        }
    }
    Cblacs_gridexit(grid);
}
