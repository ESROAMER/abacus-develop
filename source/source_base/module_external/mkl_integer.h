#ifndef ABACUS_MKL_INTEGER_H
#define ABACUS_MKL_INTEGER_H

// Private to the generated ILP64 translation units. Application and MPI
// integers keep the ABI of the original ABACUS and LibRI declarations.
#include <mkl_cblas.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
struct Input
{
    explicit Input(const int* input) : value(input ? *input : 0), present(input != nullptr) {}
    operator MKL_INT*() { return present ? &value : nullptr; }
    MKL_INT value;
    bool present;
};

int narrow(MKL_INT value)
{
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
    {
        throw std::overflow_error("MKL result exceeds the ABACUS int interface");
    }
    return static_cast<int>(value);
}

std::size_t extent(MKL_INT n)
{
    return n > 0 ? static_cast<std::size_t>(n) : 0;
}

void copy_out(const MKL_INT* src, std::size_t size, int* dst)
{
    for (std::size_t i = 0; i < size; ++i)
    {
        dst[i] = narrow(src[i]);
    }
}

// A query and an unused argument require only a valid dummy address.
class IntegerBuffer
{
  public:
    explicit IntegerBuffer(std::size_t count) : count_(count)
    {
        if (count > 1) storage_.resize(count);
    }
    MKL_INT* data() { return storage_.empty() ? &one_ : storage_.data(); }
    std::size_t size() const { return count_; }
  private:
    std::size_t count_;
    std::vector<MKL_INT> storage_;
    MKL_INT one_ = 0;
};

bool vectors(char job)
{
    return job == 'V' || job == 'v';
}

#ifdef ABACUS_MKL_CLUSTER
struct Layout
{
    Layout(MKL_INT rows, MKL_INT cols, MKL_INT ld)
        : rows(extent(rows)), cols(extent(cols)), ld(extent(ld)), offset(0) {}
    std::size_t rows;
    std::size_t cols;
    std::size_t ld;
    std::size_t offset;
};

class IntegerMatrix
{
  public:
    explicit IntegerMatrix(const Layout& shape) : shape_(shape)
    {
        if (shape.rows && shape.cols)
        {
            storage_.resize(shape.offset + (shape.cols - 1) * shape.ld + shape.rows);
        }
    }
    MKL_INT* data() { return storage_.empty() ? &dummy_ : storage_.data(); }
    void read(const int* src)
    {
        if (storage_.empty()) return;
        for (std::size_t j = 0; j < shape_.cols; ++j)
        {
            const std::size_t start = shape_.offset + j * shape_.ld;
            std::copy_n(src + start, shape_.rows, data() + start);
        }
    }
    void write(int* dst)
    {
        if (storage_.empty()) return;
        for (std::size_t j = 0; j < shape_.cols; ++j)
        {
            const std::size_t start = shape_.offset + j * shape_.ld;
            copy_out(data() + start, shape_.rows, dst + start);
        }
    }

  private:
    Layout shape_;
    std::vector<MKL_INT> storage_;
    MKL_INT dummy_ = 0;
};

struct Grid
{
    explicit Grid(const int* desc)
    {
        Cblacs_gridinfo(desc[1], &rows, &cols, &row, &col);
    }
    MKL_INT rows;
    MKL_INT cols;
    MKL_INT row;
    MKL_INT col;
};

MKL_INT local_count(MKL_INT length, MKL_INT block, MKL_INT rank, MKL_INT source, MKL_INT size)
{
    return numroc_(&length, &block, &rank, &source, &size);
}

std::size_t pivot_size(const int* desc)
{
    if (desc[1] < 0 || desc[4] <= 0) return 1;
    const Grid grid(desc);
    if (grid.row < 0 || grid.rows <= 0) return 1;
    return extent(local_count(desc[2], desc[4], grid.row, desc[6], grid.rows) + desc[4]);
}

std::size_t cluster_size(const int* desc)
{
    if (desc[1] < 0) return 1;
    const Grid grid(desc);
    return 2 * extent(grid.rows) * extent(grid.cols);
}

// P?GEMR2D may use different grids. Off-grid ranks have no local matrix.
// Convert only the part of the local block-cyclic matrix selected by IA/JA.
Layout local_block(const int* desc, MKL_INT ia, MKL_INT ja, MKL_INT rows, MKL_INT cols)
{
    if (desc[1] < 0 || rows <= 0 || cols <= 0) return Layout(0, 0, 0);
    const Grid grid(desc);
    if (grid.row < 0 || grid.col < 0) return Layout(0, 0, 0);
    const MKL_INT first_row = local_count(ia - 1, desc[4], grid.row, desc[6], grid.rows);
    const MKL_INT first_col = local_count(ja - 1, desc[5], grid.col, desc[7], grid.cols);
    const MKL_INT end_row = local_count(ia - 1 + rows, desc[4], grid.row, desc[6], grid.rows);
    const MKL_INT end_col = local_count(ja - 1 + cols, desc[5], grid.col, desc[7], grid.cols);
    Layout result(end_row - first_row, end_col - first_col, desc[8]);
    result.offset = extent(first_col) * result.ld + extent(first_row);
    return result;
}
#endif
} // namespace
#endif
