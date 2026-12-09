// Refactored according to diago_scalapack
// This code will be futher refactored to remove the dependency of psi and hamilt
#include "diago_lapack.h"

#include "source_base/module_external/lapack_connector.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"

#include <cstring>

namespace hsolver
{
namespace
{
template <typename T>
void check_lapack_layout(const ModuleBase::MatrixBlock<T>& h_mat,
                         const ModuleBase::MatrixBlock<T>& s_mat,
                         const std::size_t n)
{
    if (h_mat.row != n || h_mat.col != n || s_mat.row != n || s_mat.col != n)
    {
        ModuleBase::WARNING_QUIT(
            "DiagoLapack",
            "The LAPACK eigensolver requires replicated " + std::to_string(n) + " x "
                + std::to_string(n) + " Hamiltonian and overlap matrices, but received "
                + std::to_string(h_mat.row) + " x " + std::to_string(h_mat.col)
                + " local blocks. Please use ScaLAPACK or ELPA for distributed matrices.");
    }
}
// Keep the diagnostics consumed by DiagoLapack::post_processing in their public int format.
template <class Integer>
std::pair<int, std::vector<int>> selected_eigen_result(Integer info, Integer found, const std::vector<Integer>& ifail)
{
    const int status = static_cast<int>(info);
    if (info <= 0) {
        return {status, {}};
    }
    if (info & 1) {
        return {status, std::vector<int>(ifail.begin(), ifail.end())};
    }
    if (info & 2) {
        return {status, {0, 0}}; // Serial LAPACK has no ScaLAPACK cluster indices.
    }
    if (info & 4) {
        return {status, {static_cast<int>(found), 0}};
    }
    if (info & 16) {
        return {status, std::vector<int>(ifail.begin(), ifail.end())};
    }
    throw std::runtime_error("info = " + std::to_string(info) + ".\n" + __FILE__ + " line " + std::to_string(__LINE__));
}
} // namespace
template <>
void DiagoLapack<double>::diag(ModuleBase::MatrixBlock<double>& h_mat,
                               ModuleBase::MatrixBlock<double>& s_mat,
                               psi::Psi<double>& psi,
                               Real* eigenvalue_in)
{
    ModuleBase::TITLE("DiagoLapack", "diag");
    assert(h_mat.col == s_mat.col && h_mat.row == s_mat.row && h_mat.desc == s_mat.desc);
    std::vector<double> eigen(this->nlocal, 0.0);
    check_lapack_layout(h_mat, s_mat, eigen.size());

    // Diag
    this->dsygvx_diag(h_mat.col, h_mat.row, h_mat.p, s_mat.p, eigen.data(), psi);
    // Copy result
    const int inc = 1;
    BlasConnector::copy(this->nbands, eigen.data(), inc, eigenvalue_in, inc);
}

template <>
void DiagoLapack<std::complex<double>>::diag(ModuleBase::MatrixBlock<std::complex<double>>& h_mat,
                                             ModuleBase::MatrixBlock<std::complex<double>>& s_mat,
                                             psi::Psi<std::complex<double>>& psi,
                                             Real* eigenvalue_in)
{
    ModuleBase::TITLE("DiagoLapack", "diag");
    assert(h_mat.col == s_mat.col && h_mat.row == s_mat.row && h_mat.desc == s_mat.desc);
    std::vector<double> eigen(this->nlocal, 0.0);
    check_lapack_layout(h_mat, s_mat, eigen.size());
    this->zhegvx_diag(h_mat.col, h_mat.row, h_mat.p, s_mat.p, eigen.data(), psi);
    const int inc = 1;
    BlasConnector::copy(this->nbands, eigen.data(), inc, eigenvalue_in, inc);
}

#ifdef __MPI
 template<>
    void DiagoLapack<double>::diag_pool(ModuleBase::MatrixBlock<double>& h_mat,
    ModuleBase::MatrixBlock<double>& s_mat,
    psi::Psi<double>& psi,
    Real* eigenvalue_in,
    MPI_Comm& comm)
{
    ModuleBase::TITLE("DiagoLapack", "diag_pool");
    assert(h_mat.col == s_mat.col && h_mat.row == s_mat.row && h_mat.desc == s_mat.desc);
    std::vector<double> eigen(this->nlocal, 0.0);
    check_lapack_layout(h_mat, s_mat, eigen.size());
    this->dsygvx_diag(h_mat.col, h_mat.row, h_mat.p, s_mat.p, eigen.data(), psi);
    const int inc = 1;
    BlasConnector::copy(this->nbands, eigen.data(), inc, eigenvalue_in, inc);
}
    template<>
    void DiagoLapack<std::complex<double>>::diag_pool(ModuleBase::MatrixBlock<std::complex<double>>& h_mat,
    ModuleBase::MatrixBlock<std::complex<double>>& s_mat,
    psi::Psi<std::complex<double>>& psi,
    Real* eigenvalue_in,
    MPI_Comm& comm)
{
    ModuleBase::TITLE("DiagoLapack", "diag_pool");
    assert(h_mat.col == s_mat.col && h_mat.row == s_mat.row && h_mat.desc == s_mat.desc);
    std::vector<double> eigen(this->nlocal, 0.0);
    check_lapack_layout(h_mat, s_mat, eigen.size());
    this->zhegvx_diag(h_mat.col, h_mat.row, h_mat.p, s_mat.p, eigen.data(), psi);
    const int inc = 1;
    BlasConnector::copy(this->nbands, eigen.data(), inc, eigenvalue_in, inc);
}
#endif

template <typename T>
std::pair<int, std::vector<int>> DiagoLapack<T>::dsygvx_once(const int ncol,
                                const int nrow,
                                const double* const h_mat,
                                const double* const s_mat,
                                double* const ekb,
                                psi::Psi<double>& wfc_2d) const
{
    ModuleBase::matrix h_tmp(ncol, nrow, false);
    memcpy(h_tmp.c, h_mat, sizeof(double) * ncol * nrow);
    ModuleBase::matrix s_tmp(ncol, nrow, false);
    memcpy(s_tmp.c, s_mat, sizeof(double) * ncol * nrow);

    const char jobz = 'V', range = 'I', uplo = 'U';
    const MathInt itype = 1;
    const MathInt il = 1;
    const MathInt iu = this->nbands;
    MathInt M = 0;
    MathInt lwork = -1;
    MathInt info = 0;
    double vl = 0, vu = 0;
    const double abstol = LAPACK_ABSTOL;
    std::vector<double> work(3, 0);
    std::vector<MathInt> iwork(1, 0);
    std::vector<MathInt> ifail(this->nlocal, 0);

    const MathInt n = this->nlocal;
    const auto solve = [&]() {
        dsygvx_(&itype, &jobz, &range, &uplo, &n, h_tmp.c, &n, s_tmp.c, &n, &vl, &vu,
            &il, &iu, &abstol, &M, ekb, wfc_2d.get_pointer(), &n, work.data(), &lwork,
            iwork.data(), ifail.data(), &info);
    };
    solve();
    if (info) {
        throw std::runtime_error("info = " + ModuleBase::GlobalFunc::TO_STRING(info) + ".\n"
                                 + std::string(__FILE__) + " line "
                                 + std::to_string(__LINE__));
    }

    // Query returned optimal lwork in work[0]
    lwork = static_cast<MathInt>(work[0]);
    work.resize(std::max<MathInt>(lwork, 3), 0);
    // LAPACK integer workspace: use conservative size (5*N)
    iwork.resize(std::max<std::size_t>(1, 5 * static_cast<std::size_t>(n)));

    solve();

    return selected_eigen_result(info, M, ifail);
}

template <typename T>
std::pair<int, std::vector<int>> DiagoLapack<T>::zhegvx_once(const int ncol,
                                const int nrow,
                                const std::complex<double>* const h_mat,
                                const std::complex<double>* const s_mat,
                                double* const ekb,
                                psi::Psi<std::complex<double>>& wfc_2d) const
{
#ifdef __DSP
    using SolverInt = int; // C_PACK uses its own 32-bit ABI.
#else
    using SolverInt = MathInt;
#endif
    ModuleBase::ComplexMatrix h_tmp(ncol, nrow, false);
    memcpy(h_tmp.c, h_mat, sizeof(std::complex<double>) * ncol * nrow);
    ModuleBase::ComplexMatrix s_tmp(ncol, nrow, false);
    memcpy(s_tmp.c, s_mat, sizeof(std::complex<double>) * ncol * nrow);

    const char jobz = 'V', range = 'I', uplo = 'U';
    const SolverInt itype = 1;
    const SolverInt il = 1;
    const SolverInt iu = this->nbands;
    SolverInt M = 0;
    SolverInt lwork = -1;
    std::size_t lrwork = 0;
    SolverInt info = 0;
    const double abstol = LAPACK_ABSTOL;
    
    const double vl = 0, vu = 0;
    std::vector<std::complex<double>> work(1, 0);
    std::vector<double> rwork(3, 0);
    std::vector<SolverInt> iwork(1, 0);
    std::vector<SolverInt> ifail(this->nlocal, 0);

    const SolverInt n = this->nlocal;
    const auto solve = [&]() {
#ifdef __DSP
        cpack_zhegvx_driver(
#else
        zhegvx_(
#endif
            &itype, &jobz, &range, &uplo, &n, h_tmp.c, &n, s_tmp.c, &n, &vl, &vu,
            &il, &iu, &abstol, &M, ekb, wfc_2d.get_pointer(), &n, work.data(), &lwork,
            rwork.data(), iwork.data(), ifail.data(), &info);
    };
    solve();
    if (info) {
        throw std::runtime_error("info=" + ModuleBase::GlobalFunc::TO_STRING(info) + ". "
                                 + std::string(__FILE__) + " line "
                                 + std::to_string(__LINE__));
    }

    // Query returned optimal lwork in work[0]
    lwork = static_cast<SolverInt>(work[0].real());
    work.resize(std::max<SolverInt>(lwork, 1), 0);
    // rwork: choose conservative size. Use baseline 7*N plus degeneracy margin
    lrwork = std::max<std::size_t>(3, (7 + static_cast<std::size_t>(this->degeneracy_max)) * n);
    rwork.resize(lrwork, 0);
    // LAPACK integer workspace: use conservative size (5*N)
    iwork.resize(std::max<std::size_t>(1, 5 * static_cast<std::size_t>(n)));

    solve();

    return selected_eigen_result(info, M, ifail);
}

template <typename T>
void DiagoLapack<T>::dsygvx_diag(const int ncol,
                                 const int nrow,
                                 const double* const h_mat,
                                 const double* const s_mat,
                                 double* const ekb,
                                 psi::Psi<double>& wfc_2d)
{
    while (true)
    {
        const std::pair<int, std::vector<int>> info_vec = dsygvx_once(ncol, nrow, h_mat, s_mat, ekb, wfc_2d);
        post_processing(info_vec.first, info_vec.second);
        if (info_vec.first == 0) {
            break;
        }
    }
}

template <typename T>
void DiagoLapack<T>::zhegvx_diag(const int ncol,
                                 const int nrow,
                                 const std::complex<double>* const h_mat,
                                 const std::complex<double>* const s_mat,
                                 double* const ekb,
                                 psi::Psi<std::complex<double>>& wfc_2d)
{
    while (true)
    {
        const std::pair<int, std::vector<int>> info_vec = zhegvx_once(ncol, nrow, h_mat, s_mat, ekb, wfc_2d);
        post_processing(info_vec.first, info_vec.second);
        if (info_vec.first == 0) {
            break;
        }
    }
}

template <typename T>
void DiagoLapack<T>::post_processing(const int info, const std::vector<int>& vec)
{
    const std::string str_info = "info = " + ModuleBase::GlobalFunc::TO_STRING(info) + ".\n";
    const std::string str_FILE
        = std::string(__FILE__) + " line " + std::to_string(__LINE__) + ".\n";
    const std::string str_info_FILE = str_info + str_FILE;

    if (info == 0)
    {
        return;
    }
    else if (info < 0)
    {
        const int info_negative = -info;
        const std::string str_index
            = (info_negative > 100)
                  ? ModuleBase::GlobalFunc::TO_STRING(info_negative / 100) + "-th argument "
                        + ModuleBase::GlobalFunc::TO_STRING(info_negative % 100) + "-entry is illegal.\n"
                  : ModuleBase::GlobalFunc::TO_STRING(info_negative) + "-th argument is illegal.\n";
        throw std::runtime_error(str_info_FILE + str_index);
    }
    else if (info % 2)
    {
        std::string str_ifail = "ifail = ";
        for (const int i: vec) {
            str_ifail += ModuleBase::GlobalFunc::TO_STRING(i) + " ";
        }
        throw std::runtime_error(str_info_FILE + str_ifail);
    }
    else if (info / 2 % 2)
    {
        int degeneracy_need = 0;
        // `vec` is iclustr, holding one [begin, end] pair per process
        for (std::size_t irank = 0; 2 * irank + 1 < vec.size(); ++irank) {
            degeneracy_need = std::max(degeneracy_need, vec[2 * irank + 1] - vec[2 * irank]);
        }
        if (degeneracy_need <= this->degeneracy_max)
        {
            throw std::runtime_error(
                str_info_FILE + "degeneracy_need = " + ModuleBase::GlobalFunc::TO_STRING(degeneracy_need) + ".\n"
                + "degeneracy_saved = " + ModuleBase::GlobalFunc::TO_STRING(this->degeneracy_max) + ".\n");
        }
        else
        {
            this->degeneracy_max = degeneracy_need;
            return;
        }
    }
    else if (info / 4 % 2)
    {
        const std::string str_M = "M = " + ModuleBase::GlobalFunc::TO_STRING(vec[0]) + ".\n";
        const std::string str_NZ = "NZ = " + ModuleBase::GlobalFunc::TO_STRING(vec[1]) + ".\n";
        const std::string str_NBANDS = "nbands = " + ModuleBase::GlobalFunc::TO_STRING(this->nbands) + ".\n";
        throw std::runtime_error(str_info_FILE + str_M + str_NZ + str_NBANDS);
    }
    else if (info / 16 % 2)
    {
        const std::string str_npos = "not positive definite = " + ModuleBase::GlobalFunc::TO_STRING(vec[0]) + ".\n";
        throw std::runtime_error(str_info_FILE + str_npos);
    }
    else
    {
        throw std::runtime_error(str_info_FILE);
    }
}
} // namespace hsolver
