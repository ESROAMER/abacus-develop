#include "source_hsolver/kernels/hegvd_op.h"
#include "source_base/module_container/base/third_party/lapack.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace lapackConnector = container::lapackConnector; // see "source_base/module_container/base/third_party/lapack.h"

namespace hsolver
{
// hegvd and sygvd; dn for dense?
template <typename T>
struct hegvd_op<T, base_device::DEVICE_CPU>
{
    using Real = typename GetTypeReal<T>::type;
    void operator()(const base_device::DEVICE_CPU* d,
                    const int nstart,
                    const int ldh,
                    const T* hcc,
                    T* scc,
                    Real* eigenvalue,
                    T* vcc)
    {
        for (int i = 0; i < nstart * ldh; i++)
        {
            vcc[i] = hcc[i];
        }
        int info = 0;
        // SYGVD needs more WORK than HEGVD when eigenvectors are requested.
        const bool real_problem = std::is_same<T, Real>::value;
        int lwork = real_problem ? 1 + 6 * nstart + 2 * nstart * nstart : 2 * nstart + nstart * nstart;
        T* work = new T[lwork];
        std::fill(work, work + lwork, T(0));

        int lrwork = 1 + 5 * nstart + 2 * nstart * nstart;
        Real* rwork = new Real[lrwork];
        std::fill(rwork, rwork + lrwork, Real(0));

        int liwork = 3 + 5 * nstart;
        int* iwork = new int[liwork];
        std::fill(iwork, iwork + liwork, 0);

        //===========================
        // calculate all eigenvalues
        //===========================
        lapackConnector::hegvd(1,
                                'V',
                                'U',
                                nstart,
                                vcc,
                                ldh,
                                scc,
                                ldh,
                                eigenvalue,
                                work,
                                lwork,
                                rwork,
                                lrwork,
                                iwork,
                                liwork,
                                info);

        if (info != 0)
        {
            std::cout << "Error: hegvd failed, linear dependent basis functions\n"
                      << ", wrong initialization of wavefunction, or wavefunction information loss\n"
                      << ", output overlap matrix scc.txt to check\n"
                      << std::endl;
            // print scc to file scc.txt
            std::ofstream ofs("scc.txt");
            for (int i = 0; i < nstart; i++)
            {
                for (int j = 0; j < nstart; j++)
                {
                    ofs << scc[i * ldh + j] << " ";
                }
                ofs << std::endl;
            }
            ofs.close();
        }
        assert(0 == info);

        delete[] work;
        delete[] rwork;
        delete[] iwork;
    }
};

// template <typename T>
// struct hegv_op<T, base_device::DEVICE_CPU>
// {
//     using Real = typename GetTypeReal<T>::type;
//     void operator()(const base_device::DEVICE_CPU* d,
//                     const int nbase,
//                     const int ldh,
//                     const T* hcc,
//                     T* scc,
//                     Real* eigenvalue,
//                     T* vcc)
//     {
//         for (int i = 0; i < nbase * ldh; i++)
//         {
//             vcc[i] = hcc[i];
//         }

//         int info = 0;

//         int lwork = 2 * nbase - 1;
//         T* work = new T[lwork];
//         Parallel_Reduce::ZEROS(work, lwork);

//         int lrwork = 3 * nbase - 2;
//         Real* rwork = new Real[lrwork];
//         Parallel_Reduce::ZEROS(rwork, lrwork);

//         //===========================
//         // calculate all eigenvalues
//         //===========================
//         LapackWrapper::xhegv(1, 'V', 'U', nbase, vcc, ldh, scc, ldh, eigenvalue, work, lwork, rwork, info);

//         if (info != 0)
//         {
//             std::cout << "Error: xhegv failed, linear dependent basis functions\n"
//                       << ", wrong initialization of wavefunction, or wavefunction information loss\n"
//                       << ", output overlap matrix scc.txt to check\n"
//                       << std::endl;
//             // print scc to file scc.txt
//             std::ofstream ofs("scc.txt");
//             for (int i = 0; i < nbase; i++)
//             {
//                 for (int j = 0; j < nbase; j++)
//                 {
//                     ofs << scc[i * ldh + j] << " ";
//                 }
//                 ofs << std::endl;
//             }
//             ofs.close();
//         }
//         assert(0 == info);

//         delete[] work;
//         delete[] rwork;
//     }
// };

// heevx and syevx
/**
 * @brief heevx computes the first m eigenvalues and their corresponding eigenvectors of
 * a complex generalized Hermitian-definite eigenproblem.
 *
 * both heevx and syevx are implemented through the `evx` interface of LAPACK.
 * wrapped in LapackWrapper::xheevx
 */
template <typename T>
struct heevx_op<T, base_device::DEVICE_CPU>
{
    using Real = typename GetTypeReal<T>::type;
    void operator()(const base_device::DEVICE_CPU* /*ctx*/,
                    const int nstart,
                    const int ldh,
                    const T* hcc,     // hcc
                    const int nbands, // nbands
                    Real* eigenvalue, // eigenvalue
                    T* vcc)           // vcc
    {
        // LAPACK overwrites A. Keep the caller's matrix and its leading dimension.
        const auto size = static_cast<std::size_t>(nstart) * ldh;
        std::vector<T> aux(hcc, hcc + size);
        BlasInt info = 0;
        BlasInt lwork = -1;
        std::vector<T> work(1);
        std::vector<Real> rwork(static_cast<std::size_t>(7) * nstart);
        std::vector<BlasInt> iwork(static_cast<std::size_t>(5) * nstart);
        std::vector<BlasInt> ifail(nstart);

        const auto solve = [&]() {
            lapackConnector::heevx('V', 'I', 'L', nstart, aux.data(), ldh, 0, 0, 1, nbands, 0, nbands,
                eigenvalue, vcc, ldh, work.data(), lwork, rwork.data(), iwork.data(), ifail.data(), info);
        };
        solve();
        if (info != 0) {
            throw std::runtime_error("heevx workspace query failed with info = " + std::to_string(info));
        }
        lwork = static_cast<BlasInt>(get_real(work[0]));
        work.resize(lwork);
        solve();
        if (info != 0) {
            throw std::runtime_error("heevx failed with info = " + std::to_string(info));
        }
    }
};

template <typename T>
struct hegvx_op<T, base_device::DEVICE_CPU>
{
    using Real = typename GetTypeReal<T>::type;
    void operator()(const base_device::DEVICE_CPU* d,
                    const int nbase,
                    const int ldh,
                    T* hcc,
                    T* scc,
                    const int m,
                    Real* eigenvalue,
                    T* vcc)
    {
        BlasInt info = 0;
        BlasInt lwork = -1;
        std::vector<T> work(1);
        std::vector<Real> rwork(static_cast<std::size_t>(7) * nbase);
        std::vector<BlasInt> iwork(static_cast<std::size_t>(5) * nbase);
        std::vector<BlasInt> ifail(nbase);

        const auto solve = [&]() {
            lapackConnector::hegvx(1, 'V', 'I', 'U', nbase, hcc, ldh, scc, ldh, 0, 0, 1, m, 0, m,
                eigenvalue, vcc, ldh, work.data(), lwork, rwork.data(), iwork.data(), ifail.data(), info);
        };
        solve();
        if (info != 0) {
            throw std::runtime_error("hegvx workspace query failed with info = " + std::to_string(info));
        }
        lwork = static_cast<BlasInt>(get_real(work[0]));
        work.resize(lwork);
        solve();
        if (info != 0) {
            throw std::runtime_error("hegvx failed with info = " + std::to_string(info));
        }
    }
};

template struct hegvd_op<std::complex<float>, base_device::DEVICE_CPU>;
template struct hegvd_op<std::complex<double>, base_device::DEVICE_CPU>;

template struct heevx_op<std::complex<float>, base_device::DEVICE_CPU>;
template struct heevx_op<std::complex<double>, base_device::DEVICE_CPU>;

template struct hegvx_op<std::complex<float>, base_device::DEVICE_CPU>;
template struct hegvx_op<std::complex<double>, base_device::DEVICE_CPU>;

// template struct hegv_op<std::complex<float>, base_device::DEVICE_CPU>;
// template struct hegv_op<std::complex<double>, base_device::DEVICE_CPU>;
#ifdef __LCAO
template struct hegvd_op<double, base_device::DEVICE_CPU>;
template struct heevx_op<double, base_device::DEVICE_CPU>;
template struct hegvx_op<double, base_device::DEVICE_CPU>;
// template struct hegv_op<double, base_device::DEVICE_CPU>;
#endif
} // namespace hsolver
