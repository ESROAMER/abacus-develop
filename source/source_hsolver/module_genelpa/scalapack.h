#ifndef ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_SCALAPACK_H
#define ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_SCALAPACK_H

#include "source_base/module_external/math_int.h"

// scalapack
MathInt numroc_(const MathInt *N, const MathInt *NB, const MathInt *IPROC, const MathInt *ISRCPROC, const MathInt *NPROCS);
void descinit_(MathInt *DESC, const MathInt *M, const MathInt *N, const MathInt *MB, const MathInt *NB, const MathInt *IRSRC, const MathInt *ICSRC, const MathInt *ICTXT, const MathInt *LLD, MathInt *INFO);
void pdpotrf_(const char *UPLO, const MathInt *N, double *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA, MathInt *INFO);
void pzpotrf_(const char *UPLO, const MathInt *N, double _Complex *A, const MathInt *IA, const MathInt *JA, const MathInt *DESCA, MathInt *INFO);
void pdsyev_(const char *JOBZ, const char *UPLO, MathInt *N, double *A, MathInt *IA, MathInt *JA, MathInt *DESCA,
             double *W, double *Z, MathInt *IZ, MathInt *JZ, MathInt *DESCZ, double *WORK, MathInt *LWORK, MathInt *INFO);
void pdgemr2d_(MathInt *M, MathInt *N, double *A, MathInt *IA, MathInt *JA, MathInt *DESCA,
               double *B, MathInt *IB, MathInt *JB, MathInt *DESCB, MathInt *ICTXT);
void pzgemr2d_(MathInt *M, MathInt *N, double _Complex *A, MathInt *IA, MathInt *JA, MathInt *DESCA,
               double _Complex *B, MathInt *IB, MathInt *JB, MathInt *DESCB, MathInt *ICTXT);

#endif // ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_SCALAPACK_H
