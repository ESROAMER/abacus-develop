#ifndef ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_PBLAS_H
#define ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_PBLAS_H

#include "source_base/module_external/math_int.h"

void pddot_(MathInt* n, double* dot, double* x, MathInt* ix, MathInt* jx, MathInt* descx, MathInt* incx,
                                 double* y, MathInt* iy, MathInt* jy, MathInt* descy, MathInt* incy);
                                 
void pzdotc_(MathInt* n, double _Complex* dot, double _Complex* x, MathInt* ix, MathInt* jx, MathInt* descx, MathInt* incx,
                                 double _Complex* y, MathInt* iy, MathInt* jy, MathInt* descy, MathInt* incy);
void pdsymv_(char* uplo, MathInt* n,
             double* alpha, double* a, MathInt* ia, MathInt* ja, MathInt* desca,
                            double* x, MathInt* ix, MathInt* jx, MathInt* descx, MathInt* incx,
             double* beta,  double* y, MathInt* iy, MathInt* jy, MathInt* descy, MathInt* incy);
void pdtran_(MathInt* m , MathInt* n ,
             double* alpha , double* a , MathInt* ia , MathInt* ja , MathInt* desca ,
             double* beta ,  double* c , MathInt* ic , MathInt* jc , MathInt* descc );

void pdgemm_(char* transa , char* transb , MathInt* m , MathInt* n , MathInt* k ,
             double* alpha , double* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                             double* b , MathInt* ib , MathInt* jb , MathInt* descb ,
             double* beta ,  double* c , MathInt* ic , MathInt* jc , MathInt* descc );
void pzgemm_(char* transa , char* transb , MathInt* m , MathInt* n , MathInt* k ,
             double _Complex* alpha , double _Complex* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                                      double _Complex* b , MathInt* ib , MathInt* jb , MathInt* descb ,
             double _Complex* beta ,  double _Complex* c , MathInt* ic , MathInt* jc , MathInt* descc );
void pdsymm_(char* side , char* uplo , MathInt* m , MathInt* n ,
             double* alpha , double* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                             double* b , MathInt* ib , MathInt* jb , MathInt* descb ,
             double* beta ,  double* c , MathInt* ic , MathInt* jc , MathInt* descc );
void pzsymm_(char* side , char* uplo , MathInt* m , MathInt* n ,
             double _Complex* alpha , double _Complex* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                                      double _Complex* b , MathInt* ib , MathInt* jb , MathInt* descb ,
             double _Complex* beta ,  double _Complex* c , MathInt* ic , MathInt* jc , MathInt* descc );
void pzhemm_(char* side , char* uplo , MathInt* m , MathInt* n ,
             double _Complex* alpha , double _Complex* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                                      double _Complex* b , MathInt* ib , MathInt* jb , MathInt* descb ,
             double _Complex* beta ,  double _Complex* c , MathInt* ic , MathInt* jc , MathInt* descc );
void pdtrmm_(char* side , char* uplo , char* transa , char* diag , MathInt* m , MathInt* n ,
             double* alpha , double* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                             double* b , MathInt* ib , MathInt* jb , MathInt* descb );
void pztrmm_(char* side , char* uplo , char* transa , char* diag , MathInt* m , MathInt* n ,
             double _Complex* alpha ,  double _Complex* a , MathInt* ia , MathInt* ja , MathInt* desca ,
                                       double _Complex* b , MathInt* ib , MathInt* jb , MathInt* descb );

#endif // ABACUS_SOURCE_HSOLVER_MODULE_GENELPA_PBLAS_H
