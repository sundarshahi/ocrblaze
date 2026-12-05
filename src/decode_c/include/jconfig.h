/* jconfig.h as libjpeg-turbo 3.2.0's CMake writes it for the Pillow 13.0.0 wheels (62 ABI, arithmetic coding on).
   Only JPEG_LIB_VERSION changes the struct layout the shim compiles against. */
#define JPEG_LIB_VERSION 62
#define LIBJPEG_TURBO_VERSION 3.2.0
#define LIBJPEG_TURBO_VERSION_NUMBER 3002000
#define C_ARITH_CODING_SUPPORTED 1
#define D_ARITH_CODING_SUPPORTED 1
#define MEM_SRCDST_SUPPORTED 1
#define WITH_SIMD 1
#ifndef BITS_IN_JSAMPLE
#define BITS_IN_JSAMPLE 8
#endif
