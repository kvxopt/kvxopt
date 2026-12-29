# Third-party libraries in the KVXOPT wheels

KVXOPT is distributed under the GNU General Public License, version 3 or later
(see `LICENSE`). The binary wheels published on PyPI also contain the libraries
listed here. Each one keeps its own license, and all of them can be combined with
GPL-3.0-or-later. The source distribution contains none of them.

The wheels carry the full license texts in the `licenses/licenses/third_party`
folder of `kvxopt-<version>.dist-info`.

| Library | License | Notes |
| --- | --- | --- |
| OpenBLAS | BSD-3-Clause | Includes LAPACK (BSD-3-Clause) and ReLAPACK (MIT) |
| SuiteSparse: UMFPACK | GPL-2.0-or-later | Compiled into `kvxopt.umfpack` |
| SuiteSparse: CHOLMOD | LGPL-2.1-or-later, GPL-2.0-or-later | Depends on the CHOLMOD module; built without METIS |
| SuiteSparse: KLU, BTF | LGPL-2.1-or-later | Compiled into `kvxopt.klu` |
| SuiteSparse: AMD, COLAMD, SuiteSparse_config | BSD-3-Clause | |
| GLPK | GPL-3.0-or-later | Includes AMD and COLAMD, MiniSat (MIT) and zlib (Zlib); built without GMP |
| GSL | GPL-3.0-or-later | Windows wheels use the CMake port from <https://github.com/ampl/gsl> |
| FFTW | GPL-2.0-or-later | |
| OSQP | Apache-2.0 | Includes QDLDL (Apache-2.0) and AMD (BSD-3-Clause) |

The OpenBLAS binary in the Windows wheels is the official build of the OpenBLAS
project. It is statically linked with the GCC runtime libraries, under the
[GCC Runtime Library Exception](https://www.gnu.org/licenses/gcc-exception-3.1.html).

## Source code

The source code of KVXOPT and the exact source archives of these libraries are
attached to the release with the same version number at
<https://github.com/kvxopt/kvxopt/releases>. The versions, checksums and build
scripts are in the `.ci` folder of <https://github.com/kvxopt/kvxopt>.
