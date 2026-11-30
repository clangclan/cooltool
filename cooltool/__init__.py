"""cooltool: regenerative-cooling estimate from a chamber model (STEP / STL)."""
import os as _os

# numpy and scipy each load an OpenBLAS that reserves buffers for every CPU thread at import (about 0.75 GB of
# private memory per copy on a 24-thread CPU), in the GUI and again in the worker process. cooltool's array work is
# element-wise or small matrix products, so more BLAS threads buy no speed (measured: same recognition and run
# time with 1 thread). Set before numpy is imported anywhere in the package; the user can still override it.
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_k, '1')
