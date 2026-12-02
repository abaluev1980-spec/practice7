#!/usr/bin/env python3
"""Единая точка входа; запуск: python recsys.py --help."""
import os

# До импорта NumPy/BLAS: фиксируем параллелизм для воспроизводимости.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

if __name__ == "__main__":
    from musicrec.cli import main
    main()
