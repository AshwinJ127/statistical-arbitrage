"""
setup.py — builds the C++ orderbook extension in-place.

Run from the stat-arb/ directory:
    pip install pybind11
    python setup.py build_ext --inplace

The compiled .so lands in execution/ and is importable as:
    from execution.orderbook import LimitOrderBook
"""

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        name="execution.orderbook",
        sources=["execution/orderbook.cpp"],
        cxx_std=17,
        extra_compile_args=["-O2"],
    ),
]

setup(
    name="stat-arb-orderbook",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
