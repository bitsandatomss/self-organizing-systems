"""Predictability-Aware Surrogates (PAS).

A small research framework for asking when learned dynamical surrogates can
replace, accelerate, or intelligently schedule exact simulations of cellular
automata and other self-organizing systems.

The package deliberately keeps the exact simulator as the ground truth and
treats a surrogate as a proposal engine.  The central object is not a single
model but an experimental loop:

    observe -> learn -> explore -> intervene -> validate -> update
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
