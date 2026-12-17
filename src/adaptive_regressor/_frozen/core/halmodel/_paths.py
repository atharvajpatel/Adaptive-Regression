"""Put our solver packages on sys.path. We import them; we do not copy them."""
import os
import sys

_BNB = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E2E_DIR = os.path.join(_BNB, "e2e")            # package hal_e2e (order 0, v2 solver)
FO_DIR = os.path.join(_BNB, "first_order")     # package fo (order 1, certified screen)


def add_solver_paths():
    for p in (E2E_DIR, FO_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
