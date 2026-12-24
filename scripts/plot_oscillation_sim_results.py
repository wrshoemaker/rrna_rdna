"""
SI Fig. oscillation_sim_results: inferred oscillation parameters of a simulated oscillating ASV, relative abundance vs CLR.
Usage: python plot_oscillation_sim_results.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulation_utils

simulation_utils.plot_oscillation_artifact_simulation()  # writes analysis/oscillation_sim_results.png
