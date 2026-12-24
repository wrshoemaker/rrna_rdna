"""
SI Fig. oscillation_sim_phase_results: inferred phases in the simulated community, relative abundance vs CLR.
Usage: python plot_oscillation_sim_phase_results.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulation_utils

simulation_utils.plot_oscillation_artifact_phase_simulation()  # writes analysis/oscillation_sim_phase_results.png
