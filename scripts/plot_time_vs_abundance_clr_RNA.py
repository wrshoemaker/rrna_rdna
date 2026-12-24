"""
SI Fig. time_vs_abundance_clr_RNA: CLR-transformed rRNA over time with the fitted oscillating gamma model, all ASVs.
Usage: python plot_time_vs_abundance_clr_RNA.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sine_parameter_utils

# writes analysis/time_vs_abundance_clr_RNA.png
sine_parameter_utils.plot_time_vs_abundance_clr(data_type='RNA')
