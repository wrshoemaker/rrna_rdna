"""
SI Fig. autocorrelation_otu_DNA: autocorrelation of CLR-transformed rDNA with the model prediction, all ASVs.
Usage: python plot_autocorrelation_otu_DNA.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_autocorrelation_otu

plot_autocorrelation_otu.plot_autocorrelation_otu('DNA')  # writes analysis/autocorrelation_otu_DNA.png
