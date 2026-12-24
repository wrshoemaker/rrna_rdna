"""
SI Fig. autocorrelation_otu_RNA: autocorrelation of CLR-transformed rRNA with the model prediction, all ASVs.
Usage: python plot_autocorrelation_otu_RNA.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_autocorrelation_otu

# writes analysis/autocorrelation_otu_RNA.png
plot_autocorrelation_otu.plot_autocorrelation_otu('RNA')
