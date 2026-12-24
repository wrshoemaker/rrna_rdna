"""
SI Fig. copy_number_vs_rna_dna_ratio_k: operon copy number vs the difference of the fitted rRNA and rDNA constants, ln K_rRNA - ln K_rDNA.
Usage: python plot_copy_number_vs_rna_dna_ratio_k.py   (run from scripts/)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_copy_number_vs_rna_dna_ratio

plot_copy_number_vs_rna_dna_ratio.make_plot(
    use_carrying_capacity=True
)  # writes analysis/copy_number_vs_rna_dna_ratio_k.png
