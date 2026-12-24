"""
Correct the sample labels of the dada2 sequence tables.

dada2.R / dada2_rna.R sorted the FASTQ paths (fnFs <- sort(...)) but not the
sample names, so every row of seqtab.nochim was named after the wrong SRR run.
The read content is correct; only the labels are permuted.

dada2's own logs record the true mapping:
  filter_trim_summary.txt  rows named by the FASTQ file filterAndTrim() read
  read_tracking.txt        the same rows, renamed with the (unsorted) sample names
Row i of the two files is the same sample (input read counts are asserted equal).

The corrected columns are also reordered by sample number (ULD001.., ULc001..),
so that column j of the DNA table and column j of the RNA table are the same
sampling date. Downstream code (e.g. sine_parameter_utils) pairs DNA and RNA
samples by column position and takes the sampling day from the RNA labels.

Writes, for DNA and RNA:
  data/dada2/<TYPE>/seqtab_nochim_<TYPE>_relabeled.txt
  data/dada2/<TYPE>/sample_label_map_<TYPE>.tsv   (wrong_label -> true_run)
Originals are left untouched.
"""

import csv
import os
import sys

data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


library_name = {
    r['Run']: r['LibraryName'] for r in csv.DictReader(open(os.path.join(data_dir, 'sra_metadata_annotated.csv')))
}


def read_rows(path):
    """Read a tab-separated table, skipping the header line; returns a list of rows split on tabs."""
    lines = open(path).read().splitlines()[1:]
    return [l.split('\t') for l in lines if l.strip()]


for lib in ['DNA', 'RNA']:
    d = os.path.join(data_dir, 'dada2', lib)
    ft = read_rows(os.path.join(d, 'filter_trim_summary.txt'))
    tr = read_rows(os.path.join(d, 'read_tracking.txt'))
    if len(ft) != len(tr):
        sys.exit(
            '%s: row counts differ (%d vs %d); a sample was dropped after '
            'filtering, so rows cannot be aligned by position' % (lib, len(ft), len(tr))
        )

    mapping = {}
    for f, t in zip(ft, tr):
        true_run = f[0].replace('_1.fastq.gz', '')
        wrong_label = t[0]
        if int(f[1]) != int(t[1]):
            sys.exit('%s: input reads differ for %s / %s' % (lib, true_run, wrong_label))
        mapping[wrong_label] = true_run
    if len(set(mapping.values())) != len(mapping):
        sys.exit('%s: mapping is not one-to-one' % lib)

    src = os.path.join(d, 'seqtab_nochim_%s.txt' % lib)
    lines = open(src).read().splitlines()
    header = lines[0].split('\t')
    lead = header[0] == ''
    names = header[1:] if lead else header
    missing = [n for n in names if n not in mapping]
    if missing:
        sys.exit('%s: %d seqtab samples not in read_tracking.txt' % (lib, len(missing)))
    new_names = [mapping[n] for n in names]
    # reorder columns by sample number (= sampling order)
    order = sorted(range(len(new_names)), key=lambda j: int(library_name[new_names[j]][3:]))
    off = 1  # first field of each data row is the ASV sequence
    lines[0] = '\t'.join(([''] if lead else []) + [new_names[j] for j in order])
    for i in range(1, len(lines)):
        if lines[i].strip():
            f = lines[i].split('\t')
            lines[i] = '\t'.join(f[:off] + [f[off + j] for j in order])

    out = os.path.join(d, 'seqtab_nochim_%s_relabeled.txt' % lib)
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    with open(os.path.join(d, 'sample_label_map_%s.tsv' % lib), 'w') as fh:
        fh.write('wrong_label\ttrue_run\n')
        for k in names:
            fh.write('%s\t%s\n' % (k, mapping[k]))

    n_changed = sum(k != v for k, v in mapping.items())
    print('%s: %d samples, %d relabeled -> %s' % (lib, len(names), n_changed, out))
