# Required HA1 reference sequence

Place exactly one FASTA record at `data/reference/h3_ha1_reference.fasta`.

It must be a **mature H3 HA1 amino-acid sequence**, with the first amino acid corresponding to position 1 in the mature HA1 numbering scheme used by the selected antigenic-site reference. Do not use an untrimmed HA0 precursor or guess the signal-peptide offset.

Record the following in `data/reference/reference_metadata.txt`:

- NCBI accession.version and strain name
- collection date and host
- exact sequence record URL
- evidence that the FASTA represents mature HA1 (GenBank `mat_peptide` feature or another explicit annotation)
- numbering convention used

The alignment code maps each query HA1 sequence to this reference. It refuses to infer numbering from the short `PGNDNST` motif because a motif offset can fail when insertions/deletions or sequence annotation differences occur.
