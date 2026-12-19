# Warm-up: an external IRES set, and what it is worth

*Team DetransformedLatte — KSE Winter Omics Hackathon 2026, partner Yuria-Pharm.*

The warm-up asks us to assemble IRES sequences from public databases, design a
negative set, describe both, and say whether they help. This is that write-up,
including the part where the answer is "barely".

Everything here is reproducible from `src/features/external.py` and the
procedure in the last section. The scored result is in `experiments/results.csv`
under `external-rfam`.

---

## 1. Positives — where they come from

Rfam 15.0, every family whose name or description says *IRES* or *internal
ribosome entry*: **32 families**, taken as full-region hits (`fasta_files/`),
not just seed alignments.

| step | sequences |
|---|---|
| raw hits across 32 families | 4 138 |
| after alphabet filter (ACGT only) and length 120–1200 nt | 3 911 |
| **after de-duplication** | **3 257** |

De-duplication dropped 654 sequences — 16 %. Rfam families overlap, and the
same genomic region is a hit in more than one of them. Left in, an identical
sequence would sit on both sides of a cross-validation split and inflate every
number below.

The set is dominated by **cellular** IRESs, not viral ones:

| family | n | | family | n |
|---|---|---|---|---|
| IRES_Cx43 (connexin-43) | 533 | | IRES_c-myc | 140 |
| ODC_IRES (ornithine decarboxylase) | 355 | | IRES_TrkB | 122 |
| IRES_Bip | 221 | | IRES_HIF1 | 111 |
| IRES_n-myc | 218 | | IRES_c-sis | 110 |
| IRES_Bag1 | 211 | | IRES_FGF1 | 105 |
| | | | 20 others | 1 131 |

**This is the first thing to flag about the whole exercise.** Our own training
set is largely viral and 42 % Picornaviridae. Rfam's IRES content is mostly
human cellular 5′UTRs. The two sets are not samples of the same population, and
the length distributions say so too: median **217 nt** in Rfam against **619 nt**
in ours.

---

## 2. Negatives — three kinds, each controlling a different confounder

A negative set is a claim about what the classifier is *not* allowed to use.
One kind of negative is one control; we used three.

| kind | n | what it rules out |
|---|---|---|
| **dinucleotide-preserving shuffle** | 3 257 | base composition, GC, CpG bias, and every dinucleotide frequency — all held exactly fixed, so only the *order* of nucleotides differs |
| **antisense** (reverse complement) | 3 257 | composition identical by construction; structure-forming potential nearly identical; only strand-specific motifs differ |
| **CDS fragment** | 1 879 | real viral coding sequence with real codon usage, taken ≥1500 nt into a RefSeq viral genome so no 5′UTR can sneak in; lengths drawn from the positives' own distribution |

The shuffle is Altschul–Erikson (a uniform random Eulerian walk on the
nucleotide graph), not a naive shuffle. Verified rather than assumed:
**0 of 3 257 shuffles differ from their source in any dinucleotide count.**

Total: 3 257 positives, 8 393 negatives, 11 650 sequences.

### Composition and structure of the four groups

| group | n | median length | GC | MFE per nt |
|---|---|---|---|---|
| Rfam IRES | 3 257 | 217 | 0.577 ± 0.135 | **−0.365 ± 0.130** |
| dinucleotide shuffle | 3 257 | 217 | 0.577 ± 0.135 | **−0.356 ± 0.117** |
| antisense | 3 257 | 217 | 0.577 ± 0.135 | **−0.360 ± 0.134** |
| CDS fragment | 1 879 | 220 | 0.443 ± 0.099 | −0.237 ± 0.076 |
| *our training set, for scale* | *1 686* | *619* | *0.466* | *−0.311* |

(MFE from ViennaRNA on 120 sequences per group.)

### The result we did not expect

**A real IRES is no more structured than a shuffle of itself.** −0.365 against
−0.356 per nucleotide, with standard deviations around 0.13: the difference is
a rounding error.

That is worth stating plainly, because "IRESs are highly structured elements"
is the usual framing. They are structured — but only as much as any sequence of
the same composition would be. Global folding energy carries almost no
IRES-specific information. The CDS fragments do fold less (−0.237), but that
is a GC effect (0.443 against 0.577), not an IRES effect.

This matches what we found independently on our own data: the structure feature
set alone scored **26.62/75**, the worst of any set we tried, and adding it to
k-mers moved the total by +0.15. Two different datasets, same conclusion.

---

## 3. Can a classifier tell them apart?

LightGBM on 5-mer frequencies, grouped 5-fold CV. Groups are the Rfam family
(a positive, its shuffle and its reverse complement always travel together) and,
for CDS fragments, the source genome. `seq_length` is **excluded** — with a
median of 217 against our 619, a classifier allowed to see length would learn
which database a sequence came from and nothing else.

| comparison | AUC |
|---|---|
| all negatives pooled | 0.666 |
| IRES vs **CDS fragment** | **0.828** |
| IRES vs **dinucleotide shuffle** | 0.694 |
| IRES vs **antisense** | **0.546** |

Read bottom-up, this is the informative ordering:

* **Antisense is nearly indistinguishable (0.546).** Reverse-complementing an
  IRES destroys it biologically while leaving its 5-mer spectrum almost
  untouched. Our representation is therefore close to strand-blind. Whatever
  makes an IRES work is directional, and 5-mer frequencies barely see it.
* **Shuffles are distinguishable but not easily (0.694).** Some signal lives in
  nucleotide *order* beyond dinucleotide statistics, which is the honest
  positive result of this exercise.
* **CDS is the easy negative (0.828)** — and the least interesting, because
  coding sequence differs from a 5′UTR in composition and codon periodicity
  without that saying anything about IRES activity.

A single-number AUC against pooled negatives (0.666) would have hidden all
three of these.

> ⚠️ Our first run reported IRES vs CDS at **0.397** — below chance. The cause
> was our own grouping bug: all CDS fragments shared one group, so in the fold
> where that group was held out the model had never seen a CDS fragment at all.
> Fixed by grouping on the source genome. Recorded here because a sub-chance AUC
> is a useful thing to recognise as a bug rather than a finding.

---

## 4. Does it buy points? — No.

The classifier's probability is handed to the main model as one extra column,
`ext_ires_score` (`src/features/external.py`). It is trained only on public
data, so it leaks nothing: the column is a deterministic function of the
sequence, available for the benchmark exactly as for training.

Applied to our 1 686 sequences, the score on its own is far from empty:

| cell type | Spearman with log2 | AUPRC | π |
|---|---|---|---|
| mtubes | **+0.471** | 0.230 | 0.123 |
| tcell | +0.334 | 0.310 | 0.178 |
| hepa | −0.041 | 0.520 | 0.560 |

A model that never saw one of our measurements reaches ρ = +0.47 on myotubes.
As a sanity check on both datasets, that is the best news in this document.

**But it is information we already have.** The diagnostic that settles it is
the correlation with our model's *residual* — what our predictions get wrong:

| cell type | ρ(ext, our OOF) | ρ(ext, rank residual) | ρ(ext, residual among actives) |
|---|---|---|---|
| mtubes | +0.533 | **−0.136** | −0.021 |
| tcell | +0.359 | −0.060 | −0.102 |
| hepa | −0.110 | +0.073 | **+0.138** |

The external score correlates *more strongly with our own prediction* (+0.533)
than with the truth (+0.471) for myotubes. It is a weaker copy of what we
already compute. Residual correlations are zero or negative everywhere except
hepatocytes, where +0.138 is the one place it might add anything.

Measured end to end through `src/scoring.score()` on the committed folds:

| feature sets | S1 | S2 | S3 | S4 | **total** |
|---|---|---|---|---|---|
| kmer + positional + structure | 13.87 | 7.14 | 1.22 | 16.92 | **39.15** |
| **+ external** | 13.78 | 7.26 | 1.24 | 16.91 | **39.19** |

**+0.04.** Our threshold for a single comparison is 0.3, and this is an eighth
of it. The column is not used by the submitted model.

The breakdown is the diagnostic coming true: block 2 gains a little
(7.14 → 7.26) and block 1 gives back about as much (13.87 → 13.78). Nothing
moves in block 4. The external score is not adding a new view of the problem;
it is re-weighting one we already have.

---

## 5. Why this was still worth doing

Three things came out of it that the score does not show.

1. **A quantitative answer to "are IRESs structured?"** — no more than their own
   shuffles are. We can now say that with an external dataset behind it instead
   of only our own 1 686 sequences.
2. **A measurement of what our features cannot see.** AUC 0.546 against
   antisense says our k-mer representation is close to strand-blind. That is a
   concrete, falsifiable statement about the representation, and it points at
   what a stronger one would have to capture.
3. **An independent check on the training data.** ρ = +0.47 on myotubes from a
   model trained only on Rfam means the YP-Biotech measurements agree with
   public IRES annotation. Had that come out near zero, it would have been a
   warning about the labels.

What it does not do is break the ceiling. The reason is visible in section 1:
Rfam's IRES content is mostly human cellular 5′UTRs at a median of 217 nt, and
our benchmark is metagenomic at 619 nt. More sequences from a different
population are not the same as more sequences.

---

## 6. Rebuilding the artifact

Needs network access, which is why the classifier is an artifact rather than a
step of training. `experiments/artifacts/external_ires_clf.joblib`, 1.9 MB.

1. **Family list** — `https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/database_files/family.txt.gz`,
   keep rows whose name matches `IRES` or whose description matches
   *internal ribosome entry* → 32 accessions.
2. **Positives** — for each accession,
   `https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/fasta_files/<RF#####>.fa.gz`.
   Filter to ACGT and 120–1200 nt, then de-duplicate on exact sequence.
3. **Negatives** — Altschul–Erikson dinucleotide shuffle and reverse complement
   of every positive; plus fragments of
   `https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/viral.1.1.genomic.fna.gz`
   (the first 26 MB of the gzip stream is enough: 3 187 genomes), taken at a
   random offset ≥1500 nt, with lengths drawn from the positives.
4. **Classifier** — LightGBM, `n_estimators=500, learning_rate=0.05,
   num_leaves=31, colsample_bytree=0.4, random_state=0`, on
   `features.kmer.add(df)` with `seq_length` dropped. Dump `{clf, columns}`
   to `experiments/artifacts/external_ires_clf.joblib`.

Without the artifact, `src/features/external.py` raises with these
instructions; every other feature set is unaffected.
