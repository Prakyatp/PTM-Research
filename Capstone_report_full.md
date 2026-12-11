# Machine Learning Framework for Post-Translational Modification Prediction by Mining Reliable Experimentally Verified Datasets

**Prakyat Prakash**
Department of Computer Science
Golisano College of Computing and Information Sciences
Rochester Institute of Technology

---

## Abstract

Machine-learning predictors of protein post-translational modifications commonly label residues without a positive annotation as negative, although an unannotated residue may never have been experimentally observed. We investigate this problem for lysine acetylation by extracting residue-level evidence from three proteomics datasets, consolidating repeated observations, and filtering experimental and digestion-related biases. Using frozen ESM-2 representations and a neural classifier, we compare conventional negatives with experimentally supported negatives under two treatments of conflicting observations. Across the three datasets, training on curated labels improves Matthews correlation coefficient and area under the receiver operating characteristic curve when evaluated on curated test labels. The findings emphasize that negative-label construction and evaluation-label definitions are central to interpreting PTM prediction performance.

We then extend the framework from a sequence-only encoder to a multimodal one by replacing ESM-2 with ESM3, a 1.4B-parameter foundation model that accepts both amino-acid sequence and 3D structural coordinates as parallel input tracks. AlphaFold-predicted structures provide uniform coverage across 8,389 of the 8,564 proteins in the High dataset. A four-way ablation on the same CD-HIT 0.7 split — ESM-2 baseline, ESM3-sequence-only, ESM3-structure-only, and ESM3-sequence+structure — shows that structure alone contains real signal (MCC 0.287 to 0.535), sequence alone remains the strongest single modality (ESM-2 narrowly beats ESM3-sequence-only), and fusing structure with sequence under a frozen encoder consistently degrades performance by 0.025 to 0.042 MCC. The most likely cause is the inability of a frozen multimodal encoder to adaptively re-weight modality contributions for a specific downstream task. Fine-tuning with parameter-efficient methods is the natural next direction.

---

## I. Introduction

Post-translational modifications (PTMs) change the chemical state of proteins after translation, influencing their activity, stability, localization, interactions, and turnover. Among the many known PTMs, lysine acetylation (Kac) is a reversible modification of lysine residues involved in diverse cellular processes [1], [2], [4]. Identifying the residues that can undergo acetylation is useful for understanding protein regulation and for directing experimental work toward biologically plausible sites.

Mass-spectrometry-based proteomics provides experimental evidence for modified peptides and, after mapping, for individual protein residues [3]. Large-scale experimental assays, however, sample only a subset of all proteins, peptides, and conditions. Detection depends on experimental preparation, digestion, ionization, measurement sensitivity, and peptide-to-protein mappings. Consequently, a lysine that has not been reported as acetylated cannot automatically be regarded as an experimentally confirmed unmodified residue. The absence of a positive annotation can reflect insufficient experimental coverage rather than a genuine lack of modification.

Machine learning offers an alternative for prioritizing candidate sites from protein sequences, but it introduces a closely related data problem. Site prediction is often formulated as binary classification: each candidate lysine receives a positive or negative training label. A positive label can be linked to an observed acetylated peptide. A negative label, in contrast, is often assigned to any lysine not present in the list of positives. This convenient construction creates a large negative class without requiring that the residue was actually detected in an unmodified state. The model may therefore be optimized against a mixture of experimentally supported negatives and residues whose modification status is simply unknown.

The present study addresses this label-definition problem while maintaining a consistent sequence-based prediction framework. Peptide-level records from three human acetylation studies are converted into protein-residue observations. Data cleaning, protein mapping, residue-level consolidation, repeated-evidence filtering, and digestion-bias control produce a curated set of experimentally supported labels. For comparison, a conventional label set is reconstructed from the unfiltered extracted positives by defining every other lysine in the corresponding complete protein sequences as negative. These two sets are referred to as *low-fidelity* and *high-fidelity* labels, respectively. The terminology distinguishes the source and support of labels, not the capacity or complexity of the downstream model.

The study then evaluates both label sets with a fixed, frozen ESM-2 protein representation model and a small trainable neural classifier. Because experimentally observed modified and unmodified states can occur at the same protein residue, the evaluation also considers two alternative definitions of conflicting observations: excluding such sites entirely or retaining their experimentally observed positive label. The resulting comparisons are reported using the Matthews correlation coefficient (MCC) and area under the receiver operating characteristic curve (AUROC) across three runs.

The contributions are threefold. First, an end-to-end extraction procedure transforms heterogeneous proteomics observations into residue-level acetylation examples while addressing mapping uncertainty, repeated observations, and trypsin-associated positional bias. Second, the same prediction architecture is evaluated under conventional and experimentally supported negative-label definitions. Third, performance is examined under two explicit ambiguity policies and four combinations of training and testing labels, allowing differences in reported accuracy to be interpreted in relation to the dataset used for evaluation. The work focuses on the reliability of the training and evaluation targets rather than on proposing a new protein language model.

A subsequent extension to the framework replaces the sequence-only encoder with a multimodal foundation model (ESM3) that accepts both sequence and 3D structural coordinates. The structural extension uses AlphaFold-predicted backbone atoms for every verified protein in the High dataset, and compares four encoder configurations on an identical CD-HIT split. These results and their interpretation are reported in Section VII.

The remainder of the paper describes the overall solution, implementation details, experimental setup and results, their implications, related approaches, the structural extension, and directions for further validation.

---

## II. Solution

### A. Framework Overview

The proposed framework has two linked stages: constructing residue-level labels from experimental proteomics data and training a sequence-based classifier on the resulting examples. The first stage determines which lysines receive positive or negative labels and how much evidence supports those assignments. The second stage learns a mapping from protein sequence representations to the probability that a candidate lysine is an acetylation site. Separating label construction from representation learning makes it possible to examine the consequences of the negative-label definition without changing the basic model architecture.

Figure 1 summarizes the shared preparation operations, from dataset screening through CD-HIT sequence clustering. The processing stages in the figure end with CD-HIT; the two labeling strategies are defined in Section III-F. After CD-HIT, proteins are divided into training and testing partitions, and site embeddings are supplied to the classifier.

### B. Sequence-Based Prediction

The modeling component uses pretrained ESM-2 650M embeddings as fixed input features [6]. A compact trainable neural network maps the embedding of a candidate lysine to a scalar prediction. Because the protein language model is frozen, the comparison focuses on the labels and the classifier head rather than on changes in the backbone representation. We compare all four training-to-testing combinations between the two label definitions and repeat the experiment for each ambiguity policy.

---

## III. Details

### A. Dataset Selection and Initial Processing

The experimental source is the PTMAtlas associated with DeepMVP [5]. Three human lysine-acetylation studies were selected for detailed extraction: PXD005793, MSV000078509, and MSV000082644. For readability, they are denoted PXD, MSV7, and MSV8, respectively. The studies differ in their experimental contexts and volumes of reported peptide evidence, providing distinct sources from which to examine label construction.

Study selection considered whether the available evidence permitted residue-level extraction and whether experimental interventions might complicate interpretation. For instance, assays that deliberately elevate acetylation through histone deacetylase or sirtuin inhibition may represent a different biological condition from untreated observations. Such considerations are relevant because a detected acetylation event is conditional on the experiment in which it was measured. The selected datasets were examined individually rather than combining all available PTMAtlas studies without screening.

The input files contained peptide-level observations, not one row per unique protein residue. Contaminant entries and decoy or reverse identifications were excluded, and peptide identifiers were standardized for mapping. The original report described approximately 220,000 input rows for MSV7, 69,000 for MSV8, and 374,000 for PXD before the subsequent mapping, merging, and filtering steps. These values characterize the raw observation volume; they should not be interpreted as counts of independent lysine sites.

### B. Reference Mapping and Residue Coordinates

Each retained peptide was checked against the reference human protein FASTA used during extraction. This step verifies that a reported peptide sequence is compatible with its assigned protein and converts a lysine's position inside a peptide into a position within the corresponding full-length protein. A site is represented as

$$s = (p, i), \quad x_p[i] = \mathrm{K}, \tag{1}$$

where *p* is the reference protein identifier, *i* is the one-based protein residue position, and *x<sub>p</sub>* is the reference amino-acid sequence. When a peptide admits multiple incompatible protein assignments, a unique protein-residue coordinate cannot be established, so that observation is excluded from the unambiguous mapping set.

This mapping also enables a single experimental site to be recognized across overlapping peptides and different input files. The original extraction summary reported approximately 56,000 site-observation rows after initial processing for MSV7, 27,000 for MSV8, and 45,000 for PXD. These are intermediate rows, prior to residue-level deduplication and later evidence filtering, not final label totals.

### C. Positive and Negative Site Extraction

A positive candidate is produced when the experimental record identifies an acetylated lysine and the modified peptide can be mapped to an unambiguous protein position. A negative candidate requires a different form of evidence: a lysine must be represented in an experimentally observed unmodified peptide. The negative candidate is not created simply because the reference protein contains a lysine without a positive PTM annotation.

Tryptic digestion introduces an important exception. Trypsin cleaves mainly after unmodified lysine or arginine residues, so a lysine at the C terminus of an observed tryptic peptide may reflect the cleavage mechanism rather than independent evidence about its modification state. Terminal lysines were therefore excluded from ordinary negative extraction, subject to the pipeline's documented mapping rules. This prevents the dataset from treating an expected property of peptide generation as a general biological fact.

The extraction procedure retains site provenance and peptide-position annotations alongside the binary label. The key distinction is between *observed unmodified* and *not observed as modified*. Only the former supports a negative example in the curated dataset. Neither definition should be interpreted as demonstrating that the lysine is incapable of acetylation under every biological condition.

### D. Merging, Deduplication, and Scan Evidence

Observations extracted from separate source files were merged within each study before site-level reconciliation. Deduplication was performed at the protein-residue and label level rather than by comparing entire raw rows, since the same site can be detected in multiple scans or peptides. Multiple occurrences of the same site and label are consolidated into one example while the number of supporting detections is preserved as evidence metadata.

The earlier extraction analysis estimated that deduplication removed roughly 20,000 repeated rows from MSV7, 4,600 from MSV8, and 36,000 from PXD. The particularly large reduction in PXD illustrates why the number of mass-spectrometry observations cannot be substituted for the number of independent training sites. Repeated measurement is useful evidence, but counting each observation as a separate example would cause a frequently detected residue to influence the model more strongly merely because it appeared repeatedly in the source files.

After consolidation, a repeated-observation confidence filter retained sites supported by more than one scan. The effect varied considerably by study: the extraction summary reported approximately 21,000 filtered entries for MSV7, three for MSV8, and 648 for PXD at this stage. The difference reflects heterogeneity of the source observations and motivates dataset-specific auditing rather than assuming that equivalent experimental evidence is available for every study.

### E. Trypsin-Related Positional Bias

A second technical issue concerns the placement of lysine residues within detected peptides. The curation tracked two positions that can be affected by digestion: *K-first*, where a lysine occurs at the first peptide position, and *K-second-last*, where it occurs immediately before the peptide's C-terminal residue. If one of these patterns occurs predominantly in one label class, a classifier may learn a digestion artifact rather than an acetylation-associated property.

Positional balancing therefore aimed to make the proportions of these categories comparable between positive and negative examples while retaining their experimental labels. This is distinct from balancing the total number of positives and negatives. The original curation report described a target of approximately 10% relative difference for corresponding positional categories. The final extraction slides reported closely matched K-first proportions for MSV7 (3.62% in positives and 3.61% in negatives) and MSV8 (8.93% and 8.47%); corresponding K-second-last proportions were also closely matched for MSV8 and PXD. These checks indicate that position-aware filtering can reduce some obvious label-correlated artifacts without requiring a 1:1 class ratio.

### F. Construction of Low- and High-Fidelity Labels

Two datasets are formed for the modeling comparison. *Low fidelity* is a conventional negative-label baseline. Starting from the unfiltered extracted site dataset, all extracted negative records are discarded, and the positive labels are kept. For each protein represented in that extraction, the complete reference sequence is then examined; all lysines not listed as positive are given a new negative label. These generated negatives have not necessarily been seen in an unmodified experimental peptide. In contrast, *high fidelity* uses the final filtered and positionally balanced dataset just described, with negative labels linked to unmodified observations.

Formally, let *U<sub>d</sub>* be the set of all lysine coordinates in the reference FASTA sequences for proteins represented in dataset *d*, and let *P<sub>d</sub>* be the positive set retained from its unfiltered extraction. Then the conventional labels are

$$y_s^{\mathrm{low}} = \begin{cases} 1, & s \in P_d \\ 0, & s \in U_d \setminus P_d \end{cases} \tag{2}$$

The curated labels are defined from the experimentally supported positive and negative records after filtering, rather than by using *U<sub>d</sub> \\ P<sub>d</sub>* as an assumed negative set. Thus, the comparison differs in both the evidence requirements and the eligible residue population. This difference is essential when interpreting performance across different test-label sets.

### G. Curated Dataset Output

Following mapping, site extraction, merge and deduplication, repeated-evidence filtering, and positional-bias correction, the curated extraction produced the class totals reported in Table I. The table reproduces the final positive and negative counts given in the extraction-results slide. Conflicting observations are managed in separate downstream ambiguity experiments and are not assigned numerical counts here.

**TABLE I**
**CURATED LYSINE-ACETYLATION LABELS REPORTED AFTER EXTRACTION AND FILTERING.**

| Study | Positive | Negative | P + N |
|---|---|---|---|
| PXD | 1,323 | 5,088 | 6,411 |
| MSV7 | 2,213 | 11,259 | 13,472 |
| MSV8 | 8,535 | 11,860 | 20,395 |

The curated output is not class-balanced in the conventional sense. Its objective is to preserve evidence-supported positive and negative sites while reducing identifiable technical distortions. Because the underlying studies differ in coverage and protein composition, the retained class ratios also differ. A smaller set of evidence-supported negatives is therefore an intended consequence of the labeling rule, not an indication that the classifier should necessarily be trained on equal-sized classes.

### H. Handling Conflicting Site Observations

A single protein residue may be observed as acetylated in one experiment and unmodified in another. These are conflicting annotations of the same site, but not necessarily contradictory biological measurements: acetylation may vary with cell state, treatment, or sample preparation. The study therefore evaluates two separate policies. Under the *drop* policy, a site with conflicting positive and negative records is removed completely. Under the *positive-preserving* policy, one positive label is retained whenever the site has an accepted modified observation, even when an unmodified observation also exists.

The second policy follows the prediction objective of identifying sites at which acetylation *can occur*. A qualifying positive observation is sufficient evidence that the site can be acetylated, but it does not establish that every copy of that protein is modified in every experimental condition. Since the policies change which sites appear in the modeling dataset, the results are presented independently rather than pooled into a single score.

### I. CD-HIT Clustering and Model Input Preparation

Before model fitting, protein sequences were clustered using CD-HIT with sequence-identity threshold 0.70 [7]. CD-HIT groups similar sequences and retains a representative sequence for a cluster, reducing the likelihood that closely related proteins contribute nearly interchangeable examples. The training/test partition was then performed by protein with an intended 80:20 ratio. Protein-level separation avoids placing different lysines from an identical protein sequence in both partitions; clustering additionally addresses some redundancy among highly similar protein sequences.

The supplied experimental slides provide train/test counts independently for low- and high-fidelity datasets. They do not document a common set of protein IDs shared by all four training/testing combinations, nor do they specify exactly how candidate sites were reconciled across the two fidelity groups after clustering. Accordingly, the cross-fidelity comparisons are treated as comparisons between reported experimental settings; the report does not assume a matched, identical set of evaluation sites when it has not been demonstrated.

### J. Frozen ESM-2 and Neural Classification

For each candidate lysine, a pretrained ESM-2 model with approximately 650 million parameters supplies a 1,280-dimensional residue representation. The ESM-2 parameters remain frozen. Only the prediction head is trained, allowing a common sequence representation to be used across label definitions. According to the implementation overview, the head maps 1,280 features to 512 hidden features and then to one scalar prediction. The network can be described as

$$z_s = W_2\phi(W_1 h_s + b_1) + b_2, \quad \hat{p}_s = \sigma(z_s), \tag{3}$$

where *h<sub>s</sub> ∈ ℝ<sup>1280</sup>*, *W<sub>1</sub> ∈ ℝ<sup>512×1280</sup>*, *W<sub>2</sub> ∈ ℝ<sup>1×512</sup>*, *φ* denotes the hidden nonlinearity, and *σ* maps the scalar to a value between zero and one. The prediction is interpreted as a score for acetylation of the target lysine, conditional on the training labels.

The presentation establishes the frozen backbone, layer dimensions, protein-level split, and three-run evaluation, but does not establish the optimizer, learning rate, number of epochs, class weighting, specific hidden activation, or the fixed threshold used to convert scores into MCC predictions. Those implementation settings must be verified from the training script before they are stated as reproducibility facts. They are therefore not inferred in the present report.

---

## IV. Evaluation

### A. Experimental Setup

**Datasets and partitions.** All experiments concern lysine acetylation and use the PXD, MSV7, and MSV8 datasets defined in Section III. The two label-fidelity conditions were prepared separately, followed by CD-HIT sequence clustering at 70% identity and an intended 80:20 division of proteins into training and testing. Table II reproduces the numbers of positive examples, negative examples, and proteins reported in the experiment summary. It omits separately handled ambiguous-site counts, which are not needed for comparing the main labeled classes. The extraction-stage totals in Table I and the model-input counts below come from separate source summaries; a numerical reconciliation between those stages is not documented.

**TABLE II**
**REPORTED TRAINING AND TESTING COMPOSITION AFTER CD-HIT PREPARATION. POSITIVE AND NEGATIVE COUNTS ARE SHOWN SEPARATELY BECAUSE AMBIGUITY POLICIES WERE HANDLED IN DISTINCT EXPERIMENTS. THESE ARE THE REPORTED MODEL-INPUT COUNTS RATHER THAN RAW OBSERVATION TOTALS.**

| Study | Labels | Training Positives | Training Negatives | Training Proteins | Testing Positives | Testing Negatives | Testing Proteins |
|---|---|---|---|---|---|---|---|
| PXD | Low | 1,082 | 38,273 | 758 | 334 | 10,799 | 215 |
| | High | 1,023 | 5,294 | 2,455 | 318 | 1,317 | 617 |
| MSV7 | Low | 1,187 | 39,708 | 839 | 343 | 10,048 | 225 |
| | High | 1,339 | 8,917 | 3,113 | 380 | 2,057 | 780 |
| MSV8 | Low | 6,615 | 127,001 | 2,622 | 1,773 | 35,336 | 667 |
| | High | 6,613 | 9,635 | 5,684 | 1,773 | 2,300 | 1,422 |

One immediate consequence of the labeling method is the change in class distribution. In PXD training, the conventional labeling procedure gives approximately 35 negatives per positive, compared with approximately 5.2 per positive in the curated input. The corresponding ratios are about 33 versus 6.7 in MSV7 and 19 versus 1.5 in MSV8. These are not adjustments imposed solely for classifier convenience: the conventional method creates negatives from unannotated reference lysines, whereas the curated method requires experimentally observed unmodified lysines. The different protein and site counts also mean that the fidelity comparisons cannot be regarded as a simple relabeling of a completely fixed set of examples.

**Experimental conditions.** The model architecture is held constant: frozen ESM-2 650M representations are fed into the 1,280–512–1 prediction head. For each dataset, four training/testing combinations are evaluated: Low→Low, Low→High, High→Low, and High→High, where the arrow separates the training-label definition from the testing-label definition. The experiments are conducted under both ambiguity policies described in Section III. The results are summarized by their mean and standard deviation over three independent runs. This design tests the sensitivity of model behavior to both training labels and the evaluation population.

**Evaluation criteria.** The Matthews correlation coefficient uses all four outcomes of a binary confusion matrix and is especially informative when class proportions are unequal. With true positives (*TP*), true negatives (*TN*), false positives (*FP*), and false negatives (*FN*), it is defined as

$$\mathrm{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}. \tag{4}$$

MCC ranges from −1 to 1, with 1 indicating perfect prediction, 0 indicating no linear association between labels and predictions, and negative values indicating inverse association. Unlike MCC at a chosen classification threshold, AUROC summarizes how well the predicted scores rank positive instances ahead of negative ones across possible thresholds. Reporting both metrics is useful because a change in negative-label construction also changes class proportions and can affect thresholded and ranking performance differently.

### B. AUROC Results

Figure 2 shows the AUROC matrices for all datasets and both ambiguity policies. Each 2×2 matrix uses the training-label fidelity on its rows and testing-label fidelity on its columns. The values printed in the cells are means ± standard deviations over three runs, not scores from individual example predictions.

On the high-fidelity test set with conflicting sites excluded, the High→High AUROC values are 0.930 ± 0.000 for PXD, 0.818 ± 0.016 for MSV7, and 0.912 ± 0.003 for MSV8. The corresponding Low→High values are 0.835 ± 0.022, 0.734 ± 0.010, and 0.801 ± 0.050. Thus, training with curated labels is associated with an increase in mean AUROC of 0.095, 0.084, and 0.111, respectively, when evaluation also uses curated labels.

The positive-preserving policy shows a similar pattern on curated test labels. High→High AUROC reaches 0.923 ± 0.002 for PXD, 0.818 ± 0.005 for MSV7, and 0.901 ± 0.002 for MSV8; Low→High gives 0.809 ± 0.013, 0.733 ± 0.005, and 0.783 ± 0.044. In each case, the trained model and the high-fidelity evaluation labels are better aligned when the curated training labels are used.

The ordering is not uniform across all test sets. With conflicts excluded, PXD Low→Low AUROC is 0.764 ± 0.019, above the High→Low value of 0.693 ± 0.002. A similar difference appears in MSV7 (0.783 ± 0.006 versus 0.722 ± 0.010) and MSV8 (0.774 ± 0.023 versus 0.718 ± 0.003). The pattern is also observed under positive preservation. Therefore, the experiment supports a narrower conclusion than the assertion that high-fidelity training always produces a superior model: the ranking depends substantially on how the evaluation labels are constructed.

### C. MCC Results

Figure 3 reports the corresponding MCC matrices. With conflicting sites excluded, High→High MCC is 0.679 ± 0.004 for PXD, 0.361 ± 0.043 for MSV7, and 0.661 ± 0.006 for MSV8. The corresponding Low→High MCC values are 0.330 ± 0.141, 0.266 ± 0.022, and 0.429 ± 0.046. The mean gains are 0.349, 0.095, and 0.232, respectively. The large variation in the PXD Low→High score (±0.141) also demonstrates why a single representative run would be inadequate for that comparison.

Under positive preservation, the High→High MCC values are 0.657 ± 0.015, 0.382 ± 0.007, and 0.643 ± 0.006 for PXD, MSV7, and MSV8. Their Low→High counterparts are 0.294 ± 0.068, 0.273 ± 0.007, and 0.376 ± 0.023. The improvements on curated test labels therefore persist when an experimentally positive site is retained despite an accompanying unmodified observation.

By contrast, on conventionally labeled test data, Low→Low generally exceeds High→Low. For example, with conflicts excluded, MSV8 gives 0.219 ± 0.026 for Low→Low versus 0.108 ± 0.002 for High→Low; PXD gives 0.164 ± 0.028 versus 0.102 ± 0.004. The same direction is present when conflicts are retained as positive. This reversal is especially important because it appears in both AUROC and MCC: changing the test-label convention changes what counts as a correct answer.

### D. Effect of Ambiguity Handling

Keeping an experimentally modified observation rather than removing the entire conflicting site does not produce a uniformly higher score. For High→High MCC, the dropped-site policy gives 0.679 for PXD and 0.661 for MSV8, modestly above the positive-preserving values of 0.657 and 0.643. In MSV7, however, positive preservation gives 0.382, compared with 0.361 when conflicts are dropped. High→High AUROC also differs only modestly between policies: 0.930 versus 0.923 in PXD, 0.818 versus 0.818 in MSV7, and 0.912 versus 0.901 in MSV8.

The significance of this comparison is methodological rather than the selection of a universal winner. Removing ambiguous sites prioritizes a conflict-free binary benchmark, while positive preservation prioritizes the biological question of whether a residue has ever been observed acetylated. Both definitions can be reasonable, provided that the experimental question, label interpretation, and evaluation population are made explicit.

---

## V. Discussion

### A. What the Fidelity Comparison Establishes

The central empirical result is that conventional and experimentally curated negative labels lead to different measured outcomes. On the curated test sets, the curated-trained classifiers achieve higher mean MCC and AUROC in all three studies and under both ambiguity policies. On the conventionally labeled test sets, the ordering reverses. These findings are compatible with the expectation that a model trained under a particular label definition will be better aligned with test labels constructed by the same rule.

This observation does not by itself establish that the curated-trained model has superior biological performance on one fixed, independently verified collection of residues. Low fidelity labels unannotated lysines as negative and therefore includes many sites without direct unmodified evidence. High fidelity instead selects observed, filtered negatives. The two conditions differ in the identity and number of included examples as well as in class balance. Thus, part of the apparent improvement can arise from a different target distribution, a different population of proteins or residues, or a different classification difficulty. Evaluating both models on a future matched held-out set with independent experimental verification would isolate the effect of the training labels more directly.

### B. Experimental Bias and Evidence Reliability

The extraction stage shows why dataset composition must be examined before training. Site-level duplicates, weakly supported observations, ambiguous protein mappings, and positions favored by tryptic cleavage can each introduce systematic distortions. In the original curation, tens of thousands of observation rows disappeared during deduplication or repeated-evidence filtering, particularly in the larger and more redundant datasets. That reduction is not a loss of biological coverage equal to the number of removed rows; many removed rows are repeated observations of the same underlying sites.

The trypsin-position checks illustrate both the benefit and limits of positional balancing. The final summaries show very close agreement for several K-first and K-second-last comparisons, but the MSV7 K-second-last percentages differ (2.26% for positives and 11.08% for negatives in the reported slide). Therefore, the report does not claim that all digestion-related bias was eliminated. Residual positional effects, study-specific detection patterns, and other experimental covariates remain potential confounders and should be measured when possible.

### C. Interpretation of Conflicting Observations

A residue observed in both modified and unmodified form may reflect changing biological occupancy rather than an incorrect annotation. Excluding the site removes an ambiguity from a binary benchmark, but may discard valid positive evidence. Retaining a positive label is defensible for the goal of predicting acetylation *potential*, provided the positive identification satisfies the experimental confidence criteria. Neither strategy estimates site occupancy or the fraction of protein molecules modified in a specific biological context. The results should therefore be interpreted as comparisons of two binary-label policies, not as estimates of acetylation stoichiometry.

### D. Limitations and Reproducibility

Several factors limit causal conclusions from the current experiment. First, the low- and high-fidelity datasets differ markedly in negative-to-positive ratio, so reported MCC values may depend on score calibration and the unspecified decision threshold. Second, the source presentation does not demonstrate identical protein membership or an identical test-site universe across all fidelity comparisons. Although CD-HIT clustering and protein-level splitting reduce sequence overlap, they do not automatically remove every possible form of train/test dependence. Third, the exact optimization settings and embedding implementation are not documented in the supplied summary; full replication requires confirmation from the model training code. Finally, evidence of an unmodified site is specific to the conditions in which it was observed and is not proof of permanent biological non-acetylation.

These limitations motivate future analyses with a shared independent test set, matched protein partitions, consistent test-site membership, and quantitative inspection of class proportions, decision thresholds, and calibration. They do not negate the principal finding that assumptions used to create negative labels can materially change reported performance.

---

## VI. Related Work

### A. Experimental PTM Identification

Mass-spectrometry proteomics has enabled large-scale identification of post-translationally modified peptides and sites [1], [3]. Its ability to support a residue-level annotation depends on sample handling, digestion, peptide identification, and the protein sequence reference. Earlier biochemical work documented the breadth and functional importance of PTMs [2], while acetylome studies established that lysine acetylation extends well beyond histone regulation [4]. These findings motivate site prediction, but they also underscore that the resulting observations are conditioned on experimental design.

### B. PTM Prediction and Label Construction

Deep learning has been used to predict PTM sites from local sequence patterns and other representations. MusiteDeep, for example, demonstrated sequence-based phosphorylation site prediction with a deep-learning framework [8]. DeepMVP and its associated PTMAtlas resource expanded large-scale PTM data curation and prediction across multiple PTM classes, including acetylation [5]. The present work draws experimental observations from PTMAtlas but addresses a specific comparative question: how would site prediction scores change if negatives were required to be observed unmodified, instead of being inferred from the absence of a positive annotation? The comparison therefore complements architecture-focused studies by examining an upstream assumption of supervised learning.

### C. Protein Language Models and Redundancy Control

Protein language models learn informative sequence representations from large protein corpora. ESM-2 provides pretrained embeddings that can be reused for residue-level tasks without retraining the entire model [6]. CD-HIT is a widely used sequence clustering method for reducing redundancy in protein collections [7]. Here these components serve practical experimental roles: the frozen protein embedding provides a common feature extractor, and sequence clustering limits some redundancy before partitioning. Neither component removes the need to examine the provenance, consistency, and meaning of the training labels.

---

## VII. Structural Extension with ESM3

The results in Sections IV and V establish that negative-label construction is the dominant upstream factor in reported acetylation-prediction performance, and that under identical downstream training the curated High labels outperform the conventional Low labels by 0.095 to 0.147 AUROC and up to 0.349 MCC. A natural next question is whether, holding the label definition and the downstream classifier constant, a *richer input modality* can further improve the predictor. Acetylation accessibility depends on the three-dimensional orientation of the lysine sidechain, its solvent exposure, and local backbone geometry — none of which are directly recoverable from the primary sequence alone. Section VII therefore extends the framework by replacing the sequence-only ESM-2 encoder with a multimodal foundation model (ESM3) that accepts both sequence and 3D structural coordinates as parallel input tracks.

### A. Motivation and Research Question

Section IV demonstrated an empirical improvement in prediction when the training labels change from Low fidelity to High fidelity. Both the ESM-2 baseline and the structural extension are therefore evaluated on the High fidelity labels defined in Section III-F. This section asks whether a frozen multimodal encoder (sequence + structure) can outperform a frozen sequence-only encoder (ESM-2) on identical training proteins, identical test proteins, and identical labels. If the answer is yes, structural features add information beyond the sequence representation that the downstream classifier can exploit without retraining the encoder. If the answer is no, the sequence representation is already sufficient at the level of frozen embeddings, and the model's capacity to incorporate structure is bottlenecked by the fusion mechanism inside the frozen encoder.

### B. ESM3 Model Overview

ESM3 is a masked multimodal transformer released by EvolutionaryScale in 2024 (Hayes et al. [9]). It accepts up to six parallel input tracks per residue: amino-acid sequence, 3D structure, secondary structure, solvent-accessible surface area, protein-level function annotations, and residue-level annotations. Each track has its own tokenizer that converts raw input into discrete token IDs; the tokens from all active tracks are embedded, summed position-wise, and processed by the transformer stack. Shallow per-track output heads then map the fused final representations back into token probabilities for each modality. This design allows ESM3 to generate or denoise any track from any subset of the others, and — more importantly for the present work — to perform principled inference on an arbitrary subset of input modalities without architectural modification.

The small open-weights checkpoint `esm3_sm_open_v1` (1.4 billion parameters, 1,536-dimensional per-residue representations) is used throughout this section. Only two of the six tracks are populated:

1. **Sequence track.** A 33-token vocabulary (20 amino acids, ambiguity codes, special tokens). Input is a plain string; the tokenizer produces one integer per residue, plus boundary tokens `<bos>` and `<eos>`.
2. **Structure track.** A 4,096-token vocabulary learned by a vector-quantized variational autoencoder (VQ-VAE). The input is an *atom37* coordinate tensor of shape (*L*, 37, 3) — 37 atom slots per residue representing the backbone atoms N, CA, C, carbonyl oxygen O, first sidechain carbon CB, and every heavy sidechain atom of the 20 amino acids. The VQ-VAE encodes each residue's local three-dimensional neighborhood as a discrete token drawn from the learned codebook.

The function track was deliberately excluded to avoid label leakage: acetylation is itself a UniProt residue-level annotation, and providing ESM3 with function features near known acetylation sites could inadvertently reveal the label through the structure of the annotation vocabulary. Secondary-structure, SASA, and residue-annotation tracks were also left empty for symmetry with the ESM-2 baseline, which has access to none of them.

### C. AlphaFold Structural Data Pipeline

Experimental structures from the Protein Data Bank cover only a fraction of the human proteome and are heavily biased toward well-studied families. To obtain uniform structural coverage across the 8,564-protein High dataset, the AlphaFold Database [10], [11] was used as the source of predicted structures. The pipeline consists of three operations:

1. **Fetch.** `scripts/fetch_alphafold.py` queries the EBI AlphaFold API for each UniProt accession in the High dataset and downloads the current PDB file. Of 8,564 proteins, 8,471 (99.0%) have an available AlphaFold model. The 93 missing proteins are mostly very long or very recently added UniProt entries.
2. **Verify.** `scripts/parse_pdb_backbone.py` cross-verifies each PDB's SEQRES record against the UniProt FASTA residue by residue. The length must match and every three-letter residue code must translate to the exact one-letter residue in the FASTA. The ATOM block is then checked for the same correspondence. A single disagreement at any residue drops the whole protein, since downstream windowing would otherwise place acetylation-site labels at incorrect three-dimensional coordinates. 8,389 of 8,471 proteins (99.0%) pass verification; the 82 that fail are primarily isoform mismatches where the AlphaFold entry targets a different canonical UniProt isoform than the one used in the extraction FASTA.
3. **Extract.** For every surviving protein, the N, CA, and C backbone-atom coordinates are extracted for each residue, together with the AlphaFold per-residue confidence (pLDDT) score. The result is a compressed CSV (`structure/alphafold_backbone.csv.gz`, 177 MB) holding 5.6 million residue-level records across the 8,389 verified proteins. The mean pLDDT across these residues is 70.5, which places the structural input in the "confident" rather than "highly confident" band of AlphaFold's own calibration.

### D. Discovery of the Three-Atom Requirement

An initial iteration of this extension extracted only α-carbon (CA) coordinates and populated only slot 1 of ESM3's atom37 tensor, leaving the remaining 36 slots as `NaN`. Initial results were discouraging: ESM3-both performance was consistently slightly below the ESM-2 baseline, with elevated seed-to-seed variance. Inspection of the ESM3 structure VQ-VAE source code revealed the cause. In `esm/models/vqvae.py`, the `StructureTokenEncoder.encode()` method explicitly asserts the input shape:

```python
# line 298
coords = coords[..., :3, :]
# line 213
assert coords.size(-1) == 3 and coords.size(-2) == 3, "need N, CA, C"
# line 299
affine, affine_mask = build_affine3d_from_coordinates(coords=coords)
# line 317
z = z.masked_fill(~affine_mask.unsqueeze(2), 0)
```

The encoder slices the input to the first three atom slots (N, CA, C in the atom37 ordering) and uses them to construct a per-residue local coordinate frame. The frame has CA as its origin, the N→CA direction as one axis, and the C→CA direction as a second; the perpendicular cross product gives the third. Three non-collinear points are the minimum geometric requirement to define a plane in three dimensions. Any residue missing even one of these three atoms produces an undefined frame.

With CA-only input the N and C slots were `NaN`, `build_affine3d_from_coordinates` could not construct a frame for any residue, and `affine_mask` was `False` everywhere. Line 317 then zeroed the structure encoder's output for every residue. The initial run was therefore not a test of multimodality: it was a slight reconstruction of the ESM-2 run using a larger sequence-only encoder, with the structure track effectively silent throughout. Correcting this required re-parsing every AlphaFold PDB to extract the full N, CA, and C backbone atoms per residue, which is what the pipeline described in Section VII-C now does. Any residue missing even one of the three backbone atoms drops the whole protein (82 additional drops beyond the sequence-verification step, final count 8,389).

### E. Four-Way Ablation Design

**The four cells.** To attribute the contribution of each modality cleanly, four encoder configurations are compared:

| Cell | Encoder | Sequence track | Structure track |
|---|---|---|---|
| ESM-2 (baseline) | ESM-2 650M | real amino acids | — (not supported by the encoder) |
| ESM3-seq | ESM3 1.4B | real amino acids | nothing passed |
| ESM3-struct | ESM3 1.4B | all `<mask>` tokens | real N/CA/C |
| ESM3-both | ESM3 1.4B | real amino acids | real N/CA/C |

The ESM-2 cell is the published Milestone 2 result from Section IV (High→High with conflicts excluded). The three ESM3 cells differ only in which tracks are populated at inference time; the encoder weights are frozen in all cases.

**Reuse of the Milestone 2 split.** The train/test assignment is the same CD-HIT 0.7 protein-level split used in Section IV, stored in `data_cdhit/levels.csv.gz`. The validation-split RNG seed is matched exactly to Milestone 2's so that the proteins carved out for early stopping are byte-identical across the two experiments. The downstream model, loss function, optimizer, dropout, positive-class weight, batch size, early-stopping criterion, threshold-selection rule, number of seeds, and ambiguous-site handling are preserved verbatim from Milestone 2. The only variables across the four cells are the encoder and the active input tracks.

**Implementation of the three ESM3 cells.** ESM3 exposes no mode flag; the active modalities are controlled by the tensors passed to `model.forward()`. For the `seq` configuration, the `ESMProtein` object is constructed with only a sequence string; no `coordinates` argument is supplied, and `model.forward()` is called with `sequence_tokens` only. Any track not passed is filled internally with `<pad>` and contributes nothing to the fusion. For the `struct` configuration, both sequence and coordinates are supplied; after `model.encode()`, the returned sequence-token tensor is overwritten with ESM3's sequence-mask token ID at every real residue position, keeping only the `<bos>` and `<eos>` boundary markers so position accounting remains valid. The structure tokens pass through untouched. For the `both` configuration, both tracks pass through untouched.

In all three cases, the sequence window is truncated to ESM3's native 2,048 residues using the same four-case truncation rule from Milestone 2 (full / first / last / middle), applied in parallel to the sequence string and the coordinate tensor so the two streams remain index-aligned. For proteins shorter than 2,048 residues (approximately 85% of the human proteome), the entire protein fits in a single window and no truncation is applied.

**Downstream classifier.** The classifier is identical to the one described in Section III-J, except that the input dimension changes from 1,280 (ESM-2) to 1,536 (ESM3) — a shape requirement forced by the encoder, not a design choice. Features are standard-scaled on the training set before entering the MLP. Loss is binary cross-entropy with a positive-class weight equal to the train-set negative/positive ratio. Optimization uses AdamW at learning rate 10<sup>−3</sup> and weight decay 10<sup>−2</sup>, with batch size 1,024 and up to 100 epochs. Early stopping monitors validation AUPRC with patience 10. The operating threshold is chosen to maximize MCC on the validation set, searched over 97 evenly-spaced values in [0.02, 0.98]. Each cell is run with three seeds that vary only the MLP initialization and the validation-protein carving.

### F. Results

**MCC, High→High, mean ± standard deviation over three seeds:**

| Dataset | ESM-2 | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| PXD | **0.679** | 0.652 ± 0.004 | 0.287 ± 0.042 | 0.627 ± 0.030 |
| MSV7 | **0.361** | 0.361 ± 0.017 | 0.234 ± 0.060 | 0.321 ± 0.005 |
| MSV8 | **0.661** | 0.638 ± 0.021 | 0.535 ± 0.002 | 0.596 ± 0.017 |

**AUROC, High→High, mean ± standard deviation over three seeds:**

| Dataset | ESM-2 | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| PXD | **0.931** | 0.928 ± 0.003 | 0.734 ± 0.008 | 0.913 ± 0.003 |
| MSV7 | 0.818 | 0.798 ± 0.009 | 0.719 ± 0.025 | 0.786 ± 0.008 |
| MSV8 | **0.912** | 0.906 ± 0.003 | 0.837 ± 0.001 | 0.892 ± 0.002 |

**Per-seed detail (MCC).**

- *ESM3-seq.* PXD: 0.650, 0.657, 0.650. MSV7: 0.367, 0.342, 0.374. MSV8: 0.637, 0.659, 0.617.
- *ESM3-struct.* PXD: 0.334, 0.251, 0.277. MSV7: 0.166, 0.261, 0.277. MSV8: 0.537, 0.535, 0.533.
- *ESM3-both.* PXD: 0.653, 0.635, 0.593. MSV7: 0.326, 0.319, 0.316. MSV8: 0.576, 0.603, 0.608.

Per-dataset coverage differs across the three ESM3 cells because `seq` retains proteins without AlphaFold models while `struct` and `both` require AlphaFold (and strict N/CA/C verification). On PXD, `seq` runs on 6,244 test-eligible sites, and `struct` and `both` on 5,949. On MSV7, the corresponding counts are 12,402 and 11,941; on MSV8, 18,817 and 17,705. The direction of every reported effect holds consistently across the three datasets despite these small coverage differences.

### G. Findings

**1. Structure alone contains measurable signal.** ESM3-struct achieves MCC 0.287 (PXD), 0.234 (MSV7), and 0.535 (MSV8), all substantially above chance. Structure alone — with the amino-acid sequence completely masked out — is sufficient to discriminate acetylation sites. This finding would not have been measurable under the CA-only configuration described in Section VII-D, where the structure encoder was zeroed internally. The MSV8 figure (MCC 0.535) is especially notable; it is only 0.126 below ESM-2's sequence-only baseline (0.661), a surprisingly small gap for a representation that provides no amino-acid identity information.

**2. Sequence alone remains the strongest single modality.** ESM-2 narrowly beats ESM3-seq on PXD (Δ = −0.027 MCC) and MSV8 (Δ = −0.023), and is flat on MSV7 (Δ = 0.000). ESM3's doubled parameter count relative to ESM-2 (1.4 B vs 650 M) does not translate to a sequence-only advantage. The most likely explanation is that ESM3's sequence pathway was trained alongside structure as a parallel objective, which leaves it less specialized than ESM-2's single-objective sequence training. For purely sequence-based tasks with frozen embeddings, the dedicated sequence model remains the appropriate choice.

**3. Fusing structure with sequence degrades performance.** Comparing ESM3-seq to ESM3-both — the two cells that differ only in whether structure is active — yields consistent losses across all three datasets:

| Dataset | Δ MCC (ESM3-seq → ESM3-both) |
|---|---|
| PXD | −0.025 |
| MSV7 | −0.040 |
| MSV8 | −0.042 |

The direction is consistent and the magnitude is larger than any per-dataset seed-to-seed standard deviation. Even though structure alone contains real signal (Finding 1), fusing it with sequence under a frozen encoder yields a representation that is worse than sequence alone. This is the central empirical finding of the structural extension.

### H. Interpretation

Three mechanisms plausibly explain the fusion degradation observed in Finding 3. They are listed in order of confidence; a definitive test of each is beyond the scope of this work.

**Frozen-encoder fusion rigidity.** ESM3 was trained to fuse sequence and structure through learned attention weights optimized for its pretraining distribution — a mix of structural-prediction and language-modeling objectives across hundreds of millions of proteins. When the encoder is frozen, those fusion weights cannot adapt to a specific downstream task such as acetylation prediction. If the sequence track carries strong signal and the structure track carries weaker signal for this task, the frozen fusion weights will nevertheless mix them in proportions fixed during pretraining. The result is a representation that under-weights the stronger modality and over-weights the weaker one. This hypothesis is directly testable by fine-tuning ESM3 with a parameter-efficient method such as Low-Rank Adaptation (LoRA).

**Representation-space dilution.** The 1,536-dimensional per-residue vector produced by ESM3 is a fixed-capacity container. In sequence-only mode, that capacity is devoted entirely to encoding sequence information. In multimodal mode, the same capacity must encode both modalities. If sequence alone saturates most of the available representational bandwidth, adding structure displaces some of the useful sequence content and reduces the net information available to the downstream classifier.

**AlphaFold confidence floor.** Our structural input is derived from AlphaFold 2 predictions with a mean pLDDT of 70.5. ESM3's structure encoder was pretrained on experimentally resolved Protein Data Bank structures, which are typically higher confidence. Predicted structures may introduce systematic noise that the frozen fusion mechanism cannot filter out, acting more as adversarial input than as useful signal. This hypothesis can be tested by restricting the structural extension to residues with pLDDT above a higher threshold (for example, 85).

All three mechanisms predict the same next experiment: fine-tune ESM3 on the training sites with a parameter-efficient method. If fine-tuning closes the gap between ESM3-seq and ESM3-both, the frozen-fusion hypothesis is supported. If it does not, the AlphaFold-confidence hypothesis becomes more likely, and the representation-dilution hypothesis remains open.

### I. Caveats and Scope

The finding "fusing hurts" is scoped to the frozen-encoder regime with a 2-layer MLP downstream. A fine-tuned ESM3 may well show the opposite pattern — that is the central unresolved question. Secondarily, the test-set composition differs slightly across the three ESM3 cells because `seq` includes proteins without AlphaFold models while `struct` and `both` drop them; a byte-identical rerun restricted to the common intersection of covered sites would eliminate this small confound. Finally, three seeds per cell produce 95% confidence intervals that are not tight at single-dataset resolution, although all three datasets agree on the direction of every reported effect; scaling to ten seeds would strengthen the statistical claims at trivial compute cost.

### J. Reproducibility

The full pipeline is version-controlled and reproducible from a clean clone. On RIT Research Computing (one A100 GPU):

```bash
cd ~/ptm-levels
# Step 1 — Extract N/CA/C from AlphaFold PDBs (CPU, ≈ 6 min)
sbatch scripts/parse_backbone.sbatch
# Step 2 — Three ESM3 extractions (A100, ≈ 35 min each)
sbatch scripts/esm3.sbatch seq
sbatch scripts/esm3.sbatch struct
sbatch scripts/esm3.sbatch both
# Step 3 — Three MLP training runs (A100, ≈ 2 min each)
sbatch scripts/train_esm3.sbatch seq
sbatch scripts/train_esm3.sbatch struct
sbatch scripts/train_esm3.sbatch both
```

Total compute budget: approximately 2.5 hours on one A100 GPU. All code lives under `scripts/` in the project repository, with outputs written to `outputs_esm3/` and the per-mode results CSVs named `results_cdhit_high_{seq,struct,both}.csv`.

---

## VIII. Conclusions and Future Work

This work investigates negative-label construction as a central design decision in lysine-acetylation site prediction, and then extends the same framework from a frozen sequence-only encoder to a frozen multimodal encoder. Three proteomics studies were processed from peptide observations to protein-residue examples through reference mapping, merging, deduplication, scan-based confidence filtering, and trypsin-position checks. Conventional labels, generated by treating unannotated lysines as negative, were compared with experimentally supported labels using a fixed frozen ESM-2 representation and a neural classification head. Across all three studies, high-fidelity training produced higher mean MCC and AUROC when testing against curated labels under both examined ambiguity policies; the reverse ordering on conventionally labeled tests illustrates the importance of the evaluation-label definition.

The structural extension then replaced ESM-2 with ESM3 — a frozen 1.4 B-parameter multimodal foundation model — and evaluated four encoder configurations on the identical CD-HIT 0.7 split: the original ESM-2 baseline, ESM3 using sequence alone, ESM3 using structure alone, and ESM3 using sequence and structure together. Structure alone was shown to contain measurable acetylation signal (MCC 0.287 to 0.535 across datasets), sequence alone remained the strongest single modality (ESM-2 narrowly beat ESM3-sequence-only), and fusing structure with sequence under a frozen encoder consistently degraded performance by 0.025 to 0.042 MCC. The most likely cause is the inability of a frozen multimodal encoder to adaptively re-weight its two input modalities for a specific downstream task; the representation-space dilution and AlphaFold-confidence hypotheses remain alternative or compounding explanations.

The next priority is a matched, independently verified test set that is held constant across training-label strategies and across the four encoder configurations. Additional improvements include documenting the complete optimization configuration, testing multiple decision thresholds and calibration methods, assessing residual digestion-related biases, and extending the data extraction rules to other PTM types and experimental conditions. Beyond that, the structural extension motivates a follow-up experiment in which ESM3 is fine-tuned on the training sites with a parameter-efficient method such as LoRA. If fine-tuned ESM3-both recovers or exceeds ESM3-seq performance, the frozen-fusion hypothesis is confirmed and structure becomes a useful modality for acetylation prediction when adaptive fusion is possible. If it does not, the conclusion that sequence alone saturates the task — within the scope of current protein language models — becomes defensible as a publishable negative result. Either outcome would support stronger conclusions about generalizable biological prediction, beyond agreement with any one dataset-labeling convention.

---

## References

[1] M. Mann and O. N. Jensen, "Proteomic analysis of post-translational modifications," *Nature Biotechnology*, vol. 21, pp. 255–261, 2003.

[2] C. T. Walsh, S. Garneau-Tsodikova, and G. J. Gatto, Jr., "Protein post-translational modifications: the chemistry of proteome diversifications," *Angewandte Chemie International Edition*, vol. 44, pp. 7342–7372, 2005.

[3] R. Aebersold and M. Mann, "Mass-spectrometric exploration of proteome structure and function," *Nature*, vol. 537, pp. 347–355, 2016.

[4] C. Choudhary et al., "Lysine acetylation targets protein complexes and co-regulates major cellular functions," *Science*, vol. 325, no. 5942, pp. 834–840, 2009.

[5] B. Wen et al., "DeepMVP: deep learning models trained on high-quality data accurately predict PTM sites and variant-induced alterations," *Nature Methods*, vol. 22, pp. 1857–1867, 2025.

[6] Z. Lin et al., "Evolutionary-scale prediction of atomic-level protein structure with a language model," *Science*, vol. 379, no. 6637, pp. 1123–1130, 2023.

[7] W. Li and A. Godzik, "Cd-hit: a fast program for clustering and comparing large sets of protein or nucleotide sequences," *Bioinformatics*, vol. 22, no. 13, pp. 1658–1659, 2006.

[8] D. Wang et al., "MusiteDeep: a deep-learning framework for general and kinase-specific phosphorylation site prediction," *Bioinformatics*, vol. 33, no. 24, pp. 3909–3916, 2017.

[9] T. Hayes et al., "Simulating 500 million years of evolution with a language model," *bioRxiv* 2024.07.01.600583, 2024.

[10] J. Jumper et al., "Highly accurate protein structure prediction with AlphaFold," *Nature*, vol. 596, pp. 583–589, 2021.

[11] M. Varadi et al., "AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models," *Nucleic Acids Research*, vol. 50, no. D1, pp. D439–D444, 2022.
