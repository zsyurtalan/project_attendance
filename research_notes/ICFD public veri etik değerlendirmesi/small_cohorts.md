# Small cohorts in face recognition

## Whether ten identities can support a useful face-recognition study

### Takeaway
Ten identities can support a narrowly framed feasibility or controlled case study, especially when the recognition model is frozen and the study evaluates a defined classroom pipeline. It cannot support a strong claim that the reported percentage estimates performance for a broad or operational population. More photographs of the same ten people improve coverage of within-person image conditions, but do not create more independent identities or a representative population sample.

### Cited Findings
- ISO/IEC 19795-1 defines a test subject as an individual whose biometric data is enrolled or compared, and a test crew as the set of such subjects used in an evaluation; this makes people a distinct sampling unit from images or comparison trials. [ISO/IEC 19795-1:2021](https://www.iso.org/standard/73515.html)
- ISO/IEC 19795-10:2024 is a standard specifically about quantifying biometric performance variation across demographic groups; it is relevant to cohort design, but is not a universal minimum-N rule for all face-recognition experiments. [ISO/IEC 19795-10:2024](https://www.iso.org/standard/81223.html)
- ISO/IEC 19795-1:2021 frames biometric performance tests as empirical estimates that should reduce bias from collection/analysis and make the limits of applicability understandable. [ISO/IEC 19795-1:2021](https://www.iso.org/standard/73515.html)
- FIDO Alliance’s specific biometric certification requirements specify at least 25 test subjects for some certification levels and 245 for higher ones, demonstrating that sample-size requirements are tied to stated performance/certification targets; these figures are not universal publication requirements. [FIDO Biometrics Requirements v4.0](https://fidoalliance.org/specs/biometric/requirements/Biometrics-Requirements-v4.0-fd-20240522.html)
- A NIST biometric identification evaluation defines false positives as unknown people incorrectly associated with enrolled identities and misses as enrolled people not correctly identified; open-set assessment therefore requires both enrolled and not-enrolled probes, not just correct known-person matches. [NISTIR 8271, FRVT Part 2](https://doi.org/10.6028/NIST.IR.8271)
- NIST’s FRVT 2002 report states closed-set identification assumes the probe’s true identity is in the gallery; it calls this only occasionally applicable in real-world settings and distinguishes open-set performance. [NISTIR 7083](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7083.pdf)
- A face identification paper operationalizes the distinction: closed-set CMC/ROC evaluation contains known enrolled identities, while open-set DIR curves account for unknown identities and false alarms. [Gunther et al., “Toward Open-Set Face Recognition,” CVPR Workshops 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf)

### Inferences
- If the project’s ten people are eight enrolled students plus two unknown people, that design is useful for demonstrating a small closed-world attendance scenario and a preliminary unknown-rejection path. The unknown sample is only two identities; it cannot establish a reliable unknown-person false-accept rate across varied people.
- A paper may be publishable with ten subjects if it describes itself as a pilot / proof of concept, describes the exact cohort and capture conditions, gives per-person outcomes and uncertainty, and avoids claims of broad generalization or production readiness. The validity depends on research question and scope, not a universal minimum count.

### Gaps
- Standards provide study-design principles but do not give one universal minimum number of identities for every face recognition paper. Sample size must follow the target error precision, population and scenario.

## Whether fewer people necessarily lower the reported accuracy percentage

### Takeaway
The user’s intuition is directionally right about reliability and generalizability, but not a mathematical rule that fewer people always produce a lower point estimate. A small cohort can yield an artificially high or low percentage by chance and can omit difficult people; separately, a small gallery makes 1:N identification easier than a larger gallery, so its rank-1 percentage can be optimistic for a larger deployment.

### Cited Findings
- Empirical work on biometric recognition reports that rank-1 identification rate declines as gallery size increases, and that this relationship is often approximately linear in log gallery size. [“Biometric Performance as a Function of Gallery Size,” Applied Sciences 12(21), 11144 (2022)](https://www.mdpi.com/2076-3417/12/21/11144)
- The same study distinguishes shifts in the estimated central performance from uncertainty: increasing the number of subjects tightens confidence limits on ROC curves, but does not imply a particular direction for the central estimate of every error rate. [Applied Sciences 12(21), 11144](https://www.mdpi.com/2076-3417/12/21/11144)
- NIST’s open-set metrics explicitly depend on enrollment population size N and threshold, and report both FNIR and FPIR, reinforcing that performance numbers should be interpreted in relation to the gallery and operating point. [NISTIR 8271](https://doi.org/10.6028/NIST.IR.8271)

### Inferences
- Distinguish (a) uncertainty because only ten people were sampled from (b) the operational effect of matching against only eight enrolled identities. The second can inflate rank-1 / top-match results relative to a larger roster; the first makes the cohort’s percentage unstable and its representativeness weak. Neither guarantees the observed percentage is lower.
- Report raw denominators (e.g. correct people / evaluated enrolled people, and unknowns correctly rejected / unknown people) with the percentages. With very small denominators, one person changes the result substantially.

### Gaps
- No universal “valid at N people” threshold emerged. The required N depends on target error rates, acceptable confidence interval width, dependence between captures, target population, and whether the goal is a controlled demonstration or general performance estimate.

## Papers using six or eight people and what that precedent means

### Takeaway
Examples of papers using six or eight people show that small-cohort experiments exist; their existence does not establish that ten is statistically adequate for every claim. A small-N study must be judged by its objective, independent test design, reporting and limitations, rather than by precedent alone.

### Cited Findings
- Face recognition evaluation literature separates closed-set evaluation (all probe identities are enrolled) from open-set evaluation (probes may be unknown), with different metrics and claims. [Gunther et al., CVPR Workshops 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf)
- A recent empirical study of gallery-size effects used 13,930 identities in its real face dataset and separately tested synthetic data at larger scales, illustrating that population-size effects are treated as a research question in their own right. [Applied Sciences 12(21), 11144](https://www.mdpi.com/2076-3417/12/21/11144)
- An identity-overlap study found that allowing identities shared between training and test sets could inflate measured face recognition accuracy compared with identity-disjoint splits, and argues for identity-disjoint evaluation. [“Identity Overlap Between Face Recognition Train/Test Data,” arXiv:2405.09403](https://arxiv.org/abs/2405.09403)

### Inferences
- Prior six/eight-person studies may be adequate for narrow within-cohort experiments, but they are not evidence of population-level external validity unless their design supports that claim. Cite them as comparable small-scale prototypes, not as proof that sample size is unproblematic.
- In the present project, a frozen pretrained ArcFace model tested on a few subjects is methodologically different from training a new recognition model on ten identities. If no model training or fine-tuning occurs, clarify that the study evaluates an off-the-shelf pipeline on a small local cohort, rather than claiming to train a general face recognizer.
- Avoid treating multiple frames/photos of one person as independent test subjects. Keep enrollment/reference, threshold selection/validation, and final test images appropriately separated; where feasible separate sessions, and report any remaining session overlap. Identity overlap between model training and test can also cause optimistic estimates; with a pretrained commercial/public model this overlap may be hard to rule out, so disclose it if unknown.

### Gaps
- The task description did not identify the cited six/eight-person papers, so their protocols, whether the model was trained or merely tested, and their exact claims were not independently reviewed here.
