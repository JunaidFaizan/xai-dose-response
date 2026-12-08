# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Cover letter for *Machine Learning* (Springer)

<!-- docx: paper/build_mlj_docs.py (called by build_paper.py --mlj) writes MLJ_cover_letter.docx from the paragraphs below the line. One page. -->

---

8 December 2026

The Editor-in-Chief
*Machine Learning* (Springer)

Dear Editor-in-Chief,

On behalf of all authors, I submit the manuscript "A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers" by Dr Raafiya Gulmeher, Md Junaid Faizan Shaikh and Dr Asma Parveen for consideration as a research article in *Machine Learning*.

Deletion and insertion metrics decide which explanations of trained image classifiers are called faithful, but they are rarely tested against a known model reliance. We trained 293 convolutional neural networks in which a signed training dose sets the measured, chance-corrected reliance on an injected shortcut, and scored fixed oracle explanations with four metrics. The metrics respond to reliance but are not calibrated to it: among models with chance-corrected reliance of at most 50%, black and blur deletion prefer the shortcut explanation for 79–93% of the Pet models and 100% of the CIFAR-10 models, and the verdicts depend on the size and form of the explanations compared. The study gives machine-learning researchers a controlled, pre-registered test of the metrics they use to judge what a trained model has learned.

Two recent papers in *Machine Learning* are the closest work: Gevaert et al. (2024, https://doi.org/10.1007/s10994-024-06550-x) on evaluating feature attribution methods in the image domain, and Clark et al. (2024, https://doi.org/10.1007/s10994-024-06574-3, XAI-TRIS) on false-positive attribution in non-linear image benchmarks. Both evaluate attribution methods; our study holds the explanations fixed and varies the model's measured reliance, so that false positives of the evaluation metrics themselves become visible.

The predictions were pre-registered, and the amendments and their completion notes are time-stamped on Zenodo as versions 1 to 4 of one record (https://doi.org/10.5281/zenodo.24285532, https://doi.org/10.5281/zenodo.24333540, https://doi.org/10.5281/zenodo.24416017 and https://doi.org/10.5281/zenodo.24495658; concept DOI https://doi.org/10.5281/zenodo.24285531). Ten of the thirteen pre-registered predictions held, and the manuscript reports the three that did not. The code, per-model results and trained checkpoints are archived at https://doi.org/10.5281/zenodo.24551101.

This manuscript was submitted to *Neurocomputing* in December 2026 and was declined by the editor before peer review, because it did not fit that journal's readership. The manuscript is original, has not been published before and is not under consideration for publication elsewhere. All authors have approved the manuscript and agree with its submission. The authors have no relevant financial or non-financial interests to disclose. This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

Sincerely,

Md Junaid Faizan Shaikh, corresponding author, on behalf of all authors
Department of Computer Science and Engineering, Khaja Bandanawaz University
Administrative Building, Khaja Bandanawaz University Campus, Rauza-i Buzurg
Kalaburagi, Karnataka 585104, India
E-mail: junaid.faizan.codes@gmail.com · ORCID: 0009-0002-6565-1835
