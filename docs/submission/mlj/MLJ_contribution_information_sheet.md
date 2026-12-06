# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## MLJ Contribution Information Sheet

<!-- docx: paper/build_mlj_docs.py (called by build_paper.py --mlj) writes MLJ_contribution_information_sheet.docx from the paragraphs below the line. 1-2 pages. Every number is taken from the manuscript text (paper/mlj/MLJ_manuscript.docx), which is generated from the result CSVs; tests/test_mlj.py checks this. -->

---

**MLJ Contribution Information Sheet**
Manuscript: "A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers"
Authors: Dr Raafiya Gulmeher, Md Junaid Faizan Shaikh (corresponding author, junaid.faizan.codes@gmail.com), Dr Asma Parveen

## 1. What is the main claim of the paper? Why is this an important contribution to the machine learning literature?

Deletion and insertion metrics, the perturbation metrics most often used to decide which explanations of a trained image classifier are faithful, respond to the model's reliance on a shortcut but are not calibrated to it, and their verdicts depend on the size and form of the explanations being compared. This matters because these metrics are used to choose between attribution methods and to conclude what a trained model has learned. A metric that reports a shortcut the model barely uses supports wrong conclusions about the model, and until now the metrics have rarely been tested against a known reliance, because the true explanation of a trained network is normally unknown. We contribute a dose-response protocol that sets a model's reliance with a signed training dose, measures it on held-out conflicting images, corrects it for chance, and scores fixed oracle explanations, so that the metrics are tested independently of any attribution method.

## 2. What is the evidence you provide to support your claim?

We trained 293 convolutional neural networks on Oxford-IIIT Pet (with object masks), CIFAR-10 (two networks), MNIST and PneumoniaMNIST, and scored oracle explanations with four metrics (black, blur and inpainting deletion, and blur insertion). Main results:

- **Responsive.** The preference for the shortcut map over the object map rises with chance-corrected reliance in 27 of 28 metric–setting cells (Spearman ρ = 0.49–0.98).
- **Not calibrated.** Among models with chance-corrected reliance of at most 50%, black and blur deletion prefer the shortcut map for 79–93% of the Pet models (50–64% with a per-model margin) and for 100% of the CIFAR-10 models. On Pet three metrics switch at 1.3–5.4% reliance, while the models follow the shortcut on half of the images only at 54.1%. Against per-image behavioural labels the class-stratified AUROC is 0.74–0.88 on natural images, but within a single model only 0.50–0.78.
- **Size and form dependent.** A size-matched object map moves the MNIST switch points from 38.7–39.3% to 0.9–8.6%, and on CIFAR-10 black deletion prefers a random pixel ordering over a centred object map 72–81% of the time at low reliance.
- **Pre-registered.** Three of four Pet predictions held (black deletion failed a form-matched control), four of five on an ImageNet-pretrained network with gap-filled settings, and three of four on exact ROAD (Remove and Debias) and a watermark shortcut. Exact ROAD still over-detects the shortcut for 9 of 14 low-reliance Pet models; blur deletion did not over-detect the watermark (2 of 9 low-reliance models), while black deletion did (9 of 9).

Implication: a metric should be validated at several measured reliance levels, against behavioural ground truth and with size- and form-matched controls, before it is used to rank explanation methods.

## 3. What papers by other authors make the most closely related contributions, and how is your paper related to them?

- Gevaert et al. (2024), "Evaluating feature attribution methods in the image domain", *Machine Learning* 113(9). They compare attribution methods and metrics on image data and find that the metrics measure different properties and do not transfer across datasets. We test the metrics against a known, graded reliance instead of comparing them with one another.
- Clark et al. (2024), "XAI-TRIS: non-linear image benchmarks to quantify false positive post-hoc attribution of feature importance", *Machine Learning* 113(9). They show false-positive attributions of explanation methods on benchmarks with known important features. We show the counterpart for the evaluation metrics: with oracle maps and no attribution method involved, the metrics over-detect a shortcut the model barely uses.
- Yang and Kim (2019, BAM) and Kim et al. (2022, SMERF) control what a model relies on in order to evaluate attribution methods; Adebayo et al. (2022) ask whether explanations reveal spurious correlations. We use the same idea of controlled reliance, varied in steps and measured, to evaluate the metrics themselves.
- Tomsett et al. (2020), Hedström et al. (2023a, MetaQuantus) and Klein et al. (2024, LATEC) show that metrics are unreliable or disagree, without a ground truth of model reliance. Rong et al. (2022a, ROAD) and Blücher et al. (2024) show that the fill of removed pixels confounds the scores; we test exact ROAD as a pre-registered extension.

## 4. Have you published parts of your paper before, for instance in a conference?

No. No part of the paper has been published before, in a conference or elsewhere. The pre-registered predictions and amendments are archived on Zenodo (versions 1 to 4 of one record, concept DOI https://doi.org/10.5281/zenodo.24285531), and the code, per-model results and trained checkpoints are archived at https://doi.org/10.5281/zenodo.24551101; these records hold no manuscript text. The work is part of the second author's M.Tech project at Khaja Bandanawaz University. [[AUTHOR: keep or delete the sentence about the earlier Neurocomputing desk rejection]] An earlier version was submitted to *Neurocomputing* and was declined by the editor before peer review because it did not fit that journal's readership.
