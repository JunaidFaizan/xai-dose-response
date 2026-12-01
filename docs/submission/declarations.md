# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Declarations for the submission form and the manuscript

The manuscript carries the same sections (built by `paper/build_paper.py --submission`), in this order before the
reference list: Acknowledgements, the generative-AI declaration, CRediT, competing interest, Funding, Data
availability. None is on the title page. The journal also asks for the competing-interest declaration as a Word file
from its declarations tool (`declaration_of_competing_interests.docx` is only a draft). Fields in
double square brackets starting with `AUTHOR:` are for the author.

**Authors** (in this order; author decision of 2026-11-26, AUTHOR_ANSWERS.md, "Authorship change").
1. Dr Raafiya Gulmeher (a). 2. Md Junaid Faizan Shaikh (a, corresponding author). 3. Dr Asma Parveen (a).
(a) Department of Computer Science and Engineering, Khaja Bandanawaz University, Administrative Building, Khaja
Bandanawaz University Campus, Rauza-i Buzurg, Kalaburagi, Karnataka 585104, India.
Corresponding author: Md Junaid Faizan Shaikh. E-mail: junaid.faizan.codes@gmail.com. ORCID 0009-0002-6565-1835.
For the submission system: Dr Raafiya Gulmeher, e-mail raafiya@kbn.university, ORCID 0000-0001-7445-1849 (Scopus Author ID 58876280800, linked through the ORCID; no field is needed). Her ORCID is printed on the title page; her e-mail and Scopus ID are not. Dr Asma Parveen: e-mail parveen1@kbn.university, ORCID 0000-0002-7209-7409 (Scopus Author ID 57192084075 links to her profile; no field is needed). Her ORCID is printed on the title page; her e-mail and Scopus ID are not.

**CRediT authorship contribution statement.** Dr Raafiya Gulmeher: Supervision. Md Junaid Faizan Shaikh:
Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization,
Writing – original draft, Writing – review & editing, Project administration. Dr Asma Parveen:
Supervision.

**Declaration of competing interest.** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Data availability.** The code, per-model result files, analysis tables and trained checkpoints are deposited in the
Zenodo repository, DOI 10.5281/zenodo.24551101 (https://doi.org/10.5281/zenodo.24551101; version 1.0.0,
concept DOI 10.5281/zenodo.24551100) (code: MIT licence; data, results and checkpoints: CC BY 4.0). The
pre-registered predictions and amendments are in the Zenodo record 10.5281/zenodo.24285531 (concept DOI; versions
10.5281/zenodo.24285532, 10.5281/zenodo.24333540, 10.5281/zenodo.24416017 and 10.5281/zenodo.24495658). The raw
images of MNIST, CIFAR-10, PneumoniaMNIST (MedMNIST) and Oxford-IIIT Pet (CC BY-SA 4.0) are not redistributed;
they are available from their owners.

**Code availability.** The code is in the repository `https://github.com/JunaidFaizan/xai-dose-response`
(public since 2026-11-26) and in the Zenodo release above. It
includes the training, scoring and analysis scripts and `paper/build_paper.py`, which generates every
number of the manuscript from the result files.

**Acknowledgements.** The authors thank Kaggle for the free GPU notebook sessions used to train and score the larger models.

**Declaration of generative AI and AI-assisted technologies in the manuscript preparation process.**
During the preparation of this work the authors used the Kiro AI coding assistant, with Anthropic's Claude models and other large language models available in Kiro, to help write and run the analysis code, to help draft and edit the manuscript text, tables and supplementary material, and to help search for and check literature. After using these tools, the authors reviewed and edited the content as needed, checked the reported numbers against the result files and every reference against its source, and take full responsibility for the content of the published article.

Elsevier's policy (read on 2026-11-23): authors disclose AI use in manuscript preparation in a
separate declaration, placed before the references, that names the tool, its purpose and the extent of
the author's oversight; AI tools cannot be listed as authors.
Source: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
