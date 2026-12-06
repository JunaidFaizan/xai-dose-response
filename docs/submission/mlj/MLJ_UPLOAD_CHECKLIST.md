# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Upload checklist for *Machine Learning* (Springer, Editorial Manager)

Built with `.venv\Scripts\python.exe paper\build_paper.py --mlj` (2026-12-05). The rules below are from the journal's
submission guidelines (https://link.springer.com/journal/10994/submission-guidelines, the author's saved copy of
2026-12-05). Items marked AUTHOR need the author's action.

### 0. Before you start

- [ ] **AUTHOR: decline the Neurocomputing transfer offer first** (link "Decline to Transfer" in the editor's
  e-mail, deadline 2027-01-04 23:59). The cover letter and the submission form state that the manuscript is not
  under consideration elsewhere; this is only true once the transfer is declined.
- [ ] **AUTHOR: author order (for information only).** The MLJ guide recommends that for an article based mainly on a
  student's thesis the student is usually listed as principal (first) author (it cites the APA Science Student
  Council, 2006). The current order (Dr Raafiya Gulmeher, Md Junaid Faizan Shaikh, Dr Asma Parveen) was decided with
  your guide and is kept. Raise it with her only if you want to.
- [ ] Each co-author has approved the final manuscript (written approval).
- [ ] Fill the two remaining markers (Section 6), rebuild with `build_paper.py --mlj`, then check with
  `build_paper.py --mlj --final` (it fails while any marker remains).

### 1. Editorial Manager steps

1. Go to the journal page https://link.springer.com/journal/10994 and click **Submit manuscript**. Register or log
   in as Md Junaid Faizan Shaikh (corresponding author).
2. **Article type:** choose "Research article" if offered; otherwise take the closest type in the list (for example
   "Original Research" or "Regular paper") and note which one you chose. Do not choose a special-issue or
   ECML PKDD journal-track type (that track requires conference attendance).
3. **Attach files** in the order of Section 2.
4. **Enter the metadata** of Section 3 (title, abstract, keywords, authors, funding).
5. **Answer the declarations** of Section 4.
6. **Additional information:** open access: **decline** (subscription route, no fee). Suggested reviewers:
   optional, skipped (if you add any, the system requires their institutional e-mail addresses).
7. Build the PDF, check every page, and approve the submission.

### 2. Files and their item types

| Item type in Editorial Manager | File |
|---|---|
| Manuscript (Word) | `paper/mlj/MLJ_manuscript.docx` (title page with acknowledgements, abstract, main text, Appendix A, Statements and Declarations, references; figures embedded) |
| Online Resource / Electronic Supplementary Material | `paper/mlj/ESM_1.pdf`, caption: "Online Resource 1: full pre-registered outcome table, size-matched responsiveness, paired metric comparisons, legacy analysis, original model set, exact ROAD next to the existing metrics, and the watermark models (Tables S1–S7)" |
| Figure (one item each) | `paper/mlj/Figure_1.pdf` … `Figure_7.pdf`, `paper/mlj/Figure_A1.pdf` (vector PDF) |
| MLJ Contribution Information Sheet (or "Supplementary material for review" if no separate item exists) | `docs/submission/mlj/MLJ_contribution_information_sheet.docx` (export to PDF with Word if the system asks for PDF) |
| Cover letter | `docs/submission/mlj/MLJ_cover_letter.docx` (or paste the text into the cover-letter box) |

Do not upload the Neurocomputing files (`paper/paper_submission.docx`, highlights, the Elsevier declaration of
interests, the Neurocomputing cover letter).

### 3. Metadata to enter

- **Title:** A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers
- **Abstract:** copy it from page 2 of `MLJ_manuscript.docx` (247 words; limit 150–250).
- **Keywords (6):** Explainable AI; Faithfulness metrics; Perturbation metrics; Shortcut learning; Meta-evaluation; Pre-registration
- **Authors** (in this order; all: Department of Computer Science and Engineering, Khaja Bandanawaz University,
  Administrative Building, Khaja Bandanawaz University Campus, Rauza-i Buzurg, Kalaburagi, Karnataka 585104, India):
  1. Dr Raafiya Gulmeher, raafiya@kbn.university, ORCID 0000-0001-7445-1849 (put "Dr" in the Title field)
  2. Md Junaid Faizan Shaikh, junaid.faizan.codes@gmail.com, ORCID 0009-0002-6565-1835, **corresponding author**
  3. Dr Asma Parveen, parveen1@kbn.university, ORCID 0000-0002-7209-7409 (put "Dr" in the Title field)
- **Funding:** none. "This research did not receive any specific grant from funding agencies in the public,
  commercial, or not-for-profit sectors."

### 4. Declarations (as in the manuscript's "Statements and Declarations")

- Competing interests: "The authors have no relevant financial or non-financial interests to disclose."
- Ethics approval, consent to participate, consent for publication: not applicable (no human or animal
  participants; public datasets only).
- Data availability: Zenodo release https://doi.org/10.5281/zenodo.24551101; pre-registration record versions
  10.5281/zenodo.24285532, 10.5281/zenodo.24333540, 10.5281/zenodo.24416017, 10.5281/zenodo.24495658 (concept DOI
  10.5281/zenodo.24285531); GitHub https://github.com/JunaidFaizan/xai-dose-response (make it public before
  submitting); raw images from their owners (MNIST, MedMNIST, CIFAR-10, Oxford-IIIT Pet), not redistributed.
- Code availability: same release, MIT licence.
- Use of AI: documented in the Methods section (Section 3.10, "Use of AI tools"), as MLJ asks; there is no separate
  AI declaration. If the form has an AI question, answer "yes" and point to Section 3.10.
- Previously published: no (see question 4 of the contribution sheet).
- Open access: decline (subscription, no fee).

### 5. What changed from the Neurocomputing version (format only)

Author–year citations and an APA 7 reference list (one added reference: Clark et al. 2024, XAI-TRIS, Machine
Learning, verified on Crossref), acknowledgements and all ORCIDs on the title page, "Statements and Declarations"
before the references, the AI statement moved into the Methods, Online Resource 1 instead of the supplementary
material, table footnotes with superscript letters, appendix numbering A1, page numbers, no highlights. The
introduction and Section 2.1 add a few sentences that position the work against Gevaert et al. (2024) and
Clark et al. (2024). No number, result, title or author detail changed (checked by `tests/test_mlj.py`).

### 6. Remaining markers (fill, then rebuild)

- `MLJ_cover_letter.md`: AUTHOR: date of submission (first line of the letter).
- `MLJ_contribution_information_sheet.md`: AUTHOR: keep or delete the sentence about the earlier Neurocomputing desk
  rejection (question 4; delete the marker and, if you prefer, the sentence after it).
