# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Upload checklist for *Machine Learning* (Springer submission portal)

The files listed below are built by `build_paper.py --mlj`; this checklist itself is written by hand. The rules are from
the journal's submission guidelines (https://link.springer.com/journal/10994/submission-guidelines, the author's saved
copy of 2026-12-05). Items marked AUTHOR need the author's action. The steps follow the Springer portal tabs: Files,
Details, Authors, Declarations and Review.

### 0. Before you start

- [ ] **AUTHOR: author order (for information only).** The MLJ guide recommends that for an article based mainly on a
  student's thesis the student is usually listed as principal (first) author (it cites the APA Science Student
  Council, 2006). The current order (Dr Raafiya Gulmeher, Md Junaid Faizan Shaikh, Dr Asma Parveen) was decided with
  your guide and is kept. Raise it with her only if you want to.
- [ ] Each co-author has approved the final manuscript (written approval).
- [ ] Rebuild with `build_paper.py --mlj --final` before uploading. It fails while any unfilled marker remains.

### 1. Portal steps, by tab

Check each tab on the live portal before you enter anything.

1. **Start.** Go to the journal page https://link.springer.com/journal/10994 and click **Submit manuscript**. Register
   or log in as Md Junaid Faizan Shaikh (corresponding author).
2. **Files tab.** Attach the files of Section 2, in the order listed there.
3. **Details tab.** Article type: choose "Research article" if offered; otherwise take the closest type in the list
   (for example "Original Research" or "Regular paper") and note which one you chose. Do not choose a special-issue or
   ECML PKDD journal-track type (that track requires conference attendance). Enter the title, abstract and keywords of
   Section 3. Open access: **decline** (subscription route, no fee). Suggested reviewers: optional, skipped (if you add
   any, the system requires their institutional e-mail addresses).
4. **Authors tab.** Enter the authors, e-mail addresses, ORCIDs, affiliation and the corresponding author, as in
   Section 3.
5. **Declarations tab.** Answer the declarations of Section 4, including funding.
6. **Review tab.** Build the PDF, check every page, and approve the submission.

### 2. Files and their item types

| Portal item | File |
|---|---|
| Manuscript (one Word file, figures embedded) | `paper/mlj/MLJ_manuscript.docx` (title page with acknowledgements, abstract, main text, Appendix A, Statements and Declarations, references) |
| Supplementary material (Online Resource 1) | `paper/mlj/ESM_1.pdf`, caption: "Online Resource 1: full pre-registered outcome table, size-matched responsiveness, paired metric comparisons, legacy analysis, original model set, exact ROAD next to the existing metrics, and the watermark models (Tables S1–S7)" |
| Cover letter | `docs/submission/mlj/MLJ_cover_letter.docx` (or paste the text into the cover-letter box) |
| Related file | `docs/submission/mlj/MLJ_contribution_information_sheet.docx` (export to PDF with Word if the system asks for PDF) |

Do not upload the separate figure PDFs (`paper/mlj/Figure_1.pdf` to `Figure_7.pdf` and `Figure_A1.pdf`). The figures are
embedded in the manuscript file.

Do not upload the Neurocomputing files (`paper/paper_submission.docx`, highlights, the Elsevier declaration of
interests, the Neurocomputing cover letter).

### 3. Metadata to enter

- **Title:** A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers
- **Abstract:** copy it from page 2 of `MLJ_manuscript.docx` (248 words; limit 150–250).
- **Keywords (6):** Explainable AI; Faithfulness metrics; Perturbation metrics; Shortcut learning; Meta-evaluation; Pre-registration
- **Authors** (in this order; all: Department of Computer Science and Engineering, Khaja Bandanawaz University,
  Administrative Building, Khaja Bandanawaz University Campus, Rauza-i Buzurg, Kalaburagi, Karnataka 585104, India):
  1. Dr Raafiya Gulmeher, raafiya@kbn.university, ORCID 0000-0001-7445-1849 (put "Dr" in the Title field)
  2. Md Junaid Faizan Shaikh, junaid.faizan.codes@gmail.com, ORCID 0009-0002-6565-1835, **corresponding author**
  3. Dr Asma Parveen, parveen1@kbn.university, ORCID 0000-0002-7209-7409 (put "Dr" in the Title field)

### 4. Declarations (as in the manuscript's "Statements and Declarations")

- Funding: "This research did not receive any specific grant from funding agencies in the public, commercial, or
  not-for-profit sectors."
- Competing interests: "The authors have no relevant financial or non-financial interests to disclose."
- Ethics approval, consent to participate, consent for publication: not applicable (no human or animal
  participants; public datasets only).
- Data availability: Zenodo release https://doi.org/10.5281/zenodo.24551101; pre-registration record versions
  10.5281/zenodo.24285532, 10.5281/zenodo.24333540, 10.5281/zenodo.24416017, 10.5281/zenodo.24495658 (concept DOI
  10.5281/zenodo.24285531); GitHub https://github.com/JunaidFaizan/xai-dose-response (public); raw images from their owners (MNIST, MedMNIST, CIFAR-10, Oxford-IIIT Pet), not redistributed.
- Code availability: same release, MIT licence.
- Use of AI: documented in the Methods section (Section 3.10, "Use of AI tools"), as MLJ asks; there is no separate
  AI declaration. If the form has an AI question, answer "yes" and point to Section 3.10.
- Previously published: no (see question 4 of the contribution sheet).
- Open access: decline (subscription, no fee).

### 5. Format changes for Machine Learning (format only)

Author–year citations and an APA 7 reference list (one added reference: Clark et al. 2024, XAI-TRIS, Machine
Learning, verified on Crossref), acknowledgements and all ORCIDs on the title page, "Statements and Declarations"
before the references, the AI statement moved into the Methods, Online Resource 1 instead of the supplementary
material, table footnotes with superscript letters, appendix numbering A1, page numbers, no highlights. The
introduction and Section 2.1 add a few sentences that position the work against Gevaert et al. (2024) and
Clark et al. (2024). No number, result, title or author detail changed (checked by `tests/test_mlj.py`).
