# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Upload checklist for the Neurocomputing submission system (Elsevier)

One page, in the order of the submission form. Step names can differ slightly in the live system; the content does
not. Sizes are in bytes, from the build of 2026-11-26 after the three-author change and the author's answers on affiliation and CRediT role (`paper\build_paper.py --submission`
and `paper\build_submission_docx.py`). Rebuild and re-check the sizes if anything changes.

**Before you start:** the cover letter date is filled in (2 December 2026, done 2026-12-02; no marker is left). Get the written approval of both co-authors for the final version. If anything changes, run
`.venv\Scripts\python.exe paper\build_submission_docx.py` and then `.venv\Scripts\python.exe paper\build_paper.py --final`. It must pass. The GitHub repository is public since
2026-11-26 (D19 done).

### Step 1. Article type
- **Regular article** (not a short communication, review or special issue).

### Step 2. Attach files (one file per item; choose the item type shown)

| Item type | File | Size (bytes) |
|---|---|---|
| Abstract (required file in the journal form) | `docs/submission/abstract.docx` (the abstract only, 247 words, same text as in the manuscript) | see file |
| Manuscript | `paper/paper_submission.docx` (47 pages in Word, 3 of them landscape table pages) | 4529050 |
| Highlights | `docs/submission/highlights.docx` (editable; same five bullets as `paper/highlights_submission.txt`, 366 bytes, if a text file is wanted) | 36955 |
| Figure 1 | `paper/figures_submission/Figure_1.pdf` (vector) | 44791 |
| Figure 2 | `paper/figures_submission/Figure_2.pdf` (vector) | 44758 |
| Figure 3 | `paper/figures_submission/Figure_3.pdf` (vector) | 35766 |
| Figure 4 | `paper/figures_submission/Figure_4.pdf` (vector) | 44712 |
| Figure 5 | `paper/figures_submission/Figure_5.pdf` (vector) | 44422 |
| Figure 6 | `paper/figures_submission/Figure_6.pdf` (vector) | 43651 |
| Figure 7 | `paper/figures_submission/Figure_7.pdf` (vector) | 77907 |
| Figure A.1 | `paper/figures_submission/Figure_A1.pdf` (vector) | 19145 |
| Supplementary material | `paper/supplementary_submission.docx` (7 pages) | 54089 |
| Cover letter | `docs/submission/cover_letter.docx` (one page; date filled in) | 38118 |
| Declaration of interest statement | The submission form shows a tickbox: "I confirm that no authors of this manuscript have any competing financial or non-financial interests". If you tick it, do not upload a declaration `.docx`. If the form asks for a file instead, use the `.docx` from the journal's declarations tool (select "I have nothing to declare"). `docs/submission/declaration_of_competing_interests.docx` (37062) is a repository draft for reference only; do not upload it | tickbox, or from the tool |

Upload the PDF of every figure. All eight figures are vector PDFs redrawn from the result files by
`paper/build_paper.py`; their PNGs are 2967 px wide (`Figure_1.png` 690114, `Figure_2.png` 708443, `Figure_3.png`
583145, `Figure_4.png` 661333, `Figure_5.png` 634040, `Figure_6.png` 545710, `Figure_7.png` 681392, `Figure_A1.png`
238037) and are a fallback if the system rejects a PDF. Do not upload both formats of the same figure.

### Step 3. Research data
- Link the data set: DOI **10.5281/zenodo.24551101** (https://doi.org/10.5281/zenodo.24551101), Zenodo, version
  1.0.0, published 2026-11-26. It is also cited in the manuscript (Data availability and the reference list).

### Step 4. Manuscript details
- Title: A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers
- Abstract: paste from the manuscript (247 words as Word counts them).
- Keywords, as in the paper: Explainable AI; Faithfulness metrics; Perturbation metrics; Shortcut learning;
  Meta-evaluation; Pre-registration.
- Authors, in this order: 1. Dr Raafiya Gulmeher; 2. Md Junaid Faizan Shaikh; 3. Dr Asma Parveen (names exactly as
  on the title page). In Elsevier's submission system, enter "Dr" in the separate Title field and the names in the
  given-name and family-name fields (Raafiya / Gulmeher; Md Junaid Faizan / Shaikh; Asma / Parveen). Corresponding author: Md Junaid Faizan Shaikh, Khaja Bandanawaz University, ORCID
  **0009-0002-6565-1835** (link the ORCID account if asked). Dr Raafiya Gulmeher (author 1): e-mail raafiya@kbn.university, ORCID 0000-0001-7445-1849 (her Scopus Author ID 58876280800 is linked through the ORCID; no field is needed; e-mail and Scopus ID are not printed in the manuscript). Dr Asma Parveen (author 3): e-mail parveen1@kbn.university, ORCID 0000-0002-7209-7409 (her Scopus Author ID 57192084075 links to her profile; no field is needed; e-mail and Scopus ID are not printed in the manuscript).
- Corresponding e-mail: junaid.faizan.codes@gmail.com. This is a personal address; it is printed on the title page
  and will be published with the article.
- Funding: none (the manuscript states that the research received no specific grant).

### Step 5. Additional questions and options
- Suggested reviewers: none (optional field, skipped).
- Preprint posting on SSRN: **OFF**.
- Open access: not chosen at submission (decided only at the publishing agreement after acceptance).
- Data in Brief or MethodsX co-submission: no.
- The system may ask for an editor-facing "Author statement" (for example: not under consideration elsewhere, the
  authors approve the submission). Answer it in the form; the cover letter already states both.
- The "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process" is already
  in the manuscript, before the acknowledgements and the references. If the form asks about AI use, answer yes and
  point to that section.

### Step 6. Build PDF and approve
- Check the system-built PDF: title, e-mail on the title page, all 7 figures and Fig. A.1, the three landscape table
  pages (Tables 5, 12 and 15), the supplement, then submit.
