# A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers

## Submission checklist (Neurocomputing, Elsevier)

Mapped to the journal's guide for authors and to the journal's own submission checklist. Items with a row number are
in `DEFERRED.md`. `[x]` = done by the build and checked by `build_paper.py --submission` or the tests; `[ ]` = the
author (or a later step) must do it.

### 1. Manuscript file
- [x] Word `.docx`, single column, no strikethrough or underline (`paper/paper_submission.docx`)
- [x] Single-anonymized review: author names stay on the title page
- [x] Abstract at most 250 words, not numbered (247 as Word counts; abbreviations spelled out)
- [x] Keywords: 6, English, none with "and" or "of": Explainable AI; Faithfulness metrics; Perturbation metrics; Shortcut learning; Meta-evaluation; Pre-registration
- [x] Sections numbered 1., 1.1; appendix lettered (Appendix A, Table A.1, Fig. A.1); cross-references by number
- [x] One English variant (British), checked by the build against American spellings (CRediT role names excepted)
- [x] Page count in Word: 47 pages main text (3 landscape table pages), 7 pages supplement (D22; no page limit stated)
- [ ] Spelling and grammar check in Word

### 2. Title page
- [x] Article title; three authors in the decided order (Dr Raafiya Gulmeher, Md Junaid Faizan Shaikh, Dr Asma Parveen; AUTHOR_ANSWERS.md, "Authorship change"; prefix "Dr" for the first and third authors, author decision 2026-11-26), given and family names, affiliations with superscript letters, corresponding author (Md Junaid Faizan Shaikh) marked with an asterisk; co-authors by name only
- [x] Dr Asma Parveen's department and affiliation: affiliation a, the same department as the other authors (D38, done 2026-11-26)
- [x] Spelling of "Gulmeher" confirmed by her ORCID record 0000-0001-7445-1849 (2026-11-26) (the staff page shows "Gulmaher"; D40)
- [x] Full postal address of the affiliation including the country (D32, done 2026-11-28)
- [x] Corresponding author e-mail, personal Gmail, printed on the title page (D14, done 2026-11-28); the cover letter has one neutral sentence saying that there is no institutional address at present
- [x] ORCID 0009-0002-6565-1835 (corresponding author only)

### 3. Highlights (separate editable file)
- [x] 3 to 5 bullets, each at most 85 characters including spaces: `docs/submission/highlights.docx` (`.txt` and `.md` kept)
- [x] File name contains "highlights"

### 4. Tables
- [x] Editable text, numbered consecutively, cited in the text, captions above, notes below the table
- [x] Horizontal rules only (top, under the header, bottom); no vertical rules and no shading; table text at least 8 pt, fixed widths inside the text block, Tables 5, 12 and 15 on landscape pages
- [ ] Tables used sparingly: candidates that repeat results given elsewhere (Tables 7, 8, 10, 13; D23). Decide in Word

### 5. Figures
- [x] Separate files `paper/figures_submission/Figure_1` to `Figure_7` and `Figure_A1` (`.pdf` and `.png`), cited in order, every figure has a caption
- [x] All figures (1 to 7 and A.1): vector PDF and 2967 px PNG redrawn from the result files, readable text, colour-blind-safe palette with line styles, markers or hatching (D33 done)
- [ ] Figures 3, 7 and A1 are bitmaps (2210, 2195 and 1430 px wide) because they come from plots made by the analysis code; Fig. 3 and 7 are 98 % of the 2244 px target, Fig. A1 is 64 % (D33)
- [x] No figure shows dataset photographs, so no image permission or attribution line is needed (all figures are plots; Oxford-IIIT Pet is CC BY-SA 4.0 and would need an attribution line in the caption)

### 6. References and citations
- [x] Numbered in order of first appearance; every listed reference is cited (asserted by the build)
- [x] Datasets and software cited with author, title, repository or venue, version, year and identifier: MNIST, PneumoniaMNIST (MedMNIST), CIFAR-10, Oxford-IIIT Pet, PyTorch, torchvision, Captum, ROAD code, own code release
- [ ] Open items in the reference list: N13 fixes of older entries (D21)
- [ ] Reference style is free at submission (the guide states no strict style); check once more in Word

### 7. Declarations (before the reference list, none on the title page)
- [x] Order: CRediT, Declaration of competing interest, Funding, Data availability, Declaration of generative AI and AI-assisted technologies in the manuscript preparation process, Acknowledgements (directly before the references)
- [x] AI statement: Kiro with Anthropic Claude models and other large language models in Kiro (D17, done 2026-11-28)
- [x] Acknowledgements (Kaggle GPU sessions; the guide is now an author, D18), competing interests (D16), funding (D15), all from AUTHOR_ANSWERS.md
- [x] CRediT: Md Junaid Faizan Shaikh (eleven roles), Dr Raafiya Gulmeher (Supervision) and Dr Asma Parveen (Supervision; D39, done 2026-11-26), as decided by the author
- [ ] Declaration of competing interests as a Word file **generated by the journal's declarations tool** (author signatures not required). `declaration_of_competing_interests.docx` is only a convenience draft (D34)
- [ ] Each of the three authors confirms the competing-interest declaration in Elsevier's declarations tool (D42)

### 8. Research data (Option C)
- [x] Data availability section names what is deposited, the licences, the dataset sources, and that raw images are not redistributed
- [x] Zenodo release uploaded (2026-11-26, version 1.0.0) and DOI 10.5281/zenodo.24551101 inserted in the paper, `CITATION.cff`, the cover letter, `declarations.md` and `RELEASE_README.md` (D13, D36); concept DOI 10.5281/zenodo.24551100
- [ ] GitHub repository public (D19)

### 9. Author information
- [x] Vitae skipped (D35). Elsevier's guide asks for a biography (at most 100 words) and a photograph as a request; supply them later if the journal asks (template: `docs/submission/author_biography_TEMPLATE.docx`)

### 10. Cover letter and submission form
- [x] Article type: Regular article; scope-fit sentence (neural networks; not a combination of existing algorithms)
- [x] E-mail, competing interests and funding in the letter; no suggested reviewers (D27, skipped)
- [x] Pre-registration DOIs named in the letter

### 11. Before pressing submit (journal checklist)
- [ ] Upload the files and fill the form as listed in `UPLOAD_CHECKLIST.md` (exact files, sizes and answers per step)
- [ ] Corresponding author named with full contact details; all files uploaded (manuscript, highlights, figures, supplement, cover letter, declaration, vitae)
- [ ] Permissions: no third-party figures; dataset licences stated
- [ ] Not under consideration elsewhere; the thesis or institution check done (University approval, if required, before submission); all three authors approve the final version and agree with its submission; the corresponding author obtains the written approval of both co-authors (Dr Raafiya Gulmeher and Dr Asma Parveen) before submitting (D41)
- [ ] Publishing route: submit by the standard (subscription) route; the open-access choice and its article processing charge come only at the publishing agreement after acceptance. Do not pick open access at submission
- [ ] SSRN preprint posting through the submission system is optional: leave it OFF
- [ ] Data in Brief or MethodsX co-submission is optional and **not recommended** (article processing charges after acceptance)

### 12. Build (agent)
- [x] `.venv\Scripts\python.exe paper\build_paper.py --submission` passes its checks
- [ ] `.venv\Scripts\python.exe paper\build_paper.py --final` passes (fails now only on the date of submission in `cover_letter.md`)
- [x] `.venv\Scripts\python.exe -m unittest discover -s tests -t .` passes
- [x] Title is exactly "A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut Reliance in CNN Image Classifiers" in every file
- [x] `docs/submission/highlights.md` equals `paper/highlights_submission.txt`

### 13. Final read-through (author, T6.5)
- [ ] Every number checked against the CSVs (D25); page count; repository public (done 2026-11-26); submit
