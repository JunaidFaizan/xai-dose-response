"""Checks of the Machine Learning (Springer) submission build.
Builds paper/mlj/MLJ_manuscript.docx, paper/mlj/ESM_1.docx (+ ESM_1.pdf with Word, if installed), the figure files
and the Word files in docs/submission/mlj with `paper/build_paper.py --mlj`, and checks them against the journal's
submission guidelines (author-year citations, title page, Statements and Declarations, Online Resource 1) and against
the Neurocomputing submission build (paper/paper_submission.docx): the numbers in the body text must not change.
"""
import re
import subprocess
import sys
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
MLJ = PAPER / "mlj"
DOCS = ROOT / "docs" / "submission" / "mlj"
TITLE = ("A Dose-Response Evaluation of Explanation Metrics under Controlled Shortcut "
         "Reliance in CNN Image Classifiers")
AUTHORS = [("Dr\u00a0Raafiya Gulmeher", "0000-0001-7445-1849"), ("Md Junaid Faizan Shaikh", "0009-0002-6565-1835"),
           ("Dr\u00a0Asma Parveen", "0000-0002-7209-7409")]
DECLARATIONS = ["Funding", "Competing interests", "Ethics approval", "Consent to participate",
                "Consent for publication", "Data availability", "Code availability", "Authors' contributions"]
QUESTIONS = [
    "What is the main claim of the paper? Why is this an important contribution to the machine learning literature?",
    "What is the evidence you provide to support your claim?",
    "What papers by other authors make the most closely related contributions, and how is your paper related to them?",
    "Have you published parts of your paper before, for instance in a conference?",
]
YEAR = r"(?:19|20)\d\d[a-z]?"
NAME = r"[A-Z][\w\u00c0-\u017f'\u2019-]+"


def paragraphs(path):
    return [p.text for p in Document(path).paragraphs]


def text_of(path):
    d = Document(path)
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            parts.extend(c.text for c in r.cells)
    return "\n".join(parts)


def tables_of(path):
    return [c.text for t in Document(path).tables for r in t.rows for c in r.cells]


def fold(s):
    s = s.replace("\u00f8", "o")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def split_authors(part):
    """'Hedström, A., Weber, L., & Höhne, M. M.-C.' -> ['Hedström, A.', 'Weber, L.', 'Höhne, M. M.-C.']."""
    return [a for a in re.split(r"(?<=\.), (?:& )?|, \u2026 ", part) if a]


def label_of(entry):
    """In-text label and year of an APA reference entry: ('Hedström et al.', '2023a')."""
    m = re.match(r"(.+?)\.? \((" + YEAR + r")\)\. ", entry)
    assert m, entry[:80]
    authors = split_authors(m.group(1) + ("." if not m.group(1).endswith(".") else ""))
    surnames = [a.split(", ")[0] if ", " in a else a.rstrip(".") for a in authors]
    label = surnames[0] if len(surnames) == 1 else f"{surnames[0]} & {surnames[1]}" if len(surnames) == 2 \
        else f"{surnames[0]} et al."
    return label, m.group(2)


def numbers(text):
    """Multiset of the numbers in a text after removing citations, cross-references to tables, figures, sections
    and the supplement (the parts that differ between the Neurocomputing and the MLJ build by design)."""
    text = re.sub(r"\[\d+(?:[,\u2013-] ?\d+)*\]", "", text)  # numbered citations
    text = re.sub(r"(et al\.|" + NAME + r"|contributors),? \(?" + YEAR + r"(?=[;),])", r"\1", text)  # author-year
    text = re.sub(r"Online Resource \d+|Supplementary Table S\d+|Tables? S\d+(?: and S\d+)?|"
                  r"(?:Table|Fig\.) A\.?\d+|Fig\. 8\b", "", text)  # Fig. 8: the appendix figure of the MLJ build
    text = re.sub(r"Sections? \d+(?:\.\d+)*(?:(?:, | and |\u2013)\d+(?:\.\d+)*)*", "", text)
    text = re.sub(r"(?m)^\d+(?:\.\d+)*\. ", "", text)  # heading numbers
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", text))


def body(paras, end_heading):
    """Abstract and the text from the Introduction to the end of Appendix A (title page, declarations and the
    reference list excluded)."""
    start = next(i for i, p in enumerate(paras) if p.startswith("Abstract "))
    end = paras.index(end_heading)
    return "\n".join(paras[start:end])


class MLJBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = subprocess.run([sys.executable, str(PAPER / "build_paper.py"), "--mlj"], cwd=ROOT,
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
        cls.path = MLJ / "MLJ_manuscript.docx"
        cls.main = text_of(cls.path)
        cls.paras = paragraphs(cls.path)
        cls.esm = text_of(MLJ / "ESM_1.docx")
        cls.refs = cls.paras[cls.paras.index("References") + 1:]
        cls.refs = [r for r in cls.refs if r.strip()]
        cls.before_refs = cls.main.split("\nReferences\n")[0]

    def test_title_and_authors_on_the_title_page(self):
        self.assertTrue(self.paras[0] == TITLE)
        self.assertIn(TITLE, self.esm)
        head = self.main[:self.main.index("\nAbstract ")]
        self.assertIn("Dr\u00a0Raafiya Gulmehera, Md Junaid Faizan Shaikha,*, Dr\u00a0Asma Parveena", head)
        for name, orcid in AUTHORS:
            self.assertIn(f"{name}: https://orcid.org/{orcid}", head)
        self.assertIn("Rauza-i Buzurg, Kalaburagi, Karnataka 585104, India", head)
        self.assertIn("* Corresponding author: Md Junaid Faizan Shaikh. E-mail: junaid.faizan.codes@gmail.com", head)
        self.assertNotIn("kbn.university", self.main)
        self.assertNotIn("Gulmaher", self.main + self.esm)

    def test_acknowledgements_on_the_title_page(self):
        d = Document(self.path)
        texts = [p.text for p in d.paragraphs]
        ack = texts.index("Acknowledgements")
        abstract = next(i for i, t in enumerate(texts) if t.startswith("Abstract "))
        self.assertLess(ack, abstract)
        self.assertEqual(texts[ack + 1], "The authors thank Kaggle for the free GPU notebook sessions used to train "
                                         "and score the larger models.")
        breaks = [i for i, p in enumerate(d.paragraphs) if 'w:type="page"' in p._p.xml]
        self.assertTrue(breaks and ack < breaks[0] < abstract, (ack, breaks[:1], abstract))
        self.assertEqual(self.main.count("The authors thank Kaggle"), 1)

    def test_abstract_keywords_no_highlights(self):
        abstract = self.main.split("\nAbstract ", 1)[1].split("\n", 1)[0]
        self.assertTrue(150 <= len(abstract.split()) <= 250, len(abstract.split()))
        for abbreviation in ("CNN", "AUROC", "BCa", "FPR"):
            self.assertNotIn(abbreviation, abstract)
        keywords = self.main.split("\nKeywords ", 1)[1].split("\n", 1)[0].split(" \u00b7 ")
        self.assertTrue(4 <= len(keywords) <= 6, keywords)
        self.assertNotIn("Highlights", self.main)
        self.assertFalse((MLJ / "highlights_submission.txt").exists())

    def test_statements_and_declarations_before_references(self):
        start = self.paras.index("Statements and Declarations")
        positions = [self.paras.index(h, start) for h in DECLARATIONS]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[-1], self.paras.index("References"))
        section = "\n".join(self.paras[start:self.paras.index("References")])
        for needle in ("did not receive any specific grant", "no relevant financial or non-financial interests",
                       "10.5281/zenodo.24551101", "10.5281/zenodo.24285531", "10.5281/zenodo.24285532",
                       "https://github.com/JunaidFaizan/xai-dose-response", "MIT licence", "CC BY-SA 4.0",
                       "Md Junaid Faizan Shaikh: Conceptualization", "Dr\u00a0Asma Parveen: Supervision"):
            self.assertIn(needle, section)
        self.assertNotIn("Declaration of generative AI", self.main)
        self.assertNotIn("CRediT authorship contribution statement", self.main)
        self.assertNotIn("Declaration of competing interest\n", self.main)

    def test_ai_use_in_methods(self):
        method = self.main[self.main.index("\n3. Method\n"):self.main.index("\n4. Experimental setup\n")]
        self.assertIn("\n3.10. Use of AI tools\nDuring the preparation of this work the authors used the Kiro AI "
                      "coding assistant", method)
        self.assertIn("and take full responsibility for the content of the published article.", method)
        self.assertEqual(self.main.count("Kiro AI coding assistant"), 1)

    def test_online_resource_citations_resolve(self):
        self.assertNotIn("Supplementary", self.main)
        self.assertEqual(set(re.findall(r"Online Resource (\d+)", self.main)), {"1"})
        self.assertTrue((MLJ / "ESM_1.docx").exists())
        esm_tables = [int(n) for n in re.findall(r"(?m)^Table S(\d+)\. ", self.esm)]
        self.assertEqual(esm_tables, list(range(1, 8)))
        for m in re.finditer(r"Table S(\d+)", self.main):
            self.assertIn(int(m.group(1)), esm_tables)
            self.assertTrue(self.main[:m.start()].endswith("Online Resource 1, "), self.main[m.start() - 60:m.end()])
        self.assertIn("Online Resource 1", self.esm[:300])

    def test_author_year_citations_resolve_and_list_is_alphabetical(self):
        labels = [label_of(r) for r in self.refs]
        self.assertEqual(len(set(labels)), len(labels), "two entries share an in-text label and year")
        firsts = [fold(r.split(",")[0].split(" (")[0]) for r in self.refs]
        self.assertEqual(firsts, sorted(firsts), "reference list is not alphabetical")
        self.assertFalse([r for r in self.refs if re.match(r"\[\d+\]", r)], "numbered entries left")
        cited = set()
        for group in re.findall(r"\(([^()]*?" + YEAR + r")\)", self.before_refs):
            for item in group.split("; "):
                m = re.search(r"(" + NAME + r"(?: et al\.| & " + NAME + r")?|TorchVision maintainers and "
                              r"contributors), (" + YEAR + r")$", item)
                if m:
                    cited.add((m.group(1), m.group(2)))
        for m in re.finditer(r"(" + NAME + r" et al\.) \((" + YEAR + r")[,;)]", self.before_refs):
            cited.add((m.group(1), m.group(2)))
        self.assertFalse(cited - set(labels), f"citations without a list entry: {sorted(cited - set(labels))}")
        self.assertFalse(set(labels) - cited, f"list entries never cited: {sorted(set(labels) - cited)}")
        self.assertNotRegex(self.before_refs, r"\[\d+(?:, \d+)*\]", "numbered citation left")
        self.assertNotIn("\u2983", self.main)
        # same author, same year: a, b, c
        self.assertIn(("Rong et al.", "2022a"), labels)
        self.assertIn(("Rong et al.", "2022b"), labels)
        self.assertIn(("Hedstr\u00f6m et al.", "2023c"), labels)

    def test_reference_style(self):
        d = Document(self.path)
        start = [p.text for p in d.paragraphs].index("References")
        entries = [p for p in d.paragraphs[start + 1:] if p.text.strip()]
        italic = [p for p in entries if any(r.italic for r in p.runs)]
        self.assertEqual(len(italic), len(entries), "every entry has an italic journal, book or report title")
        for p in entries:
            self.assertNotRegex(p.text, r"(?<!https://)(?<!/)\bdoi\.org", p.text[:60])
            self.assertNotIn("et al.", p.text.split(" (")[0], p.text[:60])  # all authors up to 20
        tris = [p.text for p in entries if p.text.startswith("Clark, B., Wilming, R., & Haufe, S. (2024). XAI-TRIS")]
        self.assertEqual(len(tris), 1)
        self.assertIn("https://doi.org/10.1007/s10994-024-06574-3", tris[0])
        self.assertTrue(any("https://doi.org/10.1007/s10994-024-06550-x" in p.text for p in entries))
        self.assertTrue(any("Zenodo. https://doi.org/10.5281/zenodo.24551101" in p.text for p in entries))
        self.assertTrue(any("\u2026 Zhang, K. (2018)" in p.text for p in entries))  # 39 authors: 19, ..., last

    def test_headings_three_levels_and_table_footnotes(self):
        d = Document(self.path)
        styles = {p.style.name for p in d.paragraphs if p.style.name.startswith("Heading")}
        self.assertTrue(styles <= {"Heading 1", "Heading 2", "Heading 3"}, styles)
        for p in d.paragraphs:
            if p.style.name in ("Heading 2", "Heading 3"):
                self.assertRegex(p.text, r"^\d+\.\d+(\.\d+)?\. |^[A-Z]", p.text)
        for text in (self.main, self.esm):
            self.assertNotRegex(text, "[\u2020\u2021]", "table footnote symbols are superscript letters")
        xml = d.element.xml
        self.assertIn("<w:vertAlign w:val=\"superscript\"/>", xml)
        self.assertRegex(self.main, r"(?m)^Table A1\. ")
        self.assertRegex(self.main, r"(?m)^Fig\. 8 ")
        self.assertNotRegex(self.main, r"\b(Table|Fig\.) A\.\d")

    def test_no_internal_codes_or_paths(self):
        for name, text in (("manuscript", self.before_refs), ("ESM", self.esm)):
            for pattern in (r"\.csv\b", r"\.py\b", r"\.md\b", r"docs/", r"paper/", r"results/", r"\[\[",
                            r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", r"\bD\d{2}\b", r"\bT\d\.\d\b",
                            r"audit", r"reviewer", r"Neurocomputing", r"Elsevier", r"DEFERRED", r"ROADMAP"):
                self.assertIsNone(re.search(pattern, text), (name, pattern))

    def test_numbers_unchanged_against_the_neurocomputing_build(self):
        nc = PAPER / "paper_submission.docx"
        nc_paras = paragraphs(nc)
        nc_body = body(nc_paras, "CRediT authorship contribution statement")
        mlj_body = body(self.paras, "Statements and Declarations")
        # the one MLJ-only date: when the added reference (Clark et al., 2024) was checked
        added = "; the one reference added later, Clark et al. (2024), was checked on 2026-12-05"
        self.assertEqual(mlj_body.count(added), 1)
        mlj_body = mlj_body.replace(added, "")
        self.assertEqual(numbers(mlj_body), numbers(nc_body))
        self.assertEqual(numbers("\n".join(tables_of(self.path))), numbers("\n".join(tables_of(nc))))
        esm_paras = paragraphs(MLJ / "ESM_1.docx")
        supp_paras = paragraphs(PAPER / "supplementary_submission.docx")
        self.assertEqual(numbers("\n".join(esm_paras[1:])), numbers("\n".join(supp_paras[1:])))
        self.assertEqual(numbers("\n".join(tables_of(MLJ / "ESM_1.docx"))),
                         numbers("\n".join(tables_of(PAPER / "supplementary_submission.docx"))))

    def test_figure_files(self):
        for label in [str(n) for n in range(1, 8)] + ["A1"]:
            pdf = MLJ / f"Figure_{label}.pdf"
            self.assertTrue(pdf.exists(), label)
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"), label)
            self.assertNotIn(b"/Subtype /Image", pdf.read_bytes()[:400000], label)  # vector
        self.assertFalse(list(MLJ.glob("Figure_*.png")))

    def test_contribution_sheet_and_cover_letter(self):
        sheet = text_of(DOCS / "MLJ_contribution_information_sheet.docx")
        for q in QUESTIONS:
            self.assertIn(q, sheet)
        self.assertIn(TITLE, sheet)
        self.assertLess(len(sheet.split()), 1100, "the sheet must fit on 1-2 pages")
        for n in set(re.findall(r"\d+(?:[.,]\d+)*", sheet)):  # every number of the sheet is in the manuscript
            self.assertIn(n, self.main, n)
        for doi in ("10.1007/s10994-024-06550-x", "10.1007/s10994-024-06574-3"):
            self.assertIn(doi, self.main)
        self.assertNotIn("[[AUTHOR", sheet)
        self.assertNotIn("An earlier version was submitted to Neurocomputing", sheet)
        self.assertIn("No. No part of the paper has been published before", sheet)
        letter = text_of(DOCS / "MLJ_cover_letter.docx")
        self.assertNotIn("[[AUTHOR", letter)
        self.assertIn("8 December 2026", letter)
        self.assertIn("submitted to Neurocomputing in December 2026", letter)
        self.assertIn("Dear Editor-in-Chief,", letter)
        self.assertIn(TITLE, letter)
        for doi in ("10.1007/s10994-024-06550-x", "10.1007/s10994-024-06574-3", "10.5281/zenodo.24285532",
                    "10.5281/zenodo.24333540", "10.5281/zenodo.24416017", "10.5281/zenodo.24495658",
                    "10.5281/zenodo.24285531", "10.5281/zenodo.24551101"):
            self.assertIn(doi, letter)
        self.assertNotRegex(letter, r"\.md\b|\.py\b|docs/|paper/|\bD\d{2}\b|\bT\d\.\d\b")
        for n in set(re.findall(r"\d+(?:[.,]\d+)*%", letter)):
            self.assertIn(n, self.main, n)
        for path in (DOCS / "MLJ_cover_letter.md", DOCS / "MLJ_contribution_information_sheet.md",
                     DOCS / "MLJ_UPLOAD_CHECKLIST.md"):
            self.assertIn(TITLE, path.read_text(encoding="utf8"), path.name)

    def test_final_passes_when_no_markers_remain(self):
        run = subprocess.run([sys.executable, str(PAPER / "build_paper.py"), "--mlj", "--final"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        self.assertIn("--mlj --final: no markers remain", run.stdout)


if __name__ == "__main__":
    unittest.main()
