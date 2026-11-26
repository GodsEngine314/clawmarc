"""Cranfield and Reuters sources, built from small fixtures in the original formats."""

import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from mintkit.cli import main
from mintkit.models import ModelSpec
from mintkit.sources import load_source, select

CRAN_DOCS = """.I 1
.T
wing flutter .
.A
smith,a.
.B
j. ae. 1958.
.W
wing flutter .
  flutter of a swept
wing was measured .
.I 2
.T
.A
.B
.W
.I 3
.T
boundary layers .
.A
.B
.W
boundary layers .
laminar boundary layer growth .
"""
CRAN_QUERIES = """.I 001
.W
what causes wing
flutter .
.I 004
.W
how do boundary layers grow .
"""
CRAN_QRELS = "1 1 1\n1 3 4\n1 1 -1\n2 3 2\n2 2 3\n2 9 -1\n"


def _cranfield(directory: Path) -> Path:
    directory.mkdir()
    for name, text in (("cran.all.1400", CRAN_DOCS), ("cran.qry", CRAN_QUERIES), ("cranqrel", CRAN_QRELS)):
        (directory / name).write_text(text, encoding="latin-1")
    return directory


def test_cranfield_grades_queries_and_title_repeat(tmp_path):
    source = load_source(f"cranfield:{_cranfield(tmp_path / 'cran')}")
    docs = list(source.iter_docs())
    assert [doc.doc_id for doc in docs] == ["1", "3"]
    assert source.skipped == ["2"]
    assert docs[0].title == "wing flutter ."
    assert docs[0].text == "flutter of a swept wing was measured ."
    assert docs[0].meta == {"author": "smith,a.", "bib": "j. ae. 1958."}
    assert docs[0].embed_title
    assert [(query.qid, query.text) for query in source.queries("test")] == [
        ("1", "what causes wing flutter ."), ("2", "how do boundary layers grow ."),
    ]
    # Code 1 (complete answer) becomes 4; -1 rows and skipped documents are dropped.
    assert source.qrels("test") == {"1": {"1": 4, "3": 1}, "2": {"3": 3}}
    assert source.count() == 2
    with pytest.raises(ValueError, match="Unknown Cranfield split"):
        source.queries("dev")


def test_cranfield_reads_the_tarball(tmp_path):
    directory = _cranfield(tmp_path / "cran")
    archive = tmp_path / "cran.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(directory.iterdir()):
            tar.add(path, arcname=path.name)
    from_tar, from_dir = load_source(f"cranfield:{archive}"), load_source(f"cranfield:{directory}")
    assert list(from_tar.iter_docs()) == list(from_dir.iter_docs())
    assert from_tar.qrels("test") == from_dir.qrels("test")
    assert list(from_tar.describe()["files"]) == [str(archive)]


OLD_SGM = """<!DOCTYPE lewis SYSTEM "lewis.dtd">
<REUTERS TOPICS="YES" LEWISSPLIT="TRAIN" CGISPLIT="TRAINING-SET" OLDID="5544" NEWID="1">
<DATE>26-FEB-1987 15:01:01.79</DATE>
<TOPICS><D>cocoa</D></TOPICS>
<PLACES><D>el-salvador</D><D>usa</D></PLACES>
<PEOPLE></PEOPLE>
<ORGS></ORGS>
<EXCHANGES></EXCHANGES>
<COMPANIES></COMPANIES>
<UNKNOWN> &#5;&#5;&#5;C T
&#22;&#22;&#1;f0704&#31;reute</UNKNOWN>
<TEXT>&#2;
<TITLE>BAHIA COCOA REVIEW</TITLE>
<DATELINE>    SALVADOR, Feb 26 - </DATELINE><BODY>Showers continued throughout the week in
the Bahia cocoa zone, said &lt;Comissaria Smith&gt;.
    Arrivals were 155,221 bags.
 reuter
 Reuter
&#3;</BODY></TEXT>
</REUTERS>
<REUTERS TOPICS="YES" LEWISSPLIT="TEST" CGISPLIT="TRAINING-SET" OLDID="5545" NEWID="2">
<DATE>26-FEB-1987 15:02:20.00</DATE>
<TOPICS><D>earn</D></TOPICS>
<PLACES><D>usa</D></PLACES>
<PEOPLE></PEOPLE><ORGS></ORGS><EXCHANGES></EXCHANGES><COMPANIES></COMPANIES>
<UNKNOWN></UNKNOWN>
<TEXT TYPE="BRIEF">&#2;
<TITLE>BRIEF ITEM HEADLINE ONLY</TITLE>
&#3;</TEXT>
</REUTERS>
<REUTERS TOPICS="NO" LEWISSPLIT="NOT-USED" CGISPLIT="TRAINING-SET" OLDID="5546" NEWID="3">
<DATE>26-FEB-1987 15:03:00.00</DATE>
<TOPICS><D>earn</D><D>money-fx</D></TOPICS>
<PLACES></PLACES><PEOPLE></PEOPLE><ORGS></ORGS><EXCHANGES></EXCHANGES><COMPANIES></COMPANIES>
<UNKNOWN></UNKNOWN>
<TEXT TYPE="UNPROC">&#2;
FEDERAL RESERVE WEEKLY REPORT
Net free reserves 644 vs 1,337
&#3;</TEXT>
</REUTERS>
"""


def _old_reuters(directory: Path) -> Path:
    directory.mkdir()
    (directory / "reut2-000.sgm").write_text(OLD_SGM, encoding="latin-1")
    (directory / "README.txt").write_text("ignored", encoding="ascii")
    return directory


def test_old_reuters_separates_title_body_and_labels(tmp_path):
    source = load_source(f"oldreuters:{_old_reuters(tmp_path / 'old')}")
    first, unprocessed = source.iter_docs()
    assert first.doc_id == "1"
    assert first.title == "BAHIA COCOA REVIEW"
    assert first.text == (
        "Showers continued throughout the week in the Bahia cocoa zone, said <Comissaria Smith>.\n\n"
        "Arrivals were 155,221 bags."
    )
    assert "BAHIA COCOA REVIEW" not in first.text and "cocoa" not in first.title.split()
    assert not first.embed_title
    assert first.meta["topics"] == ["cocoa"] and first.meta["places"] == ["el-salvador", "usa"]
    assert first.meta["dateline"] == "SALVADOR, Feb 26 -"
    assert first.meta["lewis_split"] == "TRAIN"
    # The BRIEF story has only a headline and is skipped; UNPROC keeps its raw text.
    assert unprocessed.doc_id == "3" and unprocessed.title is None
    assert unprocessed.text.startswith("FEDERAL RESERVE WEEKLY REPORT")
    assert source.count() == 2


def test_old_reuters_topics_split(tmp_path):
    source = load_source(f"oldreuters:{_old_reuters(tmp_path / 'old')}")
    assert source.splits() == ["topics"]
    assert [(query.qid, query.text) for query in source.queries("topics")] == [
        ("cocoa", "cocoa"), ("earn", "earnings and earnings forecasts"), ("money-fx", "money foreign exchange"),
    ]
    # The skipped BRIEF story (NEWID 2, earn) is not judged.
    assert source.qrels("topics") == {"cocoa": {"1": 1}, "earn": {"3": 1}, "money-fx": {"3": 1}}
    selection = select(source, "qrels:1", split="topics", seed=3)
    assert len(selection.queries) == 1


def _newsml(item_id: int, headline: str, topics: list[str], paragraphs: list[str]) -> str:
    codes = "".join(f'<code code="{code}"><editdetail action="confirmed"/></code>' for code in topics)
    body = "".join(f"<p>{text}</p>" for text in paragraphs)
    return (
        '<?xml version="1.0" encoding="iso-8859-1" ?>\n'
        f'<newsitem itemid="{item_id}" id="root" date="1996-08-20" xml:lang="en">\n'
        f"<title>MEXICO: {headline}</title>\n<headline>{headline}</headline>\n"
        f"<byline>A Writer</byline>\n<dateline>MEXICO CITY</dateline>\n<text>\n{body}\n</text>\n"
        '<metadata>\n<codes class="bip:countries:1.0"><code code="MEX"/></codes>\n'
        f'<codes class="bip:topics:1.0">{codes}</codes>\n'
        '<codes class="bip:industries:1.0"><code code="I81402"/></codes>\n'
        '<dc element="dc.date.published" value="1996-08-20"/>\n</metadata>\n</newsitem>\n'
    )


def _new_reuters(directory: Path) -> Path:
    directory.mkdir()
    with zipfile.ZipFile(directory / "19960820.zip", "w") as archive:
        archive.writestr("10newsML.xml", _newsml(10, "Markets rally", ["CCAT", "M11"], ["Stocks rose.", "Rates fell."]))
        archive.writestr("9newsML.xml", _newsml(9, "Peso steady", ["M11", "MCAT"], ["The peso held."]))
        archive.writestr("11newsML.xml", _newsml(11, "Empty story", ["M11"], []))
    with zipfile.ZipFile(directory / "19960821.zip", "w") as archive:
        archive.writestr("12newsML.xml", _newsml(12, "Strike ends", ["CCAT", "C42"], ["Workers returned."]))
    with zipfile.ZipFile(directory / "codes.zip", "w") as archive:
        archive.writestr("topic_codes.txt", "ignored")
    (directory / "tmp").mkdir()
    (directory / "tmp" / "10newsML.xml").write_text(_newsml(10, "Duplicate", ["M11"], ["Copy."]), encoding="latin-1")
    (directory / "topic_codes.txt").write_text(
        "; Topic Codes\n; CODE\tDESCRIPTION\nC42\tLABOUR\nCCAT\tCORPORATE/INDUSTRIAL\nM11\tEQUITY MARKETS\n",
        encoding="latin-1",
    )
    return directory


def test_new_reuters_reads_day_archives_only(tmp_path):
    source = load_source(f"newreuters:{_new_reuters(tmp_path / 'new')}")
    docs = list(source.iter_docs())
    # Numeric itemid order within a day, days in order; the empty story is skipped.
    assert [doc.doc_id for doc in docs] == ["9", "10", "12"]
    rally = docs[1]
    assert rally.title == "Markets rally"
    assert rally.text == "Stocks rose.\n\nRates fell."
    assert "Markets rally" not in rally.text and not rally.embed_title
    assert rally.meta["original_title"] == "MEXICO: Markets rally"
    assert rally.meta["topics"] == ["CCAT", "M11"]
    assert rally.meta["countries"] == ["MEX"] and rally.meta["industries"] == ["I81402"]
    assert [doc.doc_id for doc in source.get_docs(["12", "9", "11", "404"])] == ["9", "12"]
    assert list(source.describe()["files"]) == ["19960820.zip", "19960821.zip"]


def test_new_reuters_topics_split_and_bounds(tmp_path):
    root = _new_reuters(tmp_path / "new")
    source = load_source(f"newreuters:{root}")
    assert [(query.qid, query.text) for query in source.queries("topics")] == [
        ("C42", "labour"), ("CCAT", "corporate/industrial"), ("M11", "equity markets"), ("MCAT", "MCAT"),
    ]
    assert source.qrels("topics")["M11"] == {"9": 1, "10": 1}
    bounded = load_source(f"newreuters:{root}", topic_min_docs=2, topic_max_docs=2)
    assert list(bounded.qrels("topics")) == ["CCAT", "M11"]
    assert bounded.describe()["topics_split"]["queries"] == 2
    with pytest.raises(ValueError, match="bounds"):
        load_source(f"newreuters:{root}", topic_min_docs=3, topic_max_docs=2)


def _sidecars(run_root: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(run_root.glob("**/*.cxcc.json"))]


@pytest.mark.parametrize("embed_title", [False, True])
def test_reuters_title_stays_out_of_embedded_text(tmp_path, capsys, monkeypatch, fake_model, embed_title):
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_args, **_kwargs: fake_model(dimensions=self.dim))
    root = _old_reuters(tmp_path / "old")
    options = [
        "mint", f"oldreuters:{root}", "--models", "bge", "--layout", "files", "--include-preimage",
        "--issued-unix", "1782071790", "--quiet", "--no-direct-ids", "--prep-workers", "1",
        "--runs-dir", str(tmp_path / "runs"), "--embed-title" if embed_title else "--no-embed-title",
    ]
    assert main(options) == 0
    run_dir = Path(capsys.readouterr().out.strip())
    sidecars = {meta["text_segments"]["title"]: meta["text_segments"] for meta in _sidecars(run_dir)}
    cocoa = sidecars["BAHIA COCOA REVIEW"]
    if embed_title:
        assert cocoa["title_source"] == "dataset"
        assert cocoa["embedding_preimage"].startswith("BAHIA COCOA REVIEW Showers")
    else:
        assert cocoa["title_source"] == "dataset-unembedded"
        assert cocoa["embedding_preimage"].startswith("Showers continued")
        assert "BAHIA" not in cocoa["embedding_preimage"]
    queries = [json.loads(line) for line in (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {query["qid"] for query in queries} == {"cocoa", "earn", "money-fx"}
