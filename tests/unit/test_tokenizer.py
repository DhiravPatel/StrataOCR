import pytest

from strataocr.core.errors import ValidationFailed
from strataocr.recognition.tokenizer import BLANK, CodepointTokenizer, build_standard_vocab
from strataocr.synthetic.corpus import lexicon

LANGS = ["en", "hi", "mr", "gu", "bn", "ta", "te", "kn", "ml", "pa"]


@pytest.fixture(scope="module")
def tok():
    return build_standard_vocab()


@pytest.mark.parametrize("lang", LANGS)
def test_round_trip_lexicons(tok, lang):
    for word in lexicon(lang):
        assert tok.decode(tok.encode(word)) == word


def test_blank_is_zero(tok):
    assert tok.tokens[0] == BLANK
    assert 0 not in tok.encode("abc")
    assert tok.decode([0, tok.encode("a")[0], 0]) == "a"


def test_unknown_raises(tok):
    with pytest.raises(ValidationFailed):
        tok.encode("漢")
    assert tok.unknown_chars("a漢b") == ["漢"]


def test_nfc_applied(tok):
    assert tok.encode("क़") == tok.encode("क़")


def test_vocab_is_stable_and_matches_committed(tok):
    committed = CodepointTokenizer.load("configs/recognition/vocab-v1.json")
    assert committed.sha256 == tok.sha256
    assert len(tok) == len(set(tok.tokens))


def test_rejects_bad_vocab():
    with pytest.raises(ValidationFailed):
        CodepointTokenizer(tokens=("a", "b"))
    with pytest.raises(ValidationFailed):
        CodepointTokenizer(tokens=(BLANK, "a", "a"))
    with pytest.raises(ValidationFailed):
        CodepointTokenizer(tokens=(BLANK, "ab"))


def test_save_load(tmp_path, tok):
    tok.save(tmp_path / "v.json")
    assert CodepointTokenizer.load(tmp_path / "v.json") == tok
