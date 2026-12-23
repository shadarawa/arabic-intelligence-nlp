from arabic_intelligence.preprocessing import normalize_arabic, tokenize_arabic


def test_normalizes_alef_and_diacritics():
    assert normalize_arabic("أَحْمَد") == "احمد"


def test_preserves_negation():
    assert "ليس" in normalize_arabic("الخدمة ليست جيدة")


def test_removes_urls_and_mentions():
    result = normalize_arabic("رائع @user https://example.com")
    assert "@user" not in result
    assert "https" not in result
    assert "رائع" in result


def test_tokenizer_empty_and_nonempty():
    assert tokenize_arabic("") == []
    assert tokenize_arabic("هذا اختبار") == ["هذا", "اختبار"]
