from app.corpus import Page, chunk_page, clean_text


def test_clean_text_strips_running_header_and_page_number():
    raw = "E-INVOICE GUIDELINE (VERSION 4.8)\n13\nThe Supplier’s TIN‑number"
    assert clean_text(raw) == "The Supplier's TIN-number"


def test_chunk_page_overlaps_and_covers_all_words():
    page = Page("doc", 1, " ".join(f"w{i}" for i in range(100)))
    chunks = chunk_page(page, chunk_words=40, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "w99"


def test_chunk_page_empty_page_gives_no_chunks():
    assert chunk_page(Page("doc", 1, ""), chunk_words=40, overlap=10) == []
