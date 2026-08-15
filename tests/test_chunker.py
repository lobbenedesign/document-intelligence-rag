from docrag.ingestion.chunker import chunk_document, split_sentences
from docrag.models import Document


def _doc(text: str) -> Document:
    return Document(document_id="d1", title="Test Doc", source_type="test", text=text)


class TestSplitSentences:
    def test_splits_on_terminal_punctuation(self):
        assert split_sentences("Prima frase. Seconda frase! Terza frase?") == [
            "Prima frase.",
            "Seconda frase!",
            "Terza frase?",
        ]

    def test_ignores_empty_input(self):
        assert split_sentences("   ") == []

    def test_single_sentence_no_terminal_punctuation(self):
        assert split_sentences("Una frase senza punto finale") == ["Una frase senza punto finale"]


class TestChunkDocument:
    def test_empty_document_produces_no_chunks(self):
        assert chunk_document(_doc("")) == []

    def test_never_splits_mid_sentence(self):
        text = " ".join(f"Questa è la frase numero {i}." for i in range(20))
        chunks = chunk_document(_doc(text), max_chars=100, overlap_sentences=0)
        for chunk in chunks:
            assert chunk.text.strip().endswith((".", "!", "?"))

    def test_a_single_sentence_longer_than_max_chars_is_not_truncated(self):
        long_sentence = "Parola " * 40 + "fine."
        chunks = chunk_document(_doc(long_sentence), max_chars=20, overlap_sentences=0)
        assert len(chunks) == 1
        assert chunks[0].text == long_sentence

    def test_overlap_repeats_the_last_n_sentences_in_the_next_chunk(self):
        sentences = [f"Frase numero {i} con del testo di riempimento." for i in range(6)]
        text = " ".join(sentences)
        chunks = chunk_document(_doc(text), max_chars=90, overlap_sentences=1)
        assert len(chunks) >= 2
        # the last sentence of chunk N appears again as the first of chunk N+1
        for i in range(len(chunks) - 1):
            last_sentence_of_current = split_sentences(chunks[i].text)[-1]
            first_sentence_of_next = split_sentences(chunks[i + 1].text)[0]
            assert last_sentence_of_current == first_sentence_of_next

    def test_chunk_ids_are_stable_and_ordered(self):
        text = " ".join(f"Frase {i}." for i in range(10))
        chunks = chunk_document(_doc(text), max_chars=30, overlap_sentences=0)
        assert [c.chunk_id for c in chunks] == [f"d1-chunk-{i:02d}" for i in range(len(chunks))]
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_chunks_carry_document_metadata(self):
        doc = Document(document_id="d2", title="Titolo", source_type="regolamento", text="Una frase.")
        [chunk] = chunk_document(doc)
        assert chunk.document_id == "d2"
        assert chunk.document_title == "Titolo"
        assert chunk.source_type == "regolamento"
