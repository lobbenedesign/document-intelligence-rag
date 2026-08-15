from docrag.embeddings.text_normalize import tokenize_and_stem


class TestTokenizeAndStem:
    def test_verb_and_noun_forms_of_the_same_root_collapse_to_the_same_stem(self):
        # the concrete case documented in text_normalize.py: without stemming
        # "pago" and "pagamento" are unrelated tokens and a query about
        # paying mortgage installments fails to match the chunk that talks
        # about "mancato pagamento" — see docs/adr/0003.
        assert tokenize_and_stem("pago") == tokenize_and_stem("pagamento") == ["pag"]
        assert "rat" in tokenize_and_stem("le rate del mutuo")
        assert "rat" in tokenize_and_stem("una rata mensile")

    def test_common_stopwords_are_removed(self):
        tokens = tokenize_and_stem("il conto è per il cliente")
        assert "il" not in tokens
        assert "per" not in tokens

    def test_modal_verbs_are_removed_as_stopwords(self):
        # found empirically: "posso" un-stemmed collided with "possono" in an
        # unrelated chunk and produced a false-positive retrieval match
        tokens = tokenize_and_stem("posso disdire un abbonamento")
        assert "poss" not in tokens

    def test_interrogative_qual_is_removed(self):
        tokens = tokenize_and_stem("qual è il limite massimo")
        assert not any(t.startswith("qual") for t in tokens)

    def test_short_tokens_are_dropped(self):
        tokens = tokenize_and_stem("ho un conto e un IBAN")
        assert all(len(t) > 2 for t in tokens)

    def test_empty_string_yields_no_tokens(self):
        assert tokenize_and_stem("") == []
