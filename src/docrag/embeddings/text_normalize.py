"""Italian tokenization + stemming for the TF-IDF embedder.

Plain TF-IDF over raw tokens misses obvious matches an Italian speaker would
consider trivially the same word: "pago" (I pay) and "pagamento" (payment)
share no substring pattern simple enough for a hand-rolled rule, but a
proper Snowball stemmer collapses both to "pag". This was found empirically,
not assumed — a query phrased as "cosa succede se non pago le rate del
mutuo?" originally scored the correct chunk (which uses "mancato pagamento
di sette rate") *below* an unrelated document, because "pago" and
"pagamento" were distinct, unrelated tokens to the vectorizer. Stemming both
to "pag" is what makes that query retrieve the right chunk — see
docs/adr/0003 and tests/test_text_normalize.py for the concrete case.
"""

from __future__ import annotations

import re

from nltk.stem.snowball import SnowballStemmer

_TOKEN_RE = re.compile(r"[a-zàèéìòù]+")
_stemmer = SnowballStemmer("italian")

_STOPWORDS = frozenset(
    "il lo la i gli le un uno una di a da in con su per tra fra e o ma se non "
    "che chi cui come dove quando perché più meno molto poco tutto tutti ogni "
    "questo questa questi queste quello quella quelli quelle è sono sia essere "
    "al allo alla ai agli alle del dello della dei degli delle nel nello nella "
    "nei negli nelle sul sullo sulla sui sugli sulle si ci vi ne anche pure "
    "già mai ancora così quindi dunque suo sua suoi sue mio mia miei mie "
    "posso puoi può possiamo potete possono voglio vuoi vuole vogliamo volete "
    "vogliono devo devi deve dobbiamo dovete devono faccio fai facciamo fate "
    "qual quale quali cosa mi ti gli le lo la ho hai ha abbiamo avete hanno".split()
)


def tokenize_and_stem(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [_stemmer.stem(t) for t in tokens if t not in _STOPWORDS and len(t) > 2]
