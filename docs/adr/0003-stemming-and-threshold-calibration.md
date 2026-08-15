# ADR 0003 — Stemming italiano e calibrazione empirica della soglia

## Stato
Accettata

## Contesto
La prima versione di `TfidfEmbedder` tokenizzava senza stemming, con una
stop-word list scritta a mano. Eseguendo query realistiche contro il corpus
reale (non contro casi di test scritti a priori — vedi il processo sotto),
sono emersi tre problemi concreti, non ipotetici:

1. **Mismatch morfologico.** La query "Cosa succede se non pago le rate del
   mutuo?" recuperava come primo risultato un chunk del Conto Corrente Base
   (punteggio 0,084), mentre il chunk realmente rilevante del Mutuo
   Ipotecario — quello che contiene "mancato pagamento di sette rate...
   decadenza dal beneficio del termine" — scorava solo 0,073, sotto qualunque
   soglia ragionevole. Causa: "pago" (verbo, prima persona) e "pagamento"
   (sostantivo) sono token distinti per un tokenizzatore senza stemming, "rate"
   e "rata" idem.
2. **Falsi positivi da parole funzionali ad alta frequenza.** La query
   "Posso disdire un abbonamento Netflix?" (fuori tema, deve essere
   rifiutata) recuperava un chunk dell'informativa privacy con punteggio
   0,125 — sopra la soglia di grounding — perché "posso" e "possono" (dal
   chunk, "I dati possono essere comunicati...") condividevano lo stesso
   token, unico overlap su una query di 4 token: abbastanza per generare un
   coseno ingannevolmente alto.
3. Stesso problema con "qual" (da "Qual è la ricetta della pizza
   margherita?", fuori tema) contro "quale"/interrogativi presenti altrove.

## Decisione
1. `embeddings/text_normalize.py` introduce `tokenize_and_stem`: tokenizza,
   rimuove le stop-word, poi applica `nltk.stem.snowball.SnowballStemmer("italian")`
   — uno stemmer algoritmico consolidato, non regole scritte a mano
   (un tentativo iniziale di regole custom è stato scartato: "pagamento"
   con suffisso "-amento" rimosso lasciava comunque un residuo di 3
   caratteri, insufficiente a distinguere un falso positivo da un vero
   stem — lo Snowball di nltk gestisce questi casi correttamente e non
   richiede download di dati, solo l'algoritmo).
2. La stop-word list è stata estesa con i verbi modali più comuni (posso,
   puoi, deve, voglio, ...) e gli interrogativi (qual, quale, cosa) dopo
   aver osservato empiricamente che generavano falsi positivi — non per
   principio generale, ma perché la query 2 sopra lo ha dimostrato.
3. `DEFAULT_MIN_SIMILARITY = 0.10` in `rag_service.py` è stato scelto
   verificando che rimanga sotto ai punteggi delle query pertinenti reali
   (0,145 per la query sul mutuo, dopo il fix dello stemming) e sopra ai
   punteggi delle query fuori tema (0,079-0,099 nei casi osservati) — con
   un margine che in un caso specifico è nullo (vedi Conseguenze).

## Il processo, non solo il risultato
Nessuno di questi tre problemi era visibile scrivendo test unitari a priori:
sono emersi eseguendo query realistiche contro l'indice reale
(`python3 -c "..."` interattivo, prima di scrivere `tests/test_retriever.py`)
e leggendo i punteggi grezzi. Il corpus della cartella `tests/` riflette
questi casi specifici (`test_stemming_makes_a_verb_form_query_match_a_noun_form_chunk`,
`TestTokenizeAndStem::test_modal_verbs_are_removed_as_stopwords`) — non
sono stati inventati per "avere più test", sono le regressioni concrete
trovate e poi bloccate.

## Alternative scartate
- **Un vero modello di embedding semantico anche offline** (es. un modello
  sentence-transformers scaricato una volta e usato localmente). Avrebbe
  risolto il problema morfologico e quello semantico insieme, ma introduce
  una dipendenza pesante (centinaia di MB di pesi del modello) per un
  corpus di 6 documenti — sproporzionato rispetto al problema, e in
  contrasto con l'obiettivo di `make demo` senza setup. Resta l'estensione
  naturale se il corpus crescesse a dimensioni reali.
- **Alzare la soglia invece di correggere lo stemming.** Avrebbe ridotto i
  falsi positivi ma anche eliminato veri positivi già borderline (il
  bonifico SEPA Instant fallito, punteggio 0,099) — non risolve il problema
  a monte, lo nasconde spostandolo altrove.

## Conseguenze
- `on_topic_top1_accuracy` sul set etichettato: 100% (12/12) dopo il fix
  dello stemming, misurato con `docrag.eval.harness.evaluate` — vedi README
  §Numeri misurati per il numero pre-fix.
- `off_topic_refusal_rate`: 100% (7/7).
- Caso limite dichiarato: "Cosa succede se il bonifico istantaneo non va a
  buon fine?" recupera correttamente il chunk giusto (`doc-sepa-instant`)
  ma con punteggio 0,099, appena sotto la soglia di 0,10 — viene rifiutato
  invece di risposto. Non è stato alzato artificialmente lo stemming o
  abbassata la soglia per far sparire questo caso: è un vero confine fra un
  falso rifiuto (qui) e un vero falso positivo altrove ("Qual è la capitale
  del Giappone?" scora anch'esso 0,099, su un documento sbagliato) — lo
  stesso punteggio, due query semanticamente opposte. TF-IDF, anche con
  stemming, non ha modo di distinguerle: è il limite dichiarato di un
  embedding lessicale, non semantico.
