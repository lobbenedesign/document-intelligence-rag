# ADR 0001 — Il retrieval non dipende da un vendor di embedding specifico

## Stato
Accettata

## Contesto
Stesso ragionamento di `transaction-intelligence-agent/docs/adr/0001`, applicato
al layer di embedding invece che al layer di generazione: quale modello di
embedding usare — locale/on-prem per data residency, o un'API hosted — è una
decisione infrastrutturale che un team AI platform di una banca rivede più
volte nel ciclo di vita di un prodotto, non una scelta fatta una volta per
tutte in fase di design.

## Decisione
`docrag.embeddings` espone un `Protocol` (`EmbeddingClient`) con due
responsabilità: `fit(corpus)` (apprendimento del vocabolario, no-op per gli
embedder basati su API) ed `embed(texts)` (restituisce un vettore per testo).
Nessun modulo fuori da `embeddings/` importa un SDK di un vendor specifico.

Sono forniti due client concreti:
- `TfidfEmbedder`: deterministico, offline, zero dipendenze esterne a
  pagamento. È il client di default in test, demo CLI e servizio FastAPI.
- `OpenAIEmbedder`: wrapper sottile sull'SDK `openai`, si attiva
  automaticamente se `OPENAI_API_KEY` è settata.

Lo stesso pattern si applica al layer di sintesi della risposta
(`docrag.llm`, `AnswerSynthesizer` Protocol): `FakeAnswerSynthesizer`
estrattivo di default, `OpenAIAnswerSynthesizer` generativo opzionale.

## Alternative scartate
- **Un solo layer che combina retrieval ed embedding di un vendor specifico
  (es. un client Pinecone che gestisce anche l'embedding).** Più comodo da
  scrivere una volta, ma lega la scelta del vector store a quella del
  modello di embedding — due decisioni indipendenti che in produzione si
  vogliono poter cambiare separatamente.
- **Un framework RAG general-purpose (LlamaIndex, LangChain).** Stesso
  ragionamento di `transaction-intelligence-agent/docs/adr/0001`: la
  superficie di astrazione necessaria qui è piccola (due Protocol, un
  vector store in-memory), un framework generico nasconderebbe la logica
  di grounding dietro livelli di indirection che non aggiungono valore
  dimostrativo a questa scala.

## Conseguenze
- Testare retrieval e grounding non richiede una chiave API né una chiamata
  di rete: `TfidfEmbedder` e `FakeAnswerSynthesizer` giocano lo stesso ruolo
  architetturale di un provider reale.
- Il costo è dichiarato in `docs/adr/0002` e nel README: TF-IDF non è un
  embedding semantico, non generalizza a sinonimi che non condividono una
  radice lessicale.
