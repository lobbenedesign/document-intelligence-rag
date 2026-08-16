# ADR 0004 — Nessun Redis, nessuna blockchain

## Stato
Accettata

## Contesto
Due domande distinte, sollevate esplicitamente: serve un sistema stile
Redis? Serve una blockchain?

## Decisione: Redis — non nello scope attuale, ma è il candidato più vicino di tutto il portfolio
Non aggiunto, ma questo è il repository del portfolio in cui la domanda è
più vicina a un sì. `InMemoryVectorStore` tiene tutti i vettori TF-IDF di
tutti i chunk in un array Python in memoria di processo — corretto per sei
documenti sintetici, ma è esattamente il tipo di store che un vero vector
database (o Redis con il modulo RediSearch/vector similarity) sostituisce
quando il corpus cresce oltre ciò che sta comodamente in RAM di un singolo
processo, o quando più istanze del servizio devono condividere lo stesso
indice invece di ricalcolarlo ciascuna per conto proprio all'avvio (vedi
`_retriever.index(_chunks)` in `api/main.py`, eseguito una volta per
processo).

Non implementato qui per lo stesso motivo per cui `aml-fraud-graph` non usa
Neo4j: il corpus sintetico di sei documenti sta comodamente in memoria, e
un adattatore Redis-vector scritto contro un problema di scala che questo
ambiente non ha sarebbe stato codice non verificabile. La soglia oltre cui
questo smette di essere vero è chiara: quando il corpus non sta più in RAM
di un singolo processo, o quando il servizio deve scalare a più istanze
senza ricalcolare l'indice a ogni avvio — a quel punto Redis (o un vector
database dedicato: Qdrant, pgvector, Pinecone) è la risposta corretta, non
un'ottimizzazione prematura.

## Decisione: blockchain — non pertinente
Non aggiunta. Il retrieval documentale su testi che la banca già possiede
non è un problema di consenso fra parti indipendenti — è un problema di
ricerca su un corpus di proprietà di un'unica entità. Non c'è nulla da
far concordare fra parti che non si fidano l'una dell'altra. Stessa
conclusione, per ragioni analoghe, negli ADR equivalenti degli altri
repository di questo portfolio.

## Conseguenze
- Nessun cambiamento di codice da questo ADR.
- Se il corpus crescesse oltre la scala dimostrativa attuale, il primo
  cambiamento architetturale sarebbe sostituire `InMemoryVectorStore` con
  un vector database dedicato dietro la stessa interfaccia (`add`,
  `search`) già usata oggi — coerente con `ADR-0001`
  (`embedding-provider-agnostic`), che ha già isolato l'embedder dietro
  un'interfaccia per lo stesso motivo.
