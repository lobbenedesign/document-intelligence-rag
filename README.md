# document-intelligence-rag

RAG (Retrieval-Augmented Generation) su documenti bancari: chunking
sentence-aware, retrieval con stemming italiano, risposte sempre citate,
**rifiuto esplicito quando nessun documento è sufficientemente pertinente**
— non un'allucinazione presentata con sicurezza.

[![CI](https://img.shields.io/badge/CI-configured-blue)]()
[![Python](https://img.shields.io/badge/python-3.11-blue)]()
[![Coverage](https://img.shields.io/badge/coverage-97%25-green)]()

## In breve

Leggendo articoli online sul mercato bancario mi sono chiesto come potrebbe essere
organizzato davvero un sistema che risponde a domande su documenti bancari lunghi e densi
(fogli informativi, regolamenti, termini e condizioni) senza inventare risposte plausibili
ma sbagliate — il rischio più concreto di qualunque sistema di ricerca basato su un
modello linguistico. Questo repository è la mia risposta: un motore RAG che cita sempre
la fonte esatta, e si rifiuta esplicitamente di rispondere quando non trova un fondamento
sufficiente nei documenti indicizzati.

**A cosa può servire**: è un esempio concreto di come si costruisce un sistema di ricerca
documentale che preferisce dire "non lo so" a inventare — utile per chi vuole vedere
citazione obbligatoria e rifiuto esplicito implementati e testati, non solo descritti.

![Onboarding della console](docs/screenshots/onboarding.png)

![Console di ricerca documentale con risposta citata dal vivo](docs/screenshots/console-in-use.png)

---

## Problema

"Intelligent document understanding" — comprensione automatica di documenti
non strutturati (fogli informativi, regolamenti, termini e condizioni) — è
una competenza esplicitamente citata come parte del lavoro di un team AI in
banca: centinaia di documenti normativi e contrattuali, migliaia di domande
di clienti e operatori su condizioni, scadenze, procedure. Questo repository
implementa la parte del problema che conta di più per la fiducia
nell'output: non "il sistema risponde", ma "il sistema risponde solo
quando può farlo con una fonte verificabile, e lo dichiara quando non può".

**Cosa NON fa questo progetto** (dichiarato, non omesso): non fa OCR su
documenti scannerizzati (il corpus è testo pulito), non gestisce tabelle o
layout complessi, non ha un vector database reale (vedi
`retrieval/vector_store.py`), e il default offline (TF-IDF) non è un
embedding semantico — non generalizza a sinonimi che non condividono una
radice lessicale, un limite reso esplicito in `docs/adr/0001` e misurato,
non nascosto, in `docs/adr/0003`.

## Architettura

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Synthetic corpus │───▶│  Chunker          │───▶│  Retriever         │
│  (6 documenti,    │    │  sentence-aware,  │    │  embed + index +   │
│  scritti per      │    │  overlap 1 frase  │    │  cosine search     │
│  questo progetto)  │    └──────────────────┘    └──────────────────┘
└──────────────────┘                                       │
                                                             ▼
                                                    ┌──────────────────┐
                                                    │   RagService       │
                                                    │   soglia 0.10 →     │
                                                    │   grounded/rifiuto  │
                                                    └──────────────────┘
                                                             │
                                            ┌────────────────┴────────────────┐
                                     ┌─────────────┐              ┌──────────────────┐
                                     │TfidfEmbedder │              │ OpenAIEmbedder     │
                                     │FakeAnswer-   │              │ OpenAIAnswer-      │
                                     │Synthesizer   │              │ Synthesizer        │
                                     │(default,     │              │ (opzionali,        │
                                     │ offline)     │              │  OPENAI_API_KEY)   │
                                     └─────────────┘              └──────────────────┘
```

`RagService.ask` non chiama mai il synthesizer se nessun chunk supera la
soglia di similarità — la decisione di rifiutare è presa sul retrieval, non
delegata al modello di generazione (`docs/adr/0002`).

## Rispetto ai prodotti di categoria

"Intelligent document understanding" è citato esplicitamente come area di
lavoro del team AI di riferimento per questo portfolio. I sistemi RAG
enterprise di riferimento (AWS Bedrock Knowledge Bases, Azure AI Search,
strumenti interni delle banche) condividono lo stesso principio guida che
questo repository implementa end-to-end: **citazione obbligatoria e rifiuto
esplicito** invece di sintesi libera senza fonte — qui non come slogan ma
come soglia numerica testata (`docs/adr/0002`) con un caso limite dichiarato
(vedi sotto), non come promessa generica di "risposte affidabili".

## Numeri misurati

Valutazione eseguita con `python scripts/demo.py` (12 query pertinenti + 7
fuori tema, etichettate a mano in `eval/labeled_queries.py`, corpus di 6
documenti sintetici / 36 chunk):

| Metrica | Valore |
|---|---|
| Documenti indicizzati | 6 (481 parole medie, 36 chunk totali) |
| Tempo di indicizzazione | ~30 ms per l'intero corpus (TF-IDF, hardware locale) |
| Top-1 accuracy sulle query pertinenti | **100%** (12/12 — il chunk in cima alla classifica proviene sempre dal documento corretto) |
| Tasso di risposta sulle query pertinenti | **91,7%** (11/12 — vedi il caso limite sotto) |
| Tasso di rifiuto sulle query fuori tema | **100%** (7/7) |
| Copertura test | **97%** |
| Test totali | 60, tutti verdi |

**Il caso limite, dichiarato non nascosto:** "Cosa succede se il bonifico
istantaneo non va a buon fine?" recupera correttamente il chunk giusto
(`doc-sepa-instant`, la sezione sui tentativi di re-invio falliti) ma con
punteggio di similarità 0,099 — appena sotto la soglia di grounding di
0,10 — e viene quindi rifiutata invece che risposta. Non è un bug tenuto
nascosto: la stessa soglia (0,099) è anche il punteggio massimo ottenuto da
una query genuinamente fuori tema ("Qual è la capitale del Giappone?", che
recupera un chunk sbagliato). Nessuna soglia singola separa correttamente
questi due casi con TF-IDF — è il limite dichiarato di un embedding
lessicale, non semantico, vedi `docs/adr/0003` per il dettaglio completo di
come è stata calibrata la soglia.

## Console chat (interfaccia)

`make serve` espone anche una console a `http://localhost:8004/` (HTML/JS
statico, nessuna build): un'interfaccia **conversazionale** (non un modulo
di ricerca) dove ogni risposta porta un badge esplicito "fondata su
citazioni" o "rifiutata", le citazioni cliccabili con lo snippet esatto, e
una libreria documenti sempre visibile a fianco — invece di dover indovinare
quali documenti sono indicizzati. Chip di domande suggerite per iniziare
subito. Una modale al primo accesso spiega cosa fa la console e perché
esiste, persistita in `localStorage`. Tema chiaro/scuro con palette
dedicata (verde oliva/oro, ispirata a una biblioteca invece del solito blu
da SaaS).

## Come si esegue

```bash
git clone <repo> && cd document-intelligence-rag
make install
make demo     # indicizza il corpus, esegue la valutazione etichettata, 4 query di esempio — nessuna chiave API richiesta
make test     # 58 test, coverage report
make serve    # FastAPI su http://localhost:8001
              #   POST /ask (domanda in linguaggio naturale)
              #   GET  /documents · /healthz
```

Oppure via Docker: `docker compose up --build`.

Per usare un vero modello di embedding e generazione invece dei default
offline, basta esportare `OPENAI_API_KEY` prima di `make serve` — il
servizio li rileva automaticamente (`docs/adr/0001`), nessun'altra modifica
necessaria.

## Cosa ho imparato / limiti noti

- **La calibrazione di un retriever non si fa a tavolino.** I tre problemi
  documentati in `docs/adr/0003` (mismatch morfologico "pago"/"pagamento",
  falso positivo su "posso"/"possono", falso positivo su "qual") sono
  emersi tutti eseguendo query reali contro l'indice reale e leggendo i
  punteggi grezzi — nessuno era prevedibile scrivendo test unitari a
  priori. I test che li bloccano ora esistono perché quei casi sono stati
  trovati, non il contrario.
- **Un hand-rolled stemmer per l'italiano è più fragile di quanto sembri.**
  Un primo tentativo con regole di suffisso scritte a mano falliva
  esattamente sul caso che doveva risolvere ("pagamento" restava
  invariato). Uno stemmer algoritmico consolidato (`nltk`'s Snowball) lo ha
  risolto senza richiedere download di dati né una dipendenza pesante.
- **Un solo numero di "accuratezza" nasconde più di quanto riveli.**
  `on_topic_top1_accuracy` (il retrieval trova il documento giusto?) e
  `off_topic_refusal_rate` (il sistema si rifiuta quando deve?) sono
  tenute separate in `eval/harness.py` di proposito: un retriever può avere
  top-1 accuracy perfetta sulle domande a cui risponde e restare un sistema
  pericoloso se risponde anche a domande fuori dal suo dominio.
- **TF-IDF, anche con stemming, resta un embedding lessicale.** Non collega
  "istituto di credito" a "banca" se non condividono una radice — un vero
  modello di embedding semantico (locale o via `OpenAIEmbedder`) risolverebbe
  la classe di errore che lo stemming non può toccare.
- **Nessun dato bancario reale è stato usato.** Tutti i sei documenti del
  corpus sono testo originale scritto per questo progetto (`ingestion/corpus.py`),
  non estratti né parafrasati da fogli informativi reali di alcuna banca.
- **Una soglia di similarità unica su query molto brevi resta fragile,
  anche con stemming.** Trovato costruendo la console: "come funziona la
  ricetta della carbonara?" (fuori tema) ottiene 0,168 di similarità con
  un chunk sul mutuo — sopra soglia — perché condivide lo stem `funzion`
  ("funziona" / "in funzione del rapporto LTV"), l'unico termine di
  contenuto che i due testi hanno in comune dopo la rimozione delle
  stopword. Il punteggio non è distinguibile da quello di query genuine
  altrettanto brevi: "cosa succede se non pago le rate del mutuo?" (in
  tema) ottiene 0,146, **più basso** del falso positivo fuori tema. Una
  soglia scalare su cosine similarity non può separare questi due casi
  senza perdere l'uno o l'altro — servirebbe un secondo segnale
  indipendente (es. un minimo di stem di contenuto condivisi, non solo il
  punteggio aggregato) per risolverlo strutturalmente. Non corretto in
  questo repository perché la correzione minima possibile (alzare la
  soglia) avrebbe comunque respinto query genuine ugualmente brevi — vedi
  sopra i numeri misurati, non una scelta arbitraria.

## Decisioni architetturali

- [`ADR-0001`](docs/adr/0001-embedding-provider-agnostic.md) — perché retrieval e sintesi non dipendono da un vendor specifico
- [`ADR-0002`](docs/adr/0002-refuse-instead-of-hallucinate.md) — perché il rifiuto è il comportamento di default, non un caso limite
- [`ADR-0003`](docs/adr/0003-stemming-and-threshold-calibration.md) — stemming italiano e calibrazione empirica della soglia (il processo, non solo il risultato)
- [`ADR-0004`](docs/adr/0004-no-redis-no-blockchain.md) — perché Redis e blockchain non servono qui, e qual è la soglia oltre cui Redis servirebbe

## Nel contesto del portfolio

Terzo repository di [`banca-sandbox`](https://github.com/lobbenedesign/banca-sandbox), scelto
dopo il repositioning del portfolio verso AI/ML/GenAI: un match diretto con
"intelligent document understanding", una competenza citata esplicitamente
come parte del lavoro quotidiano del team di riferimento. Stesso standard
degli altri due repo: numeri misurati non aggettivi, ADR per ogni decisione
non ovvia, `make demo` come unico comando richiesto per vedere il sistema
funzionare, corpus e test costruiti guardando cosa succede davvero quando
lo si esegue — non assunto a tavolino.
