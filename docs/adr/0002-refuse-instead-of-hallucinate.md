# ADR 0002 — Rifiutare è il comportamento di default, non un caso limite

## Stato
Accettata

## Contesto
Un sistema che risponde a domande su fogli informativi, regolamenti e
termini contrattuali bancari tratta informazioni su cui un cliente prende
decisioni reali (quanto costa estinguere un mutuo in anticipo, entro quanti
giorni posso contestare un addebito). Un RAG che sintetizza sempre una
risposta, anche quando il retrieval non ha trovato nulla di realmente
pertinente, produce il fallimento peggiore possibile in questo dominio:
un'allucinazione presentata con la stessa sicurezza di un fatto verificato.

## Decisione
`RagService.ask` applica una soglia di similarità coseno
(`DEFAULT_MIN_SIMILARITY = 0.10`) ai risultati del retrieval *prima* di
invocare il synthesizer. Se nessun chunk supera la soglia, la richiesta non
raggiunge mai il layer di sintesi: viene restituito `RagAnswer(grounded=False,
citations=[])` con un testo di rifiuto esplicito
(`REFUSAL_TEXT`), non una domanda al modello di "rispondi se puoi".

Questo è rinforzato due volte, non una:
1. La soglia di similarità è la prima linea di difesa, applicata al
   retrieval, indipendente dal synthesizer in uso.
2. `OpenAIAnswerSynthesizer` porta un system prompt che istruisce il modello
   a rispondere esclusivamente dagli estratti forniti e a dichiarare
   esplicitamente quando sono insufficienti — una seconda linea, nel caso in
   cui i chunk passati alla soglia contengano comunque informazione
   parziale che il modello dovrebbe riconoscere come tale.

## Alternative scartate
- **Rispondere sempre, aggiungendo un disclaimer generico** ("questa
  risposta potrebbe non essere accurata"). Sposta l'onere di giudicare
  l'affidabilità sull'utente in ogni singola interazione, invece di farlo
  fare al sistema una volta, nel punto in cui ha effettivamente
  l'informazione per farlo (il punteggio di retrieval).
- **Lasciare che sia solo il prompt del modello generativo a decidere se
  rifiutare.** Fragile: dipende dal modello seguire l'istruzione in modo
  affidabile, e non protegge affatto quando si usa `FakeAnswerSynthesizer`
  (che non "ragiona" sul contenuto, lo presenta soltanto) — la soglia
  applicata al retrieval funziona identicamente con entrambi i synthesizer.

## Conseguenze
- La soglia (0.10) è una scelta di giudizio ingegneristico calibrata
  empiricamente sul corpus reale di questo repository (vedi
  `docs/adr/0003` e README §Numeri misurati), non su un dataset di query
  bancarie reali etichettato in modo indipendente.
- Conseguenza diretta e accettata: un caso genuinamente borderline può
  essere rifiutato quando in realtà un umano lo giudicherebbe rispondibile
  (vedi il caso "bonifico istantaneo non riuscito" nel README, punteggio
  0,099 contro soglia 0,10) — un falso rifiuto è considerato l'errore
  preferibile rispetto a un falso positivo su questo dominio.
