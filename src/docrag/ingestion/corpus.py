"""Synthetic banking document corpus.

Every document below is original text written for this project — no real
bank's terms, fee schedule or privacy notice is reproduced or paraphrased
from a real source. Same discipline as data/synthetic.py in
transaction-intelligence-agent: a demo that needs believable banking prose
does not need real banking data to get it, and using real data here would
raise exactly the GDPR/confidentiality questions this repo's own retrieval
system is meant to help a bank answer carefully.
"""

from __future__ import annotations

from docrag.models import Document

_CONTO_CORRENTE = Document(
    document_id="doc-conto-base",
    title="Foglio Informativo — Conto Corrente Base",
    source_type="foglio_informativo",
    text=(
        "Il Conto Corrente Base è riservato ai clienti consumatori e prevede un canone "
        "annuo di 36 euro, addebitato in quattro rate trimestrali di 9 euro ciascuna. "
        "Il canone include dieci operazioni gratuite al mese fra bonifici SEPA in uscita, "
        "prelievi presso sportelli automatici del gruppo e pagamenti con carta di debito. "
        "Oltre la decima operazione mensile, ogni operazione aggiuntiva è addebitata a 0,80 euro. "
        "Il prelievo presso ATM di altre banche in Italia costa 2 euro a operazione; "
        "il prelievo presso ATM all'estero nell'area SEPA costa 3 euro più un cambio "
        "valutario dello 0,5% se la valuta non è l'euro. "
        "Non è previsto alcun fido automatico: uno scoperto non autorizzato comporta "
        "l'addebito di interessi al tasso del 12% annuo calcolato sui giorni di effettivo "
        "utilizzo, oltre a una commissione di istruttoria veloce di 20 euro per ogni "
        "trimestre in cui si verifica uno sconfino, se l'importo dello sconfino supera "
        "500 euro o si protrae oltre sette giorni consecutivi. "
        "L'apertura del conto è gratuita e non richiede un deposito minimo iniziale. "
        "La chiusura del conto è gratuita in qualsiasi momento, senza penali, con un "
        "preavviso di trenta giorni se il conto presenta un saldo positivo da trasferire "
        "su un altro conto indicato dal cliente. "
        "L'estratto conto è disponibile gratuitamente in formato digitale con cadenza "
        "mensile; la richiesta di copia cartacea è a pagamento, 3 euro per invio postale."
    ),
)

_SEPA_INSTANT = Document(
    document_id="doc-sepa-instant",
    title="Regolamento — Bonifico SEPA Instant",
    source_type="regolamento",
    text=(
        "Il bonifico SEPA Instant consente il trasferimento di fondi fra conti in area "
        "SEPA con accredito sul conto del beneficiario entro dieci secondi dall'invio "
        "dell'ordine, ventiquattro ore su ventiquattro, tutti i giorni dell'anno inclusi "
        "festivi e weekend. "
        "L'importo massimo per singola operazione è di 15.000 euro; il plafond giornaliero "
        "complessivo per i clienti consumatori è di 30.000 euro, elevabile su richiesta "
        "previa valutazione del profilo di rischio del cliente. "
        "Prima dell'autorizzazione del pagamento viene eseguito un controllo di "
        "corrispondenza fra il nome del beneficiario indicato dall'ordinante e "
        "l'intestatario reale dell'IBAN di destinazione (Verification of Payee). "
        "In caso di mancata corrispondenza, l'ordinante riceve un avviso prima di "
        "confermare il pagamento e può comunque procedere assumendosene la responsabilità, "
        "oppure annullare l'operazione senza alcun costo. "
        "La commissione per bonifico SEPA Instant è di 1 euro per operazione per i clienti "
        "privati; è inclusa senza sovrapprezzo nel canone per i clienti titolari di Conto "
        "Corrente Base che non abbiano esaurito le operazioni gratuite mensili. "
        "Se il pagamento non può essere completato entro la finestra dei dieci secondi per "
        "indisponibilità tecnica della banca ricevente, il sistema effettua fino a tre "
        "tentativi di re-invio nell'arco di un'ora; se tutti i tentativi falliscono, "
        "l'importo non lascia mai il conto dell'ordinante e nessuna commissione viene "
        "addebitata per il tentativo non riuscito. "
        "Un bonifico SEPA Instant, una volta accreditato, non può essere revocato "
        "unilateralmente dall'ordinante: un eventuale storno richiede il consenso "
        "esplicito del beneficiario o l'apertura di una procedura di richiamo fondi per "
        "sospetta frode, gestita dal servizio reclami."
    ),
)

_CARTA_CREDITO = Document(
    document_id="doc-carta-gold",
    title="Termini e Condizioni — Carta di Credito Gold",
    source_type="termini_e_condizioni",
    text=(
        "La Carta di Credito Gold è una carta revolving con plafond personalizzato fino a "
        "10.000 euro, soggetto a valutazione del merito creditizio al momento della richiesta "
        "e rivedibile annualmente. "
        "Il canone annuo è di 60 euro, azzerato per il primo anno e per gli anni successivi "
        "in cui la spesa complessiva sulla carta superi 3.000 euro. "
        "Il tasso di interesse applicato in caso di rimborso rateale (opzione revolving) è "
        "del 19,90% annuo (TAEG variabile, comprensivo di spese di gestione), calcolato sul "
        "saldo residuo mensile. "
        "L'estratto conto mensile riepiloga le spese del periodo; il cliente può scegliere "
        "fra rimborso a saldo (senza interessi, entro 25 giorni dalla data di chiusura "
        "dell'estratto conto) o rimborso rateale con rata minima pari al 5% del saldo o "
        "50 euro, a seconda di quale importo sia maggiore. "
        "In caso di smarrimento o furto, il cliente deve contattare immediatamente il "
        "servizio blocco carte attivo 24 ore su 24; le operazioni non autorizzate "
        "effettuate prima della richiesta di blocco sono rimborsate integralmente entro "
        "dieci giorni lavorativi, salvo il caso di colpa grave o dolo del titolare, in "
        "conformità alla normativa PSD2 sui servizi di pagamento. "
        "La procedura di chargeback per contestare un addebito non riconosciuto o una "
        "merce non ricevuta va aperta entro 120 giorni dalla data dell'operazione contestata "
        "tramite il servizio clienti o l'area riservata; l'esito della contestazione viene "
        "comunicato entro 90 giorni. "
        "Il prelievo di contante tramite ATM con la carta di credito è soggetto a una "
        "commissione del 4% dell'importo prelevato, minimo 5 euro, e gli interessi sul "
        "prelievo decorrono dal giorno dell'operazione, senza periodo di grazia."
    ),
)

_PRIVACY = Document(
    document_id="doc-privacy",
    title="Informativa Privacy e Trattamento Dati Personali",
    source_type="informativa_privacy",
    text=(
        "I dati personali del cliente sono trattati dalla banca, in qualità di titolare del "
        "trattamento, per finalità contrattuali (gestione del rapporto di conto corrente e "
        "dei servizi accessori), per obblighi di legge (antiriciclaggio, adeguata verifica "
        "della clientela, segnalazioni all'Anagrafe Tributaria) e, previo consenso specifico "
        "e revocabile in ogni momento, per finalità di marketing e profilazione commerciale. "
        "La base giuridica del trattamento per finalità contrattuali e di legge non richiede "
        "il consenso del cliente, essendo necessaria all'esecuzione del contratto o "
        "all'adempimento di un obbligo normativo. "
        "I dati sono conservati per la durata del rapporto contrattuale e, successivamente "
        "alla sua cessazione, per un periodo di dieci anni ai fini di adempimento degli "
        "obblighi di legge in materia fiscale e antiriciclaggio, salvo termini diversi "
        "previsti da normative specifiche. "
        "Il cliente può in ogni momento esercitare i diritti previsti dagli articoli 15-22 "
        "del Regolamento UE 2016/679 (GDPR): accesso ai propri dati, rettifica, cancellazione "
        "nei limiti compatibili con gli obblighi di conservazione, limitazione del "
        "trattamento, portabilità dei dati e opposizione al trattamento per finalità di "
        "marketing. La richiesta va indirizzata al Responsabile della Protezione dei Dati "
        "(DPO) tramite l'area riservata o posta raccomandata. "
        "I dati possono essere comunicati a soggetti terzi strettamente necessari "
        "all'erogazione del servizio (circuiti di pagamento, centrali rischi, autorità di "
        "vigilanza) e non sono mai ceduti a terzi per finalità commerciali proprie di questi "
        "ultimi senza consenso esplicito e separato del cliente. "
        "In caso di violazione dei dati personali (data breach) che comporti un rischio "
        "elevato per i diritti e le libertà del cliente, la banca provvede a notificarlo "
        "senza ingiustificato ritardo, come previsto dall'articolo 34 del GDPR."
    ),
)

_RECLAMI = Document(
    document_id="doc-reclami",
    title="Guida ai Reclami e alla Risoluzione delle Controversie",
    source_type="guida_procedurale",
    text=(
        "Il cliente che ritenga di aver subito un disservizio o un addebito non corretto "
        "può presentare reclamo scritto all'Ufficio Reclami della banca, tramite l'area "
        "riservata, posta raccomandata o posta elettronica certificata, allegando la "
        "documentazione a supporto. "
        "L'Ufficio Reclami è tenuto a fornire una risposta motivata entro sessanta giorni "
        "dal ricevimento del reclamo per questioni relative a servizi bancari generici, "
        "ed entro quindici giorni lavorativi per reclami relativi a servizi di pagamento "
        "(bonifici, addebiti diretti, operazioni con carta), in conformità alla normativa "
        "di trasparenza bancaria della Banca d'Italia. "
        "Se la risposta della banca non è soddisfacente, o se non arriva entro i termini "
        "previsti, il cliente può rivolgersi all'Arbitro Bancario Finanziario (ABF), un "
        "organismo indipendente di risoluzione stragiudiziale delle controversie fra "
        "clienti e intermediari bancari, competente per controversie di valore fino a "
        "200.000 euro (illimitato per richieste di risarcimento del danno). "
        "Il ricorso all'ABF può essere presentato solo dopo aver esaurito la procedura di "
        "reclamo diretto alla banca e comunque non oltre dodici mesi dalla presentazione "
        "del reclamo stesso. "
        "Il costo per il cliente che presenta ricorso all'ABF è di 20 euro, rimborsati in "
        "caso di accoglimento anche parziale del ricorso; l'esito della decisione dell'ABF "
        "non è vincolante per il cliente, che mantiene il diritto di rivolgersi "
        "successivamente all'autorità giudiziaria ordinaria. "
        "In alternativa all'ABF, per controversie relative a contratti conclusi online il "
        "cliente può utilizzare la piattaforma europea di risoluzione delle controversie "
        "online (ODR), raggiungibile tramite il portale della Commissione Europea."
    ),
)

_MUTUO = Document(
    document_id="doc-mutuo-fisso",
    title="Foglio Informativo — Mutuo Ipotecario a Tasso Fisso",
    source_type="foglio_informativo",
    text=(
        "Il Mutuo Ipotecario a Tasso Fisso è destinato all'acquisto, costruzione o "
        "ristrutturazione della prima o seconda casa, con importo finanziabile fino "
        "all'80% del valore dell'immobile perizia (LTV), elevabile al 95% con garanzia "
        "integrativa per la prima casa. "
        "La durata del finanziamento va da un minimo di cinque a un massimo di trenta anni; "
        "il tasso di interesse è fisso per l'intera durata del mutuo e determinato al "
        "momento della stipula sulla base dell'IRS di periodo corrispondente maggiorato di "
        "uno spread compreso fra 1,20% e 2,00% in funzione del rapporto LTV e del profilo "
        "creditizio del richiedente. "
        "Le spese di istruttoria ammontano a 500 euro, addebitate al momento "
        "dell'erogazione; le spese di perizia dell'immobile sono a carico del cliente e "
        "variano in funzione del valore dell'immobile, indicativamente fra 200 e 400 euro. "
        "È obbligatoria la stipula di una polizza assicurativa contro i rischi di incendio "
        "e scoppio sull'immobile ipotecato, per l'intera durata del mutuo. "
        "L'estinzione anticipata, totale o parziale, è sempre consentita senza alcuna "
        "penale per i mutui stipulati da persone fisiche per l'acquisto o la "
        "ristrutturazione di immobili ad uso abitativo, in conformità alla normativa sulla "
        "portabilità e surroga dei mutui (Legge Bersani); per mutui a finalità diverse "
        "(ad esempio immobili strumentali a un'attività d'impresa) può essere prevista una "
        "penale di estinzione anticipata fino all'1% del capitale residuo, comunque "
        "indicata esplicitamente nel contratto individuale. "
        "In caso di mancato pagamento di sette rate anche non consecutive, la banca ha "
        "facoltà di dichiarare la decadenza dal beneficio del termine e richiedere "
        "l'immediato rimborso del capitale residuo, fatta salva la possibilità per il "
        "cliente di richiedere una rinegoziazione delle condizioni prima che si arrivi a "
        "tale soglia."
    ),
)

CORPUS: list[Document] = [
    _CONTO_CORRENTE,
    _SEPA_INSTANT,
    _CARTA_CREDITO,
    _PRIVACY,
    _RECLAMI,
    _MUTUO,
]
