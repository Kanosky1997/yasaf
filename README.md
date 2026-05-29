# Yasaf Trading Agent

Agent de trading autonome en mode recherche et paper-trading.

Ce projet suit une progression en six phases :

| Phase | Etat | Contenu |
| --- | --- | --- |
| 1 | Pret | Fetch via CCXT et stockage SQLite |
| 2 | Pret | Strategie EMA crossover + RSI |
| 3 | Pret | Backtesting avec rendement, drawdown et ordres |
| 4 | Pret | Paper trading sur donnees live, sans broker reel |
| 5 | Pret | Dashboard Streamlit |
| 6 | Verrouille | Live trading optionnel, non implemente par defaut |

> Avertissement : ce code est fourni pour l'apprentissage, la simulation et la recherche. Il ne constitue pas un conseil financier et ne doit pas etre branche a un compte reel sans revue humaine, tests, conformite et limites operationnelles strictes.

## Demarrage

Installe le projet en mode editable :

```powershell
cd "C:\Users\JoelLandry\OneDrive - Montagu West Human Capital\Documents\Yasaf"
python -m pip install -e .
```

## Phase 1 - Fetch CCXT + SQLite

```powershell
python -m yasaf.cli fetch --exchange binance --symbol BTC/USDT --timeframe 1h --limit 500 --db data/yasaf.sqlite
```

## Phase 2 - Strategie EMA + RSI

La strategie par defaut utilise :

- EMA rapide : 12
- EMA lente : 26
- RSI : 14
- achat : croisement haussier EMA avec RSI sous zone de surchauffe
- vente : croisement baissier ou sortie RSI/EMA

## Phase 3 - Backtesting

Depuis SQLite :

```powershell
python -m yasaf.cli backtest --exchange binance --symbol BTC/USDT --timeframe 1h --db data/yasaf.sqlite
```

Depuis CSV :

```powershell
python -m yasaf.cli backtest --csv examples/sample_prices.csv --symbol YSF --timeframe 1d
```

## Phase 4 - Paper trading

```powershell
python -m yasaf.cli paper --exchange binance --symbol BTC/USDT --timeframe 1m --iterations 10
```

## Phase 5 - Dashboard Streamlit

Application graphique principale :

```powershell
python -m streamlit run app.py --server.port 8501
```

Puis ouvre :

```text
http://localhost:8501
```

L'interface permet de :

- recuperer les donnees via CCXT ;
- stocker et relire SQLite ;
- configurer EMA, RSI et limites de risque ;
- lancer un backtest ;
- heberger un agent paper-trading dans la session Streamlit ;
- lancer manuellement l'agent sur les dernieres donnees de marche live via CCXT ;
- verifier que le live trading reste verrouille.

Dans l'onglet `Live market test`, le bouton `Fetch live + run agent` recupere les dernieres bougies du marche, alimente l'agent papier et affiche signal, confiance, ordre simule, cash, position et equity.
Les quantites crypto sont fractionnaires, ce qui permet de tester BTC/ETH meme avec des limites de risque faibles.

Pour la simulation continue :

- configure `Starting cash` en dollars ;
- configure obligatoirement `Take Profit (%)` et `Stop Loss (%)` ;
- clique `Start continuous simulation` ;
- l'application boucle ensuite sur les dernieres donnees live, execute uniquement des ordres papier, et ferme les positions papier si TP/SL est touche ;
- clique `Stop continuous simulation` pour arreter la boucle.

L'onglet `Multi-asset simulation` permet d'analyser une liste de paires, avec un broker papier partage et un agent independant par actif. Le capital de depart est commun, puis les limites de risque plafonnent l'allocation par actif. Les paires indisponibles sur l'exchange apparaissent dans `Unavailable assets`.
Le suivi P&L affiche equity, P&L total, P&L latent, allocation et courbe d'evolution. Les positions papier ouvertes peuvent etre fermees manuellement avec `Close selected position now`.

## Phase 6 - Live optionnel

Le live trading est volontairement bloque :

```powershell
python -m yasaf.cli live
```

## Structure

```text
yasaf/
  agent.py      Orchestration autonome tick par tick
  backtest.py   Execution historique et metriques
  broker.py     Broker papier et portefeuille
  dashboard.py  Interface Streamlit
  data.py       CSV et stockage SQLite
  market_data.py Fetch CCXT
  models.py     Objets metier
  paper.py      Boucle paper trading
  risk.py       Garde-fous de risque
  strategy.py   EMA, RSI et signaux
```

## Exemple de resultat

Le backtest imprime :

- la valeur finale du portefeuille ;
- le rendement ;
- le drawdown maximum ;
- le nombre d'ordres executes.

## Prochaines extensions utiles

- connecteur de donnees temps reel ;
- modele de signal plus riche ;
- journalisation structuree ;
- tableau de bord ;
- mode approbation humaine avant execution ;
- connecteur broker uniquement apres durcissement des garde-fous.
