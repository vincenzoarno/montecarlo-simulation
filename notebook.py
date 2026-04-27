import pandas as pd
import numpy as np
import yfinance as yf
import  matplotlib.pyplot as plt

#come prima cosa, utilizza yfinance eper scaricare i dati di una serie di asset.
#in questo caso spy (sp500), qqq(nasdaq), gld(oro), tlt(bond lunghi)
tickers=["SPY","QQQ", "GLD", "TLT"]
weights=np.array([0.45, 0.25, 0.15, 0.15])
prices= yf.download(tickers, period="max", auto_adjust=True)["Close"]
#calcolo i ritorni giornalieri facendo 
returns= prices.pct_change().dropna()
#proviamo 2 strade della simulazione montecarlo all'inizio facciamo il bootstrapping (simulazione storica)
#per prima cosa segnamo il numero di simulazioni
#trasformiamo returns in un array con 
rets=returns.values
n_sims=10000
#il numero di giorni 
horizon=252
#il valore del capitale
initial_value= 10_000
#e creiamo una lista nel quale mettere il valore finale del portafoglio
final_values=[]
#e una lista delle prime 50 simulazioni da salvare
paths_to_plot=[]
#una lista dei max_drawdown
max_drawdown=[]
#ora facciamo il loop
for i in range(n_sims):
   idx= np.random.randint(0, len(rets), size=horizon)
   sampled_returns= rets[idx,:]
   portfolio_returns= sampled_returns @ weights
   portfolio_path= initial_value * np.cumprod(1 + portfolio_returns)
   running_max=np.maximum.accumulate(portfolio_path)
   drawdown= (portfolio_path / running_max)-1
   max_drawdown.append(drawdown.min()) 
   final_values.append(portfolio_path[-1])
   if i <= 50:
       paths_to_plot.append(portfolio_path) 

final_values= np.array(final_values)
prob_loss= (final_values < initial_value).mean()
print("probabilita di finire sotto v0 in percentuale:", prob_loss * 100, "%")
#probabilita di finire sotto v0 in percentuale: 15.129999999999999 %
var_95= np.percentile(final_values, 5)
print("VaR 95% (valore finale al 5° percentile):", var_95)
#VaR 95% (valore finale al 5° percentile): 9286.638103543373
cvar_95 = final_values[final_values <= var_95].mean()
print("CVaR 95% (media dei peggiori 5%):", cvar_95)
#CVaR 95% (media dei peggiori 5%): 8878.014886795218
#iniziamo adesso a rappresentare i grafici.
plt.figure()

plt.hist(final_values, bins=60)

plt.axvline(
    initial_value,
    linestyle="--",
    linewidth=2
)

plt.title("Distribution of Final Portfolio Values")
plt.xlabel("Final Portfolio Value")
plt.ylabel("Frequency")

plt.show()

#prima final_values che contiene il valore finale del portafoglio in ogni simulazione
#adesso facciamo il grafico delle 50 curve che abbbiamo salvato
import matplotlib.pyplot as plt

plt.figure()

for path in paths_to_plot:
    plt.plot(path, linewidth=1)

plt.title("Monte Carlo Portfolio Paths (50 Simulations)")
plt.xlabel("Days")
plt.ylabel("Portfolio Value")

plt.show()
#per fare invece la tabella:

summary = pd.DataFrame({
    "Metric": [
        "Initial Value (V0)",
        "Probability of Finishing Below V0",
        "VaR 95% (Final Value)",
        "CVaR 95% (Worst 5%)"
    ],
    "Value": [
        f"{initial_value:,.0f}",
        f"{prob_loss*100:.2f}%",
        f"{var_95:,.0f}",
        f"{cvar_95:,.0f}"
    ]
})

