import wb
import numpy as np
import math

country_iso2 = "AR"
model_size = 100_000

iso3 = wb.iso2_to_iso3(country_iso2)

pbi = wb.fetch_gdp_history(iso3, start_year=1990)
log_returns = np.log(pbi["gdp"] / pbi["gdp"].shift(1))
log_returns = log_returns.dropna()

p = log_returns[log_returns < 0].count() / log_returns.count()

E = p
V = p * (1 - p)

print({
    "type": "Bernoulli",
    "E": E,
    "Var": V
})

n = log_returns.count()
PB = lambda x : ( math.factorial(n) / (math.factorial(x) * math.factorial(n - x)) ) * p**x * (1-p)**(n-x)
EB = n * p
VB = n * p * (1 - p)

print({
    "type": "Binominal",
    "E": EB,
    "Var": VB
})

def rand_bernoulli(p):
    return np.random.rand() < p # menor, porque rand() genera una distribución uniforma.

def rand_binominal(n, p):
    # Se suman porque bernoulli devuevle 0 o 1. 
    # Entonces, con esa suma tenes la cantidad de experimentos que dieron 1 en n experimentos
    return sum(rand_bernoulli(p) for _ in range(n)) 

N_MC = 100_000
monaco = [rand_binominal(n, p) for _ in range(N_MC)]

print({
    "E_teorica": n * p,
    "E_simulada": np.mean(monaco),
    "Coincide": np.isclose(np.mean(monaco), n * p, rtol=1e-3)
})
