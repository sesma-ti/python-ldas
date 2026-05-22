import wb
import pandas as pd
import numpy as np

"""
PARAMETROS
"""
GAMMA = 0.3
SEED = 123
BETA_HOP_COUNTRY = 0.00005
COUNTRY_RISK_MARGIN = 0.6
RHO = 0.5 # Tolerancia al riesgo del negocio

rng = np.random.default_rng(SEED)

"""
INPUTS DEL NEGOCIO
"""

umbrals = {
    "SP.URB.TOTL.IN.ZS": 90,     # Urbanización mínima
    "IT.NET.USER.ZS": 70,        # Internet mínimo
    "IC.TAX.TOTL.CP.ZS": 0.5,    # Presión fiscal mínima
    "IS.ROD.DNST.K2": 0.5        # Densidad vial mínima
}

country_iso2 = "NG"


"""
CONSTRUCCION DE LA TABLA DE DATOS
"""
cols = list(umbrals.keys())

country = wb.iso2_to_iso3(country_iso2)

df = wb.build_macro_dataframe(country, cols)

X = df[cols]
u = pd.Series(umbrals)

fail = (X < u).astype("Int8")
missing = X.isna().astype("Int8")

latent_missing = rng.binomial(1, GAMMA, size=missing.shape)
effective_fail = fail + latent_missing * missing

n_siniestros = effective_fail.sum(axis=1)

"""
CONSTRUCCION DE FRECUENCIAS (1xS)
"""
mean = n_siniestros.mean()
var  = n_siniestros.var(ddof=0)
dispersion_ratio = var / mean

frecs = []
model = ""
N_SIM = 100_000

if 0.8 <= dispersion_ratio <= 1.2:
    model = "poisson"
    frecs = rng.poisson(mean, size=N_SIM)

elif dispersion_ratio < 0.8:
    p_i = fail.mean(axis=0) + GAMMA * missing.mean(axis=0)
    p_i = p_i.clip(0, 1)

    cv = p_i.std() / p_i.mean()

    if cv < 0.1:
        model = "binomial"
        n = len(p_i)
        p = mean / n
        frecs = rng.binomial(n, p, size=N_SIM)

    else:
        model = "poisson-binomial"
        frecs = rng.binomial(
            1,
            p_i.values,
            size=(N_SIM, len(p_i))
        ).sum(axis=1)

else:
    model = "neg_binomial"
    eps = 1e-8
    alpha = max((var - mean) / mean**2, eps)
    r = 1.0 / alpha
    p = r / (r + mean)
    frecs = rng.negative_binomial(r, p, size=N_SIM)


print({
    "model": model,
    "mean": mean,
    "var": var,
    "dispersion": dispersion_ratio,
    "sim_mean": frecs.mean(),
    "sim_var": frecs.var(ddof=0),
})


"""
CONSTRUCCION DE SEVERIDADES

sevs = Base_Deterministica x Riesgo_Aleatorio
Riesgo_Aleatorio ~ LogNormal(u, sigma)
"""
I = np.clip((u - X) / u, 0, None)

BASE_LOSS = BETA_HOP_COUNTRY * df["gdp"].mean()

sevs = BASE_LOSS * I * rng.lognormal(0, COUNTRY_RISK_MARGIN)

impact_index = I.mean().mean()   # severidad estructural país

def simulate_severity(n):
    return BASE_LOSS * impact_index * rng.lognormal(
        0, COUNTRY_RISK_MARGIN, size=n
    )

aggregate_losses = np.zeros(N_SIM)

for i in range(N_SIM):
    n = frecs[i]
    if n > 0:
        aggregate_losses[i] = simulate_severity(n).sum()

EL = aggregate_losses.mean()
VaR90 = np.quantile(aggregate_losses, 0.90)
TVaR90 = aggregate_losses[aggregate_losses >= VaR90].mean()
VaR95 = np.quantile(aggregate_losses, 0.95)
TVaR95 = aggregate_losses[aggregate_losses >= VaR95].mean()
VaR99 = np.quantile(aggregate_losses, 0.99)
TVaR99 = aggregate_losses[aggregate_losses >= VaR99].mean()
EC = VaR99 - EL
Premium = EL + EC * RHO
Score = RHO * (EC / EL)

print({
    "Country": country,
    "Loss_Metrics": {
        "Expected_Loss": EL,
        "Economic_Capital": EC
    },
    "Risk_Measures": {
        "VaR": {
            "90%": VaR90,
            "95%": VaR95,
            "99%": VaR99
        },
        "TVaR": {
            "90%": TVaR90,
            "95%": TVaR95,
            "99%": TVaR99
        }
    },
    "Pricing": {
        "Risk_Tolerance_RHO": RHO,
        "Technical_Premium": Premium,
        "Risk_Loading": EC * RHO
    },
    "Risk_Score": Score
})

