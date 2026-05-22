import wb
import pandas as pd
import numpy as np
import lda_utils

"""
PARAMETROS
"""
BENCHMARK_COUNTRY_ISO2 = "AR"
SEED = 123
MISSING_WEIGHT = 0.3
HOP_GDP_PORC = 0.0004
N_SIM = 100_000
HOP_RISK_PROFILE = 0.5

"""
SETUP
"""
country_iso2 = "MX"
indicators = [
    "SP.URB.TOTL.IN.ZS",     # Urbanización mínima
    "IT.NET.USER.ZS",        # Internet mínimo
    "IC.TAX.TOTL.CP.ZS",    # Presión fiscal mínima
    "IS.ROD.DNST.K2"       # Densidad vial mínima
]
rng = np.random.default_rng(SEED)

"""
BUILD WB DATA FRAMES
"""

iso3_benchmark = wb.iso2_to_iso3(BENCHMARK_COUNTRY_ISO2)
iso3_country = wb.iso2_to_iso3(country_iso2)

df_benchmark = wb.build_macro_dataframe(iso3_benchmark, indicators)
df_country = wb.build_macro_dataframe(iso3_country, indicators)

"""
BUILD FRECUENCY DISTRIBUTION
"""

events = (df_benchmark > df_country).astype("Int8")[indicators]

na_benchmark = df_benchmark.isna().astype("Int8")[indicators]
na_country = df_country.isna().astype("Int8")[indicators]
missing = na_benchmark + na_country
latent_missing = rng.binomial(1, MISSING_WEIGHT, size=missing.shape)

efective_events = events + latent_missing * missing

n_siniestros = efective_events.sum(axis=1)

frec_var = lda_utils.build_frequency_var(
    n_siniestros,
    fail=events,
    missing=missing,
    gamma=MISSING_WEIGHT,
    rng=rng,
    n_sim=N_SIM
)

frecs = frec_var.get('frecs')

frecs = np.asarray(frecs)

"""
BUILD SEVERITY DISTRIBUTION
"""

gdp_benchmark_mean = df_benchmark["gdp"].mean()
gdp_country_mean = df_country["gdp"].mean()

base_gdp = gdp_country_mean - gdp_benchmark_mean

base_loss = HOP_GDP_PORC * base_gdp

relative_loss = np.clip((df_benchmark - df_country) / df_benchmark, 0, None)[indicators]

mean_severity = relative_loss.mean().mean()
std_severity = relative_loss.std().mean()

total_loss = (base_loss * relative_loss).sum(axis=1)

def severity_by_frec(frec):
    return total_loss.mean() * rng.lognormal(mean_severity, std_severity, size=frec)

"""
BUILD LOSS DISTRIBUTION
"""

ld = np.zeros(N_SIM)

for i in range(N_SIM):
    n = frecs[i]
    if n > 0:
        ld[i] = severity_by_frec(n).sum()


"""
REPORTING
"""

EL = ld.mean()
VaR90 = np.quantile(ld, 0.90)
TVaR90 = ld[ld >= VaR90].mean()
VaR95 = np.quantile(ld, 0.95)
TVaR95 = ld[ld >= VaR95].mean()
VaR99 = np.quantile(ld, 0.99)
TVaR99 = ld[ld >= VaR99].mean()
EC = VaR99 - EL
Premium = EL + EC * HOP_RISK_PROFILE
Score = HOP_RISK_PROFILE * (EC / EL)

print({
    "Benchmark": BENCHMARK_COUNTRY_ISO2,
    "Country": country_iso2,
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
        "Risk_Tolerance_RHO": HOP_RISK_PROFILE,
        "Technical_Premium": Premium,
        "Risk_Loading": EC * HOP_RISK_PROFILE
    },
    "Risk_Score": Score
})

