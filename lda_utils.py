import numpy as np

def build_frequency_var(
    n_siniestros,
    *,
    fail=None,
    missing=None,
    gamma=None,
    n_sim=100_000,
    rng = np.random.default_rng(123),
    dispersion_tol=0.2
):
    """
    Construye una variable de frecuencia LDA.

    Regla clave:
    - Sin estructura → subdispersión = Binomial homogénea
    - Poisson-Binomial solo si se pasa fail/missing/gamma
    """

    x = np.asarray(n_siniestros)

    mean = x.mean()
    var = x.var(ddof=0)

    if mean <= 0:
        raise ValueError("La media debe ser positiva")

    dispersion = var / mean

    diagnostics = {
        "mean": mean,
        "var": var,
        "dispersion": dispersion
    }

    # --------------------
    # POISSON
    # --------------------
    if abs(dispersion - 1.0) <= dispersion_tol:
        model = "poisson"
        params = {"lambda": mean}
        frecs = rng.poisson(mean, size=n_sim)

    # --------------------
    # SUBDISPERSIÓN
    # --------------------
    elif dispersion < 1.0 - dispersion_tol:

        # Caso SIN estructura → Binomial homogénea
        if fail is None or missing is None or gamma is None:
            model = "binomial"

            # Soporte mínimo coherente
            n = int(np.ceil(x.max()))
            p = mean / n

            params = {"n": n, "p": p}
            frecs = rng.binomial(n, p, size=n_sim)

            diagnostics["note"] = (
                "Subdispersión sin estructura: "
                "se utiliza Binomial homogénea por defecto."
            )

        # Caso CON estructura → posible Poisson-Binomial
        else:
            p_i = fail.mean(axis=0) + gamma * missing.mean(axis=0)
            p_i = p_i.clip(0, 1)

            cv = p_i.std() / p_i.mean()
            diagnostics["cv_p_i"] = cv

            if cv < 0.1:
                model = "binomial"
                n = len(p_i)
                p = mean / n
                params = {"n": n, "p": p}
                frecs = rng.binomial(n, p, size=n_sim)
            else:
                model = "poisson-binomial"
                params = {"p_i": p_i.values}
                frecs = rng.binomial(
                    1,
                    p_i.values,
                    size=(n_sim, len(p_i))
                ).sum(axis=1)

    # --------------------
    # SOBREDISPERSIÓN
    # --------------------
    else:
        model = "negative-binomial"

        eps = 1e-8
        alpha = max((var - mean) / mean**2, eps)
        r = 1.0 / alpha
        p = r / (r + mean)

        params = {"r": r, "p": p}
        frecs = rng.negative_binomial(r, p, size=n_sim)

    diagnostics.update({
        "sim_mean": frecs.mean(),
        "sim_var": frecs.var(ddof=0)
    })

    return {
        "model": model,
        "params": params,
        "frecs": frecs,
        "diagnostics": diagnostics
    }