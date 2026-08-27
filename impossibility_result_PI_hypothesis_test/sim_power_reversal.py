"""Power of sharp vs conservative lower-bound tests for Var(Y(1)-Y(0)).

Model per arm d (n_d obs): Y = b0 + b1*X1 + b2*X2 + tau*d + eps_d,
eps_d ~ N(0, s_d^2), X1, X2 iid N(0,1).

Sharp analyst regresses Y on (1, X1, X2) in each arm -> residual sd tau_d.
Conservative analyst regresses Y on (1, X1) -> residual sd omega_d,
omega_d^2 = b2^2 + s_d^2.

Lower bound on Var(Y(1)-Y(0)):  L = (sd_gap)^2, sd_gap = s1 - s0 (resp. w1 - w0).
Test H0: L <= v0  vs  H1: L > v0, one-sided Wald on the variance scale:
  T = sqrt(n) * (Lhat - v0) / sigma_hat,
  sigma_hat^2 = 2 (sh1-sh0)^2 (sh1^2/p + sh0^2/q).

Exact finite-sample simulation via the OLS orthogonal decomposition, per arm:
  RSS_full ~ s^2 * chi2(n_d - 3)                       (full regression, k=3)
  G = ||M_[1,X1] X2||^2 ~ chi2(n_d - 2)
  b2_hat = b2 + s * Z / sqrt(G),  Z ~ N(0,1) indep of RSS_full, G
  RSS_small = RSS_full + b2_hat^2 * G                  (small regression, k=2)
  tau_hat^2 = RSS_full/(n_d-3),  omega_hat^2 = RSS_small/(n_d-2)
This is the exact joint law of the two residual variances (Gaussian theory),
and is invariant to (b0, b1, tau), so those are irrelevant.
"""
import numpy as np

def draw_stats(n_d, s1, s0, b2, reps, rng, v0, p=0.5):
    """Return (T_SL, T_CL) arrays, exact finite-sample, paired (common randomness)."""
    q = 1.0 - p
    n = int(round(n_d / p))  # total n consistent with arm size
    out = []
    hats = {}
    for d, s in ((1, s1), (0, s0)):
        rss_f = s**2 * rng.chisquare(n_d - 3, reps)
        G = rng.chisquare(n_d - 2, reps)
        bh = b2 + s * rng.standard_normal(reps) / np.sqrt(G)
        rss_s = rss_f + bh**2 * G
        hats[(d, 'tau2')] = rss_f / (n_d - 3)
        hats[(d, 'om2')] = rss_s / (n_d - 2)
    for key in ('tau2', 'om2'):
        sh1 = np.sqrt(hats[(1, key)]); sh0 = np.sqrt(hats[(0, key)])
        gap = sh1 - sh0
        Lhat = gap**2
        sig = np.sqrt(2.0 * gap**2 * (sh1**2 / p + sh0**2 / q))
        sig = np.maximum(sig, 1e-12)
        out.append(np.sqrt(n) * (Lhat - v0) / sig)
    return out[0], out[1]  # T_SL, T_CL


def brute_force(n_d, s1, s0, b2, reps, rng, v0, p=0.5, batch=2000):
    """Actual OLS on simulated data, to validate draw_stats."""
    n = int(round(n_d / p)); q = 1 - p
    Ts, Tc = [], []
    done = 0
    while done < reps:
        m = min(batch, reps - done); done += m
        res = {}
        for d, s in ((1, s1), (0, s0)):
            X1 = rng.standard_normal((m, n_d)); X2 = rng.standard_normal((m, n_d))
            eps = s * rng.standard_normal((m, n_d))
            Y = 1.0 + 0.7 * X1 + b2 * X2 + 0.5 * d + eps  # b0=1, b1=.7, tau=.5 arbitrary
            for tag, cols in (('tau2', (X1, X2)), ('om2', (X1,))):
                k = 1 + len(cols)
                W = np.stack([np.ones((m, n_d))] + list(cols), axis=2)  # (m, n_d, k)
                WtW = np.einsum('mik,mil->mkl', W, W)
                WtY = np.einsum('mik,mi->mk', W, Y)
                beta = np.linalg.solve(WtW, WtY[..., None])[..., 0]
                fit = np.einsum('mik,mk->mi', W, beta)
                rss = np.sum((Y - fit)**2, axis=1)
                res[(d, tag)] = rss / (n_d - k)
        for key in ('tau2', 'om2'):
            sh1 = np.sqrt(res[(1, key)]); sh0 = np.sqrt(res[(0, key)])
            gap = sh1 - sh0
            sig = np.maximum(np.sqrt(2 * gap**2 * (sh1**2 / p + sh0**2 / q)), 1e-12)
            t = np.sqrt(n) * (gap**2 - v0) / sig
            (Ts if key == 'tau2' else Tc).append(t)
    return np.concatenate(Ts), np.concatenate(Tc)


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    v0 = 0.25
    # ---- validation: exact scheme vs brute force ----
    n_d, s1, s0, b2 = 30, 2.0, 1.0, 0.3
    Ts_e, Tc_e = draw_stats(n_d, s1, s0, b2, 400_000, rng, v0)
    Ts_b, Tc_b = brute_force(n_d, s1, s0, b2, 60_000, rng, v0)
    for lbl, a, b in (('sharp', Ts_e, Ts_b), ('conserv', Tc_e, Tc_b)):
        pa = [np.mean(a > c) for c in (1.0, 1.645, 2.0)]
        pb = [np.mean(b > c) for c in (1.0, 1.645, 2.0)]
        se = [np.sqrt(x * (1 - x) / len(b)) for x in pb]
        print(f"{lbl}: exact P(T>c) = {np.round(pa,4)}  brute = {np.round(pb,4)}  (brute se ~ {np.round(se,4)})")
