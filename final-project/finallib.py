import numpy as np
from scipy.special import erfc, erfcinv

#Functions

def q_function(x):
    """Gaussian upper-tail probability Q(x) = P(Z > x), Z ~ N(0, 1).

    Q(x) = 0.5 * erfc(x / sqrt(2))   (carried over from MP2).
    Using erfc directly keeps full relative accuracy deep in the tail,
    where 1 - Phi(x) would cancel catastrophically.
    """
    x = np.asarray(x, dtype=float)
    return 0.5 * erfc(x / np.sqrt(2.0))


def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    """ln f(x|H1) / f(x|H0) for two Gaussians with (possibly) different covariances.

        LLR(x) = -1/2 (x-mu1)^T S1^-1 (x-mu1) + 1/2 (x-mu0)^T S0^-1 (x-mu0)
                 - 1/2 ln(det S1 / det S0)

    The (2 pi)^(d/2) constants cancel. Positive values favour H1.
    x may be one point (d,) or many points (N, d); returns shape (N,).
    """
    mu0 = np.atleast_1d(np.asarray(mu0, dtype=float))
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=float))
    S0 = np.atleast_2d(np.asarray(S0, dtype=float))
    S1 = np.atleast_2d(np.asarray(S1, dtype=float))
    x = np.atleast_2d(np.asarray(x, dtype=float))

    d0 = x - mu0
    d1 = x - mu1
    # Quadratic forms via solve:  sum over columns of d * (S^-1 d)
    q0 = np.sum(d0 * np.linalg.solve(S0, d0.T).T, axis=1)
    q1 = np.sum(d1 * np.linalg.solve(S1, d1.T).T, axis=1)

    _, logdet0 = np.linalg.slogdet(S0)
    _, logdet1 = np.linalg.slogdet(S1)
    return -0.5 * q1 + 0.5 * q0 - 0.5 * (logdet1 - logdet0)


def linear_discriminant(x, mu0, mu1, S):
    """Equal-covariance LLR:  w^T x - tau, with

        w   = S^-1 (mu1 - mu0)
        tau = w^T (mu0 + mu1) / 2

    This is exactly log_likelihood_ratio(x, mu0, S, mu1, S): the quadratic
    terms and the log-determinant cancel when S0 = S1 = S. Decide H1 when > 0
    (minimum probability of error for equal priors).
    """
    mu0 = np.atleast_1d(np.asarray(mu0, dtype=float))
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=float))
    S = np.atleast_2d(np.asarray(S, dtype=float))
    x = np.atleast_2d(np.asarray(x, dtype=float))

    # A solve can return enormous weights for a numerically rank-deficient estimate.
    if is_singular(S):
        raise np.linalg.LinAlgError("Covariance is rank deficient; a linear detector cannot be fitted")
    w = np.linalg.solve(S, mu1 - mu0)
    tau = w @ (mu0 + mu1) / 2.0
    return x @ w - tau


def roc_curve_from_scores(s0, s1):
    """Empirical ROC by sweeping a threshold over the pooled scores.

    s0 : scores of samples whose truth is H0
    s1 : scores of samples whose truth is H1
    Rule: decide H1 when score >= t.

    The threshold takes every distinct value of the pooled scores, from the
    largest down to the smallest.

    Ties: scores that are exactly equal can never be split by a threshold,
    so all of them change decision together. We therefore emit ONE ROC point
    per distinct score value (after the last member of each tie group); a
    tie between an H0 and an H1 score shows up as a diagonal segment, which
    the trapezoid rule correctly credits with half the area.

    Endpoints: t = +inf (nothing declared H1) gives (0, 0) and is prepended
    explicitly; t = min(score) declares everything H1 and gives (1, 1), which
    the sweep reaches on its own. The curve therefore always runs corner to
    corner, no matter how far into the tails the scores go.

    Returns (pfa, pd, auc), with auc from the trapezoid rule.
    """
    s0 = np.ravel(np.asarray(s0, dtype=float))
    s1 = np.ravel(np.asarray(s1, dtype=float))
    n0, n1 = s0.size, s1.size
    if n0 == 0 or n1 == 0:
        raise ValueError("need at least one score from each class")

    scores = np.concatenate([s0, s1])
    is_h1 = np.concatenate([np.zeros(n0, bool), np.ones(n1, bool)])

    order = np.argsort(-scores, kind="mergesort")     # descending
    scores = scores[order]
    is_h1 = is_h1[order]

    tp = np.cumsum(is_h1)          # H1 samples at or above the threshold
    fp = np.cumsum(~is_h1)         # H0 samples at or above the threshold

    # last index of every group of equal scores
    last_of_group = np.r_[np.nonzero(np.diff(scores))[0], scores.size - 1]

    pd = np.r_[0.0, tp[last_of_group] / n1]
    pfa = np.r_[0.0, fp[last_of_group] / n0]
    auc = float(np.trapezoid(pd, pfa))
    return pfa, pd, auc


def empirical_error_rate(decisions, truth):
    """Fraction of decisions that disagree with the truth (both 0/1 or bool)."""
    decisions = np.asarray(decisions).astype(bool)
    truth = np.asarray(truth).astype(bool)
    if decisions.shape != truth.shape:
        raise ValueError("decisions and truth must have the same shape")
    return float(np.mean(decisions != truth))



# Helpers


def q_inverse(p):
    """Inverse of the Q function: Q(q_inverse(p)) = p."""
    p = np.asarray(p, dtype=float)
    return np.sqrt(2.0) * erfcinv(2.0 * p)


def phi_cdf(x):
    """Standard normal CDF, Phi(x) = 1 - Q(x) = Q(-x)."""
    return q_function(-np.asarray(x, dtype=float))


def mahalanobis_sq(mu0, mu1, S):
    """delta^2 = (mu1 - mu0)^T S^-1 (mu1 - mu0)."""
    dmu = np.asarray(mu1, float) - np.asarray(mu0, float)
    return float(dmu @ np.linalg.solve(np.atleast_2d(S), dmu))


def error_rate_with_se(decisions, truth):
    """Empirical error rate and its binomial standard error sqrt(p(1-p)/n)."""
    p = empirical_error_rate(decisions, truth)
    n = np.asarray(truth).size
    return p, float(np.sqrt(p * (1.0 - p) / n))


def analytic_roc(pfa, delta):
    """Pd(Pfa) = Q(Q^-1(Pfa) - delta) for a Gaussian shift detector."""
    return q_function(q_inverse(pfa) - delta)


def pd_at_pfa(pfa_curve, pd_curve, target):
    """Pd of an empirical ROC at a target Pfa.

    Takes the highest Pd achievable with Pfa <= target (a step-function
    read-off: no interpolation between ROC points)."""
    pfa_curve = np.asarray(pfa_curve)
    pd_curve = np.asarray(pd_curve)
    target = np.atleast_1d(target)
    idx = np.searchsorted(pfa_curve, target, side="right") - 1
    return pd_curve[idx]


def gaussian_samples(n, mu, S, rng):
    """n draws from N(mu, S) as an (n, d) array, via the Cholesky factor of S."""
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    L = np.linalg.cholesky(np.atleast_2d(S))
    return mu + rng.standard_normal((n, mu.size)) @ L.T


def sample_mean_cov(X):
    """Sample mean and unbiased covariance of X with shape (N, d) (from MP3)."""
    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    m = X.mean(axis=0)
    Xc = X - m
    S = (Xc.T @ Xc) / (N - 1)
    return m, 0.5 * (S + S.T)


def pooled_covariance(X0, X1):
    """Pooled (shared) covariance estimate from two classes.

    S_pooled = [ (N0-1) S0 + (N1-1) S1 ] / (N0 + N1 - 2)

    It is a sum of N0 + N1 - 2 rank-one outer products (each class loses one
    degree of freedom to its own mean), so its rank is at most N0 + N1 - 2.
    """
    X0 = np.asarray(X0, float)
    X1 = np.asarray(X1, float)
    C0 = X0 - X0.mean(axis=0)
    C1 = X1 - X1.mean(axis=0)
    S = (C0.T @ C0 + C1.T @ C1) / (X0.shape[0] + X1.shape[0] - 2)
    return 0.5 * (S + S.T)


def scatter_matrix(X):
    """Sums of squares and products of deviations from the sample mean (Fisher's S_pq)."""
    X = np.asarray(X, float)
    C = X - X.mean(axis=0)
    return C.T @ C


def fisher_discriminant(XA, XB):
    """Fisher (1936) discriminant between samples XA and XB, from the paper's equations.

    d_p  = mean_A - mean_B                       (Table II)
    S_pq = within-species sums of squares and products, pooled  (Table III)
    Solve  sum_q S_pq lambda_q = d_p  (Fisher's equations (1)) for lambda.
    Returns (lam, d, S).  lam is proportional to Sigma_pooled^-1 d.
    """
    d = np.asarray(XA, float).mean(axis=0) - np.asarray(XB, float).mean(axis=0)
    S = scatter_matrix(XA) + scatter_matrix(XB)
    lam = np.linalg.solve(S, d)
    return lam, d, S


def loo_scores(X0, X1, quadratic=False):
    """Leave-one-out LLR scores for every sample of two classes.

    Each sample is scored by a Gaussian detector refitted without it: the
    pooled-covariance linear rule (quadratic=False) or the separate-covariance
    quadratic rule (quadratic=True). Positive score -> class 1.
    Returns (scores_of_class0, scores_of_class1).
    """
    X0 = np.asarray(X0, float)
    X1 = np.asarray(X1, float)

    def fit_score(A, B, x):
        m0, m1 = A.mean(axis=0), B.mean(axis=0)
        if quadratic:
            return log_likelihood_ratio(x, m0, np.cov(A.T), m1, np.cov(B.T))[0]
        return linear_discriminant(x, m0, m1, pooled_covariance(A, B))[0]

    s0 = np.array([fit_score(np.delete(X0, i, axis=0), X1, X0[i]) for i in range(len(X0))])
    s1 = np.array([fit_score(X0, np.delete(X1, i, axis=0), X1[i]) for i in range(len(X1))])
    return s0, s1


def ks_statistic(samples, cdf):
    """sup |empirical CDF - analytic CDF| (carried over from MP2)."""
    samples = np.sort(np.asarray(samples, dtype=float))
    n = samples.size
    F = np.asarray(cdf(samples), dtype=float)
    return float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n)))


def is_singular(S, rtol=None):
    """True if S is numerically rank deficient (uses the SVD rank)."""
    S = np.atleast_2d(S)
    return bool(np.linalg.matrix_rank(S, tol=rtol) < S.shape[0])


# ---------------------------------------------------------------------------
# Part II, Track A2: cell-averaging CFAR
#
# Model: every range cell holds complex Gaussian noise n = nI + j nQ with
# nI, nQ ~ N(0, mu/2), so the envelope |n| is Rayleigh (MP2 Step 7) and the
# square-law output X = |n|^2 is exponential with mean mu (the noise power).
# A Swerling I target of SNR s adds an independent complex Gaussian echo of
# power s*mu, so the cell under test (CUT) is exponential with mean mu(1+s).
# CA-CFAR: estimate mu by the mean of M reference cells, mu_hat = Z/M, and
# declare a target when X_cut > alpha * mu_hat.
# ---------------------------------------------------------------------------

def square_law_cells(shape, power, rng):
    """Square-law detector outputs |n|^2 for complex Gaussian cells of mean power `power`.

    Built from I and Q Gaussians (not rng.exponential) so the chain
    Gaussian -> Rayleigh envelope -> exponential power is the one in the model.
    `power` broadcasts against `shape`.
    """
    s = np.sqrt(np.asarray(power, dtype=float) / 2.0)
    i = rng.standard_normal(shape)
    q = rng.standard_normal(shape)
    return (s * i) ** 2 + (s * q) ** 2


def cfar_alpha(pfa, M):
    """CA-CFAR multiplier for design P_FA with M reference cells.

    From P_FA = (1 + alpha/M)^(-M):   alpha = M (P_FA^(-1/M) - 1).
    """
    pfa = np.asarray(pfa, dtype=float)
    M = np.asarray(M, dtype=float)
    return M * np.expm1(-np.log(pfa) / M)


def cfar_pfa(alpha, M, inr=()):
    """Exact CA-CFAR false-alarm probability.

    Homogeneous noise: (1 + alpha/M)^(-M). Each interferer of INR I_j that sits in
    the reference window replaces one noise cell, and its factor becomes
    (1 + alpha (1 + I_j)/M)^(-1).
    """
    return cfar_pd_swerling1(alpha, M, 0.0, inr)


def cfar_pd_swerling1(alpha, M, snr, inr=()):
    """Exact CA-CFAR detection probability for a Swerling I target (linear SNR).

    P_D = E[exp(-alpha Z / (M (1+s)))], with Z a sum of independent exponentials,
        = (1 + a)^-(M-k) * prod_j (1 + a (1 + I_j))^-1,   a = alpha / (M (1+s)),
    where k = len(inr) reference cells hold interferers with linear INRs I_j.
    Entries in inr may be arrays for a parameter sweep; its first axis counts cells.
    """
    snr = np.asarray(snr, dtype=float)
    inr = np.atleast_1d(np.asarray(inr, dtype=float))
    a = np.asarray(alpha, dtype=float) / (np.asarray(M, dtype=float) * (1.0 + snr))
    out = (1.0 + a) ** (-(np.asarray(M, dtype=float) - len(inr)))
    for I in inr:
        out = out / (1.0 + a * (1.0 + I))
    return out


def ideal_pd_swerling1(pfa, snr):
    """Known-noise-power (fixed threshold T = mu ln(1/P_FA)) detector: P_D = P_FA^(1/(1+s))."""
    return np.asarray(pfa, dtype=float) ** (1.0 / (1.0 + np.asarray(snr, dtype=float)))


def required_snr_swerling1(pfa, pd, M=None):
    """Linear SNR a Swerling I target needs to reach (pfa, pd).

    Ideal detector (M=None):  1 + s = ln P_FA / ln P_D.
    CA-CFAR with M cells:     1 + s = (P_FA^(-1/M) - 1) / (P_D^(-1/M) - 1).
    """
    pfa = np.asarray(pfa, dtype=float)
    pd = np.asarray(pd, dtype=float)
    if M is None:
        return np.log(pfa) / np.log(pd) - 1.0
    M = np.asarray(M, dtype=float)
    return np.expm1(-np.log(pfa) / M) / np.expm1(-np.log(pd) / M) - 1.0


def cfar_loss_db(pfa, pd, M):
    """CFAR loss: extra SNR (dB) the CA-CFAR needs over the known-noise detector."""
    return 10.0 * np.log10(required_snr_swerling1(pfa, pd, M) / required_snr_swerling1(pfa, pd))


def ca_cfar(x, M, guard, alpha):
    """Sliding-window cell-averaging CFAR over the last axis of x.

    For each cell under test, the reference window is M/2 cells on each side,
    separated from the CUT by `guard` cells on each side. Window sums use
    cumulative sums, so the cost is O(length) per profile, independent of M.

    Returns (threshold, detect), both shaped like x. Cells too close to either
    end for a full window get threshold = nan and detect = False (no
    wrap-around, no half windows).
    """
    if M % 2:
        raise ValueError("M must be even (M/2 reference cells on each side)")
    x = np.asarray(x, dtype=float)
    h = M // 2
    L = x.shape[-1]
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)], axis=-1)
    k = np.arange(h + guard, L - h - guard)            # CUTs with a full window
    lag = c[..., k - guard] - c[..., k - guard - h]    # cells k-guard-h .. k-guard-1
    lead = c[..., k + guard + 1 + h] - c[..., k + guard + 1]
    thr = np.full(x.shape, np.nan)
    thr[..., k] = alpha * (lag + lead) / M
    det = np.zeros(x.shape, dtype=bool)
    det[..., k] = x[..., k] > thr[..., k]
    return thr, det



def auc_standard_error(s0, s1):
    """Nonparametric SE of the two-sample empirical AUC, including half credit for ties.

    Each positive score's placement is its win fraction against the negatives.
    Each negative score's placement is the positive win fraction against it.
    The independent class contributions are var(positive placements)/n1 and
    var(negative placements)/n0. This is the two-sample U-statistic SE.
    """
    s0 = np.ravel(np.asarray(s0, dtype=float))
    s1 = np.ravel(np.asarray(s1, dtype=float))
    if s0.size < 2 or s1.size < 2:
        raise ValueError("AUC standard error needs at least two scores per class")
    sorted0, sorted1 = np.sort(s0), np.sort(s1)
    lo0 = np.searchsorted(sorted0, s1, side="left")
    hi0 = np.searchsorted(sorted0, s1, side="right")
    positive_placements = (lo0 + hi0) / (2.0 * s0.size)
    lo1 = np.searchsorted(sorted1, s0, side="left")
    hi1 = np.searchsorted(sorted1, s0, side="right")
    negative_placements = 1.0 - (lo1 + hi1) / (2.0 * s1.size)
    variance = (positive_placements.var(ddof=1) / s1.size
                + negative_placements.var(ddof=1) / s0.size)
    return float(np.sqrt(variance))



def gaussian_sprt(delta, truth, boundary, rng, max_samples=10_000):
    """Simulate the symmetric Gaussian SPRT using its exact LLR increments.

    Under class i, increments have mean (2*i-1)*delta**2/2 and SD delta.
    Return (decisions, sample_counts). All paths must stop before max_samples;
    an unfinished path raises an error instead of being forced into a decision.
    Only paths that have not stopped receive new observations.
    """
    truth = np.asarray(truth, dtype=bool)
    if truth.ndim != 1 or truth.size == 0:
        raise ValueError("truth must be a nonempty one-dimensional array")
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    if not np.isfinite(boundary) or boundary <= 0:
        raise ValueError("boundary must be finite and positive")
    if not isinstance(max_samples, (int, np.integer)) or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")

    totals = np.zeros(truth.size)
    decisions = np.zeros(truth.size, dtype=bool)
    sample_counts = np.zeros(truth.size, dtype=np.int64)
    drift = (2 * truth.astype(float) - 1) * delta**2 / 2
    active = np.arange(truth.size)
    for step in range(1, max_samples + 1):
        totals[active] += drift[active] + delta * rng.standard_normal(active.size)
        upper = totals[active] >= boundary
        lower = totals[active] <= -boundary
        stopped = upper | lower
        decisions[active[upper]] = True
        sample_counts[active[stopped]] = step
        active = active[~stopped]
        if active.size == 0:
            return decisions, sample_counts
    raise RuntimeError(f"{active.size} SPRT paths unfinished at max_samples={max_samples}")


def gaussian_sprt_reference(delta, boundary, order=160):
    """Return (false-alarm probability, mean count under H0) by quadrature.

    Solve the first-step integral equations on (-boundary, boundary) with
    Gauss-Legendre quadrature. Symmetry gives the same miss rate and H1 mean.
    This deterministic reference includes discrete-observation overshoot.
    """
    from scipy.special import roots_legendre

    if delta <= 0 or boundary < 0:
        raise ValueError("delta must be positive and boundary nonnegative")
    nodes, weights = roots_legendre(order)
    positions = boundary * nodes
    weights = boundary * weights
    drift = -delta**2 / 2
    standardized = (positions[None, :] - positions[:, None] - drift) / delta
    kernel = np.exp(-0.5 * standardized**2) / (delta * np.sqrt(2 * np.pi))
    transition = kernel * weights[None, :]
    upper_exit = q_function((boundary - positions - drift) / delta)
    solutions = np.linalg.solve(
        np.eye(order) - transition, np.column_stack([upper_exit, np.ones(order)])
    )
    from_zero = np.exp(-0.5 * ((positions - drift) / delta)**2)
    from_zero *= weights / (delta * np.sqrt(2 * np.pi))
    error = q_function((boundary - drift) / delta) + from_zero @ solutions[:, 0]
    mean_count = 1 + from_zero @ solutions[:, 1]
    return float(error), float(mean_count)
