# %% [markdown]
# # Lab 1 (3 h) -- PCA and LDA with scikit-learn, kNN in the PCA space, kernel PCA
#
# Université de Technologie de Troyes, BML03 2026-2027
#
# Jean-Luc Bouchot (jean-luc.bouchot@inria.fr)
#
# Work cell by cell: open lab1_template.ipynb in Jupyter, or this .py file in VS Code / Spyder / PyCharm
# (they split it into cells at the `# %%` markers).
# Replace every `# TODO`. Questions marked `# Q:` are to be answered in a short comment
# (2-5 lines) right below them: they are part of what you hand in.
#
# Suggested timing: Part A 55 min, Part B 35 min, Part C 30 min, Part D 35 min, then the bonus.

# %% Imports and helpers (given)
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits, load_wine, make_circles
from sklearn.decomposition import PCA, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
plt.rcParams["figure.figsize"] = (6, 4)


def align_signs(A, B):
    """Flip the sign of each column of B so that it best matches the same column of A."""
    s = np.sign(np.sum(A * B, axis=0))
    s[s == 0] = 1
    return B * s


def show_images(images, titles=None, cmap="gray_r", symmetric=False, size=1.3):
    """Display a list of 64-vectors as 8x8 images in one row.
    symmetric=True: diverging colour map centred at 0 (for principal axes)."""
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size * 1.15))
    for j, (ax, v) in enumerate(zip(np.atleast_1d(axes), images)):
        if symmetric:
            m = np.abs(v).max()
            ax.imshow(v.reshape(8, 8), cmap="RdBu_r", vmin=-m, vmax=m)
        else:
            ax.imshow(v.reshape(8, 8), cmap=cmap)
        ax.axis("off")
        if titles is not None:
            ax.set_title(titles[j], fontsize=8)
    plt.show()


wine = load_wine()
Xw, yw, wine_names = wine.data, wine.target, np.array(wine.feature_names)
X, y = load_digits(return_X_y=True)           # 1797 images 8x8, pixels in 0..16
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print("wine:", Xw.shape, " digits:", X.shape, " train/test:", len(X_tr), len(X_te))


# =============================================================================
# %% [markdown]
# ## Part A -- PCA with scikit-learn (~55 min)

# %% A0. Look at the data before reducing it (~15 min)
Xws = StandardScaler().fit_transform(Xw)                # standardised wine data, used in all of Part A
order = np.argsort(yw, kind="stable")                 # the wines sorted by cultivar
# TODO: (a) correlation matrix of the 13 features (np.corrcoef(Xw.T)), shown twice with plt.imshow:
#           with a sequential colour map (cmap="viridis") and with a diverging one centred at 0
#           (cmap="RdBu_r", vmin=-1, vmax=1). Add a colour bar and the feature names
#           (ax.set_xticks(range(13), wine_names, rotation=90), same for y).
#       (b) the data matrix itself as an image (aspect="auto"): one row per wine, sorted by cultivar
#           (Xw[order]), each feature rescaled to [0, 1] by (x - min) / (max - min), sequential colour map.
#       (c) parallel coordinates of the raw data Xw and of the standardised data Xws, side by side:
#           one line per wine (ax.plot(range(13), x, color=..., alpha=0.3)), coloured by cultivar.
# Q: which colour map is right for (a), and why? Which options of imshow are mandatory then? And for (b)? Which features seem to separate the
#    cultivars? What do you notice on the raw parallel coordinates?

# %% A1. What scikit-learn computes
pca = PCA(n_components=2).fit(Xws)
print("mean_ shape", pca.mean_.shape, " components_ shape", pca.components_.shape)
# TODO: 1. build U_k (p x k) from pca.components_, compute the codes z_i = U_k^T (x_i - xbar)
#          of all wines by hand and compare with pca.transform(Xws) (np.allclose);
#       2. same for the reconstructions xhat_i = xbar + U_k z_i and pca.inverse_transform;
#       3. compute the eigenvalues of S = X^T X / n (np.linalg.eigvalsh; the data are already
#          centred) and compare the two largest ones with pca.explained_variance_.
# Q: what are U_k, the codes and the reconstructions in terms of scikit-learn's attributes and
#    methods? Explain the small difference between explained_variance_ and the eigenvalues of S.

# %% A2. To standardise or not to standardise, that is the question
# TODO: side by side, the PC1-PC2 scatter plots (coloured by yw) of (a) the raw data Xw and
#       (b) the standardised data Xws. For each, print explained_variance_ratio_ and the names
#       of the 3 features with the largest |loading| on PC1 (np.argsort on -abs(components_[0])).
#       Then a second figure with three panels: box plots of the 13 raw features (ax.boxplot(Xw)),
#       box plots of the 13 standardised features, and a bar plot of the 13 loadings of PC1
#       (components_[0]), raw and standardised side by side.
# Q: what does PC1 show on the raw data? Explain the loadings with the box plots. When should one
#    standardise, and when not?

# %% A3. A matter of eigenfaces; the scree plot
pca_full = PCA().fit(X_tr)
# TODO: plot the explained variance ratio of each component (bar plot) and its cumulative sum;
#       find the number of components needed for 90% and for 95% of the variance
#       (np.cumsum, np.searchsorted).
# Q: how many components for 90%, 95%? Is there a clear "elbow"? How would you choose k?

# %% A4. Eigendigits and reconstructions
# TODO: (a) show_images([pca_full.mean_]) and the first 7 axes (rows of components_) with
#           symmetric=True;
#       (b) reconstruct the test image X_te[3] with k in [1, 2, 5, 10, 20, 40, 64]
#           (PCA(k).fit(X_tr), then transform + inverse_transform) and display them;
#       (c) for k = 1..64, compute the mean squared reconstruction error mean_i ||x_i - xhat_i||^2
#           on the training images and on the test images, and the sum of the discarded
#           eigenvalues sum_{j>k} lambda_j (from pca_full.explained_variance_, converted to the
#           1/n convention). Check the theorem with np.allclose; plot the three curves (semilogy).
# Q: which theorem did you check? Why is the test error larger than the training error?


# =============================================================================
# %% [markdown]
# ## Part B -- LDA (~35 min)

# %% B1. Wine: PCA vs LDA
lda_w = LinearDiscriminantAnalysis(n_components=2).fit(Xws, yw)
Z_lda = lda_w.transform(Xws)
Z_pca = PCA(2).fit_transform(Xws)
# TODO: plot Z_pca and Z_lda side by side, coloured by cultivar.
# Q: compare the two pictures. Which method uses the labels?


# %% B2. Scatter matrices and the LDA directions by hand
def scatter_matrices(X, y):
    """Within-class, between-class and total scatter matrices (sums, not averages)."""
    # TODO
    raise NotImplementedError


def lda_directions(S_W, S_B, k):
    """The four-step recipe of Lecture 2. Returns W (p x k, columns w_j) and rho (k,), decreasing."""
    # TODO: eigh of S_W -> S_W^{-1/2}; M = S_W^{-1/2} S_B S_W^{-1/2}; eigh of M (ascending order!);
    #       keep the k largest; w_j = S_W^{-1/2} v_j.
    raise NotImplementedError


# TODO: S_W, S_B, S_T = scatter_matrices(Xws, yw); check S_T = S_W + S_B and print the rank of S_B.
#       W, rho = lda_directions(S_W, S_B, 2); check S_B W = S_W W diag(rho) and W^T S_W W = I;
#       compare rho with eigh(S_B, S_W, eigvals_only=True) (scipy, ascending order).
#       Compute your coordinates (Xws - mean) @ W and their |correlation| with each column of Z_lda.
# Q: how many discriminant axes are there for the wine data, and why? In what sense do your
#    coordinates "agree" with scikit-learn's?

# %% B3. Digits: training vs test pictures
lda_d = LinearDiscriminantAnalysis(n_components=2).fit(X_tr, y_tr)
pca_d = PCA(2).fit(X_tr)
# TODO: three scatter plots coloured by digit (cmap="tab10"): PCA of the test images, LDA of
#       the training images, LDA of the test images. Print the test accuracy of
#       LinearDiscriminantAnalysis() used as a classifier (fit on the training set, .score).
# Q: compare PCA and LDA, and the LDA pictures of the training and of the test images.

# %% B4. LDA finds chimeras in pure noise
n0, p0 = 60, 50
X_rand = rng.standard_normal((2 * n0, p0))
y_rand = rng.integers(0, 3, 2 * n0)                   # random labels: there is nothing to find
Xr_tr, Xr_te, yr_tr, yr_te = X_rand[:n0], X_rand[n0:], y_rand[:n0], y_rand[n0:]
# TODO: fit LinearDiscriminantAnalysis(n_components=2) on the training part; plot the
#       embeddings of the training and of the test points; print the training and test
#       accuracies. Same accuracies with LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").
# Q: what do you observe, and why? What does it imply for LDA plots?


# =============================================================================
# %% [markdown]
# ## Part C -- k nearest neighbours in the PCA space (~30 min)

# %% C1. Accuracy of 5-NN after PCA
ks = [2, 3, 5, 10, 15, 20, 30, 40, 64]
# TODO: for each k, test accuracy of make_pipeline(PCA(n_components=k), KNeighborsClassifier(n_neighbors=5))
#       fitted on (X_tr, y_tr); plot it against k, with two horizontal lines: 5-NN on the raw
#       pixels, and LinearDiscriminantAnalysis(n_components=9) + 5-NN.
# Q: how many components are needed? What is gained by reducing the dimension? Is LDA better?

# %% C2. Choosing k and the number of neighbours together
# TODO: GridSearchCV(make_pipeline(PCA(), KNeighborsClassifier()), param_grid, cv=5, n_jobs=-1)
#       with pca__n_components in [5, 10, 15, 20, 30, 40, 64] and
#       kneighborsclassifier__n_neighbors in [1, 3, 5, 10, 20], fitted on the training set.
#       Print best_params_, best_score_ and the test accuracy (grid.score(X_te, y_te)).
# Q: why must the PCA be INSIDE the pipeline that is cross-validated?

# %% C3. kNN and useless features: the curse of dimensionality
for q in [0, 100, 500, 2000]:
    noise = rng.normal(0, 4, size=(len(X), q))       # q useless features, std 4 (pixels: 0..16)
    Xn = np.hstack([X, noise])
    Xn_tr, Xn_te = train_test_split(Xn, test_size=0.25, stratify=y, random_state=0)
    # TODO: test accuracy of (a) 5-NN on Xn, (b) PCA(20) + 5-NN, (c) StandardScaler + PCA(20) + 5-NN.
# Q: explain the three behaviours. (Hints: what happens to the distances when q grows? Which
#    directions does PCA keep? What does standardisation do to the noise features?)


# =============================================================================
# %% [markdown]
# ## Part D -- Kernel PCA (~35 min). Read Section D of the handout first.

# %% D1. Concentric circles: PCA fails, an explicit feature map works
Xc, yc = make_circles(400, factor=0.3, noise=0.05, random_state=0)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)


def phi2(X):
    """Explicit feature map of the degree-2 polynomial kernel on R^2: (x1^2, sqrt(2) x1 x2, x2^2)."""
    # TODO
    raise NotImplementedError


# TODO: (a) plot the data, and its PCA (2 components);
#       (b) PCA with 3 components of phi2(Xc): for each component j, print its variance, its
#           axis, and the CV accuracy cross_val_score(LogisticRegression(), Z[:, [j]], yc, cv=5).mean();
#           plot the component that separates the circles against the first one;
#       (c) check that phi2(A) @ phi2(A).T == (A @ A.T) ** 2 on 5 points.
# Q: which component of phi(x) separates the circles? Why this one? Why is it not the first?


# %% D2. Kernel PCA from scratch
def rbf_kernel(A, B, gamma):
    """Matrix of k(a_i, b_j) = exp(-gamma ||a_i - b_j||^2). Hint: cdist(A, B, "sqeuclidean")."""
    # TODO
    raise NotImplementedError


def kernel_pca_fit(X, k, gamma):
    """Steps 1-4 of the handout. Return a dict with everything needed for new points
    (X, gamma, K, the k largest eigenvalues mu and their eigenvectors V) and the scores (n, k)."""
    # TODO
    raise NotImplementedError


def kernel_pca_transform(model, X_new):
    """Step 5: scores of new points."""
    # TODO
    raise NotImplementedError


gamma = 2.0
sk = KernelPCA(n_components=2, kernel="rbf", gamma=gamma).fit(Xc_tr)
# TODO: model, Z_tr = kernel_pca_fit(Xc_tr, 2, gamma); compare model["mu"] with sk.eigenvalues_,
#       Z_tr with sk.transform(Xc_tr) and kernel_pca_transform(model, Xc_te) with sk.transform(Xc_te)
#       (np.allclose(..., align_signs(...), atol=1e-6)); check that transforming Xc_tr gives Z_tr.
#       Plot the training scores and the test scores (another marker), coloured by class.
# Q: why do we need align_signs? What are the eigenvalues of scikit-learn exactly?

# %% D3. The effect of gamma
gammas = [0.1, 1, 2, 5, 10, 50, 200]
# TODO: for each gamma, KernelPCA(n_components=2, kernel="rbf", gamma=gamma) on Xc: scatter plot
#       of the embedding and CV accuracy of a LogisticRegression on the FIRST component only.
#       Print the 5 first eigenvalues (eigenvalues_) for gamma = 1e4.
# Q: describe what happens for small, medium and large gamma, and relate it to Section D.5.

# %% [markdown]
# ## Bonus
#
# ### E.1 PCA by hand: eigen-decomposition vs SVD

# %% E1. Three ways to compute PCA
def center(X):
    mean = X.mean(axis=0)
    return X - mean, mean


def pca_evd(X, k):
    """Eigen-decomposition of the p x p covariance matrix. Return U_k (p, k), lambda (k,), scores (n, k)."""
    # TODO
    raise NotImplementedError


def pca_svd(X, k):
    """Thin SVD of the centred data (np.linalg.svd(Xc, full_matrices=False) returns V, sigma, U^T)."""
    # TODO
    raise NotImplementedError


def pca_gram(X, k):
    """Eigen-decomposition of the n x n Gram matrix G = Xc Xc^T (classical MDS)."""
    # TODO
    raise NotImplementedError


# TODO: check the three functions against PCA(5).fit_transform(X) (align_signs) and check that
#       the axes are orthonormal.

# %% E2. How do the costs scale?
def timeit(f, repeat=3):
    """Median running time of f() over `repeat` runs, after one warm-up run."""
    f()
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return np.median(t)


# TODO: (a) n = 2000, p in [50, 100, 200, 400, 800, 1600, 3200]: time the three functions on
#           rng.standard_normal((n, p)) with k = 10 (use lambda: pca_evd(Xp, 10), ...);
#       (b) p = 200, n in [500, 1000, 2000, 4000, 8000, 16000]: time pca_evd and pca_svd;
#       log-log plots, and slopes estimated with np.polyfit(np.log(sizes), np.log(times), 1).
# Q: which method for n >> p? For p >> n? Compare with the operation counts of the handout.

# %% E3. ... but which one is more accurate?
delta = 1e-8
L = np.array([[1, 1], [delta, 0], [0, delta]])
# TODO: singular values of L from np.linalg.svd, and square roots of the eigenvalues of L^T L.
# Q: explain the difference.


# %% [markdown]
# ### E.2 Kernel PCA, continued: limit cases, and the digits

# %% E4. Two sanity checks: linear kernel, and small gamma
Xd_tr = X_tr / 16
# TODO: (a) kernel PCA "by hand" with the LINEAR kernel K = Xd_tr Xd_tr^T on the digits
#           (centre, eigh, scores), 3 components, compared with PCA(3).fit_transform(Xd_tr);
#       (b) kernel_pca_fit(Xd_tr, 3, 1e-4), scores divided by sqrt(2 * 1e-4), compared with the
#           PCA scores (|correlation| per component, and the largest difference).
# Q: explain both results with Section D.5 of the handout.

# %% E5. Kernel PCA on the digits: is it worth it?
# TODO: test accuracy of make_pipeline(KernelPCA(n_components=20, kernel="rbf", gamma=g),
#       KNeighborsClassifier(5)) for g in [1e-4, 5e-4, 1e-3, 3e-3], and of PCA(20) + 5-NN.
# Q: is kernel PCA useful here? What would the kernel matrix cost for n = 1e5 images?


# =============================================================================


# %% [markdown]
# ### E.3 One PCA per class

# %% E6. One PCA per digit
k_c = 5
# TODO: pcas = [PCA(k_c).fit(X_tr[y_tr == c]) for c in range(10)]: one PCA per digit, on the training images.
#       (a) For the digits 0, 1 and 8, display the mean image and the first 3 axes (show_images,
#           symmetric=True for the axes).
#       (b) Print the explained variance ratio of the 5 components of each class (summed), and of
#           PCA(5) fitted on all the training images.
#       (c) Mean squared reconstruction error of the test images, (i) each one with the PCA of its own
#           digit, (ii) with the global PCA(5).
# Q: why do 5 components explain more of one digit than of all the digits together? The digit of a
#    new image is unknown: how could the 10 class PCAs still be used to decide it?


# %% E7. Classifying with one PCA per class
def class_residuals(pcas, X):
    """(n, C) matrix: squared reconstruction error ||x_i - xhat_i||^2 of each x_i by each class PCA."""
    # TODO
    raise NotImplementedError


# TODO: predict the class whose PCA reconstructs best (argmin over the columns of class_residuals).
#       Test accuracy for k in [1, 2, 5, 10, 15, 20, 30] components per class, compared with
#       make_pipeline(PCA(k), KNeighborsClassifier(5)), and with the nearest class mean (the case k = 0).
#       Plot both accuracies against k.
# Q: what is the classifier for k = 0? Why does the accuracy decrease when k becomes large
#    (what happens for k = 64)? Compare with one global PCA followed by 5-NN.


# %% E8. Inside or outside the subspace?
def class_distances(pcas, X):
    """Three (n, C) matrices for the class PCAs pcas (fitted with k components each):
    T2[i, c] = sum_j z_cj^2 / lambda_cj  (Mahalanobis distance of the scores, inside the subspace),
    Q[i, c]  = ||x_i - xhat_c||^2        (distance to the subspace, as in E7),
    D[i, c]  = T2 + Q / sigma_c^2 + sum_j log(lambda_cj) + (p - k) log(sigma_c^2)   (both together).
    lambda_cj: explained_variance_; sigma_c^2: noise_variance_ (mean of the discarded eigenvalues)."""
    # TODO
    raise NotImplementedError


# TODO: for k in [1, 2, 5, 10, 15, 20, 30]: test accuracy of the argmin over the classes of T2, of Q
#       and of D. Check D against scikit-learn on one class: -2 * pcas[c].score_samples(X_te) should
#       equal D[:, c] + p log(2 pi).
# Q: why does T2 alone fail for small k? (Think of a "1" projected on the 1-D subspace of the 0s.)
#    What does each of T2 and Q measure, and why is D better than Q alone?
