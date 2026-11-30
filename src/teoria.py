"""
Algoritmos de la teoría de clase programados a mano con NumPy, con la misma notación que los
apuntes de la asignatura. Los usan pca_som.py, red_neuronal.py y genetico.py.

- PCA (apuntes "El algoritmo matemático del PCA"): centrar, matriz de covarianza,
  valores y vectores propios, ordenar, proyectar T = X' W.
- Mapa de Kohonen / SOM (apuntes "Mapas de Kohonen"): BMU c = argmin_j ||x - w_j||,
  vecindad gaussiana h_cj(t), regla w_j(t+1) = w_j(t) + alpha(t) h_cj(t) [x(t) - w_j(t)],
  decaimiento exponencial de alpha y sigma, error de cuantización y error topográfico.
- Perceptrón multicapa con una capa oculta ReLU (apuntes "MLP with ReLU"):
  z1 = W1 x + b1, h = ReLU(z1), z2 = W2 h + b2, y_hat = softmax(z2); entropía cruzada;
  retropropagación dL/dz2 = y_hat - y; inicialización He; descenso por gradiente en
  mini-lotes theta <- theta - eta grad; parada temprana con la pérdida de validación.
- Regresión logística por máxima verosimilitud con Newton-Raphson / IRLS (apuntes
  "Regresión logística"): beta_{t+1} = beta_t + (X^T W X)^{-1} X^T (y - p).
  Para varias clases se usa uno-contra-resto (un modelo binario por profesión).
"""
import numpy as np


# ----------------------------------------------------------------------------------------------
# PCA
# ----------------------------------------------------------------------------------------------
class PCA:
    """PCA exactamente como en los apuntes (pasos 1-5).

    Paso 1: X' = X - media.  Paso 2: Sigma = X'^T X' / (n - 1).  Paso 3: Sigma v = lambda v
    (np.linalg.eigh, porque Sigma es simétrica).  Paso 4: ordenar por lambda descendente.
    Paso 5: T = X' W con los k primeros vectores propios.
    """

    def __init__(self, k):
        self.k = k

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.media_ = X.mean(axis=0)
        Xc = X - self.media_                                   # paso 1
        Sigma = Xc.T @ Xc / (X.shape[0] - 1)                   # paso 2
        lambdas, V = np.linalg.eigh(Sigma)                     # paso 3
        orden = np.argsort(lambdas)[::-1]                      # paso 4
        self.valores_propios_ = np.clip(lambdas[orden], 0, None)
        self.vectores_propios_ = V[:, orden]
        self.varianza_explicada_ = self.valores_propios_ / self.valores_propios_.sum()
        self.W_ = self.vectores_propios_[:, :self.k]            # matriz de carga
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.media_) @ self.W_   # paso 5

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def k_para_varianza(varianza_explicada, umbral):
    """Menor k cuya varianza explicada acumulada alcanza el umbral (p. ej. 0,80)."""
    return int(np.searchsorted(np.cumsum(varianza_explicada), umbral) + 1)


# ----------------------------------------------------------------------------------------------
# Mapa auto-organizado de Kohonen (SOM)
# ----------------------------------------------------------------------------------------------
class SOM:
    """Rejilla rectangular filas x columnas. Pseudocódigo de los apuntes, una muestra por paso."""

    def __init__(self, filas, columnas, alpha0=0.5, sigma0=None, t_max=20000, semilla=42):
        self.filas, self.columnas = filas, columnas
        self.alpha0 = alpha0
        self.sigma0 = sigma0 if sigma0 is not None else max(filas, columnas) / 2
        self.t_max = t_max
        self.rng = np.random.default_rng(semilla)
        # r_j: posición de cada neurona en la rejilla 2D
        self.r = np.array([(i, j) for i in range(filas) for j in range(columnas)], dtype=float)

    def bmu(self, x):
        """Competencia: c = argmin_j ||x - w_j|| (distancia euclidiana)."""
        return int(np.argmin(((self.W - x) ** 2).sum(axis=1)))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        # Paso 1: inicialización aleatoria dentro del rango de los datos (muestras al azar)
        self.W = X[self.rng.choice(len(X), self.filas * self.columnas, replace=False)].copy()
        tau_alpha = self.t_max                                  # alpha(t) = alpha0 exp(-t/tau_alpha)
        tau_sigma = self.t_max / np.log(self.sigma0 / 0.5)       # sigma termina en 0,5 (solo la BMU)
        dist_rejilla = ((self.r[:, None, :] - self.r[None, :, :]) ** 2).sum(-1)  # ||r_c - r_j||^2
        self.historial_ = []
        for t in range(self.t_max):
            x = X[self.rng.integers(len(X))]                    # muestra aleatoria
            c = self.bmu(x)                                     # competencia
            alpha = self.alpha0 * np.exp(-t / tau_alpha)
            sigma = self.sigma0 * np.exp(-t / tau_sigma)
            h = np.exp(-dist_rejilla[c] / (2 * sigma ** 2))     # cooperación (vecindad gaussiana)
            self.W += alpha * h[:, None] * (x - self.W)         # adaptación
            if t % (self.t_max // 20) == 0:
                self.historial_.append((t, alpha, sigma, self.error_cuantizacion(X[:500])))
        return self

    def asignar(self, X):
        X = np.asarray(X, dtype=float)
        d = (X ** 2).sum(1)[:, None] - 2 * X @ self.W.T + (self.W ** 2).sum(1)[None, :]
        return np.argmin(d, axis=1)

    def error_cuantizacion(self, X):
        """(1/N) sum_i ||x_i - w_c(i)||."""
        X = np.asarray(X, dtype=float)
        return float(np.mean(np.linalg.norm(X - self.W[self.asignar(X)], axis=1)))

    def error_topografico(self, X):
        """Proporción de muestras cuyas dos mejores neuronas NO son vecinas en la rejilla."""
        X = np.asarray(X, dtype=float)
        d = (X ** 2).sum(1)[:, None] - 2 * X @ self.W.T + (self.W ** 2).sum(1)[None, :]
        dos = np.argsort(d, axis=1)[:, :2]
        salto = np.abs(self.r[dos[:, 0]] - self.r[dos[:, 1]]).max(axis=1)
        return float(np.mean(salto > 1))

    def u_matriz(self):
        """Distancia media de cada neurona a sus vecinas inmediatas (U-matriz)."""
        U = np.zeros((self.filas, self.columnas))
        for i in range(self.filas):
            for j in range(self.columnas):
                w = self.W[i * self.columnas + j]
                vec = [self.W[a * self.columnas + b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                       if 0 <= a < self.filas and 0 <= b < self.columnas]
                U[i, j] = np.mean([np.linalg.norm(w - v) for v in vec])
        return U


# ----------------------------------------------------------------------------------------------
# Perceptrón multicapa con una capa oculta ReLU
# ----------------------------------------------------------------------------------------------
def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)                         # estabilidad numérica
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLPReLU:
    """Entrada (n0) -> oculta ReLU (n1) -> salida softmax (n2). Los vectores son filas, de modo
    que z1 = X W1^T + b1 equivale a z1 = W1 x + b1 de los apuntes para cada muestra."""

    def __init__(self, n_ocultas=128, eta=0.1, lote=32, epocas=200, paciencia=10,
                 frac_validacion=0.1, semilla=42):
        self.n1, self.eta, self.lote, self.epocas = n_ocultas, eta, lote, epocas
        self.paciencia, self.frac_val = paciencia, frac_validacion
        self.rng = np.random.default_rng(semilla)

    def _adelante(self, X):
        z1 = X @ self.W1.T + self.b1                            # z(1) = W(1) x + b(1)
        h = relu(z1)                                            # h = ReLU(z(1))
        z2 = h @ self.W2.T + self.b2                            # z(2) = W(2) h + b(2)
        return z1, h, softmax(z2)                               # y_hat = softmax(z(2))

    @staticmethod
    def _perdida(Y, Yhat):
        return float(-np.mean(np.sum(Y * np.log(Yhat + 1e-12), axis=1)))   # entropía cruzada

    def fit(self, X, y):
        self.clases_ = np.unique(y)
        Y = (np.asarray(y)[:, None] == self.clases_[None, :]).astype(float)  # one-hot
        n, n0 = X.shape
        n2 = len(self.clases_)
        # Inicialización He para ReLU: N(0, 2/n_entrada)
        self.W1 = self.rng.normal(0, np.sqrt(2 / n0), (self.n1, n0)); self.b1 = np.zeros(self.n1)
        self.W2 = self.rng.normal(0, np.sqrt(2 / self.n1), (n2, self.n1)); self.b2 = np.zeros(n2)
        # Parada temprana: se reserva un 10 % del entrenamiento como validación
        idx = self.rng.permutation(n)
        n_val = int(self.frac_val * n)
        iv, it = idx[:n_val], idx[n_val:]
        mejor, sin_mejora, self.curva_ = np.inf, 0, []
        for epoca in range(self.epocas):
            for s in range(0, len(it), self.lote):
                b = it[s:s + self.lote]
                Xb, Yb = X[b], Y[b]
                z1, h, Yhat = self._adelante(Xb)
                m = len(b)
                d2 = (Yhat - Yb) / m                            # dL/dz(2) = y_hat - y
                gW2, gb2 = d2.T @ h, d2.sum(0)                  # dL/dW(2) = (y_hat - y) h^T
                dh = d2 @ self.W2                               # dL/dh = W(2)^T (y_hat - y)
                d1 = dh * (z1 > 0)                              # dL/dz(1) = dL/dh ⊙ 1[z(1) > 0]
                gW1, gb1 = (Xb.T @ d1).T, d1.sum(0)             # dL/dW(1) = dL/dz(1) x^T
                gW1 = np.asarray(gW1)
                self.W2 -= self.eta * gW2; self.b2 -= self.eta * gb2      # theta <- theta - eta grad
                self.W1 -= self.eta * gW1; self.b1 -= self.eta * gb1
            it = it[self.rng.permutation(len(it))]              # barajar entre épocas
            perdida_val = self._perdida(Y[iv], self._adelante(X[iv])[2])
            self.curva_.append((epoca + 1, self._perdida(Y[it], self._adelante(X[it])[2]), perdida_val))
            if perdida_val < mejor - 1e-4:
                mejor, sin_mejora = perdida_val, 0
                self._mejores = [p.copy() for p in (self.W1, self.b1, self.W2, self.b2)]
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    break
        self.W1, self.b1, self.W2, self.b2 = self._mejores
        return self

    def predict(self, X):
        return self.clases_[np.argmax(self._adelante(X)[2], axis=1)]   # c_hat = argmax_k y_hat_k


# ----------------------------------------------------------------------------------------------
# Regresión logística: máxima verosimilitud con Newton-Raphson (IRLS)
# ----------------------------------------------------------------------------------------------
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logistica_newton(X, y, max_iter=25, tol=1e-6, ridge=1e-3):
    """Ajuste binario. X ya incluye la columna de unos (beta_0). Devuelve beta y el número de
    iteraciones. Se suma ridge * I a X^T W X para que sea invertible (si las clases son
    separables el EMV no existe y beta crecería sin límite)."""
    beta = np.zeros(X.shape[1])                                 # beta_0 = 0
    for t in range(max_iter):
        p = sigmoide(X @ beta)                                  # p_t = sigma(X beta_t)
        w = p * (1 - p)                                         # W_t = diag(p (1 - p))
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])  # X^T W X  (= -Hessiana)
        g = X.T @ (y - p) - ridge * beta                        # gradiente: X^T (y - p)
        paso = np.linalg.solve(H, g)
        beta = beta + paso                                      # beta_{t+1} = beta_t + (X^T W X)^-1 X^T (y - p)
        if np.linalg.norm(paso) < tol:                          # ||beta_{t+1} - beta_t|| < eps
            return beta, t + 1
    return beta, max_iter


class LogisticaUnoContraResto:
    def fit(self, X, y):
        self.clases_ = np.unique(y)
        Xb = np.hstack([np.ones((len(X), 1)), X])
        self.betas_, self.iteraciones_ = [], []
        for c in self.clases_:
            beta, it = logistica_newton(Xb, (np.asarray(y) == c).astype(float))
            self.betas_.append(beta); self.iteraciones_.append(it)
        self.betas_ = np.array(self.betas_)
        return self

    def predict(self, X):
        Xb = np.hstack([np.ones((len(X), 1)), X])
        return self.clases_[np.argmax(Xb @ self.betas_.T, axis=1)]   # clase con mayor P(y=1|x)
