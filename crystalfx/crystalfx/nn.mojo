from std.math import sqrt, exp, log, tanh, pow
from crystalfx.rng import Rng


# FORMULA: sigmoid  1 / (1 + e^-x)
def sigmoid(x: Float64) -> Float64:
    return 1.0 / (1.0 + exp(-x))


# FORMULA: softmax  e^zi / sum_j e^zj   (max-shifted for stability)
def softmax(z: List[Float64]) -> List[Float64]:
    var m = z[0]
    for i in range(len(z)):
        m = max(m, z[i])
    var out = List[Float64](length=len(z), fill=0.0)
    var s = 0.0
    for i in range(len(z)):
        out[i] = exp(z[i] - m)
        s += out[i]
    for i in range(len(z)):
        out[i] = out[i] / s
    return out^


# FORMULA: cross-entropy  L = -sum_i y_i log(yhat_i)
def cross_entropy(y: List[Float64], yhat: List[Float64]) -> Float64:
    var l = 0.0
    for i in range(len(y)):
        l -= y[i] * log(yhat[i] + 1.0e-12)
    return l


# FORMULA: mean squared error  (1/N) sum (yhat - y)^2
def mse(yhat: List[Float64], y: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(y)):
        var d = yhat[i] - y[i]
        s += d * d
    return s / Float64(len(y))


# FORMULA: gradient descent  w <- w - eta grad
def sgd_update(mut p: List[Float64], g: List[Float64], lr: Float64):
    for i in range(len(p)):
        p[i] = p[i] - lr * g[i]


# FORMULA: AdamW  m = b1 m + (1-b1) g ; v = b2 v + (1-b2) g^2 ;
#   w = w - lr mhat/(sqrt(vhat)+eps) - lr wd w
def adamw_update(
    mut p: List[Float64], g: List[Float64], mut m: List[Float64], mut v: List[Float64],
    t: Int, lr: Float64, b1: Float64, b2: Float64, eps: Float64, wd: Float64,
):
    var c1 = 1.0 - pow(b1, Float64(t))
    var c2 = 1.0 - pow(b2, Float64(t))
    for i in range(len(p)):
        m[i] = b1 * m[i] + (1.0 - b1) * g[i]
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i]
        var mh = m[i] / c1
        var vh = v[i] / c2
        p[i] = p[i] - lr * mh / (sqrt(vh) + eps) - lr * wd * p[i]


struct Dense(Movable):
    var n_in: Int
    var n_out: Int
    var act: Int            # 0 = linear, 1 = tanh
    var W: List[Float64]    # n_out x n_in, row-major
    var b: List[Float64]
    var gW: List[Float64]
    var gb: List[Float64]
    var mW: List[Float64]
    var vW: List[Float64]
    var mb: List[Float64]
    var vb: List[Float64]
    var step: Int

    def __init__(out self, n_in: Int, n_out: Int, act: Int, mut rng: Rng):
        self.n_in = n_in
        self.n_out = n_out
        self.act = act
        self.W = List[Float64](length=n_in * n_out, fill=0.0)
        self.b = List[Float64](length=n_out, fill=0.0)
        self.gW = List[Float64](length=n_in * n_out, fill=0.0)
        self.gb = List[Float64](length=n_out, fill=0.0)
        self.mW = List[Float64](length=n_in * n_out, fill=0.0)
        self.vW = List[Float64](length=n_in * n_out, fill=0.0)
        self.mb = List[Float64](length=n_out, fill=0.0)
        self.vb = List[Float64](length=n_out, fill=0.0)
        self.step = 0
        var lim = sqrt(6.0 / Float64(n_in + n_out))
        for i in range(n_in * n_out):
            self.W[i] = (rng.next() * 2.0 - 1.0) * lim

    # FORMULA: neuron layer  y = sigma(W x + b)
    def forward(self, x: List[Float64]) -> List[Float64]:
        var y = List[Float64](length=self.n_out, fill=0.0)
        for o in range(self.n_out):
            var z = self.b[o]
            for i in range(self.n_in):
                z += self.W[o * self.n_in + i] * x[i]
            if self.act == 1:
                y[o] = tanh(z)
            else:
                y[o] = z
        return y^

    # FORMULA: backprop chain rule  dL/dx = dL/dy * dy/dx   (tanh' = 1 - y^2)
    def backward(mut self, x: List[Float64], y: List[Float64], dy: List[Float64]) -> List[Float64]:
        var dx = List[Float64](length=self.n_in, fill=0.0)
        for o in range(self.n_out):
            var dz = dy[o]
            if self.act == 1:
                dz = dy[o] * (1.0 - y[o] * y[o])
            self.gb[o] += dz
            for i in range(self.n_in):
                self.gW[o * self.n_in + i] += dz * x[i]
                dx[i] += self.W[o * self.n_in + i] * dz
        return dx^

    def zero_grad(mut self):
        for i in range(len(self.gW)):
            self.gW[i] = 0.0
        for i in range(len(self.gb)):
            self.gb[i] = 0.0

    def sgd_step(mut self, lr: Float64):
        sgd_update(self.W, self.gW, lr)
        sgd_update(self.b, self.gb, lr)

    def adamw_step(mut self, lr: Float64, wd: Float64):
        self.step += 1
        adamw_update(self.W, self.gW, self.mW, self.vW, self.step, lr, 0.9, 0.999, 1.0e-8, wd)
        adamw_update(self.b, self.gb, self.mb, self.vb, self.step, lr, 0.9, 0.999, 1.0e-8, 0.0)


# FORMULA: layer norm  (x - mu)/sqrt(var + eps) * gamma + beta   (over the last dim d)
def layer_norm(x: List[Float64], n: Int, d: Int, gamma: Float64, beta: Float64) -> List[Float64]:
    var out = List[Float64](length=n * d, fill=0.0)
    for r in range(n):
        var mu = 0.0
        for t in range(d):
            mu += x[r * d + t]
        mu /= Float64(d)
        var var_ = 0.0
        for t in range(d):
            var df = x[r * d + t] - mu
            var_ += df * df
        var_ /= Float64(d)
        for t in range(d):
            out[r * d + t] = (x[r * d + t] - mu) / sqrt(var_ + 1.0e-5) * gamma + beta
    return out^


# FORMULA: attention  softmax(Q K^T / sqrt(d_k)) V     (Q, K, V are n x d, row-major)
def attention(q: List[Float64], k: List[Float64], v: List[Float64], n: Int, d: Int) -> List[Float64]:
    var out = List[Float64](length=n * d, fill=0.0)
    var scale = 1.0 / sqrt(Float64(d))
    for i in range(n):
        var scores = List[Float64](length=n, fill=0.0)
        for j in range(n):
            var s = 0.0
            for t in range(d):
                s += q[i * d + t] * k[j * d + t]
            scores[j] = s * scale
        var a = softmax(scores)
        for j in range(n):
            for t in range(d):
                out[i * d + t] += a[j] * v[j * d + t]
    return out^


# One (untrained, identity-projection) transformer sub-block: LayerNorm(x + Attention(x, x, x))
def transformer_block(x: List[Float64], n: Int, d: Int) -> List[Float64]:
    var att = attention(x, x, x, n, d)
    var res = List[Float64](length=n * d, fill=0.0)
    for i in range(n * d):
        res[i] = x[i] + att[i]
    return layer_norm(res, n, d, 1.0, 0.0)
