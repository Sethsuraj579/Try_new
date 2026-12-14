from crystalfx.rng import Rng
from crystalfx.nn import Dense, softmax, cross_entropy


# Two-class toy classifier: Dense(2->6, tanh) -> Dense(6->2) -> softmax + cross-entropy, trained with SGD.
# Softmax + cross-entropy gives dL/dz = yhat - y.
def train_classifier(mut rng: Rng, epochs: Int, lr: Float64) -> Float64:
    var l1 = Dense(2, 6, 1, rng)
    var l2 = Dense(6, 2, 0, rng)
    var n = 40
    var xs = List[Float64](length=n * 2, fill=0.0)
    var ys = List[Int](length=n, fill=0)
    for i in range(n):
        var cls = i % 2
        var cx = -1.0
        if cls == 1:
            cx = 1.0
        xs[2 * i] = cx + (rng.next() - 0.5)
        xs[2 * i + 1] = cx + (rng.next() - 0.5)
        ys[i] = cls

    for _ in range(epochs):
        for i in range(n):
            var x = List[Float64](xs[2 * i], xs[2 * i + 1])
            var y = List[Float64](0.0, 0.0)
            y[ys[i]] = 1.0
            l1.zero_grad()
            l2.zero_grad()
            var h = l1.forward(x)
            var z = l2.forward(h)
            var p = softmax(z)
            var dz = List[Float64](p[0] - y[0], p[1] - y[1])
            var dh = l2.backward(h, z, dz)
            _ = l1.backward(x, h, dh)
            l1.sgd_step(lr)
            l2.sgd_step(lr)

    var correct = 0
    var loss = 0.0
    for i in range(n):
        var x = List[Float64](xs[2 * i], xs[2 * i + 1])
        var p = softmax(l2.forward(l1.forward(x)))
        var pred = 0
        if p[1] > p[0]:
            pred = 1
        if pred == ys[i]:
            correct += 1
        var y = List[Float64](0.0, 0.0)
        y[ys[i]] = 1.0
        loss += cross_entropy(y, p)
    print("classifier cross-entropy:", loss / Float64(n))
    return Float64(correct) / Float64(n)
