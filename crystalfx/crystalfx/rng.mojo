struct Rng(Movable):
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> Float64:
        # 64-bit LCG, returns a uniform number in [0, 1)
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return Float64(self.state >> 11) / 9007199254740992.0
