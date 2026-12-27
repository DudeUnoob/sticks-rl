"""Network architectures for the DQN experiments.

Every network takes the same input as the default DQN: a one-hot vector for
each of the four hands, in the order my high, my low, their high, their low.
Each `build` call returns a function that train_dqn accepts as make_net.
"""
import torch
from torch import nn


def mlp(inputs, outputs, width, depth):
    """depth = number of hidden layers. depth=0 is a linear model."""
    layers, size = [], inputs
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.ReLU()]
        size = width
    return nn.Sequential(*layers, nn.Linear(size, outputs))


class RawCounts(nn.Module):
    """Sees four plain numbers between 0 and 1 instead of one-hot vectors."""

    def __init__(self, fingers, outputs, width, depth):
        super().__init__()
        self.register_buffer("scale", torch.arange(fingers) / (fingers - 1))
        self.fingers, self.body = fingers, mlp(4, outputs, width, depth)

    def forward(self, x):
        return self.body(x.view(-1, 4, self.fingers) @ self.scale)


class Lookup(nn.Module):
    """One free weight for each pair of position and move: a Q-table trained
    with the DQN's optimizer, replay buffer, and target network."""

    def __init__(self, fingers, outputs):
        super().__init__()
        self.register_buffer("place", fingers ** torch.arange(3, -1, -1))
        self.fingers = fingers
        self.table = nn.Embedding(fingers ** 4, outputs)
        nn.init.zeros_(self.table.weight)

    def forward(self, x):
        counts = x.view(-1, 4, self.fingers).argmax(2)
        return self.table((counts * self.place).sum(1))


class Dueling(nn.Module):
    """Splits the output into a value for the position and an advantage for each move."""

    def __init__(self, inputs, outputs, width, depth):
        super().__init__()
        self.body = nn.Sequential(*list(mlp(inputs, width, width, depth))[:-1])
        self.value, self.advantage = nn.Linear(width, 1), nn.Linear(width, outputs)

    def forward(self, x):
        h = self.body(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(1, keepdim=True)


class Residual(nn.Module):
    """Each hidden layer adds to its input instead of replacing it."""

    def __init__(self, inputs, outputs, width, depth):
        super().__init__()
        self.inp = nn.Linear(inputs, width)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.out = nn.Linear(width, outputs)

    def forward(self, x):
        h = self.inp(x)
        for layer in self.layers:
            h = h + torch.relu(layer(h))
        return self.out(torch.relu(h))


class Attention(nn.Module):
    """Treats the four hands as four tokens, like a very small transformer."""

    def __init__(self, fingers, outputs, width, depth, heads=4):
        super().__init__()
        self.fingers = fingers
        self.count = nn.Linear(fingers, width, bias=False)
        self.seat = nn.Parameter(torch.randn(4, width) * 0.1)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Linear(4 * width, outputs)

    def forward(self, x):
        h = self.count(x.view(-1, 4, self.fingers)) + self.seat
        return self.out(self.encoder(h).flatten(1))


class Squeeze(nn.Module):
    """Lets the modules above accept one position as well as a batch."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x[None])[0] if x.dim() == 1 else self.net(x)


def build(arch="mlp", width=128, depth=2):
    def make_net(game):
        n, outputs = game.rules.fingers, game.n_actions
        if arch == "mlp":
            return mlp(4 * n, outputs, width, depth)
        return Squeeze({
            "raw": lambda: RawCounts(n, outputs, width, depth),
            "lookup": lambda: Lookup(n, outputs),
            "dueling": lambda: Dueling(4 * n, outputs, width, depth),
            "residual": lambda: Residual(4 * n, outputs, width, depth),
            "attention": lambda: Attention(n, outputs, width, depth),
        }[arch]())
    return make_net


def count_weights(make_net, game):
    return sum(p.numel() for p in make_net(game).parameters())
