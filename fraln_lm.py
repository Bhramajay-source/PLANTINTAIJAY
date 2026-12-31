import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Sample corpus (replace with your own text)
text = (
    "the sun rises in the east and sets in the west . "
    "the sun warms the earth and helps the plants grow . "
    "the plants reach toward the sun and drink the rain . "
    "the rain falls from the sky to nourish the earth ."
)
tokens = text.lower().split()
vocab = sorted(set(tokens))
stoi = {w: i for i, w in enumerate(vocab)}
itos = {i: w for w, i in stoi.items()}
V = len(vocab)

data = torch.tensor([stoi[w] for w in tokens], dtype=torch.long)

# Build empirical bigram counts as a local "resource feasibility" envelope
bigram_counts = torch.ones((V, V)) * 0.1  # small smoothing floor
for i in range(len(data) - 1):
    bigram_counts[data[i], data[i + 1]] += 1.0
bigram_prior = bigram_counts / bigram_counts.sum(dim=-1, keepdim=True)


# 2. FRALN-LM: 1D Field-Regulated Adaptive Lattice Language Model
class FRALNLanguageModel(nn.Module):
    def __init__(self, vocab_size, dim=16, use_reserve=True, use_neighbors=True, use_cap=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.use_reserve = use_reserve
        self.use_neighbors = use_neighbors
        self.use_cap = use_cap

        self.embed = nn.Embedding(vocab_size, dim)
        in_dim = dim * 3 if use_neighbors else dim
        self.delta_net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.Sigmoid(),
        )
        self.reserve_net = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.readout = nn.Linear(dim, vocab_size)

    def forward(self, x, prior_table):
        h = self.embed(x)
        reserve = torch.ones((x.size(0), 1), device=x.device) * 0.5

        if self.use_neighbors:
            prev_h = torch.zeros_like(h)
            prev_h[1:] = h[:-1]
            diff_h = h - prev_h
            mean_h = 0.5 * (h + prev_h)
            local_in = torch.cat([h, diff_h, mean_h], dim=-1)
        else:
            local_in = h

        dh = self.delta_net(local_in)
        gate = self.gate_net(local_in)

        if self.use_reserve:
            harvest = self.reserve_net(h)
            cost = 0.1 * dh.abs().mean(dim=-1, keepdim=True)
            reserve = torch.clamp(reserve + harvest - 0.1 - cost, 0.0, 1.0)
            scale = 0.5 + 0.5 * reserve
        else:
            scale = 1.0

        h_next = h + scale * gate * dh
        logits = self.readout(h_next)
        probs = F.softmax(logits, dim=-1)

        raw_prior = prior_table[x]
        max_allowed = torch.clamp(raw_prior * 3.0 + 0.05, max=1.0)
        raw_violations = torch.clamp(probs - max_allowed, min=0.0).mean()

        if self.use_cap:
            probs = torch.minimum(probs, max_allowed)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            applied_violations = torch.clamp(probs - max_allowed, min=0.0).mean()
        else:
            applied_violations = raw_violations

        return probs, applied_violations, reserve.mean()


def run_experiment(name, use_reserve=True, use_neighbors=True, use_cap=True, epochs=40):
    torch.manual_seed(42)
    model = FRALNLanguageModel(V, dim=16, use_reserve=use_reserve,
                               use_neighbors=use_neighbors, use_cap=use_cap)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    x, y = data[:-1], data[1:]

    for _ in range(epochs):
        opt.zero_grad()
        probs, viol, _ = model(x, bigram_prior)
        loss = F.nll_loss(torch.log(probs + 1e-8), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        probs, viol, r_mean = model(x, bigram_prior)
        nll = F.nll_loss(torch.log(probs + 1e-8), y).item()
    print(f"{name:18s} | NLL: {nll:.4f} | Violation: {viol.item():.5f} | Avg Reserve: {r_mean.item():.3f}")


if __name__ == "__main__":
    run_experiment("Full FRALN-LM",      True,  True,  True)
    run_experiment("No reserve",         False, True,  True)
    run_experiment("No neighbors",       True,  False, True)
    run_experiment("No constraint cap",  True,  True,  False)
