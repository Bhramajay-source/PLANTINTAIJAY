import torch
import torch.nn as nn
import torch.nn.functional as F

N_PATCHES = 16
STEPS = 50
SEEDS = [0, 1, 2, 3, 4]


def simulate_world(steps=STEPS, shock=True, seed=0):
    """Generates [water, nutrients, biomass] trajectories with local diffusion and optional drought."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(N_PATCHES, generator=g) * 0.5 + 0.4
    n = torch.rand(N_PATCHES, generator=g) * 0.5 + 0.4
    b = torch.rand(N_PATCHES, generator=g) * 0.2 + 0.1
    light = torch.linspace(0.6, 1.0, N_PATCHES)

    states = []
    for t in range(steps):
        states.append(torch.stack([w, n, b], dim=-1))

        # Repeated drought + heat shock between steps 15 and 30
        rain = 0.01 if (shock and 15 <= t <= 30) else 0.05
        heat_stress = 0.06 if (shock and 15 <= t <= 30) else 0.01

        w_diff = 0.1 * (torch.roll(w, 1) + torch.roll(w, -1) - 2 * w)
        b_growth = torch.minimum(0.18 * w * n * light, 0.24 * w * n * light).clamp(min=0.0)

        w = torch.clamp(w + w_diff + rain - 0.12 * b - heat_stress, 0.0, 1.0)
        n = torch.clamp(n + 0.02 - 0.10 * b_growth, 0.0, 1.0)
        b = torch.clamp(b + b_growth - 0.03 * b - 0.02 * heat_stress, 0.0, 1.0)

    return torch.stack(states, dim=0)


class PersistentFRALN(nn.Module):
    def __init__(self, use_reserve=True, use_cap=True, update_cost=0.18):
        super().__init__()
        self.use_reserve = use_reserve
        self.use_cap = use_cap
        self.update_cost = update_cost

        self.net = nn.Sequential(
            nn.Linear(7, 16),
            nn.Tanh(),
            nn.Linear(16, 3),
        )
        self.harvest_net = nn.Sequential(
            nn.Linear(3, 1),
            nn.Sigmoid(),
        )

    def step(self, state, reserve):
        nbr_mean = 0.5 * (torch.roll(state, 1, dims=0) + torch.roll(state, -1, dims=0))
        x = torch.cat([state, nbr_mean, reserve], dim=-1)
        raw_delta = self.net(x) * 0.2

        # 1. Scale raw update by reserve first
        delta = raw_delta * reserve if self.use_reserve else raw_delta

        # 2. Apply constructive feasibility projection on positive biomass growth
        if self.use_cap:
            max_b_growth = 0.24 * state[:, 0] * state[:, 1]
            delta_b = torch.minimum(delta[:, 2], max_b_growth)
            delta = torch.stack([delta[:, 0], delta[:, 1], delta_b], dim=-1)

        # 3. Post-cap energy accounting: charge only for the actual executed update
        energy_spent = delta.abs().mean(dim=-1, keepdim=True)

        if self.use_reserve:
            harvest = 0.08 * self.harvest_net(state) * state[:, 0:1]
            next_reserve = torch.clamp(reserve + harvest - self.update_cost * energy_spent, 0.05, 1.0)
        else:
            next_reserve = reserve

        next_state = torch.clamp(state + delta, 0.0, 1.0)
        return next_state, next_reserve, energy_spent.mean()

    def rollout(self, init_state, steps):
        state = init_state
        reserve = torch.ones((state.size(0), 1)) * 0.8
        preds = [state]
        total_energy = 0.0

        for _ in range(steps - 1):
            state, reserve, e = self.step(state, reserve)
            preds.append(state)
            total_energy = total_energy + e

        return torch.stack(preds, dim=0), total_energy, reserve.mean()


def run_multiseed(name, use_reserve, use_cap, epochs=60):
    rmses, viols, energies, reserves = [], [], [], []

    for s in SEEDS:
        torch.manual_seed(s)
        model = PersistentFRALN(use_reserve=use_reserve, use_cap=use_cap)
        opt = torch.optim.Adam(model.parameters(), lr=0.02)

        train_traj = simulate_world(steps=STEPS, shock=False, seed=s)
        for _ in range(epochs):
            opt.zero_grad()
            pred_traj, _, _ = model.rollout(train_traj[0], STEPS)
            loss = F.mse_loss(pred_traj, train_traj)
            loss.backward()
            opt.step()

        # Held-out test world with different seed + drought shock
        test_traj = simulate_world(steps=STEPS, shock=True, seed=s + 100)
        with torch.no_grad():
            pred_test, test_energy, end_reserve = model.rollout(test_traj[0], STEPS)
            rmse = torch.sqrt(F.mse_loss(pred_test, test_traj)).item()
            db = pred_test[1:, :, 2] - pred_test[:-1, :, 2]
            cap = 0.24 * pred_test[:-1, :, 0] * pred_test[:-1, :, 1]
            viol = torch.clamp(db - cap, min=0.0).mean().item()

        rmses.append(rmse)
        viols.append(viol)
        energies.append(test_energy.item())
        reserves.append(end_reserve.item())

    def fmt(vals):
        t = torch.tensor(vals)
        return f"{t.mean().item():.4f} ± {t.std().item():.4f}"

    print(
        f"{name:22s} | RMSE: {fmt(rmses)} | Viol: {fmt(viols)} "
        f"| Energy: {fmt(energies)} | End Res: {fmt(reserves)}"
    )


if __name__ == "__main__":
    print(f"Running {len(SEEDS)}-seed verification with post-cap energy accounting...\n")
    run_multiseed("Full Persistent FRALN", use_reserve=True,  use_cap=True)
    run_multiseed("No reserve (unbounded)", use_reserve=False, use_cap=True)
    run_multiseed("No growth cap",          use_reserve=True,  use_cap=False)
    run_multiseed("Unconstrained baseline", use_reserve=False, use_cap=False)
