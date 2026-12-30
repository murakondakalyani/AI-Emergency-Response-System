"""Train the traffic LSTM on simulated hourly congestion.

Needs PyTorch: pip install -r requirements-dev.txt
Run from the project folder:  python -m dl.train_traffic
"""
import numpy as np
import torch

from dl.features import SEQ_LEN, context, typical_congestion
from dl.traffic_model import TrafficLSTM
from utils.config import TRAFFIC_MODEL


def simulate(days, rng):
    level, ctx, drift, rain = [], [], 0.0, False
    for t in range(days * 24):
        hour, weekend = t % 24, (t // 24) % 7 >= 5
        if t % 6 == 0:
            rain = rng.random() < 0.25
        drift = 0.8 * drift + rng.normal(0, 4)
        level.append(np.clip(typical_congestion(hour, weekend, rain) + drift, 0, 100))
        ctx.append(context(hour, weekend, rain))
    return np.array(level) / 100, np.array(ctx)


def windows(level, ctx):
    feats = np.column_stack([level, ctx])
    idx = range(SEQ_LEN, len(level))
    as_t = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
    return (as_t([feats[i - SEQ_LEN:i] for i in idx]), as_t([ctx[i] for i in idx]),
            as_t([level[i] for i in idx]))


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    hist, target, y = windows(*simulate(200, rng))
    test_hist, test_target, test_y = windows(*simulate(40, rng))

    model = TrafficLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(25):
        for batch in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            nn_loss = torch.nn.functional.mse_loss(model(hist[batch], target[batch]), y[batch])
            nn_loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        mae = (model(test_hist, test_target) - test_y).abs().mean().item() * 100
    baseline = (test_hist[:, -1, 0] - test_y).abs().mean().item() * 100
    TRAFFIC_MODEL.parent.mkdir(exist_ok=True)
    np.savez(TRAFFIC_MODEL, mae=mae, baseline_mae=baseline,
             **{k: v.numpy() for k, v in model.state_dict().items()})
    print(f"Traffic model trained. Test MAE {mae:.1f} (repeat-last-hour baseline {baseline:.1f})")


if __name__ == "__main__":
    main()
