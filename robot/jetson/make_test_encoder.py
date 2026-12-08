"""Make a random-weight CNN + GRU depth encoder as ONNX, to time it on the Jetson Nano (speed test only).

Shape of the planned encoder: two depth images (D415, D405), 46 x 80 each -> one small CNN per camera -> GRU cell
(hidden 128) -> latent 32. The GRU cell is written with plain linear layers so the ONNX file has no RNN operator.
Run (CPU only): uv run python C:/Users/user/Downloads/cheondung_tools/scripts/jetson/make_test_encoder.py <out.onnx>
"""
import sys

import torch
import torch.nn as nn

H, W, FEAT, HID, LAT = 46, 80, 64, 128, 32


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ELU(),      # 23 x 40
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),     # 12 x 20
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),     # 6 x 10
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),     # 3 x 5
        nn.Flatten(), nn.Linear(64 * 3 * 5, FEAT), nn.ELU())


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c415, self.c405 = cnn(), cnn()
        self.wi, self.wh = nn.Linear(2 * FEAT, 3 * HID), nn.Linear(HID, 3 * HID)
        self.out = nn.Linear(HID, LAT)

    def forward(self, d415, d405, h):
        x = torch.cat([self.c415(d415), self.c405(d405)], dim=1)
        gi, gh = self.wi(x), self.wh(h)
        ir, iz, in_ = gi[:, :HID], gi[:, HID:2 * HID], gi[:, 2 * HID:]
        hr, hz, hn = gh[:, :HID], gh[:, HID:2 * HID], gh[:, 2 * HID:]
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        n = torch.tanh(in_ + r * hn)
        h2 = (1 - z) * n + z * h
        return self.out(h2), h2


if __name__ == "__main__":
    out = sys.argv[1]
    m = Encoder().eval()
    print("parameters:", sum(p.numel() for p in m.parameters()))
    args = (torch.rand(1, 1, H, W), torch.rand(1, 1, H, W), torch.zeros(1, HID))
    torch.onnx.export(m, args, out, input_names=["d415", "d405", "h"], output_names=["latent", "h_out"],
                      opset_version=11, dynamo=False)
    print("wrote", out)
