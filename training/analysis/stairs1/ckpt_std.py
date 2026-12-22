import sys, torch
for p in sys.argv[1:]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    s = ck["actor_state_dict"]["distribution.std_param"]
    print(p.split("/")[-1], ck.get("iter"), " ".join(f"{v:.2f}" for v in s.tolist()))
