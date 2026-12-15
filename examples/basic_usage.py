#   Readme.md
#     PYTHONPATH=src python examples/basic_usage.py      (from the repository root)
#     How to use FORGE, at a basic level. FORGE replaces nn.Linear with FusedLinear : the backward pass of a FusedLinear also updates its weight
#     (AdamW, SGD or the momentum of Muon), so there is no weight gradient and no optimizer.step() for that weight.
#     Runs on a TPU (device "tpu", through torch_tpu). Without a TPU it runs on the CPU (the same kernel in Pallas interpret mode : correct, but slow).

import torch
import torch.nn as nn
import torch.nn.functional as F
from forge_tpu import FusedLinear, MuonStep, Steps

def pick_device():
    try:
        torch.ones(1, device = "tpu")
        return "tpu"
    except Exception:
        return "cpu"

DEVICE, DTYPE = pick_device(), torch.bfloat16
torch.manual_seed(0)
x = torch.randn(64, 256, device = DEVICE, dtype = DTYPE)                                     # 64 tokens, 256 features
y = torch.randn(64, 256, device = DEVICE, dtype = DTYPE)



#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------#



# 1. A model made with FusedLinear directly. Each layer keeps its own optimizer (name, state format, hyperparameters).
model = nn.Sequential(
    FusedLinear(256, 512, optimizer_type = "adamw", state_mode = "bf16", lr = 1e-3, weight_decay = 0.01),
    nn.GELU(),
    FusedLinear(512, 256, optimizer_type = "adamw", state_mode = "int8", lr = 1e-3, weight_decay = 0.01),   # int8 moments : less memory (out_features must be a multiple of 64)
).to(DEVICE)
model.train()                                                                                # FORGE updates only in training mode (in eval mode, FusedLinear is a plain F.linear)

print(f"device : {DEVICE}")
for step in range(5):
    loss = F.mse_loss(model(x).float(), y.float())
    loss.backward()                                                                          # the backward pass ALSO updates the weights : no optimizer.step(), no zero_grad()
    print(f"[1] step {step}  loss {loss.item():.4f}")



#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------#



# 2. An existing model : change each nn.Linear into a FusedLinear. from_linear uses the same weight (no copy).
#    The parameters that FORGE does not take (here the LayerNorm, in an LLM also the embedding and the norms) go to a normal torch optimizer.
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.up, self.down = nn.LayerNorm(256), nn.Linear(256, 512, bias = False), nn.Linear(512, 256, bias = False)
    def forward(self, h): return h + self.down(F.gelu(self.up(self.norm(h))))

model = Block().to(DEVICE, DTYPE)
for name in ("up", "down"):
    setattr(model, name, FusedLinear.from_linear(getattr(model, name), optimizer_type = "adamw", lr = 1e-3, weight_decay = 0.01))
fused = {id(m.weight) for m in model.modules() if isinstance(m, FusedLinear)}
rest = torch.optim.AdamW([p for p in model.parameters() if id(p) not in fused], lr = 1e-3)  # only the LayerNorm here
model.train()

for step in range(5):
    if step == 3:                                                                            # change the lr of a FORGE layer : it is runtime data, so no recompile
        for m in model.modules():
            if isinstance(m, FusedLinear): m.fusedStateObject.hparams["lr"] = 5e-4
    loss = F.mse_loss(model(x).float(), y.float())
    loss.backward()                                                                          # FORGE layers : updated here
    rest.step(); rest.zero_grad()                                                            # the other parameters : the normal torch way
    print(f"[2] step {step}  loss {loss.item():.4f}")

state = model.up.fusedStateObject                                                            # what FORGE keeps for one layer
print(f"[2] up : step count {state.step}, m {tuple(state.m.shape)} {state.m.dtype}, v {tuple(state.v.shape)}")



#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------#



# 3. Muon. The kernel does only B = 0.95 B + G (in the backward pass). Newton-Schulz and the weight update run after it, in MuonStep.step().
model = nn.Sequential(FusedLinear(256, 512, optimizer_type = "muon"), nn.GELU(), FusedLinear(512, 256, optimizer_type = "muon")).to(DEVICE)
model.train()
opt = Steps(MuonStep(model))                                                                 # Steps joins several optimizers (e.g. Muon + AdamW for the other parameters) into one

for step in range(5):
    loss = F.mse_loss(model(x).float(), y.float())
    loss.backward()                                                                          # the momentum of each layer is updated here
    opt.step()                                                                               # Newton-Schulz + the weight update
    print(f"[3] step {step}  loss {loss.item():.4f}")
