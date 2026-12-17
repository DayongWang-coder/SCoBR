"""The selected two-context conditional repair with a fixed RGB consensus."""
import torch
from torch import nn
from idea_validation.native_depth_residual import NativeResidualHead
from idea_validation.consensus_conditioned_depth import ConsensusConditionedDepth

class DualContextResidualHead(nn.Module):
    def __init__(self,states):
        super().__init__();self.heads=nn.ModuleList([NativeResidualHead() for _ in states])
        for head,state in zip(self.heads,states):head.load_state_dict(state,strict=True)
    def forward(self,x,use_depth=True):
        deltas=[(head(x,use_depth)-head(x,False)).clamp(-2,2) for head in self.heads]
        return x[:,0]+torch.stack(deltas).mean(0)

class DualContextConsensusDepth(ConsensusConditionedDepth):
    def __init__(self,consensus_states,replay_reference_state,depth_states):
        assert len(depth_states)==2
        super().__init__(consensus_states,replay_reference_state,depth_states[0])
        self.head=DualContextResidualHead(depth_states)
        self.requires_grad_(False)
