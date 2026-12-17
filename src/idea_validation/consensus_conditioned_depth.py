"""Preserve the final RGB consensus and condition its native uncertain boundary."""
import torch
from torch import nn
from idea_validation.replay_scale_flip_consensus import ReplayScaleFlipConsensus
from idea_validation.native_depth_residual import NativeDepthResidual,NativeResidualHead

class ConsensusConditionedDepth(nn.Module):
    def __init__(self,consensus_states,replay_reference_state,depth_head_state):
        super().__init__()
        self.rgb=ReplayScaleFlipConsensus(*consensus_states)
        self.rgb.depth_enabled=False
        self.extractor=NativeDepthResidual(replay_reference_state)
        self.head=NativeResidualHead();self.head.load_state_dict(depth_head_state,strict=True)
        self.depth_enabled=True;self.last_stats={};self.requires_grad_(False)

    @property
    def relation_stats(self):return self.last_stats

    @torch.no_grad()
    def forward(self,images):
        assert len(images)==1
        self.rgb.depth_enabled=False
        output=self.rgb(images)[0]
        if not self.depth_enabled:
            self.last_stats=dict(depth_enabled=False,RGB_consensus_returned=True)
            return [output]
        self.extractor.reference(images)
        points=0;change=0.
        for index,(p,box) in enumerate(zip(output['masks'][:,0],output['boxes'])):
            data=self.extractor.extract(p,box,images[0],limit=p.numel())
            if data is None:continue
            x,xy,_=data;delta=(self.head(x,True)-self.head(x,False)).clamp(-2,2)
            q=p[xy[:,1],xy[:,0]]
            output['masks'][index,0,xy[:,1],xy[:,0]]=(torch.logit(q.clamp(.001,.999))+delta).sigmoid()
            points+=len(x);change+=float(delta.abs().sum())
        self.last_stats=dict(depth_enabled=True,query_points=points,absolute_delta_sum=change,
            RGB_consensus_unchanged=True)
        return [output]
