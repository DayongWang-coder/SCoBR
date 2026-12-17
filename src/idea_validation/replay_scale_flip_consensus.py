"""Combine scale-calibrated depth repair with v3 replay-mask view consistency."""
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou
from idea_validation.native_depth_residual import CounterfactualNativeResidual
from idea_validation.scale_consensus_native_depth import ScaleConsensusNativeDepth


class ReplayScaleFlipConsensus(nn.Module):
    def __init__(self,original_state,adapted_state,replay_state,original_rgb,original_depth,adapted_rgb,adapted_depth):
        super().__init__()
        self.scale=ScaleConsensusNativeDepth(original_state,adapted_state,original_rgb,original_depth,adapted_rgb,adapted_depth)
        self.replay=CounterfactualNativeResidual(replay_state,adapted_rgb,adapted_depth)
        self.depth_enabled=True
        self.last_stats={}
        self.requires_grad_(False)

    @property
    def relation_stats(self):return self.last_stats

    @torch.no_grad()
    def forward(self,images):
        assert len(images)==1
        self.scale.depth_enabled=self.replay.depth_enabled=self.depth_enabled
        scale=self.scale(images)[0]
        normal=self.replay(images)[0]
        flip=self.replay([images[0].flip(-1)])[0]
        assert torch.equal(scale['boxes'],normal['boxes']) and torch.equal(scale['scores'],normal['scores']) and torch.equal(scale['labels'],normal['labels'])
        width=images[0].shape[-1]
        boxes=flip['boxes'].clone()
        boxes[:,0]=width-flip['boxes'][:,2];boxes[:,2]=width-flip['boxes'][:,0]
        overlap=box_iou(normal['boxes'],boxes).cpu().numpy()
        ii,jj=linear_sum_assignment(-overlap)
        mapping={int(i):int(j) for i,j in zip(ii,jj) if overlap[i,j]>=.7}
        for i,j in mapping.items():
            normal['masks'][i]=(normal['masks'][i]+flip['masks'][j].flip(-1))*.5
        scale['masks']=(scale['masks']+normal['masks'])*.5
        self.last_stats=dict(depth_enabled=self.depth_enabled,pipeline_weights=[.5,.5],
            replay_view_weights=[.5,.5],matched_replay_views=len(mapping),
            scope='scale RGB consensus + native-scale D repair + v3 replay original/flip masks',
            detection_boxes_scores='unchanged original512 RGB')
        return [scale]
