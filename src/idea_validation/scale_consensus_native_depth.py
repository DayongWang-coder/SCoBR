"""Fixed RGB mask consensus, applying D residuals only at their trained scale."""
import torch
from torch import nn
from idea_validation.native_depth_residual import CounterfactualNativeResidual
from idea_validation.fixed_proposal_mask_scale import FixedProposalMaskScale


class ScaleConsensusNativeDepth(nn.Module):
    def __init__(self,original_state,adapted_state,original_rgb,original_depth,adapted_rgb,adapted_depth):
        super().__init__()
        self.branches=nn.ModuleList([
            CounterfactualNativeResidual(original_state,original_rgb,original_depth),
            CounterfactualNativeResidual(adapted_state,adapted_rgb,adapted_depth),
            CounterfactualNativeResidual(original_state,original_rgb,original_depth),
            CounterfactualNativeResidual(adapted_state,adapted_rgb,adapted_depth)])
        for branch in self.branches[2:]:
            branch.reference=FixedProposalMaskScale(branch.reference,720)
        self.depth_enabled=True
        self.last_stats={}

    @property
    def relation_stats(self):
        return self.last_stats

    @torch.no_grad()
    def forward(self,images):
        outputs=[]
        for index,branch in enumerate(self.branches):
            branch.depth_enabled=self.depth_enabled and index<2
            outputs.append(branch(images)[0])
        first=outputs[0]
        assert all(torch.equal(r['boxes'],first['boxes']) and torch.equal(r['scores'],first['scores']) and torch.equal(r['labels'],first['labels']) for r in outputs)
        first['masks']=torch.stack([r['masks'] for r in outputs]).mean(0)
        self.last_stats=dict(depth_enabled=self.depth_enabled,mask_views=4,
            scales=[512,512,720,720],depth_sources=[self.depth_enabled,self.depth_enabled,False,False],
            fixed_probability_weights=[.25,.25,.25,.25],reference_detections='ordinary RGB512')
        return [first]
