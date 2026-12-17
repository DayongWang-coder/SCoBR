"""Native uncertain pixels query fixed RGB FPN context and observed D evidence."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from idea_validation.partial_safe_detector import PartialSafeDetector
from idea_validation.learned_depth_points import point_features

FEATURES=55


class NativeResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(FEATURES,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.network[-1].weight); nn.init.zeros_(self.network[-1].bias)

    def forward(self,features,use_depth=True):
        if not use_depth:
            features=features.clone(); features[:,11:23]=0
        return features[:,0]+2*torch.tanh(self.network(features)[:,0])


class NativeDepthResidual(nn.Module):
    def __init__(self,reference_state,mode='depth'):
        super().__init__()
        self.reference=PartialSafeDetector(True)
        self.reference.load_state_dict(reference_state,strict=True)
        self.reference.requires_grad_(False)
        self.mode=mode; self.depth_enabled=True
        self.head=NativeResidualHead(); self.head.requires_grad_(False)
        generator=torch.Generator().manual_seed(1142)
        self.register_buffer('projection',torch.randn(32,256,1,1,generator=generator)/16)
        self.last_stats={}; self.feature=None; self.canvas=None; self.resized=None
        def capture_features(module,args,output): self.feature=F.conv2d(output['0'].detach(),self.projection)
        def capture_canvas(module,args,output): self.canvas=output[0].tensors.shape[-2:]; self.resized=output[0].image_sizes[0]
        self.reference.detector.backbone.register_forward_hook(capture_features)
        self.reference.detector.transform.register_forward_hook(capture_canvas)

    @property
    def relation_stats(self): return self.last_stats

    @torch.no_grad()
    def extract(self,p,box,image,limit=512,seed=None):
        cpu=p.cpu().numpy(); b=box.cpu().numpy()
        rgb=(image[:3].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
        depth=image[3].cpu().numpy()*1300+200; valid=image[4].cpu().numpy()>.5
        data=point_features(cpu,b,rgb,depth,valid,limit,seed)
        if data is None: return None
        native,coordinates,q=data
        h,w=image.shape[-2:]; rh,rw=self.resized; ph,pw=self.canvas
        grid=torch.as_tensor(coordinates,device=p.device,dtype=p.dtype)+.5
        grid[:,0]=grid[:,0]*rw/w/pw*2-1; grid[:,1]=grid[:,1]*rh/h/ph*2-1
        fine=F.grid_sample(self.feature,grid[None,None],mode='bilinear',padding_mode='zeros',align_corners=False)[0,:,0].T
        fine=F.layer_norm(fine,(32,))
        features=torch.cat([torch.from_numpy(native).to(p.device),fine],1)
        assert features.shape[1]==FEATURES and torch.isfinite(features).all()
        return features,coordinates,q

    @torch.no_grad()
    def forward(self,images):
        assert len(images)==1
        image=images[0]; output=self.reference(images)[0]
        probability=output['masks'][:,0].clone(); total=0; change=0.; observed=0
        for i,(p,box) in enumerate(zip(probability,output['boxes'])):
            data=self.extract(p,box,image,limit=p.numel())
            if data is None: continue
            features,coordinates,q=data
            corrected=self.head(features,self.mode=='depth' and self.depth_enabled).sigmoid()
            probability[i,coordinates[:,1],coordinates[:,0]]=corrected
            total+=len(q); change+=float((corrected-torch.from_numpy(q).to(p.device)).abs().sum())
            observed+=int((features[:,11]>.5).sum())
        output['masks']=probability[:,None]
        self.last_stats=dict(mode=self.mode,depth_enabled=self.depth_enabled,corrected_pixels=total,
                             observed_candidate_pixels=observed,mean_absolute_probability_change=change/max(total,1))
        return [output]


class CounterfactualNativeResidual(NativeDepthResidual):
    """Preserve the RGB repair, adding only the head's D-conditioned difference."""
    def __init__(self,reference_state,rgb_head_state,depth_head_state,mode='depth'):
        super().__init__(reference_state,mode)
        self.head.load_state_dict(depth_head_state,strict=True)
        self.rgb_head=NativeResidualHead()
        self.rgb_head.load_state_dict(rgb_head_state,strict=True); self.rgb_head.requires_grad_(False)

    @torch.no_grad()
    def forward(self,images):
        assert len(images)==1
        image=images[0]; output=self.reference(images)[0]
        probability=output['masks'][:,0].clone(); total=0; delta_sum=0.; clipped=0
        for i,(p,box) in enumerate(zip(probability,output['boxes'])):
            data=self.extract(p,box,image,limit=p.numel())
            if data is None: continue
            features,coordinates,q=data
            rgb_logit=self.rgb_head(features,False)
            without_depth=self.head(features,False)
            with_depth=self.head(features,self.mode=='depth' and self.depth_enabled)
            raw_delta=with_depth-without_depth
            delta=raw_delta.clamp(-2,2)
            probability[i,coordinates[:,1],coordinates[:,0]]=(rgb_logit+delta).sigmoid()
            total+=len(q); delta_sum+=float(delta.abs().sum()); clipped+=int((raw_delta.abs()>2).sum())
        output['masks']=probability[:,None]
        self.last_stats=dict(mode=self.mode,depth_enabled=self.depth_enabled,corrected_pixels=total,
                             mean_absolute_depth_logit_delta=delta_sum/max(total,1),clipped_pixels=clipped)
        return [output]
