"""Native-pixel prompt reliability features and a small residual classifier."""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import distance_transform_edt,uniform_filter

RGB_FEATURES=11
FEATURES=23


def point_features(probability,box,rgb,depth,valid,limit=1024,seed=None,query_mask=None,margin=3):
    height,width=probability.shape
    bw=max(float(box[2]-box[0]),1.); bh=max(float(box[3]-box[1]),1.)
    x0=max(0,int(np.floor(box[0]))-margin); x1=min(width,int(np.ceil(box[2]))+margin+1)
    y0=max(0,int(np.floor(box[1]))-margin); y1=min(height,int(np.ceil(box[3]))+margin+1)
    p=probability[y0:y1,x0:x1]; color=rgb[y0:y1,x0:x1].astype(np.float32)/255
    d=depth[y0:y1,x0:x1]; v=valid[y0:y1,x0:x1].astype(np.float32)
    mask=p>=.5
    if not mask.any(): return None
    indices=np.flatnonzero((p>.1)&(p<.9) if query_mask is None else query_mask[y0:y1,x0:x1])
    if not len(indices): return None
    if len(indices)>limit:
        if seed is None: indices=indices[np.linspace(0,len(indices)-1,limit).astype(int)]
        else: indices=np.sort(np.random.RandomState(seed).choice(indices,limit,replace=False))
    yy,xx=np.unravel_index(indices,p.shape)
    inside=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    outside=distance_transform_edt(~mask)
    core=(p>=.9)&(inside>=2)
    if not core.any(): core=mask
    background=(p<=.1)&(outside<=max(3,.1*max(bw,bh)))
    core_color=np.median(color[core],axis=0)
    color_spread=np.median(np.abs(color[core]-core_color),axis=0)+.03
    fg=core&(v>.5); bg=background&(v>.5)
    fg_ready=fg.sum()>=32; bg_ready=bg.sum()>=32
    fg_mean=float(np.median(d[fg])) if fg_ready else 0.
    fg_mad=float(np.median(np.abs(d[fg]-fg_mean))) if fg_ready else 0.
    bg_mean=float(np.median(d[bg])) if bg_ready else 0.
    bg_mad=float(np.median(np.abs(d[bg]-bg_mean))) if bg_ready else 0.
    mass=uniform_filter(v,size=3,mode='constant')
    local_mean=uniform_filter(d*v,size=3,mode='constant')/np.maximum(mass,1e-6)
    second=uniform_filter(d*d*v,size=3,mode='constant')/np.maximum(mass,1e-6)
    local_std=np.sqrt(np.maximum(second-local_mean*local_mean,0))
    q=np.clip(p[yy,xx],.001,.999); z=d[yy,xx]; observed=v[yy,xx]
    fields=[np.log(q/(1-q)),q,np.clip((inside[yy,xx]-outside[yy,xx])/(.1*np.sqrt(bw*bh)+1),-3,3)/3,
            (xx+x0-(box[0]+box[2])/2)/(bw/2),(yy+y0-(box[1]+box[3])/2)/(bh/2)]
    fields += [color[yy,xx,c] for c in range(3)]
    fields += [np.clip((color[yy,xx,c]-core_color[c])/color_spread[c],-3,3)/3 for c in range(3)]
    fields += [observed,
               np.clip((z-fg_mean)/(fg_mad+10),-3,3)/3*observed*fg_ready,
               np.clip((z-bg_mean)/(bg_mad+10),-3,3)/3*observed*bg_ready,
               np.clip((np.abs(z-bg_mean)-np.abs(z-fg_mean))/30,-3,3)/3*observed*fg_ready*bg_ready,
               (z-200)/1300*observed,
               np.full(len(q),float(fg.sum())/max(int(core.sum()),1)),
               np.full(len(q),float(bg.sum())/max(int(background.sum()),1)),
               mass[yy,xx],np.clip(local_std[yy,xx]/30,0,1),
               np.clip((local_mean[yy,xx]-z)/30,-3,3)/3*observed,
               np.full(len(q),float(fg_ready)),np.full(len(q),float(bg_ready))]
    features=np.stack(fields,1).astype(np.float32)
    assert features.shape[1]==FEATURES and np.isfinite(features).all()
    coordinates=np.stack([xx+x0,yy+y0],1).astype(np.int64)
    return features,coordinates,q


class PointSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(FEATURES,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,use_depth=True):
        if not use_depth:
            features=features.clone(); features[:,RGB_FEATURES:]=0
        return features[:,0]+2*torch.tanh(self.net(features)[:,0])
