"""Prediction-mask-only instance grade descriptors; no annotation arguments."""
import numpy as np
from scipy.ndimage import distance_transform_edt,binary_erosion

RGB_NAMES=['log_area','log_width','log_height','aspect','fill','eccentricity','perimeter_scale','center_x','center_y','log_major_axis','log_minor_axis']
RGB_NAMES += [f'RGB_{c}_{s}' for c in range(3) for s in ('mean','std','q10','q50','q90')]
RGB_NAMES += [f'RGB_{c}_hist{k}' for c in range(3) for k in range(8)]
V_NAMES=['coverage','core_coverage','edge_coverage','log_core_observed','quadrant_balance','K_available','quality_ready']
Z_NAMES=['median_z','IQR_z','std_z','core_minus_all','observed_major_mm','observed_minor_mm','projection_major_mm','projection_minor_mm','plane_residual_MAD','plane_x_slope','plane_y_slope']
N_RGB=len(RGB_NAMES);N_V=len(V_NAMES);N_FEATURES=N_RGB+N_V+len(Z_NAMES)

def axes(xy):
    if len(xy)<2:return 0.,0.,np.array([1.,0.])
    centered=xy-xy.mean(0);cov=centered.T@centered/max(len(xy),1);values,vectors=np.linalg.eigh(cov)
    long=vectors[:,-1];short=vectors[:,0]
    return float(np.ptp(centered@long)),float(np.ptp(centered@short)),long

def describe(rgb,depth,mask,calibration,offset=(0,0),frame_shape=None):
    """RGB uint8, native crop depth/mask, nominal camera parameters or None."""
    assert mask.any() and rgb.shape[:2]==depth.shape==mask.shape
    yy,xx=np.where(mask);h,w=mask.shape;fh,fw=frame_shape or mask.shape
    ox,oy=offset;area=len(xx);width=xx.max()-xx.min()+1;height=yy.max()-yy.min()+1
    major,minor,_=axes(np.column_stack([xx,yy]));perimeter=int((mask&~binary_erosion(mask,np.ones((3,3)),border_value=0)).sum())
    fields=[np.log1p(area)/10,np.log1p(width)/7,np.log1p(height)/7,width/max(height,1)/10,
        area/(width*height),1-minor/max(major,1),perimeter/max(np.sqrt(area),1)/10,
        (float(xx.mean())+ox)/fw,(float(yy.mean())+oy)/fh,np.log1p(major)/7,np.log1p(minor)/7]
    color=rgb[mask].astype(float)/255
    for c in range(3):fields += [float(color[:,c].mean()),float(color[:,c].std())]+np.quantile(color[:,c],[.1,.5,.9]).tolist()
    for c in range(3):fields += (np.histogram(color[:,c],bins=8,range=(0,1))[0]/area).tolist()
    assert len(fields)==N_RGB
    v=(depth>=200)&(depth<=1500);inside=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    core=mask&(inside>=5);edge=mask&(inside<=4);obs=mask&v;co=core&v
    qy,qx=np.where(obs);mx,my=(xx.min()+xx.max())/2,(yy.min()+yy.max())/2
    counts=[int(((qx>=mx if a else qx<mx)&(qy>=my if b else qy<my)).sum()) for a in (False,True) for b in (False,True)]
    constant=not obs.any() or np.ptp(depth[obs])==0
    ready=bool(obs.sum()>=64 and co.sum()>=32 and obs.sum()/area>=.2 and calibration is not None and not constant)
    support=[float(obs.sum()/area),float(co.sum()/max(int(core.sum()),1)),float((edge&v).sum()/max(int(edge.sum()),1)),
        float(np.log1p(co.sum())/10),float(4*min(counts)/max(int(obs.sum()),1)),float(calibration is not None),float(ready)]
    numeric=np.zeros(len(Z_NAMES),float)
    if ready:
        unit=calibration['unit'];values=depth[obs]*unit;corevalues=depth[co]*unit
        median=float(np.median(values));center=float(np.median(corevalues));fx,fy=calibration['fx'],calibration['fy']
        XY=np.column_stack([(qx+ox-calibration['cx'])*values/fx,(qy+oy-calibration['cy'])*values/fy])
        observed_major,observed_minor,_=axes(XY)
        planar=np.column_stack([(xx+ox-calibration['cx'])*center/fx,(yy+oy-calibration['cy'])*center/fy])
        project_major,project_minor,_=axes(planar)
        # Surface variation describes the visible surface, never full cap thickness.
        nx=(qx-(xx.min()+xx.max())/2)/max(width/2,1);ny=(qy-(yy.min()+yy.max())/2)/max(height/2,1)
        A=np.column_stack([np.ones(len(qx)),nx,ny]);target=(values-median)/30
        beta=np.linalg.solve(A.T@A+np.diag([1e-6,.01,.01]),A.T@target)
        error=values-(median+30*(A@beta))
        numeric=np.array([(median-200)/1300,(np.quantile(values,.75)-np.quantile(values,.25))/100,
            np.std(values)/100,(center-median)/100,observed_major/100,observed_minor/100,project_major/100,project_minor/100,
            np.median(abs(error))/50,beta[1],beta[2]])
        numeric=np.clip(numeric,-10,10)
    result=np.r_[fields,support,numeric].astype(np.float32);assert result.shape==(N_FEATURES,) and np.isfinite(result).all()
    return result,ready,dict(observed=int(obs.sum()),core_observed=int(co.sum()),constant=constant,ready=ready)

def feature_pair(rgb,depth,mask,calibration,offset,frame_shape,seed):
    if not mask.any():
        return np.zeros(N_FEATURES,np.float32),np.zeros(N_FEATURES,np.float32),False,dict(observed=0,core_observed=0,constant=True,ready=False,empty_prediction=True)
    real,ready,receipt=describe(rgb,depth,mask,calibration,offset,frame_shape)
    shuffled=depth.copy();v=(depth>=200)&(depth<=1500);values=depth[v].copy();np.random.RandomState(seed).shuffle(values);shuffled[v]=values
    other,sready,_=describe(rgb,shuffled,mask,calibration,offset,frame_shape)
    # Readiness uses observed-mask range, whose constancy could differ after ROI shuffle.
    # Keep the real input admission for all controls and zero unavailable feature values.
    if not ready:other[N_RGB+N_V:]=0
    other[:N_RGB+N_V]=real[:N_RGB+N_V]
    assert np.array_equal(real[:N_RGB+N_V],other[:N_RGB+N_V])
    return real,other,ready,receipt

def select_features(x,mode):
    out=x.copy()
    if mode=='rgb':out[:,N_RGB:]=0
    elif mode=='support':out[:,N_RGB+N_V:]=0
    return out
