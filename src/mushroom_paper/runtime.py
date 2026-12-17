from pathlib import Path
import os,json,hashlib

ROOT=Path(__file__).resolve().parents[2]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    digest=hashlib.sha256()
    with open(path,'rb')as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def configure():
    config=read(ROOT/'config/local.json')
    os.environ.setdefault('MUSHROOM_DATA_ROOT',config['data_root'])
    os.environ['TORCH_HOME']=str(ROOT/'assets/torch')
    return config

def selected_model(device='cuda',check_hashes=True):
    configure()
    import torch
    from idea_validation.dual_context_consensus_depth import DualContextConsensusDepth
    recipe=read(ROOT/'config/model.json')
    def load(entry):
        path=ROOT/entry['path']
        if check_hashes and sha(path)!=entry['sha256']:raise ValueError('Checkpoint hash differs: '+str(path))
        return torch.load(path,map_location='cpu',weights_only=False)['model']
    states=[load(e)for e in recipe['consensus_constructor_checkpoints']]
    depth=[load(e)for e in recipe['depth_checkpoints']]
    reference=next(s for e,s in zip(recipe['consensus_constructor_checkpoints'],states)if e['parameter']=='replay_state')
    model=DualContextConsensusDepth(states,reference,depth)
    return model.to(device).eval()

def dataset(annotation='dev_18_v3.json'):
    configure()
    from run_relation_study import ControlledDataset
    return ControlledDataset(ROOT/'data/annotations'/annotation,False,42)

def encode(prediction,image_id):
    import numpy as np
    from pycocotools import mask as mu
    rows=[]
    for i,score in enumerate(prediction['scores']):
        binary=(prediction['masks'][i,0].detach().cpu().numpy()>=.5).astype(np.uint8)
        rle=mu.encode(np.asfortranarray(binary));rle['counts']=rle['counts'].decode('ascii')
        x0,y0,x1,y1=prediction['boxes'][i].detach().cpu().tolist()
        rows.append(dict(image_id=image_id,category_id=int(prediction['labels'][i]),score=float(score),bbox=[x0,y0,x1-x0,y1-y0],segmentation=rle))
    return rows
