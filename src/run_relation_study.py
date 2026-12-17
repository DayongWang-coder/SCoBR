"""Compatibility dataset used by the retained annotation-safe loader.

Only the relevant deterministic RGB-D dataset remains; historical geometry
prototypes and command-line training dispatch are intentionally absent.
"""
import os
import torch
from rgbdseg.dataset import MushroomCocoDataset

class ControlledDataset(MushroomCocoDataset):
    def __init__(self,annotation,training,seed):
        super().__init__(os.environ.get('MUSHROOM_DATA_ROOT','D:/CV/data'),annotation,input_mode='rgbd',training=False)
        self.augment=training;self.seed=seed;self.epoch=0

    def flip_for_id(self,image_id):
        generator=torch.Generator().manual_seed(self.seed+self.epoch*100000+image_id)
        return self.augment and bool(torch.rand((),generator=generator)<.5)

    def __getitem__(self,index):
        image,target=super().__getitem__(index)
        if self.flip_for_id(int(target['image_id'])):
            width=image.shape[-1];image=image.flip(-1);target['masks']=target['masks'].flip(-1)
            x1=target['boxes'][:,0].clone();x2=target['boxes'][:,2].clone()
            target['boxes'][:,0]=width-x2;target['boxes'][:,2]=width-x1
        return image,target
