"""Decode masks at a second image scale while preserving original RGB detections."""
import torch
from torch import nn
from torchvision.models.detection.roi_heads import maskrcnn_inference, paste_masks_in_image


class FixedProposalMaskScale(nn.Module):
    def __init__(self, reference, minimum_size=720):
        super().__init__()
        self.reference=reference
        self.minimum_size=int(minimum_size)

    @torch.no_grad()
    def forward(self, images):
        assert len(images)==1 and not self.training
        result=self.reference(images)[0]
        # Detection boxes and scores originate from the unchanged 512px detector.
        del result['masks']
        detector=self.reference.detector
        previous=detector.transform.min_size
        try:
            detector.transform.min_size=(self.minimum_size,)
            original_size=images[0].shape[-2:]
            transformed,_=detector.transform([images[0][:3]],None)
            features=detector.backbone(transformed.tensors)
            h,w=transformed.image_sizes[0]
            oh,ow=original_size
            ratio=result['boxes'].new_tensor([w/ow,h/oh,w/ow,h/oh])
            boxes=result['boxes']*ratio
            pooled=detector.roi_heads.mask_roi_pool(features,[boxes],transformed.image_sizes)
            logits=detector.roi_heads.mask_predictor(detector.roi_heads.mask_head(pooled))
            probabilities=maskrcnn_inference(logits,[result['labels']])[0]
            result['masks']=paste_masks_in_image(probabilities,result['boxes'],original_size)
        finally:
            detector.transform.min_size=previous
        return [result]
