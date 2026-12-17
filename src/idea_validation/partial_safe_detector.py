"""Positive-only detector supervision on partially annotated images.

The backbone and mask head stay frozen. Complete images retain standard losses.
Ignored partial-image negatives never enter CE/BCE; positive losses retain the
original sampling-budget denominator rather than being inflated by missing labels.
"""
import torch
from rgbdseg.models import build_model


class PartialSafeDetector(torch.nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        self.detector=build_model('rgb',num_classes=2,pretrained=pretrained)
        self.partial_image=False
        self.last_stats={}
        rpn=self.detector.rpn
        assign_original=rpn.assign_targets_to_anchors
        loss_original=rpn.compute_loss
        select_original=self.detector.roi_heads.select_training_samples

        def assign(anchors,targets):
            labels,matched=assign_original(anchors,targets)
            if self.partial_image:
                labels=[label.masked_fill(label==0,-1) for label in labels]
            return labels,matched

        def rpn_loss(objectness,deltas,labels,targets):
            losses=loss_original(objectness,deltas,labels,targets)
            if self.partial_image:
                assert len(labels)==1,'Prototype requires batch size one'
                budget=rpn.fg_bg_sampler.batch_size_per_image
                maximum_positive=int(budget*rpn.fg_bg_sampler.positive_fraction)
                count=min(int((labels[0]>0).sum()),maximum_positive)
                if count==0: raise RuntimeError('Partial image has no positive RPN anchor')
                self.last_stats['partial_sampled_rpn_positives']=count
                # Standard RPN losses divide by all sampled anchors; restore that
                # denominator after the partial sampler excluded unknown negatives.
                losses=tuple(loss*count/budget for loss in losses)
            return losses

        def select(proposals,targets):
            proposals,matched,labels,regression=select_original(proposals,targets)
            count=sum(int((label>0).sum()) for label in labels)
            total=sum(len(label) for label in labels)
            self.last_stats.update(roi_positives=count,roi_sampled=total)
            self.roi_positive_fraction=count/max(total,1)
            if self.partial_image:
                if count==0: raise RuntimeError('Partial image has no positive ROI')
                # Torch CE ignores -100; torchvision box/mask losses select >0.
                labels=[label.masked_fill(label==0,-100) for label in labels]
            return proposals,matched,labels,regression

        rpn.assign_targets_to_anchors=assign
        rpn.compute_loss=rpn_loss
        self.detector.roi_heads.select_training_samples=select

    def forward(self,images,targets=None,partial=False):
        self.partial_image=bool(partial and self.training)
        self.last_stats=dict(partial_background_ignored=self.partial_image)
        losses=self.detector([image[:3] for image in images],targets)
        if self.training and self.partial_image:
            # CE's ignore-index mean divides by positives only. Restore division
            # by all sampled ROIs to match the complete-image positive weight.
            losses['loss_classifier']=losses['loss_classifier']*self.roi_positive_fraction
        return losses

    @property
    def relation_stats(self):
        return self.last_stats
