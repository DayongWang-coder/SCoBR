"""RGB detector factory retained from the evaluated model; unused backbones removed."""
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import (
    MaskRCNNPredictor, MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
)

MODEL_MIN_SIZE=512
MODEL_MAX_SIZE=1280

def _replace_predictors(model: MaskRCNN, num_classes: int) -> MaskRCNN:
    in_features=model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor=FastRCNNPredictor(in_features,num_classes)
    mask_in=model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor=MaskRCNNPredictor(mask_in,256,num_classes)
    return model

def build_model(model_type='rgb',num_classes=2,pretrained=True):
    if model_type!='rgb':
        raise ValueError('The selected system uses an RGB proposal detector.')
    if num_classes<2:
        raise ValueError('num_classes includes background')
    model=maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,min_size=MODEL_MIN_SIZE,max_size=MODEL_MAX_SIZE,
    )
    return _replace_predictors(model,num_classes)
