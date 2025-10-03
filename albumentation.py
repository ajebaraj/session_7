import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms():
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.247, 0.243, 0.261)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.CoarseDropout(
            max_holes=1, max_height=16, max_width=16,
            min_holes=1, min_height=16, min_width=16,
            fill_value=mean, mask_fill_value=None
        ),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

def get_test_transforms():
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.247, 0.243, 0.261)
    return A.Compose([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
