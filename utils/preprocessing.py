
import torch

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# Input resolution (Height, Width)
IMAGE_HEIGHT = 192
IMAGE_WIDTH = 256

IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)


# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# RGB image preprocessing
image_transform = transforms.Compose([

    transforms.Resize(
        IMAGE_SIZE,
        interpolation=InterpolationMode.BILINEAR,
        antialias=True
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )

])


# Ground-truth saliency map preprocessing
saliency_transform = transforms.Compose([

    transforms.Resize(
        IMAGE_SIZE,
        interpolation=InterpolationMode.BILINEAR,
        antialias=True
    ),

    transforms.ToTensor()

])


def preprocess_image(image):

    image = image.convert("RGB")

    return image_transform(image)


def preprocess_saliency(saliency):

    saliency = saliency.convert("L")

    return saliency_transform(saliency)


def denormalize_image(tensor):

    mean = tensor.new_tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = tensor.new_tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    tensor = tensor * std + mean

    return torch.clamp(tensor, 0, 1)

