import argparse
import os
import random
import sys
from collections.abc import Callable

import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import calculate_training_data_size, clear_aug, get_max_data_folder


class GeometricAugmentor:

    def rotate(self, image: np.ndarray, angle: float = 15) -> np.ndarray:
        angle = random.uniform(-angle, angle)

        height, width, degenerate = image.shape
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, rotation_matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101
        )
        return rotated

    # def flip(self, image, hr_vr = 0.5):
    #     return cv2.flip(image, 1) if random.random() < hr_vr else \
    #     cv2.flip(image, 0)

    def scale(self, image: np.ndarray, scaling: float | None = None) -> np.ndarray:
        if scaling is None or scaling < 0.9 or scaling > 1.1:
            scaling = random.uniform(0.9, 1.1)
        height, width, degenerate = image.shape
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, 0, scaling)
        scaled = cv2.warpAffine(
            image, rotation_matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101
        )
        return scaled

    # def random_crop(self, image, pos:str=None, size:float=None):
    #     if pos is None or pos not in ['tl', 'tr', 'bl', 'br', 'c']:
    #         pos = random.choice(['tl', 'tr', 'bl', 'br', 'c'])
    #     if size is None or size < 0.5 or size > 0.9:
    #         size = random.uniform(0.5, 0.9)
    #     new_img = None
    #     (height, width, channels) = image.shape
    #     new_height = int(height * size)
    #     new_width = int(width * size)
    #     if pos == 'tl':
    #         new_img = image[0:new_height, 0:new_width]
    #     elif pos == 'tr':
    #         new_img = image[0:new_height, width - new_width:width]
    #     elif pos == 'bl':
    #         new_img = image[height - new_height:height, 0:new_width]
    #     elif pos == 'br':
    #         new_img = image[height - new_height:height, width - new_width:width]
    #     elif pos == 'c':
    #         start_y = (height - new_height) // 2
    #         start_x = (width - new_width) // 2
    #         new_img = image[start_y:start_y + new_height, start_x:start_x + new_width]
    # return new_img

    def random_resize(self, image: np.ndarray, factor: float | None = None) -> np.ndarray:
        if factor is None or factor < 0.8 or factor > 1.2:
            factor = random.uniform(0.8, 1.2)
        height, width, channels = image.shape
        resized = cv2.resize(image, (int(width * factor), int(height * factor)))
        return resized


class PhotometricAugmentor:

    def adjust_brightness(self, image: np.ndarray, constant: int = 30) -> np.ndarray:
        if constant not in [-30, 30]:
            constant = random.choice([-30, 30])
        img = cv2.convertScaleAbs(image, alpha=1, beta=constant)
        return img

    def adjust_contrast(self, image: np.ndarray, constant: float | None = None) -> np.ndarray:
        if constant is None or constant < 0.8 or constant > 1.2:
            constant = random.uniform(0.8, 1.2)
        img = cv2.convertScaleAbs(image, alpha=constant, beta=0)
        return img

    def add_noise(self, image: np.ndarray, noise: int | None = None) -> np.ndarray:
        if noise is None or noise < 5 or noise > 15:
            noise = random.randint(5, 15)
        gauss = np.random.normal(0, noise, image.shape)
        noisy = image.astype(np.float32) + gauss
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy

    def Gauss_blur(self, image: np.ndarray, ksize: int = 3, prob: float = 0.2) -> np.ndarray:
        return cv2.GaussianBlur(image, (ksize, ksize), 0) if random.random() < prob else image


def choose_random_augmentation() -> Callable[[np.ndarray], np.ndarray]:
    augmentor_class = random.choice((GeometricAugmentor, PhotometricAugmentor))
    algorithm = augmentor_class()
    if isinstance(algorithm, GeometricAugmentor):
        methods: tuple[Callable[[np.ndarray], np.ndarray], ...] = (
            algorithm.rotate,
            algorithm.scale,
            algorithm.random_resize,
        )
    else:
        methods = (
            algorithm.adjust_brightness,
            algorithm.adjust_contrast,
            algorithm.Gauss_blur,
            algorithm.add_noise,
        )
    return random.choice(methods)


def main(clear_existing: bool = False) -> None:
    random.seed(42)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    raw_data_folder = os.path.join(root, "data", "raw")
    aug_data_folder = os.path.join(root, "data", "augmented")
    if os.path.isdir(aug_data_folder):
        existing_files = []
        for category in os.listdir(aug_data_folder):
            category_path = os.path.join(aug_data_folder, category)
            if not os.path.isdir(category_path):
                raise FileExistsError(
                    f"Unexpected entry in augmented data directory: {category_path}"
                )
            for entry in os.listdir(category_path):
                entry_path = os.path.join(category_path, entry)
                if os.path.isdir(entry_path):
                    raise FileExistsError(
                        f"Nested directory cannot be safely cleared: {entry_path}"
                    )
                if os.path.isfile(entry_path):
                    existing_files.append(entry_path)
        if existing_files and not clear_existing:
            raise FileExistsError(
                f"Augmented images already exist in {aug_data_folder}. "
                "Pass --clear-existing to replace them."
            )
        if existing_files:
            clear_aug()

    for category in os.listdir(raw_data_folder):
        full_size = calculate_training_data_size(os.path.join(raw_data_folder, category))
        max_size = get_max_data_folder()
        aug_size = int(max_size - full_size) + 20
        if aug_size <= 0:
            aug_size = 20
        category_path = os.path.join(raw_data_folder, category)
        save_category_path = os.path.join(aug_data_folder, category)
        if not os.path.exists(save_category_path):
            os.makedirs(save_category_path)
        imgs = os.listdir(category_path)
        random.shuffle(imgs)
        if not imgs:
            # Nothing to augment for this category.
            continue
        count = 1
        attempts = 0
        while count <= aug_size:
            attempts += 1
            if attempts > full_size * 2:
                break
            img = random.choice(imgs)
            img_name = "augmented_" + category + "_" + str(count) + ".jpg"
            image = cv2.imread(os.path.join(category_path, img))
            if image is None:
                continue
            for _ in range(random.randint(1, 4)):
                method = choose_random_augmentation()
                image = method(image)
            augmented_image = image
            if augmented_image is None:
                continue
            cv2.imwrite(os.path.join(save_category_path, img_name), augmented_image)
            count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Delete existing data/augmented files before generating replacements.",
    )
    main(clear_existing=parser.parse_args().clear_existing)
