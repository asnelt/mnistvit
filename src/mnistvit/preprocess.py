from os import PathLike, fspath

import torch
from torch.utils.data import DataLoader, Subset
from torchcodec.decoders import decode_image
from torchvision import datasets
from torchvision.transforms import v2


def preprocess_mnist(
    data_dir: str | PathLike, train: bool, use_augmentation: bool = False
) -> datasets.VisionDataset:
    """Preprocess the MNIST dataset.

    Normalizes the MNIST dataset with training mean and standard deviation and
    optionally augments the dataset with random affine transformations.

    Args:
        data_dir (str or os.PathLike): Directory of the MNIST dataset.
        train (bool): If true, loads the training set, else the test set.
        use_augmentation (bool, optional): If true, augments the dataset with random
            affine transformations.  Default: `False`.

    Returns:
        torchvision.datasets.VisionDataset: Image, target pairs.
    """
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize((0.1307,), (0.3081,)),
        ]
    )
    if use_augmentation:
        # Data augmentation
        transform = v2.Compose(
            [
                v2.RandomAffine(degrees=16, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transform,
            ]
        )
    dataset = datasets.MNIST(data_dir, train=train, download=True, transform=transform)
    return dataset


def get_train_loaders_mnist(
    data_dir: str | PathLike,
    batch_size: int,
    train_fraction: float = 1.0,
    use_augmentation: bool = True,
    split_seed: int | None = None,
) -> tuple[DataLoader, DataLoader | None]:
    """Get training loaders of the MNIST dataset.

    Args:
        data_dir (str or os.PathLike): Directory of the MNIST dataset.
        batch_size (int): Size of the batches of the training and validation loaders.
        train_fraction (float, optional): Fraction of the set used for the training
            loader.  The remainder is used for the validation loader.  Default: 1.0.
        use_augmentation (bool, optional): If true, augments the training set with
            random affine transformations.  Default: `True`.
        split_seed (int or None, optional): Seed for the train-validation split.
            Default: `None`.

    Returns:
        tuple: Training loader and validation loader, where the latter is `None` if
            `train_fraction` is 1.
    """
    assert 0 <= train_fraction <= 1
    dataset = preprocess_mnist(data_dir, train=True, use_augmentation=use_augmentation)
    if train_fraction == 1.0:
        train_loader = DataLoader(dataset, shuffle=True, batch_size=batch_size)
        val_loader = None
    else:
        num_train = int(len(dataset) * train_fraction)
        generator = (
            None if split_seed is None else torch.Generator().manual_seed(split_seed)
        )
        ind_perm = torch.randperm(len(dataset), generator=generator).tolist()
        train_set = Subset(dataset, ind_perm[:num_train])
        # For the validation set, generate a dataset without augmentation
        dataset_noaug = preprocess_mnist(data_dir, train=True, use_augmentation=False)
        val_set = Subset(dataset_noaug, ind_perm[num_train:])
        train_loader = DataLoader(train_set, shuffle=True, batch_size=batch_size)
        val_loader = DataLoader(val_set, shuffle=False, batch_size=batch_size)
    return train_loader, val_loader


def get_test_loader_mnist(data_dir: str | PathLike, batch_size: int) -> DataLoader:
    """Get test loader of the MNIST dataset.

    Args:
        data_dir (str or os.PathLike): Directory of the MNIST dataset.
        batch_size (int): Size of the batches of the test loader.

    Returns:
        torch.utils.data.DataLoader: Test loader.
    """
    dataset = preprocess_mnist(data_dir, train=False)
    loader = DataLoader(dataset, shuffle=False, batch_size=batch_size)
    return loader


def read_digit_image(image_file: str | PathLike) -> torch.Tensor:
    """Load a single digit image from a file.

    Center crops and resizes the image to 28 by 28 pixels, then standardizes it with its
    own mean and standard deviation.  Also inverts the image if there are more bright
    than dark pixels.

    Args:
        image_file (str or os.PathLike): The image file.

    Returns:
        torch.Tensor: The preprocessed digit image.
    """
    image = decode_image(fspath(image_file), mode="GRAY")
    transform = v2.Compose(
        [
            v2.CenterCrop(min(image.size()[1:])),
            v2.Resize([28, 28]),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    image = transform(image)
    # For robustness, standardize with image statistics rather than MNIST statistics
    image = v2.Normalize((image.mean(),), (image.std().clamp(min=1e-7),))(image)
    # Check if we need to invert the image
    if (image > 0).count_nonzero() > image.numel() / 2:
        # More bright than dark pixels
        image = -image
    return image
