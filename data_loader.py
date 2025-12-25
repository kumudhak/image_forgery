from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from img_transforms import train_transform, val_test_transform


def get_dataloaders(base_path, batch_size=16):
    """
    base_path:
        Path to 'dataset' folder
        (contains train/, val/, test/)
    """

    # TRAIN DATA
    train_dataset = ImageFolder(
        root=f"{base_path}/train",
        transform=train_transform
    )

    # VALIDATION DATA
    val_dataset = ImageFolder(
        root=f"{base_path}/val",
        transform=val_test_transform
    )

    # TEST DATA
    test_dataset = ImageFolder(
        root=f"{base_path}/test",
        transform=val_test_transform
    )

    # DATALOADERS (batching)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
