from torchvision import transforms

# Transformations for training data
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),          # Resize image
    transforms.RandomHorizontalFlip(),      # Data augmentation
    transforms.ToTensor(),                  # Convert image to tensor
    transforms.Normalize(                   # Normalize pixel values
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Transformations for validation and test data
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
