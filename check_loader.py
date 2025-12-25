from data_loader import get_dataloaders

# THIS IS YOUR BASE PATH
base_path = r"C:\Users\kumud\OneDrive\Desktop\FINAL YR PROJECT\dataset"

train_loader, val_loader, test_loader = get_dataloaders(
    base_path=base_path,
    batch_size=16
)

# Take ONE batch to test
images, labels = next(iter(train_loader))

print("Image batch shape :", images.shape)
print("Label batch shape :", labels.shape)
print("First 10 labels   :", labels[:10])
