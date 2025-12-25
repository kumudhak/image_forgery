import os

real_path = "../dataset/real"
fake_path = "../dataset/fake"

print("Real images:", len(os.listdir(real_path)))
print("Fake images:", len(os.listdir(fake_path)))
