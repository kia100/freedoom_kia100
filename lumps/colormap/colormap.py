from PIL import Image
import numpy as np

# Load the custom colormap image
image  = Image.open("COLORMAP2.png").convert("RGB")
pixels = np.asarray(image, dtype=np.int32)

if pixels.shape != (34, 256, 3):
    raise ValueError("Image resolution must be exactly 256x34 pixels")

# Load the Doom palette
with open("PLAYPAL.pal", "rb") as file:
    data = file.read(768)

if len(data) != 768:
    raise ValueError("PLAYPAL must contain at least 768 bytes")

palette = np.frombuffer(data, dtype=np.uint8)
palette = palette.reshape(256, 3).astype(np.int32)

# Convert each RGB pixel to its nearest palette index
difference = pixels[:, :, None, :] - palette[None, None, :, :]
distances  = np.sum(difference ** 2, axis=3)
colormap   = np.argmin(distances, axis=2).astype(np.uint8)

# Export the converted COLORMAP lump
colormap.tofile("COLORMAP.lmp")

print("COLORMAP successfully generated!")
print("Size:", colormap.nbytes, "bytes")
