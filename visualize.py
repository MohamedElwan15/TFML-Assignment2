import os
import numpy as np
import matplotlib.pyplot as plt


def save_each_image(X, y, out_dir="digit_images", scale=20):
    for d in range(10):
        os.makedirs(os.path.join(out_dir, str(d)), exist_ok=True)

    for i in range(len(X)):
        img = X[i].reshape(8, 8)
        img = np.kron(img, np.ones((scale, scale)))
        path = os.path.join(out_dir, str(y[i]), f"{i:04d}.png")
        plt.imsave(path, img, cmap="gray_r", vmin=0, vmax=1)

    print(f"Saved {len(X)} images to {out_dir}/")