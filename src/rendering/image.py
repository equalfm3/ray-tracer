"""Image buffer and PPM/PNG output.

Stores rendered pixel data in a numpy array and writes to PPM (always
available) or PNG (requires Pillow). Applies gamma correction and
optional Reinhard tone mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ImageBuffer:
    """Floating-point image buffer with tone mapping and output.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        data: Raw linear-space pixel data (height x width x 3).
    """

    width: int = 800
    height: int = 600
    data: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Initialize the pixel buffer to black."""
        self.data = np.zeros((self.height, self.width, 3), dtype=np.float64)

    def set_pixel(self, x: int, y: int, r: float, g: float, b: float) -> None:
        """Set a pixel's color in linear space.

        Args:
            x: Column index (0 = left).
            y: Row index (0 = top).
            r: Red channel (linear, unbounded).
            g: Green channel.
            b: Blue channel.
        """
        self.data[y, x] = [r, g, b]

    def add_sample(self, x: int, y: int, r: float, g: float, b: float) -> None:
        """Accumulate a sample into the pixel buffer.

        Args:
            x: Column index.
            y: Row index.
            r: Red channel contribution.
            g: Green channel contribution.
            b: Blue channel contribution.
        """
        self.data[y, x] += [r, g, b]

    def _tone_map(self, use_reinhard: bool = False) -> np.ndarray:
        """Apply tone mapping and gamma correction.

        Args:
            use_reinhard: If True, apply Reinhard tone mapping before gamma.

        Returns:
            uint8 image array (height x width x 3).
        """
        img = np.copy(self.data)
        img = np.maximum(img, 0.0)

        if use_reinhard:
            img = img / (1.0 + img)  # Reinhard tone mapping

        # Gamma correction (gamma = 2.2 approximated by sqrt)
        img = np.sqrt(img)

        # Clamp and convert to 8-bit
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        return img

    def write_ppm(self, path: str | Path, use_reinhard: bool = False) -> None:
        """Write the image as a PPM file.

        Args:
            path: Output file path.
            use_reinhard: Apply Reinhard tone mapping.
        """
        img = self._tone_map(use_reinhard)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            f.write(f"P3\n{self.width} {self.height}\n255\n")
            for y in range(self.height):
                row = " ".join(
                    f"{img[y, x, 0]} {img[y, x, 1]} {img[y, x, 2]}"
                    for x in range(self.width)
                )
                f.write(row + "\n")

    def write_png(self, path: str | Path, use_reinhard: bool = False) -> None:
        """Write the image as a PNG file (requires Pillow).

        Args:
            path: Output file path.
            use_reinhard: Apply Reinhard tone mapping.
        """
        from PIL import Image

        img = self._tone_map(use_reinhard)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img, "RGB").save(str(path))


if __name__ == "__main__":
    # Generate a gradient test image
    buf = ImageBuffer(width=256, height=256)
    for y in range(buf.height):
        for x in range(buf.width):
            r = x / (buf.width - 1)
            g = (buf.height - 1 - y) / (buf.height - 1)
            b = 0.25
            buf.set_pixel(x, y, r, g, b)

    buf.write_ppm("/tmp/test_gradient.ppm")
    print(f"Wrote gradient image to /tmp/test_gradient.ppm ({buf.width}x{buf.height})")

    try:
        buf.write_png("/tmp/test_gradient.png")
        print("Wrote PNG version to /tmp/test_gradient.png")
    except ImportError:
        print("Pillow not installed — PNG output unavailable")
