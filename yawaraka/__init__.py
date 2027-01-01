import ctypes
import os
import warnings
import warp as wp

wp.init()
if os.name == "nt" and not wp.config.kernel_cache_dir.isascii():
    # Warp cannot compile GPU code below a folder with non-ASCII letters: use the short (8.3) name if there is one
    buf = ctypes.create_unicode_buffer(32768)
    if ctypes.windll.kernel32.GetShortPathNameW(wp.config.kernel_cache_dir, buf, len(buf)):
        wp.config.kernel_cache_dir = buf.value
    if not wp.config.kernel_cache_dir.isascii():
        warnings.warn(f"GPU code cannot be compiled in {wp.config.kernel_cache_dir}. Set the environment variable "
                      "WARP_CACHE_PATH to a folder whose path has only ASCII letters, for example C:/warp_cache.")
