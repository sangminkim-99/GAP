"""Resolve EGL's device ordering, which can differ from nvidia-smi CUDA indices."""
def egl_index_for_cuda(cuda_index):
    import ctypes
    from mujoco.egl import egl_ext as egl
    library = ctypes.CDLL("libEGL.so.1")
    library.eglGetProcAddress.restype = ctypes.c_void_p
    library.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    pointer = library.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    if not pointer:
        raise RuntimeError("Cannot resolve the EGL/CUDA device mapping")
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(pointer)
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        value = ctypes.c_ssize_t(-1)
        if query(device, 0x323A, ctypes.byref(value)) and value.value == cuda_index:
            return index
    raise RuntimeError(f"No EGL device maps to CUDA GPU {cuda_index}")
