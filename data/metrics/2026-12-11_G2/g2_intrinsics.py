import hashlib
import numpy as np
a = np.load("examples/03/intrinsics.npy")
raw = open("examples/03/intrinsics.npy", "rb").read()
print("sha1", hashlib.sha1(raw).hexdigest(), "字节数", len(raw))
print("形状", a.shape, "dtype", a.dtype)
print("第一行 fx fy cx cy（832x480）:", [float(x) for x in a[0]])
print("各行相对第一行的最大偏差:", np.abs(a - a[0]).max(axis=0).tolist())
f = a[0]
print("换算到 832x464: fx %.9f fy %.9f cx %.9f cy %.9f" % (f[0], f[1] * 464 / 480, f[2], f[3] * 464 / 480))
