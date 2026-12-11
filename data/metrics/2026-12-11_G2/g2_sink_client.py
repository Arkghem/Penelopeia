import socket, time
t = time.monotonic()
s = socket.create_connection(("127.0.0.1", 9000))
n = 0
while True:
    b = s.recv(1 << 16)
    if not b:
        break
    n += len(b)
dt = time.monotonic() - t
print("%d 字节（%.1f MB）用了 %.2f 秒，%.2f MB/s" % (n, n / 2**20, dt, n / 2**20 / dt))
